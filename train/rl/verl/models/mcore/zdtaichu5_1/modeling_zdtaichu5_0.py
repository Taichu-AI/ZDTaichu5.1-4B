# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Megatron-Core model for ZDTaichu5.0.

Architecture
------------
    Vision encoder : C-RADIOv4-H  (ViT-H/16, 653 M params)
                     Loaded via HF ``AutoModel``; identical copies are held
                     on every tensor-parallel rank (replicated, not sharded).
                     ``make_preprocessor_external()`` is called so that pixel
                     normalisation is handled externally by the image processor,
                     exactly as in the HF ``ZDTaichu5_0_ForConditionalGeneration`` model.

    Pixel shuffle  : Space-to-depth 2×2 merge matching HF ``ps_version='v2'``:
                     (N, H, W, 1280) → (N, H/2, W/2, 5120)

    Projector      : ``ZDTaichu5_0_Projector`` (mirrors HF ``mlp1``):
                       norm         TENorm(5120)                — replicated
                       linear_fc1   TEColumnParallelLinear(5120→20480)
                       act          SquaredReLU                 — no params
                       linear_fc2   TERowParallelLinear(20480→H)

    LLM decoder    : ``Qwen3VLGPTModel`` — Qwen3.5 hybrid:
                     24 Gated DeltaNet + 8 full attention (9B, interval=4)
                     Fully distributed via Megatron TP / PP / SP.

Position encoding (M-RoPE)
--------------------------
    ``get_rope_index()`` mirrors ``ZDTaichu5_0_ForConditionalGeneration.get_rope_index()`` exactly:
      - text   tokens → 1-D positions, same value on all 3 (t, h, w) channels
      - image  tokens → InternVL tile-grid positions from ``image_grid_thw``,
                        with optional thumbnail tile at coarser resolution
      - video  tokens → (t=frame_idx, h=local_row, w=local_col)

    The result ``position_ids (3, B, S)`` is forwarded to ``Qwen3VLGPTModel``,
    which applies interleaved absolute M-RoPE in ``Qwen3VLSelfAttention``.

Training vs inference
---------------------
    EVS (Efficient Video Sampling) is an inference-time optimisation and is
    intentionally NOT applied here, so gradients flow through all video tokens.
    ``rope_deltas`` caching (needed for incremental decoding) is also omitted.
"""

import itertools
import warnings
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel

from megatron.core import tensor_parallel
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TENorm,
    TERowParallelLinear,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel import scatter_to_sequence_parallel_region
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec

from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.text_model import Qwen3VLGPTModel
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_config import (
    Qwen3VLTransformerConfig,
)
from megatron.bridge.utils.common_utils import hook_hf_module_setattr_for_tp_grad_sync
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import preprocess_packed_seqs

def _build_text_only_position_ids(
    input_ids: torch.LongTensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.LongTensor:
    """
    Build position_ids for a text-only sample (no images, no videos).

    Returns shape ``(3, B, S)`` to match the M-RoPE convention used by
    the multi-modal path; all 3 channels carry identical values since
    text has no spatial structure.

    When ``attention_mask`` is an integer-coded sub-sequence id mask
    (packed mode), positions reset to 0 at every sub-sequence boundary
    — same convention as get_rope_index, so train-time and inference-
    time absolute positions stay aligned.

    When ``attention_mask`` is binary 0/1 or None, this is a normal
    monotonically increasing sequence per batch element.
    """
    B, S = input_ids.shape
    device = input_ids.device
    position_ids = torch.zeros(3, B, S, dtype=torch.long, device=device)

    for b in range(B):
        if attention_mask is not None:
            am_b = attention_mask[b].long()
            valid = am_b > 0
            n_valid = valid.sum().item()
            if n_valid == 0:
                continue
            sub_seq_ids = am_b[valid]

            # Detect packed mode (sub-seq ids contain values other than just 1)
            unique_ids = torch.unique(sub_seq_ids)
            is_packed = unique_ids.numel() > 1 or (
                unique_ids.numel() == 1 and unique_ids.item() != 1
            )

            if is_packed:
                # Reset position at each sub-seq boundary
                change_points = (
                    sub_seq_ids[1:] != sub_seq_ids[:-1]
                ).nonzero(as_tuple=False).squeeze(-1) + 1
                boundaries = (
                    [0] + change_points.tolist() + [n_valid]
                )

                pos = torch.zeros(n_valid, dtype=torch.long, device=device)
                for s, e in zip(boundaries[:-1], boundaries[1:]):
                    pos[s:e] = torch.arange(e - s, device=device)
            else:
                # Single sequence
                pos = torch.arange(n_valid, device=device)

            # Scatter to valid positions; padding stays at 0
            for c in range(3):
                position_ids[c, b, valid] = pos
        else:
            # No attention_mask — straight 0..S-1
            pos = torch.arange(S, device=device)
            for c in range(3):
                position_ids[c, b] = pos

    return position_ids
# ---------------------------------------------------------------------------
# Activation
# ---------------------------------------------------------------------------

class SquaredReLU(nn.Module):
    """Squared ReLU: f(x) = relu(x)².  Matches the HF projector activation."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.pow(F.relu(x), 2)



class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        return (self.weight.to(torch.float32) * hidden_states).to(input_dtype)
# ---------------------------------------------------------------------------
# MLP projector
# ---------------------------------------------------------------------------

class ZDTaichu5_0_Projector(MegatronModule):
    """
    Two-layer MLP projector connecting C-RADIOv4-H to the Qwen3.5 LLM.

    Replicates the HF ``mlp1`` Sequential in a TP-aware way.  Sub-module
    names map 1:1 to HF ``Sequential`` indices so that bridge ``AutoMapping``
    entries resolve without custom mapping classes:

        Megatron sub-module       HF Sequential key
        ─────────────────────     ──────────────────
        mlp1.norm.weight          mlp1.0.weight        (standard RMSNorm, γ=1)
        mlp1.linear_fc1.weight    mlp1.1.weight        (ColumnParallelLinear)
        mlp1.linear_fc2.weight    mlp1.3.weight        (RowParallelLinear)

    Note on zero-centred gamma
    --------------------------
    Because the LLM config has ``layernorm_zero_centered_gamma=True``,
    ``TENorm`` stores γ in ``[−1, ∞)`` and applies ``output × (1 + γ)``.
    The HF projector uses standard RMSNorm (``output × γ``, γ=1).
    The bridge uses ``RMSNorm2ZeroCenteredRMSNormMapping`` (subtract / add 1)
    to convert between the two representations.

    Shapes (9B, force_image_size=512, downsample_ratio=0.5):
        pixel_shuffle_dim  =  1280 / 0.5²  =  5120
        projector_hidden   =  20480
        llm_hidden         =  4096
    """

    def __init__(
        self,
        config: Qwen3VLTransformerConfig,
        pixel_shuffle_dim: int = 5120,
        projector_hidden: int = 20480,
    ) -> None:
        super().__init__(config=config)

        # mlp1.0  — RMSNorm, replicated across all TP ranks
        self.norm = TENorm(config, pixel_shuffle_dim, eps=1e-5)

        # mlp1.1  — column-parallel: (psD → pH), output kept sharded
        self.linear_fc1 = TEColumnParallelLinear(
            pixel_shuffle_dim,
            projector_hidden,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            gather_output=False,
        )

        # mlp1.2  — no learnable parameters
        self.act = SquaredReLU()

        # mlp1.3  — row-parallel: (pH → H), input taken as sharded
        self.linear_fc2 = TERowParallelLinear(
            projector_hidden,
            config.hidden_size,
            config=config,
            init_method=config.output_layer_init_method,
            bias=False,
            skip_bias_add=False,
            input_is_parallel=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: ``(N, pixel_shuffle_dim)`` features after pixel-shuffle flatten.

        Returns:
            ``(N, hidden_size)`` projected features ready for LLM injection.
        """
        x = self.norm(x)
        x, _ = self.linear_fc1(x)
        x = self.act(x)
        x, _ = self.linear_fc2(x)
        return x


# ---------------------------------------------------------------------------
# 3-D M-RoPE position IDs
# ---------------------------------------------------------------------------

def _get_vision_position_ids(
    start_position: int,
    tile_rows: int,
    tile_cols: int,
    tile_h: int,
    tile_w: int,
    has_thumbnail: bool,
    device: torch.device,
) -> torch.LongTensor:
    """
    Compute 3-D (temporal, height, width) position IDs for one tiled image.

    Token layout (raster order):
      1. Grid tiles: tile(0,0), tile(0,1), …, tile(R-1, C-1).
         Each tile contributes ``tile_h × tile_w`` tokens in raster order.
      2. Thumbnail tile (when ``has_thumbnail=True``):
         thumbnail local(r, c) maps to global(r × tile_rows, c × tile_cols)
         so its positions overlay the grid at coarser spatial resolution.

    Returns:
        ``LongTensor`` of shape ``(3, num_vision_tokens)`` —
        rows are [temporal, height, width] positions.
    """
    npt = tile_h * tile_w

    # ── Grid tiles ──────────────────────────────────────────────────────────
    num_grid_tiles = tile_rows * tile_cols
    tile_idx = torch.arange(num_grid_tiles, device=device)
    tr = tile_idx // tile_cols
    tc = tile_idx % tile_cols

    local_idx = torch.arange(npt, device=device)
    lr = local_idx // tile_w
    lc = local_idx % tile_w

    global_h = (tr[:, None] * tile_h + lr[None, :]).reshape(-1).long()
    global_w = (tc[:, None] * tile_w + lc[None, :]).reshape(-1).long()

    total_grid = num_grid_tiles * npt
    pos_t = torch.full((total_grid,), start_position, device=device, dtype=torch.long)
    pos_h = start_position + global_h
    pos_w = start_position + global_w

    # ── Thumbnail tile ───────────────────────────────────────────────────────
    if has_thumbnail:
        thumb_h = (lr * tile_rows).long()
        thumb_w = (lc * tile_cols).long()
        pos_t = torch.cat([pos_t, pos_t.new_full((npt,), start_position)])
        pos_h = torch.cat([pos_h, start_position + thumb_h])
        pos_w = torch.cat([pos_w, start_position + thumb_w])

    return torch.stack([pos_t, pos_h, pos_w], dim=0)  # (3, num_tokens)

'''
def get_rope_index(
    tile_h: int,
    tile_w: int,
    img_context_token_id: int,
    video_context_token_id: int,
    input_ids: torch.LongTensor,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    mm_token_type_ids: Optional[torch.IntTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute 3-D M-RoPE position IDs for a mixed vision + text batch.

    Mirrors ``ZDTaichu5_0_ForConditionalGeneration.get_rope_index()`` exactly, using
    ``mm_token_type_ids`` (0=text, 1=image, 2=video) to classify each token:
      - text:  monotonically increasing integers, same on all 3 channels
      - image: ``_get_vision_position_ids()`` from InternVL tile grid
      - video: per-frame temporal position; shared spatial positions per tile

    Args:
        tile_h:                 Token rows per tile (image_size//patch_size × ds).
        tile_w:                 Token cols per tile.
        img_context_token_id:   ID for ``<|image_pad|>`` (248056).
        video_context_token_id: ID for ``<|video_pad|>`` (248057).
        input_ids:              ``(B, S)``
        image_grid_thw:         ``(num_images, 3)`` — each row ``(1, R, C)``
        video_grid_thw:         ``(num_videos, 3)`` — each row ``(F, 1, 1)``
        mm_token_type_ids:      ``(B, S)``, derived from ``input_ids`` if None
        attention_mask:         ``(B, S)`` binary mask

    Returns:
        position_ids:           ``(3, B, S)``
        mrope_position_deltas:  ``(B, 1)``
    """
    npt = tile_h * tile_w
    B, S = input_ids.shape
    device = input_ids.device

    if mm_token_type_ids is None:
        mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
        mm_token_type_ids[input_ids == img_context_token_id] = 1
        mm_token_type_ids[input_ids == video_context_token_id] = 2

    position_ids = torch.zeros(3, B, S, dtype=input_ids.dtype, device=device)
    mrope_position_deltas: List[torch.Tensor] = []

    grid_iters = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(video_grid_thw) if video_grid_thw is not None else None,
    }

    for b, cur_ids in enumerate(input_ids):
        token_types = mm_token_type_ids[b]
        if attention_mask is not None:
            valid = attention_mask[b].bool()
            cur_ids = cur_ids[valid]
            token_types = token_types[valid]

        groups = []
        for key, grp in itertools.groupby(enumerate(token_types.tolist()), lambda x: x[1]):
            grp = list(grp)
            groups.append((key, grp[0][0], grp[-1][0] + 1))

        current_pos = 0
        pos_ids_list: List[torch.Tensor] = []

        # Video tracking state: the plugin interleaves text (frame headers,
        # <|vision_start|>, <|vision_end|>) between per-frame <|video_pad|>
        # groups, so a single video produces multiple type-2 segments.  We
        # track the active video across groups to assign correct per-frame
        # temporal positions without consuming a new grid entry per frame.
        _vid_active = False
        _vid_num_frames = 0
        _vid_frame_idx = 0
        _vid_spatial_start = 0

        for modality, start_idx, end_idx in groups:
            seg_len = end_idx - start_idx

            if modality == 0:  # text
                pos_ids_list.append(
                    torch.arange(seg_len, device=device).view(1, -1).expand(3, -1) + current_pos
                )
                current_pos += seg_len

            elif modality == 1:  # image
                _vid_active = False  # reset video state
                grid = next(grid_iters[1])
                tile_rows = grid[1].item()
                tile_cols = grid[2].item()
                grid_tokens = tile_rows * tile_cols * npt
                has_thumbnail = seg_len > grid_tokens

                vpos = _get_vision_position_ids(
                    start_position=current_pos,
                    tile_rows=tile_rows,
                    tile_cols=tile_cols,
                    tile_h=tile_h,
                    tile_w=tile_w,
                    has_thumbnail=has_thumbnail,
                    device=device,
                )
                assert vpos.shape[1] == seg_len, (
                    f"Image position count mismatch: {vpos.shape[1]} vs {seg_len} "
                    f"(grid=({tile_rows},{tile_cols}), thumbnail={has_thumbnail})"
                )
                pos_ids_list.append(vpos)
                current_pos += max(tile_rows * tile_h, tile_cols * tile_w)

            elif modality == 2:  # video frame
                if not _vid_active:
                    # Start of a new video — consume one grid entry.
                    grid = next(grid_iters[2])
                    _vid_num_frames = grid[0].item()
                    _vid_frame_idx = 0
                    _vid_active = True
                    _vid_spatial_start = current_pos

                # Build positions for this single frame.
                local_idx = torch.arange(npt, device=device)
                lr = local_idx // tile_w
                lc = local_idx % tile_w

                pos_t = position_ids.new_full((npt,), _vid_spatial_start + _vid_frame_idx)
                pos_h = (_vid_spatial_start + lr).long()
                pos_w = (_vid_spatial_start + lc).long()
                vpos = torch.stack([pos_t, pos_h, pos_w], dim=0)

                assert vpos.shape[1] == seg_len, (
                    f"Video frame position count mismatch: {vpos.shape[1]} vs "
                    f"{seg_len} (frame {_vid_frame_idx}/{_vid_num_frames})"
                )
                pos_ids_list.append(vpos)

                _vid_frame_idx += 1
                # Advance current_pos to cover the spatial extent so far.
                current_pos = _vid_spatial_start + max(_vid_frame_idx, tile_h, tile_w)

                if _vid_frame_idx >= _vid_num_frames:
                    # Video complete — advance past the full temporal extent.
                    current_pos = _vid_spatial_start + max(
                        _vid_num_frames, tile_h, tile_w
                    )
                    _vid_active = False

        llm_positions = torch.cat(pos_ids_list, dim=1).reshape(3, -1)

        if attention_mask is not None:
            position_ids[:, b, attention_mask[b].bool()] = llm_positions.to(device)
        else:
            position_ids[:, b] = llm_positions.to(device)

        mrope_position_deltas.append(llm_positions.max() + 1 - len(cur_ids))

    mrope_deltas = torch.tensor(mrope_position_deltas, device=device).unsqueeze(1)
    return position_ids, mrope_deltas
'''

def get_rope_index(
    tile_h: int,
    tile_w: int,
    img_context_token_id: int,
    video_context_token_id: int,
    input_ids: torch.LongTensor,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    mm_token_type_ids: Optional[torch.IntTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute 3-D M-RoPE position IDs for a mixed vision + text batch.

    Mirrors ``ZDTaichu5_0_ForConditionalGeneration.get_rope_index()`` exactly, using
    ``mm_token_type_ids`` (0=text, 1=image, 2=video) to classify each token:
      - text:  monotonically increasing integers, same on all 3 channels
      - image: ``_get_vision_position_ids()`` from InternVL tile grid
      - video: per-frame temporal position; shared spatial positions per tile

    Sub-sequence handling for packed training
    -----------------------------------------
    When ``attention_mask`` is an *integer* sub-sequence id mask
    (``[0, 0, ..., 1, 1, 1, 2, 2, 2, 3, ..., 0, 0]`` where 0 = padding and
    each integer ≥ 1 marks tokens belonging to the same packed sub-sample),
    positions are reset to 0 at every sub-sequence boundary. This keeps the
    train-time absolute position distribution close to the inference-time
    distribution (where each sample starts at 0), and prevents drift past
    ``max_position_embeddings`` in long packed runs.

    When ``attention_mask`` is binary (0/1) or ``None``, the function falls
    back to the original single-sequence behavior.

    The image/video grid_thw lists are *cross-sub-sequence* metadata
    (entries are consumed in the order images/videos appear in the batch),
    so the iterators are maintained across sub-sequence boundaries — only
    the per-token position counter resets.

    Args:
        tile_h:                 Token rows per tile (image_size//patch_size × ds).
        tile_w:                 Token cols per tile.
        img_context_token_id:   ID for ``<|image_pad|>`` (248056).
        video_context_token_id: ID for ``<|video_pad|>`` (248057).
        input_ids:              ``(B, S)``
        image_grid_thw:         ``(num_images, 3)`` — each row ``(1, R, C)``
        video_grid_thw:         ``(num_videos, 3)`` — each row ``(F, 1, 1)``
        mm_token_type_ids:      ``(B, S)``, derived from ``input_ids`` if None
        attention_mask:         ``(B, S)``. Either binary 0/1 keep mask, or
                                integer sub-sequence id mask for packed mode.

    Returns:
        position_ids:           ``(3, B, S)``
        mrope_position_deltas:  ``(B, 1)``
    """
    npt = tile_h * tile_w
    B, S = input_ids.shape
    device = input_ids.device

    if mm_token_type_ids is None:
        mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
        mm_token_type_ids[input_ids == img_context_token_id] = 1
        mm_token_type_ids[input_ids == video_context_token_id] = 2
    
    #if torch.distributed.get_rank() == 0:   
    #    print(mm_token_type_ids.tolist())

    position_ids = torch.zeros(3, B, S, dtype=input_ids.dtype, device=device)
    mrope_position_deltas: List[torch.Tensor] = []

    # Image/video grid iterators are shared across all sub-sequences within
    # a single batch element b — entries are consumed in the order the
    # corresponding visual tokens appear in input_ids.
    grid_iters = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(video_grid_thw) if video_grid_thw is not None else None,
    }

    for b, cur_ids in enumerate(input_ids):
        token_types = mm_token_type_ids[b]

        # ── Determine sub-sequence layout ────────────────────────────────
        # If attention_mask is integer-valued (sub-seq ids ≥ 1, padding = 0),
        # we'll process each sub-sequence independently with current_pos=0.
        # If attention_mask is binary or None, the entire valid region is
        # treated as one sub-sequence (fallback to the original behavior).
        if attention_mask is not None:
            am_b = attention_mask[b].long()           # (S,)
            valid = am_b > 0
            cur_ids = cur_ids[valid]
            token_types = token_types[valid]
            sub_seq_ids = am_b[valid]                  # (n_valid,) values ≥ 1

            unique_ids = torch.unique(sub_seq_ids)
            is_packed = unique_ids.numel() > 1 or (
                unique_ids.numel() == 1 and unique_ids.item() != 1
            )
            # is_packed is True when there's more than one sub-seq id, OR
            # there's a single sub-seq id that isn't 1 (defensive). For a
            # plain binary 0/1 mask, sub_seq_ids will be all 1s → is_packed
            # is False and we go through the single-sequence path below.
        else:
            sub_seq_ids = None
            is_packed = False

        if is_packed:
            # Sub-sequence boundaries: indices where sub_seq_ids changes.
            change_points = (sub_seq_ids[1:] != sub_seq_ids[:-1]).nonzero(
                as_tuple=False
            ).squeeze(-1) + 1
            boundaries = (
                [0] + change_points.tolist() + [sub_seq_ids.numel()]
            )
        else:
            # Single-sequence fallback: one big "sub-sequence" spanning all
            # valid tokens (or all S tokens if attention_mask is None).
            n_valid = cur_ids.numel()
            boundaries = [0, n_valid]

        # ── Process each sub-sequence with its own current_pos ────────────
        sub_pos_list: List[torch.Tensor] = []
        for s, e in zip(boundaries[:-1], boundaries[1:]):
            sub_ids = cur_ids[s:e]
            sub_types = token_types[s:e]

            sub_pos = _compute_subseq_positions(
                cur_ids=sub_ids,
                token_types=sub_types,
                tile_h=tile_h,
                tile_w=tile_w,
                npt=npt,
                grid_iters=grid_iters,
                device=device,
                position_ids_template=position_ids,
            )
            sub_pos_list.append(sub_pos)

        llm_positions = torch.cat(sub_pos_list, dim=1).reshape(3, -1)

        # Scatter the computed positions back into the (3, B, S) tensor at
        # the valid positions; padding stays at 0.
        if attention_mask is not None:
            position_ids[:, b, attention_mask[b].long() > 0] = llm_positions.to(device)
        else:
            position_ids[:, b] = llm_positions.to(device)

        mrope_position_deltas.append(llm_positions.max() + 1 - len(cur_ids))

    mrope_deltas = torch.tensor(mrope_position_deltas, device=device).unsqueeze(1)
    
    return position_ids, mrope_deltas


def _compute_subseq_positions(
    *,
    cur_ids: torch.Tensor,
    token_types: torch.Tensor,
    tile_h: int,
    tile_w: int,
    npt: int,
    grid_iters: dict,
    device: torch.device,
    position_ids_template: torch.Tensor,
) -> torch.Tensor:
    """
    Compute (3, len) position IDs for a single sub-sequence.

    ``current_pos`` starts at 0 for every sub-sequence — this is what
    differentiates packed-mode behavior from plain BSHD: each packed
    sub-sample sees the same absolute position range as if it were the
    only sample in a forward pass.

    Image/video grid iterators are passed in from the caller so they
    persist across sub-sequence boundaries (entries are consumed in
    appearance order across the whole batch element).

    Video state is *local* to a sub-sequence: a video must be entirely
    contained within one packed sub-sample (the task encoder is expected
    to enforce this), so video tracking variables reset per sub-sequence.
    The assertion at the end verifies this invariant.
    """
    pos_ids_list: List[torch.Tensor] = []
    current_pos = 0

    # Video tracking — local to this sub-sequence
    _vid_active = False
    _vid_num_frames = 0
    _vid_frame_idx = 0
    _vid_spatial_start = 0

    # Group consecutive tokens by modality (0=text, 1=image, 2=video)
    groups = []
    for key, grp in itertools.groupby(
        enumerate(token_types.tolist()), lambda x: x[1]
    ):
        grp = list(grp)
        groups.append((key, grp[0][0], grp[-1][0] + 1))

    for modality, start_idx, end_idx in groups:
        seg_len = end_idx - start_idx

        if modality == 0:  # text
            pos_ids_list.append(
                torch.arange(seg_len, device=device).view(1, -1).expand(3, -1)
                + current_pos
            )
            current_pos += seg_len

        elif modality == 1:  # image
            _vid_active = False  # image never appears mid-video, but reset defensively
            grid = next(grid_iters[1])
            tile_rows = grid[1].item()
            tile_cols = grid[2].item()
            grid_tokens = tile_rows * tile_cols * npt
            has_thumbnail = seg_len > grid_tokens

            vpos = _get_vision_position_ids(
                start_position=current_pos,
                tile_rows=tile_rows,
                tile_cols=tile_cols,
                tile_h=tile_h,
                tile_w=tile_w,
                has_thumbnail=has_thumbnail,
                device=device,
            )
            assert vpos.shape[1] == seg_len, (
                f"Image position count mismatch: {vpos.shape[1]} vs {seg_len} "
                f"(grid=({tile_rows},{tile_cols}), thumbnail={has_thumbnail})"
            )
            pos_ids_list.append(vpos)
            current_pos += max(tile_rows * tile_h, tile_cols * tile_w)
        elif modality == 2:  # video frame
            if not _vid_active:
                # Start of a new video — consume one grid entry.
                grid = next(grid_iters[2])
                _vid_num_frames = grid[0].item()
                _vid_frame_idx = 0
                _vid_active = True
                _vid_spatial_start = current_pos

            # Build positions for this single frame.
            local_idx = torch.arange(npt, device=device)
            lr = local_idx // tile_w
            lc = local_idx % tile_w

            pos_t = position_ids_template.new_full(
                (npt,), _vid_spatial_start + _vid_frame_idx
            )
            pos_h = (_vid_spatial_start + lr).long()
            pos_w = (_vid_spatial_start + lc).long()
            vpos = torch.stack([pos_t, pos_h, pos_w], dim=0)

            assert vpos.shape[1] == seg_len, (
                f"Video frame position count mismatch: {vpos.shape[1]} vs "
                f"{seg_len} (frame {_vid_frame_idx}/{_vid_num_frames})"
            )
            pos_ids_list.append(vpos)

            _vid_frame_idx += 1
            # Advance current_pos to cover the spatial extent so far.
            current_pos = _vid_spatial_start + max(_vid_frame_idx, tile_h, tile_w)

            if _vid_frame_idx >= _vid_num_frames:
                # Video complete — advance past the full temporal extent.
                current_pos = _vid_spatial_start + max(
                    _vid_num_frames, tile_h, tile_w
                )
                _vid_active = False

    # Invariant: a video cannot straddle a sub-sequence boundary. If we
    # exit this sub-sequence with _vid_active=True, the task encoder has
    # split a video across packing boundaries — that's a bug upstream.
    assert not _vid_active, (
        f"Video was split across a packing sub-sequence boundary: "
        f"{_vid_frame_idx}/{_vid_num_frames} frames consumed when sub-seq "
        f"ended. The task encoder must keep videos atomic within a packed "
        f"sample."
    )

    return torch.cat(pos_ids_list, dim=1)

# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class ZDTaichu5_0_Model(MegatronModule):
    """
    ZDTaichu5.0 Megatron-Core model for distributed training.

    Components:
      • C-RADIOv4-H vision encoder  — HF AutoModel, replicated on every TP rank
      • ZDTaichu5_0_Projector   — two TP-sharded linear layers (mlp1)
      • Qwen3VLGPTModel             — Qwen3.5 hybrid LLM, full TP / PP / SP

    Pipeline parallelism
    --------------------
    The vision encoder and projector only exist on the first PP stage
    (``pre_process=True``).  All PP stages run the language model forward.

    Args:
        language_transformer_config:    Megatron ``TransformerConfig``.
        language_transformer_layer_spec:Per-layer spec, already patched so
                                        full-attention layers use
                                        ``Qwen3VLSelfAttention``.
        hf_vision_config:               HF ``RADIOConfig`` for C-RADIOv4-H.
        vit_hidden_size:                ViT output feature dim (1280).
        projector_hidden_size:          Projector intermediate dim (20480).
        downsample_ratio:               Pixel-shuffle spatial factor (0.5).
        force_image_size:               Tile side length in pixels (512).
        img_context_token_id:           Token ID for ``<|image_pad|>`` (248056).
        video_context_token_id:         Token ID for ``<|video_pad|>`` (248057).
        ps_version:                     ``"v2"`` for corrected spatial layout.
        parallel_output:                Keep LM-head logits sharded (training).
        pre_process / post_process:     PP stage flags.
        pg_collection:                  Process-group collection; defaults to MPU.
    """

    def __init__(
        self,
        language_transformer_config: Qwen3VLTransformerConfig,
        language_transformer_layer_spec: ModuleSpec,
        hf_vision_config,
        vit_hidden_size: int = 1280,
        projector_hidden_size: int = 20480,
        downsample_ratio: float = 0.5,
        force_image_size: int = 512,
        img_context_token_id: int = 248056,
        video_context_token_id: int = 248057,
        ps_version: str = "v2",
        parallel_output: bool = True,
        pre_process: bool = True,
        post_process: bool = True,
        pg_collection: Optional[ProcessGroupCollection] = None,
        mtp_block_spec=None,
    ) -> None:
        super().__init__(config=language_transformer_config)

        self.pre_process = pre_process
        self.post_process = post_process
        self.img_context_token_id = img_context_token_id
        self.video_context_token_id = video_context_token_id
        self.ps_version = ps_version
        self.downsample_ratio = downsample_ratio

        # Tile geometry — mirrors HF: tile_h = (image_size // patch_size) * ds
        patch_size = hf_vision_config.patch_size  # 16
        self.tile_h = int((force_image_size // patch_size) * downsample_ratio)  # 16
        self.tile_w = self.tile_h
        pixel_shuffle_dim = int(vit_hidden_size / (downsample_ratio ** 2))  # 5120

        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        self.pg_collection = pg_collection

        self.share_embeddings_and_output_weights = False

        # ── First PP stage: vision encoder + projector ───────────────────────
        if self.pre_process:
            # C-RADIOv4-H: loaded as a replicated HF module on every TP rank.
            self.vision_model = AutoModel.from_config(
                hf_vision_config, trust_remote_code=True
            )
            # WAR for transformers issue #38358: alias missing method.
            self.vision_model.model._initialize_weights = (
                self.vision_model.model._init_weights
            )
            # Remove the internal input_conditioner; normalisation is done by
            # the image processor before pixels reach this model.
            self.vision_model.radio_model.make_preprocessor_external()
            self.vision_model = self.vision_model.to(
                language_transformer_config.params_dtype
            )
            
            _timm_vit = getattr(
                getattr(self.vision_model, "radio_model", None),
                "model", None,
            )
            if _timm_vit is not None and hasattr(_timm_vit, "set_grad_checkpointing"):
                _timm_vit.set_grad_checkpointing(enable=True)
            elif hasattr(self.vision_model, "gradient_checkpointing_enable"):
                # Fallback for non-RADIO vision encoders that properly
                # implement HF's _set_gradient_checkpointing().
                self.vision_model.gradient_checkpointing_enable()
                
            hook_hf_module_setattr_for_tp_grad_sync(self.vision_model)

            # mlp1 projector: TENorm + 2 TP-sharded linear layers
            #self.mlp1 = ZDTaichu5_0_Projector(
            #    config=language_transformer_config,
            #    pixel_shuffle_dim=pixel_shuffle_dim,
            #    projector_hidden=projector_hidden_size,
            #)
            self.mlp1 = nn.Sequential(
                RMSNorm(pixel_shuffle_dim, eps=1e-5),
                nn.Linear(pixel_shuffle_dim, projector_hidden_size, bias=False),
                SquaredReLU(),
                nn.Linear(projector_hidden_size, language_transformer_config.hidden_size, bias=False),
            )
            # Ensure mlp1 participates in TP grad sync as well.
            hook_hf_module_setattr_for_tp_grad_sync(self.mlp1)

        # ── Language model (all PP stages) ───────────────────────────────────
        self.language_model = Qwen3VLGPTModel(
            config=language_transformer_config,
            transformer_layer_spec=language_transformer_layer_spec,
            vocab_size=language_transformer_config.vocab_size,
            max_sequence_length=language_transformer_config.language_max_sequence_length,
            parallel_output=parallel_output,
            position_embedding_type="mrope",
            rotary_percent=language_transformer_config.rotary_percent,
            pre_process=pre_process,
            post_process=post_process,
            rotary_base=language_transformer_config.rotary_base,
            fp16_lm_cross_entropy=language_transformer_config.fp16_lm_cross_entropy,
            share_embeddings_and_output_weights=False,
            scatter_embedding_sequence_parallel=False,
            pg_collection=pg_collection,
            mtp_block_spec=mtp_block_spec,
        )
        self.share_embeddings_and_output_weights = (
            self.language_model.share_embeddings_and_output_weights
        )

    # ── Utilities ────────────────────────────────────────────────────────────

    def shared_embedding_or_output_weight(self):
        if self.language_model is not None:
            return self.language_model.shared_embedding_or_output_weight()
        return None

    def set_input_tensor(self, input_tensor) -> None:
        if not isinstance(input_tensor, list):
            input_tensor = [input_tensor]
        assert len(input_tensor) == 1
        if self.pre_process:
            self.encoder_hidden_state = input_tensor[0]
        else:
            self.language_model.set_input_tensor(input_tensor[0])

    def freeze(
        self,
        freeze_language_model: bool = False,
        freeze_vision_model: bool = False,
        freeze_vision_projection: bool = False,
    ) -> None:
        """Selectively freeze sub-modules for fine-tuning."""
        if freeze_language_model and self.language_model is not None:
            for p in self.language_model.parameters():
                p.requires_grad = False
        if self.pre_process:
            if freeze_vision_model and self.vision_model is not None:
                for p in self.vision_model.parameters():
                    p.requires_grad = False
            if freeze_vision_projection and hasattr(self, "mlp1"):
                for p in self.mlp1.parameters():
                    p.requires_grad = False
        # Re-enable projector grads when only the vision backbone is frozen
        if freeze_vision_model and not freeze_vision_projection and self.pre_process:
            if hasattr(self, "mlp1"):
                for p in self.mlp1.parameters():
                    p.requires_grad = True

    # ── Vision helpers ───────────────────────────────────────────────────────

    def pixel_shuffle(self, x: torch.Tensor, scale_factor: float = 0.5) -> torch.Tensor:
        """
        Space-to-depth rearrangement (ps_version='v2' = corrected layout).

        Exactly mirrors ``ZDTaichu5_0_ForConditionalGeneration.pixel_shuffle()``.

        Input  : ``(N, W, H, C)``
        Output : ``(N, W*s, H*s, C/s²)``   where  s = scale_factor
        """
        n, w, h, c = x.size()
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(
            n,
            int(h * scale_factor),
            int(w * scale_factor),
            int(c / (scale_factor * scale_factor)),
        )
        if self.ps_version == "v1":
            warnings.warn(
                "ps_version='v1' produces a transposed spatial layout. "
                "Use ps_version='v2' for correct output.",
            )
        else:
            x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_feature(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        C-RADIOv4-H → pixel_shuffle → mlp1 projector.

        Exactly mirrors ``ZDTaichu5_0_ForConditionalGeneration.extract_feature()``.

        Args:
            pixel_values: ``(total_tiles, C, H, W)`` normalised image tiles.

        Returns:
            ``(total_tiles, tokens_per_tile, hidden_size)``
        """
        '''
        if torch.distributed.get_rank() == 0:
            print(f"[extract_feature] pixel_values shape={tuple(pixel_values.shape)} "
                f"dtype={pixel_values.dtype} "
                f"min={pixel_values.min().item():.3f} max={pixel_values.max().item():.3f} "
                f"nan={torch.isnan(pixel_values).any().item()} "
                f"inf={torch.isinf(pixel_values).any().item()}")
        
        # Defensive check: vit expects (N, 3, 512, 512)
        assert pixel_values.ndim == 4, f"expected 4D, got {pixel_values.shape}"
        assert pixel_values.shape[-1] == pixel_values.shape[-2] == 512, (
            f"vit input must be 512×512 tiles, got {pixel_values.shape[-2:]}"
        )
        '''
        vit_embeds = self.vision_model(pixel_values).features   # (N, hw², 1280)
        vit_embeds = vit_embeds.to(dtype=self.mlp1[1].weight.dtype)

        # Assume square feature map (same as HF: h = w = int(shape[1] ** 0.5))
        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        vit_embeds = self.mlp1(vit_embeds)
        return vit_embeds

    # ── Forward ──────────────────────────────────────────────────────────────
    
    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        extra_block_kwargs: Optional[dict] = None,
        # Vision inputs
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        image_flags: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass.

        Sequence layouts
        ----------------
        Non-packed (BSHD):
            input_ids           [B, S]
            position_ids        [3, B, S]
            combined_embeddings [S, B, H]
            attention_mask      [B, S]   (binary or sub-seq integer ids)

        Packed (THD):
            input_ids           [1, total_unpadded]
            position_ids        [3, 1, total_unpadded]
            combined_embeddings [total_unpadded, 1, H]
            attention_mask      None     (replaced by cu_seqlens in packed_seq_params)

        When ``packed_seq_params`` is provided, every tensor is converted from
        BSHD to THD in step 3 below (mirroring the official Qwen3VLModel pipeline)
        and ``rotary_pos_emb.is_thd_format`` is flipped so mRoPE indexes into
        ``[3, 1, total]`` instead of ``[3, B, S]``.

        Args:
            input_ids:           ``(B, S)`` token IDs.
            position_ids:        ``(3, B, S)`` pre-computed, or None to auto-compute.
            attention_mask:      ``(B, S)``. In packed mode this is the integer
                                sub-sequence id mask emitted by the task encoder.
            labels:              ``(B, S)`` next-token targets, or None on
                                non-final PP stages.
            loss_mask:           ``(B, S)`` per-token loss weights.
            packed_seq_params:   PackedSeqParams with cu_seqlens, or None.
            pixel_values:        ``(total_tiles, C, H, W)``.
            pixel_values_videos: ``(total_frames, C, H, W)``.
            image_grid_thw:      ``(num_images, 3)`` — (1, R, C) per image.
            video_grid_thw:      ``(num_videos, 3)`` — (F, 1, 1) per video.
            image_flags:         ``(total_tiles,)`` 1=real, 0=padding.
            mm_token_type_ids:   ``(B, S)`` 0=text, 1=image, 2=video.
        """
        # ── 1. First PP stage: build combined_embeddings in BSHD ─────────────
        combined_embeddings = None
        if input_ids is not None:
            vocab_size = self.config.vocab_size if hasattr(self.config, 'vocab_size') else 248320
            
            # CPU-side check (raises immediately, before async CUDA dispatch)
            ids_min = input_ids.min().item()
            ids_max = input_ids.max().item()
            
            if ids_min < 0 or ids_max >= vocab_size:
                # Find offending positions
                bad_mask = (input_ids < 0) | (input_ids >= vocab_size)
                bad_positions = bad_mask.nonzero(as_tuple=False)
                bad_values = input_ids[bad_mask]
                
                # Print enough info to identify the sample
                print(f"[FATAL] input_ids out of range!")
                print(f"  shape: {tuple(input_ids.shape)}")
                print(f"  min: {ids_min}, max: {ids_max}, vocab_size: {vocab_size}")
                print(f"  num bad: {bad_mask.sum().item()}")
                print(f"  first 20 bad (batch_idx, seq_idx): {bad_positions[:20].tolist()}")
                print(f"  first 20 bad values: {bad_values[:20].tolist()}")
                
                # Also dump surrounding context
                for b, s in bad_positions[:3].tolist():
                    start = max(0, s - 5)
                    end = min(input_ids.shape[1], s + 5)
                    print(f"  context batch={b} seq=[{start},{end}): {input_ids[b, start:end].tolist()}")
                
                raise RuntimeError("input_ids out of range — see above")
        if self.pre_process:
            try:
                combined_embeddings = self.language_model.embedding(
                    input_ids=input_ids, position_ids=None
                ).clone()  # (S, B, H)
            except:
                print(input_ids)

            # Image features
            if pixel_values is not None:
                vit_embeds = self.extract_feature(pixel_values)   # (tiles, t, H)
                if image_flags is not None:
                    vit_embeds = vit_embeds[image_flags.squeeze(-1) == 1]
                vit_flat = vit_embeds.reshape(-1, vit_embeds.shape[-1])

                emb = combined_embeddings.transpose(0, 1)         # (B, S, H)
                img_mask = (input_ids == self.img_context_token_id)
                n_slots = img_mask.sum()
                emb[img_mask] = vit_flat[:n_slots].to(dtype=emb.dtype, device=emb.device)
                combined_embeddings = emb.transpose(0, 1)
                del vit_embeds

            # Video features (no EVS during training)
            if pixel_values_videos is not None:
                vid_embeds = self.extract_feature(pixel_values_videos)
                vid_flat = vid_embeds.reshape(-1, vid_embeds.shape[-1])

                emb = combined_embeddings.transpose(0, 1)
                vid_mask = (input_ids == self.video_context_token_id)
                n_slots = vid_mask.sum()
                emb[vid_mask] = vid_flat[:n_slots].to(dtype=emb.dtype, device=emb.device)
                combined_embeddings = emb.transpose(0, 1)
                del vid_embeds

        # ── 2. 3-D M-RoPE position IDs (BSHD; attention_mask=None) ───────────
        # Mirrors the official Qwen3VLModel: pass attention_mask=None so positions
        # are computed for every BSHD slot (including padding). Padding positions
        # will either be stripped by preprocess_packed_seqs in step 3 (packed) or
        # masked out by the LLM's own attention (non-packed).
            
        if position_ids is None:
            if image_grid_thw is not None or video_grid_thw is not None:
                # Multi-modal sample: 3-D M-RoPE position IDs
                position_ids, _ = get_rope_index(
                    tile_h=self.tile_h,
                    tile_w=self.tile_w,
                    img_context_token_id=self.img_context_token_id,
                    video_context_token_id=self.video_context_token_id,
                    input_ids=input_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    mm_token_type_ids=mm_token_type_ids,
                    attention_mask=attention_mask,
                )
                #if image_grid_thw is not None:
                #    if torch.distributed.get_rank() == 0:
                #    # 找出每个 sub-seq 起点的 position_ids[0, 0, :](t channel)
                #        if attention_mask is not None:
                #            am0 = attention_mask[0].long()
                #            unique_ids = torch.unique(am0[am0 > 0]).tolist()
                #            starts = []
                #            for sid in unique_ids:
                #                first_idx = (am0 == sid).nonzero(as_tuple=False)[0].item()
                #                starts.append((sid, first_idx, position_ids[0, 0, first_idx].item()))
                #            print(f"[rope] sub-seq starts (id, idx, pos_t): {starts}, {position_ids.permute(1, 2, 0).cpu().tolist()}")
                #            print(input_ids.tolist())
            else:
                # Text-only sample: build a plain 1-D position sequence per batch
                # element. Sub-sequence boundaries (when packing) reset positions
                # at each boundary so behavior stays consistent with multi-modal
                # samples processed by get_rope_index.
                position_ids = _build_text_only_position_ids(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

        # ── 3. Packed → THD conversion ───────────────────────────────────────
        # Strip padding and reshape every BSHD tensor to THD via the official
        # preprocess_packed_seqs helper. The *integer-coded* attention_mask
        # produced by the task encoder is required here; preprocess_packed_seqs
        # uses ``attention_mask > 0`` as the keep mask.
        if packed_seq_params is not None:

            # In THD mode attention is described by cu_seqlens, not a 2-D mask.
            attention_mask = None
            # Tell the rotary embedding that position_ids is already in THD
            # layout so mRoPE indexes into (3, 1, total) instead of (3, B, S).
            self.language_model.rotary_pos_emb.is_thd_format = True

        # ── 4. Sequence-parallel scatter (must come AFTER THD conversion) ────
        # Order matters: SP scatter shards along the seq dim, and the seq dim
        # in THD mode is `total_unpadded`, not the padded `S`. Doing scatter
        # before THD would slice padded layout and create off-by-one shapes.
        if (
            self.pre_process
            and combined_embeddings is not None
            and self.config.sequence_parallel
        ):
            combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(
                combined_embeddings
            ).contiguous()

        # ── 5. Language model forward ────────────────────────────────────────
        return self.language_model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            decoder_input=combined_embeddings,
            labels=labels,
            loss_mask=loss_mask,
            packed_seq_params=packed_seq_params,
            visual_pos_masks=None,
            deepstack_visual_embeds=None,
            **(extra_block_kwargs or {}),
        )
    '''

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        extra_block_kwargs: Optional[dict] = None,
        # Vision inputs
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        image_flags: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass.

        First PP stage (``pre_process=True``):
          1. Build token embeddings from ``input_ids``.
          2. Extract vision features; inject at image / video token positions.
          3. Compute 3-D M-RoPE ``position_ids`` from tile grids.
          4. Optionally scatter to sequence-parallel region.

        All PP stages: ``Qwen3VLGPTModel`` forward.

        Args:
            input_ids:           ``(B, S)``
            position_ids:        ``(3, B, S)`` pre-computed, or None to auto-compute.
            attention_mask:      ``(B, S)``
            labels:              ``(B, S)`` token targets for cross-entropy.
            loss_mask:           ``(B, S)`` per-token loss weights.
            pixel_values:        ``(total_tiles, C, H, W)``
            pixel_values_videos: ``(total_frames, C, H, W)``
            image_grid_thw:      ``(num_images, 3)`` — (1, R, C) per image.
            video_grid_thw:      ``(num_videos, 3)``  — (F, 1, 1) per video.
            image_flags:         ``(total_tiles,)`` 1=real tile, 0=padding.
            mm_token_type_ids:   ``(B, S)`` 0=text, 1=image, 2=video.

        Returns:
            Loss ``(B, S)`` when ``labels`` is given, else logits ``(B, S, V)``.
        """
        # ── First PP stage: embed + vision injection ─────────────────────────
        combined_embeddings = None
        if self.pre_process:
            combined_embeddings = self.language_model.embedding(
                input_ids=input_ids, position_ids=None
            ).clone()                                          # (S, B, H)

            # ── Image features ───────────────────────────────────────────────
            if pixel_values is not None:
                vit_embeds = self.extract_feature(pixel_values)   # (tiles, t, H)
                if image_flags is not None:
                    vit_embeds = vit_embeds[image_flags.squeeze(-1) == 1]
                vit_flat = vit_embeds.reshape(-1, vit_embeds.shape[-1])

                emb = combined_embeddings.transpose(0, 1)         # (B, S, H)
                img_mask = (input_ids == self.img_context_token_id)
                n_slots = img_mask.sum()
                emb[img_mask] = vit_flat[:n_slots].to(dtype=emb.dtype, device=emb.device)
                combined_embeddings = emb.transpose(0, 1)
                del vit_embeds

            # ── Video features (no EVS during training) ──────────────────────
            if pixel_values_videos is not None:
                vid_embeds = self.extract_feature(pixel_values_videos)
                vid_flat = vid_embeds.reshape(-1, vid_embeds.shape[-1])

                emb = combined_embeddings.transpose(0, 1)
                vid_mask = (input_ids == self.video_context_token_id)
                n_slots = vid_mask.sum()
                emb[vid_mask] = vid_flat[:n_slots].to(dtype=emb.dtype, device=emb.device)
                combined_embeddings = emb.transpose(0, 1)
                del vid_embeds

            # ── Sequence-parallel scatter ────────────────────────────────────
            if self.config.sequence_parallel:
                combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(
                    combined_embeddings
                ).contiguous()

        # ── 3-D M-RoPE position IDs ──────────────────────────────────────────
        if position_ids is None and (image_grid_thw is not None or video_grid_thw is not None):
            position_ids, _ = get_rope_index(
                tile_h=self.tile_h,
                tile_w=self.tile_w,
                img_context_token_id=self.img_context_token_id,
                video_context_token_id=self.video_context_token_id,
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                attention_mask=attention_mask,
            )

        # ── Language model ────────────────────────────────────────────────────
        return self.language_model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            decoder_input=combined_embeddings,
            labels=labels,
            loss_mask=loss_mask,
            packed_seq_params=packed_seq_params,
            visual_pos_masks=None,
            deepstack_visual_embeds=None,
            **(extra_block_kwargs or {}),
        )
    '''