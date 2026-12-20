# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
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
from typing import Optional

import torch
from megatron.core import parallel_state as mpu
from torch.nested._internal.nested_tensor import NestedTensor

from verl.utils.megatron_utils import unwrap_model
from verl.workers.config import MtpConfig

from .util import (
    build_vlm_attn_mask_bshd,
    build_vlm_attn_mask_thd,
    postprocess_bshd,
    postprocess_bshd_engine,
    postprocess_packed_seqs,
    postprocess_thd_engine,
    preprocess_bshd,
    preprocess_bshd_engine,
    preprocess_packed_seqs,
    preprocess_thd_engine,
)


def _valid_token_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    if attention_mask.dtype == torch.bool:
        return attention_mask
    return attention_mask > 0


def _image_values_to_device(values, device):
    """Move dynamic-resolution image lists without stacking their shapes."""
    if isinstance(values, list | tuple):
        return [value.to(device) for value in values]
    return values.to(device)


def _pack_bshd_tensor_for_vlm(
    tensor: torch.Tensor,
    keep_mask: torch.Tensor,
    packed_seq_params,
    pad_value: int | float = 0,
) -> torch.Tensor:
    """Pack a BSHD tensor to THD layout using already-built padded cu_seqlens.

    This helper is intentionally CP=1 only. It mirrors preprocess_packed_seqs'
    per-sample padding layout so VLM-only tensors stay aligned with input_ids.
    """
    if tensor is None:
        return None

    batch_size, _ = keep_mask.shape
    cu_seqlens_padded = packed_seq_params.cu_seqlens_q_padded.tolist()
    total_padded = int(cu_seqlens_padded[-1])

    if tensor.dim() >= 2 and tensor.shape[:2] == keep_mask.shape:
        output = tensor.new_full((1, total_padded, *tensor.shape[2:]), pad_value)
        for i in range(batch_size):
            seqlen = int(keep_mask[i].sum().item())
            if seqlen == 0:
                continue
            start = int(cu_seqlens_padded[i])
            output[0, start : start + seqlen] = tensor[i, keep_mask[i]]
        return output

    if tensor.dim() >= 3 and tensor.shape[0] == 3 and tensor.shape[1:3] == keep_mask.shape:
        output = tensor.new_full((3, 1, total_padded, *tensor.shape[3:]), pad_value)
        for i in range(batch_size):
            seqlen = int(keep_mask[i].sum().item())
            if seqlen == 0:
                continue
            start = int(cu_seqlens_padded[i])
            output[:, 0, start : start + seqlen] = tensor[:, i, keep_mask[i]]
        return output

    return tensor


def _pack_vlm_subseq_attention_mask(attention_mask: torch.Tensor, packed_seq_params) -> torch.Tensor:
    """Build packed VLM attention_mask with globally unique contiguous sub-sequence ids."""
    keep_mask = _valid_token_mask(attention_mask)
    batch_size, _ = keep_mask.shape
    cu_seqlens_padded = packed_seq_params.cu_seqlens_q_padded.tolist()
    total_padded = int(cu_seqlens_padded[-1])
    packed_attention_mask = torch.zeros((1, total_padded), dtype=torch.long, device=attention_mask.device)

    next_subseq_id = 1
    for i in range(batch_size):
        valid = keep_mask[i]
        seqlen = int(valid.sum().item())
        if seqlen == 0:
            continue

        values = attention_mask[i, valid].long()
        if values.numel() > 1:
            change_points = (values[1:] != values[:-1]).nonzero(as_tuple=False).squeeze(-1) + 1
            boundaries = [0] + change_points.tolist() + [values.numel()]
        else:
            boundaries = [0, values.numel()]

        start = int(cu_seqlens_padded[i])
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            packed_attention_mask[0, start + left : start + right] = next_subseq_id
            next_subseq_id += 1

    return packed_attention_mask


def _pack_vlm_subseq_attention_mask_from_seqlens(
    seqlens_in_batch: torch.Tensor,
    packed_seq_params,
    device: torch.device,
) -> torch.Tensor:
    cu_seqlens_padded = packed_seq_params.cu_seqlens_q_padded.tolist()
    total_padded = int(cu_seqlens_padded[-1])
    packed_attention_mask = torch.zeros((1, total_padded), dtype=torch.long, device=device)

    next_subseq_id = 1
    for i, seqlen_tensor in enumerate(seqlens_in_batch):
        seqlen = int(seqlen_tensor.item())
        if seqlen == 0:
            continue
        start = int(cu_seqlens_padded[i])
        packed_attention_mask[0, start : start + seqlen] = next_subseq_id
        next_subseq_id += 1

    return packed_attention_mask


def _keep_mask_from_seqlens(seqlens_in_batch: torch.Tensor, max_len: int) -> torch.Tensor:
    positions = torch.arange(max_len, device=seqlens_in_batch.device).unsqueeze(0)
    return positions < seqlens_in_batch.unsqueeze(1)


def model_forward_gen(vision_model: bool = False):
    def model_forward(
        model,
        input_ids,
        attention_mask,
        position_ids,
        multi_modal_inputs: dict,
        logits_processor=None,
        logits_processor_args: dict = None,
        value_model=False,
        data_format: str = "thd",
        mtp_config: MtpConfig = None,
    ):
        """Forward pass for models with sequence packing."""
        assert data_format in ["thd", "bshd"], "data_format must be 'thd' or 'bshd'"
        if vision_model:
            from .taichu_text_modalities import install_text_modality_forward

            install_text_modality_forward(unwrap_model(model), multi_modal_inputs)
        pre_process = (
            unwrap_model(model).pre_process if not vision_model else False
        )  # vision model does not need pre_process, because we pack the input_ids to thd in the forward function
        post_process = unwrap_model(model).post_process
        sp = unwrap_model(model).config.sequence_parallel
        fp8 = unwrap_model(model).config.fp8
        use_fp8_padding = fp8 in ["e4m3", "hybrid"]

        model_kwargs = {}
        if "pixel_values" in multi_modal_inputs:
            model_kwargs["pixel_values"] = _image_values_to_device(multi_modal_inputs["pixel_values"], input_ids.device)
        if "image_grid_thw" in multi_modal_inputs:
            model_kwargs["image_grid_thw"] = multi_modal_inputs["image_grid_thw"].to(input_ids.device)
        if "pixel_values_videos" in multi_modal_inputs:
            model_kwargs["pixel_values_videos"] = multi_modal_inputs["pixel_values_videos"].to(input_ids.device)
        if "video_grid_thw" in multi_modal_inputs:
            model_kwargs["video_grid_thw"] = multi_modal_inputs["video_grid_thw"].to(input_ids.device)
        if "image_flags" in multi_modal_inputs:
            model_kwargs["image_flags"] = multi_modal_inputs["image_flags"].to(input_ids.device)
        if "mm_token_type_ids" in multi_modal_inputs:
            model_kwargs["mm_token_type_ids"] = multi_modal_inputs["mm_token_type_ids"].to(input_ids.device)
            if getattr(unwrap_model(model), "_verl_text_modality_forward", False):
                from verl.models.taichu_modalities import pad_input_modality_types

                model_kwargs["mm_token_type_ids"] = pad_input_modality_types(
                    model_kwargs["mm_token_type_ids"], attention_mask
                )

        batch_size, seq_len = attention_mask.shape[:2]
        mtp_enable_train = mtp_config and mtp_config.enable_train

        if data_format == "thd":
            cp_size = mpu.get_context_parallel_world_size()
            pack_vlm_inputs = vision_model and cp_size == 1
            valid_attention_mask = _valid_token_mask(attention_mask)
            input_ids_rmpad, packed_seq_params = preprocess_packed_seqs(
                input_ids,
                valid_attention_mask,
                pre_process=pre_process or (post_process and mtp_enable_train) or pack_vlm_inputs,
                use_fp8_padding=use_fp8_padding,
            )
            input_ids_rmpad = input_ids_rmpad.contiguous()

            # when pp > 1 and processor is not None, we need to pass the labels and loss_mask to the model
            if mtp_enable_train and post_process:
                args = {
                    k: preprocess_packed_seqs(
                        v, valid_attention_mask, pre_process=True, use_fp8_padding=use_fp8_padding
                    )[0]
                    for k, v in logits_processor_args.items()
                }
                model_kwargs["labels"] = args["label"].contiguous()
                model_kwargs["loss_mask"] = args["label_mask"].contiguous()

            input_args = dict(
                input_ids=input_ids_rmpad,
                attention_mask=None,
                position_ids=position_ids if not vision_model else None,  # vision models will calculate position_ids
                packed_seq_params=packed_seq_params,
                **model_kwargs,
            )

            if vision_model:
                if pack_vlm_inputs:
                    keep_mask = valid_attention_mask
                    input_args["attention_mask"] = _pack_vlm_subseq_attention_mask(
                        attention_mask, packed_seq_params
                    ).contiguous()
                    if position_ids is not None:
                        input_args["position_ids"] = _pack_bshd_tensor_for_vlm(
                            position_ids, keep_mask, packed_seq_params
                        ).contiguous()
                    for key in ("mm_token_type_ids", "labels", "loss_mask"):
                        value = input_args.get(key)
                        if value is not None and value.shape[:2] == attention_mask.shape:
                            input_args[key] = _pack_bshd_tensor_for_vlm(
                                value, keep_mask, packed_seq_params
                            ).contiguous()
                        elif (
                            value is not None
                            and value.dim() >= 2
                            and value.shape[0] == attention_mask.shape[0]
                            and value.shape[1] <= attention_mask.shape[1]
                        ):
                            input_args[key] = _pack_bshd_tensor_for_vlm(
                                value, keep_mask[:, : value.shape[1]], packed_seq_params
                            ).contiguous()
                else:
                    # workaround for supporting sequence packing with context parallelism
                    # cp split with sequence packing will make model lose vision token information, so we need to keep
                    # the original input_ids and pack them after vision embedding is calculated,
                    # cooperate with mbridge
                    input_args["input_ids"] = input_ids
                    input_args["attention_mask"] = attention_mask

            output_orig = model(**input_args)

            if post_process and logits_processor is not None:
                args = {
                    k: preprocess_packed_seqs(
                        v, valid_attention_mask, pre_process=True, use_fp8_padding=use_fp8_padding
                    )[0]
                    for k, v in logits_processor_args.items()
                }
                output_dict = logits_processor(output_orig, **args)
                output = {
                    k: postprocess_packed_seqs(
                        v, packed_seq_params, valid_attention_mask, batch_size, seq_len, post_process=post_process
                    )
                    for k, v in output_dict.items()
                }
            else:
                output = postprocess_packed_seqs(
                    output_orig, packed_seq_params, valid_attention_mask, batch_size, seq_len, post_process=post_process
                )
        elif data_format == "bshd":
            """
            data_format: "thd" or "bshd", default is "thd",
            why we need this?
                for some new models, GPT-OSS, the thd format is not supported, so we need to use the bshd format.
            When using the bshd format, we have to add paddings to the input_ids to meet the longest sequence length, 
            so it is recommended to disable dynamic batch size and set batch size to 1
            """
            assert fp8 is None, "fp8 is not supported for bshd format yet"

            batch_size, sequence_length = attention_mask.shape[:2]
            position_ids_for_preprocess = (
                torch.arange(sequence_length, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
                if vision_model
                else position_ids
            )
            pre_process_for_bshd = True if vision_model else pre_process
            new_input_ids, new_attention_mask, new_position_ids = preprocess_bshd(
                input_ids,
                attention_mask,
                position_ids_for_preprocess,
                sequence_parallel=sp,
                pre_process=pre_process_for_bshd,
            )
            output_orig = model(
                input_ids=new_input_ids,
                position_ids=None if vision_model else new_position_ids,
                attention_mask=new_attention_mask,
                **model_kwargs,
            )
            if post_process and logits_processor is not None:
                args = {
                    k: preprocess_bshd(
                        v, attention_mask, position_ids_for_preprocess, sequence_parallel=sp, pre_process=True
                    )[0]
                    for k, v in logits_processor_args.items()
                }
                output_dict = logits_processor(output_orig, **args)
                output = {
                    k: postprocess_bshd(
                        v, new_attention_mask, attention_mask, sequence_length, post_process=post_process
                    )
                    for k, v in output_dict.items()
                }
            else:
                output = postprocess_bshd(
                    output_orig, new_attention_mask, attention_mask, sequence_length, post_process=post_process
                )
        if value_model and post_process:
            output = output[..., 0]
        return output

    return model_forward


def _convert_to_nested_tensor(v, input_ids_lengths):
    """Convert regular tensor to NestedTensor, slicing according to input_ids_lengths.

    Args:
        v: Tensor to convert, shape [batch, seq_len]
        input_ids_lengths: List of valid lengths for each sample

    Returns:
        Converted NestedTensor
    """
    if isinstance(v, NestedTensor):
        return v

    batch_size = v.shape[0]
    assert len(input_ids_lengths) == batch_size, (
        f"len(input_ids_lengths)={len(input_ids_lengths)} != batch_size={batch_size}"
    )

    v_split_list = []
    for i in range(batch_size):
        vi = v[i]
        target_len = input_ids_lengths[i]
        if vi.shape[0] > target_len:
            vi = vi[:target_len]
        elif vi.shape[0] < target_len:
            vi = torch.cat([vi, torch.ones(target_len - vi.shape[0], dtype=vi.dtype, device=vi.device)])
        v_split_list.append(vi)

    v = torch.nested.nested_tensor(v_split_list, layout=torch.jagged)
    return v


def _build_mtp_loss_mask_nested(response_mask, input_ids_lengths, response_attention_mask):
    """Build a nested loss_mask aligned to ``input_ids = [prompt; response]`` for MTP.

    ``response_mask`` is response-only data. This expands it to full packed
    input length as prompt zeros followed by valid response positions.
    """
    if isinstance(response_mask, NestedTensor):
        response_offsets = response_mask.offsets().tolist()
        response_lengths = [response_offsets[i + 1] - response_offsets[i] for i in range(len(response_offsets) - 1)]
        batch_size = len(response_lengths)
        response_values = response_mask.values()
    else:
        assert response_attention_mask is not None, "response_attention_mask is required to align padded MTP loss_mask"
        assert not isinstance(response_attention_mask, NestedTensor), (
            "response_attention_mask must be a padded (bs, max_response_len) tensor, got NestedTensor"
        )
        assert response_attention_mask.shape == response_mask.shape, (
            f"response_attention_mask shape {response_attention_mask.shape} "
            f"!= response_mask shape {response_mask.shape}"
        )
        batch_size = response_mask.shape[0]
        response_lengths = response_attention_mask.to(torch.int32).sum(dim=-1).tolist()

    assert len(input_ids_lengths) == batch_size, (
        f"len(input_ids_lengths)={len(input_ids_lengths)} != batch_size={batch_size}"
    )

    pieces = []
    for i in range(batch_size):
        actual_total = int(input_ids_lengths[i])
        actual_response = int(response_lengths[i])
        actual_prompt = actual_total - actual_response
        assert actual_prompt >= 0, (
            f"sample {i}: actual_response={actual_response} > actual_total={actual_total}; "
            "loss_mask cannot be longer than input_ids"
        )
        prompt_pad = torch.zeros(actual_prompt, dtype=response_mask.dtype, device=response_mask.device)
        # Keep the whole valid response span; response_mask may contain internal zeros for tool outputs.
        if isinstance(response_mask, NestedTensor):
            response_piece = response_values[response_offsets[i] : response_offsets[i + 1]]
        else:
            response_piece = response_mask[i, :actual_response]
        full = torch.cat([prompt_pad, response_piece], dim=0)
        assert full.shape[0] == actual_total, (
            f"sample {i}: built loss_mask length {full.shape[0]} != input_ids length {actual_total}"
        )
        pieces.append(full)

    return torch.nested.nested_tensor(pieces, layout=torch.jagged)


def gptmodel_forward_model_engine(
    model,
    input_ids,
    multi_modal_inputs: dict,
    logits_processor=None,
    logits_processor_args: dict = None,
    value_model=False,
    vision_model=False,
    pad_token_id=None,
    data_format: str = "thd",
    mtp_enable_train: bool = False,
    local_cp_size: Optional[int] = None,
    forced_max_seqlen: Optional[int] = None,
):
    """Default forward pass for GPT models with optional sequence packing."""

    assert data_format in ["thd", "bshd"], "data_format must be 'thd' or 'bshd'"
    if vision_model:
        from .taichu_text_modalities import install_text_modality_forward

        install_text_modality_forward(unwrap_model(model), multi_modal_inputs)
    pre_process = unwrap_model(model).pre_process
    post_process = unwrap_model(model).post_process

    fp8 = unwrap_model(model).config.fp8
    use_fp8_padding = fp8 in ["e4m3", "hybrid"]

    model_kwargs = {}
    if "pixel_values" in multi_modal_inputs:
        model_kwargs["pixel_values"] = _image_values_to_device(multi_modal_inputs["pixel_values"], input_ids.device)
    if "image_grid_thw" in multi_modal_inputs:
        model_kwargs["image_grid_thw"] = multi_modal_inputs["image_grid_thw"].to(input_ids.device)
    if "pixel_values_videos" in multi_modal_inputs:
        model_kwargs["pixel_values_videos"] = multi_modal_inputs["pixel_values_videos"].to(input_ids.device)
    if "video_grid_thw" in multi_modal_inputs:
        model_kwargs["video_grid_thw"] = multi_modal_inputs["video_grid_thw"].to(input_ids.device)
    if "image_flags" in multi_modal_inputs:
        model_kwargs["image_flags"] = multi_modal_inputs["image_flags"].to(input_ids.device)
    if "mm_token_type_ids" in multi_modal_inputs:
        model_kwargs["mm_token_type_ids"] = multi_modal_inputs["mm_token_type_ids"].to(input_ids.device)

    batch_size = input_ids.shape[0]
    if data_format == "thd":
        input_ids_rmpad, packed_seq_params, position_ids_rmpad = preprocess_thd_engine(
            input_ids,
            pre_process=pre_process or (post_process and mtp_enable_train),
            use_fp8_padding=use_fp8_padding,
            local_cp_size=local_cp_size,
        )
        input_ids_rmpad = input_ids_rmpad.contiguous()

        args = {}
        if mtp_enable_train and post_process:
            # Use input_ids sequence length to ensure label and loss_mask alignment
            input_ids_offsets = input_ids.offsets()
            input_ids_lengths = input_ids_offsets.diff().tolist()
            response_attention_mask = logits_processor_args.get("response_attention_mask", None)

            for k in ["label", "loss_mask"]:
                v = logits_processor_args[k]
                if k == "loss_mask":
                    v = _build_mtp_loss_mask_nested(v, input_ids_lengths, response_attention_mask)
                else:
                    v = _convert_to_nested_tensor(v, input_ids_lengths)
                logits_processor_args[k] = v
                args[k] = preprocess_thd_engine(
                    v,
                    pre_process=True,
                    need_roll=True,
                    use_fp8_padding=use_fp8_padding,
                    local_cp_size=local_cp_size,
                )[0]

            model_kwargs["labels"] = args["label"].contiguous()
            model_kwargs["loss_mask"] = args["loss_mask"].contiguous()

        if logits_processor_args and "loss_mask" in logits_processor_args:
            logits_processor_args.pop("loss_mask")
        if logits_processor_args and "response_attention_mask" in logits_processor_args:
            logits_processor_args.pop("response_attention_mask")

        # For CP=1 VLM, keep THD input_ids and pass a packed sub-sequence mask so
        # mRoPE can preserve per-sample boundaries. CP still needs the old BSHD path.
        attention_mask = None
        if vision_model:
            cp_size = local_cp_size if local_cp_size is not None else mpu.get_context_parallel_world_size()
            if cp_size == 1:
                seqlens_in_batch = input_ids.offsets().diff()
                attention_mask = _pack_vlm_subseq_attention_mask_from_seqlens(
                    seqlens_in_batch, packed_seq_params, input_ids.device
                )
                for key in ("mm_token_type_ids", "labels", "loss_mask"):
                    value = model_kwargs.get(key)
                    if value is not None and value.dim() >= 2 and value.shape[0] == batch_size:
                        keep_mask = _keep_mask_from_seqlens(seqlens_in_batch, value.shape[1])
                        model_kwargs[key] = _pack_bshd_tensor_for_vlm(
                            value, keep_mask, packed_seq_params
                        ).contiguous()
            else:
                input_ids_rmpad, attention_mask = build_vlm_attn_mask_thd(input_ids, pad_token_id)

        output_orig = model(
            input_ids=input_ids_rmpad,
            attention_mask=attention_mask,
            position_ids=position_ids_rmpad if mtp_enable_train else None,  # position_ids is only needed for MTP
            packed_seq_params=packed_seq_params,
            **model_kwargs,
        )

        if post_process and logits_processor is not None:
            args = {
                k: preprocess_thd_engine(
                    v,
                    pre_process=True,
                    need_roll=(k == "label"),
                    use_fp8_padding=use_fp8_padding,
                    local_cp_size=local_cp_size,
                )[0]
                for k, v in logits_processor_args.items()
            }
            output_dict = logits_processor(output_orig, **args)
            output = {
                k: postprocess_thd_engine(
                    v, packed_seq_params, input_ids, batch_size, post_process=post_process, local_cp_size=local_cp_size
                )
                for k, v in output_dict.items()
            }
        else:
            output = postprocess_thd_engine(
                output_orig,
                packed_seq_params,
                input_ids,
                batch_size,
                post_process=post_process,
                local_cp_size=local_cp_size,
            )
    else:
        """
        data_format: "thd" or "bshd", default is "thd",
        why we need this?
            for some new models, GPT-OSS, the thd format is not supported, so we need to use the bshd format.
        When using the bshd format, we have to add paddings to the input_ids to meet the longest sequence length, 
        so it is recommended to disable dynamic batch size and set batch size to 1
        """
        assert local_cp_size is None, "dynamic_CP is not supported for bshd format"

        input_ids_bshd, attention_mask_bshd, position_ids_bshd = preprocess_bshd_engine(
            input_ids,
            pre_process=pre_process or (post_process and mtp_enable_train),
            use_fp8_padding=use_fp8_padding,
            forced_max_seqlen=forced_max_seqlen,
        )

        if mtp_enable_train and post_process:
            args = {}
            # Use input_ids sequence length to ensure label and loss_mask alignment
            input_ids_offsets = input_ids.offsets()
            input_ids_lengths = input_ids_offsets.diff().tolist()
            response_attention_mask = logits_processor_args.get("response_attention_mask", None)

            for k in ["label", "loss_mask"]:
                v = logits_processor_args[k]
                if k == "loss_mask":
                    v = _build_mtp_loss_mask_nested(v, input_ids_lengths, response_attention_mask)
                else:
                    v = _convert_to_nested_tensor(v, input_ids_lengths)
                logits_processor_args[k] = v
                args[k] = preprocess_bshd_engine(
                    v,
                    pre_process=True,
                    need_roll=True,
                    use_fp8_padding=use_fp8_padding,
                    forced_max_seqlen=forced_max_seqlen,
                )[0]
            model_kwargs["labels"] = args["label"].contiguous()
            model_kwargs["loss_mask"] = args["loss_mask"].contiguous()

        if logits_processor_args and "loss_mask" in logits_processor_args:
            logits_processor_args.pop("loss_mask")
        if logits_processor_args and "response_attention_mask" in logits_processor_args:
            logits_processor_args.pop("response_attention_mask")

        # For VLM model, need to pass bshd format `input_ids` and `attention_mask`.
        if vision_model:
            input_ids_bshd, attention_mask = build_vlm_attn_mask_bshd(
                input_ids, batch_size, pad_token_id, forced_max_seqlen=forced_max_seqlen
            )
        else:
            attention_mask = attention_mask_bshd

        output_orig = model(
            input_ids=input_ids_bshd,
            attention_mask=attention_mask,
            position_ids=None if vision_model else position_ids_bshd,
            **model_kwargs,
        )
        if post_process and logits_processor is not None:
            args = {
                k: preprocess_bshd_engine(
                    v,
                    pre_process=True,
                    need_roll=(k == "label"),
                    use_fp8_padding=use_fp8_padding,
                    forced_max_seqlen=forced_max_seqlen,
                )[0]
                for k, v in logits_processor_args.items()
            }
            output_dict = logits_processor(output_orig, **args)
            output = {
                k: postprocess_bshd_engine(v, attention_mask_bshd, post_process=post_process)
                for k, v in output_dict.items()
            }
        else:
            output = postprocess_bshd_engine(output_orig, attention_mask_bshd, post_process=post_process)

    if value_model and post_process:
        # output = output[..., 0]
        # while using nested tensor, the advanced indexing operation above will result in an error at backward, i.e.
        # ValueError: NestedTensor _nested_select_backward_default(grad_output: t, self: jt_all, dim: any, index: any)
        # so we use `squeeze` to remove the last dimension
        output = output.squeeze(-1)

    return output
