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

"""Bridge forward adapter honoring observed-media masks.

Adapted from Megatron-Bridge ZDTaichu5_1_Model.forward. Preserve raw token
embeddings for assistant-generated media IDs; only observation spans receive
vision features. Installed on the local unwrapped model, without modifying the
external Megatron-Bridge checkout.
"""

from types import MethodType

import torch

from verl.models.taichu_modalities import text_surrogate_ids


def install_text_modality_forward(model, multi_modal_inputs):
    if (model.__class__.__name__ == "ZDTaichu5_1_Model"
            and "mm_token_type_ids" in multi_modal_inputs
            and not getattr(model, "_verl_text_modality_forward", False)):
        model.forward = MethodType(forward, model)
        model._verl_text_modality_forward = True


def forward(
    self,
    input_ids,
    position_ids=None,
    attention_mask=None,
    labels=None,
    loss_mask=None,
    packed_seq_params=None,
    extra_block_kwargs=None,
    pixel_values=None,
    pixel_values_videos=None,
    image_grid_thw=None,
    video_grid_thw=None,
    image_flags=None,
    mm_token_type_ids=None,
    **kwargs,
):
    from verl.models.mcore.zdtaichu5_1.vision import (
        extract_video_features, get_rope_index, image_tensors, video_tensors,
    )

    if mm_token_type_ids is None:
        mm_token_type_ids = torch.zeros_like(input_ids)
        mm_token_type_ids[input_ids == self.img_context_token_id] = 1
        mm_token_type_ids[input_ids == self.video_context_token_id] = 2
    if mm_token_type_ids.shape != input_ids.shape:
        raise ValueError("Modality types must cover the complete model input")
    if ((mm_token_type_ids == 1) & (input_ids != self.img_context_token_id)).any():
        raise ValueError("Image modality mask does not match input tokens")
    if ((mm_token_type_ids == 2) & (input_ids != self.video_context_token_id)).any():
        raise ValueError("Video modality mask does not match input tokens")
    combined_embeddings = None
    if self.pre_process:
        combined_embeddings = self.language_model.embedding(input_ids=input_ids, position_ids=None).clone()
        mask = mm_token_type_ids == 1
        if pixel_values is not None:
            images = image_tensors(pixel_values, self.patch_size)
            actual = torch.tensor(
                [[1, p.shape[-2] // self.patch_size, p.shape[-1] // self.patch_size] for p in images],
                dtype=torch.long,
            )
            if image_grid_thw is not None and not torch.equal(torch.as_tensor(image_grid_thw).cpu(), actual):
                raise ValueError("Image grid metadata does not match unpadded pixel dimensions")
            if image_flags is not None:
                flags = image_flags.reshape(-1).bool().tolist()
                if len(flags) != len(images):
                    raise ValueError("image_flags must have one value per image")
                images = [p for p, keep in zip(images, flags) if keep]
                actual = actual[torch.tensor(flags)]
            image_grid_thw = actual.to(input_ids.device)
            if images:
                features = self.extract_feature(images)
                if features.shape[0] != int(mask.sum()):
                    raise ValueError("Image feature count does not match image placeholders")
                embeddings = combined_embeddings.transpose(0, 1)
                embeddings[mask] = features.to(device=embeddings.device, dtype=embeddings.dtype)
                combined_embeddings = embeddings.transpose(0, 1)
            elif mask.any():
                raise ValueError("Image placeholders have no valid image inputs")
        elif mask.any():
            raise ValueError("Image placeholders have no pixel inputs")
        video_mask = mm_token_type_ids == 2
        if pixel_values_videos is not None:
            clips = video_tensors(pixel_values_videos, self.patch_size)
            actual = torch.tensor(
                [
                    [(p.shape[0] + 1) // 2, p.shape[-2] // self.patch_size, p.shape[-1] // self.patch_size]
                    for p in clips
                ],
                dtype=torch.long,
            )
            if video_grid_thw is not None and not torch.equal(torch.as_tensor(video_grid_thw).cpu(), actual):
                raise ValueError("Video grid metadata does not match video clip dimensions")
            video_grid_thw = actual.to(input_ids.device)
            features = extract_video_features(self, clips)
            if features.shape[0] != int(video_mask.sum()):
                raise ValueError("Video feature count does not match video placeholders")
            embeddings = combined_embeddings.transpose(0, 1)
            embeddings[video_mask] = features.to(device=embeddings.device, dtype=embeddings.dtype)
            combined_embeddings = embeddings.transpose(0, 1)
        elif video_mask.any():
            raise ValueError("Video placeholders have no pixel inputs")
    if position_ids is None:
        position_ids, _ = get_rope_index(
            text_surrogate_ids(
                input_ids, mm_token_type_ids,
                (self.img_context_token_id, self.video_context_token_id),
            ),
            image_grid_thw,
            attention_mask,
            self.img_context_token_id,
            self.video_context_token_id,
            mm_token_type_ids,
            video_grid_thw=video_grid_thw,
        )
    if packed_seq_params is not None:
        attention_mask = None
        self.language_model.rotary_pos_emb.is_thd_format = True
    else:
        self.language_model.rotary_pos_emb.is_thd_format = False
    if self.pre_process and self.config.sequence_parallel:
        from megatron.core import tensor_parallel

        combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(combined_embeddings).contiguous()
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
