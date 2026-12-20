"""Whole-image/tubelet features and packed M-RoPE for ZDTaichu5.1."""

import itertools

import torch


def image_tensors(pixel_values, patch_size=16):
    """Validate RGB tensors and expose an ordered list without spatial padding."""
    if torch.is_tensor(pixel_values):
        images = [pixel_values] if pixel_values.ndim == 3 else list(pixel_values)
    elif isinstance(pixel_values, (list, tuple)):
        images = list(pixel_values)
    else:
        raise TypeError("pixel_values must be CHW, BCHW, or a list of CHW tensors")
    for image in images:
        if not torch.is_tensor(image) or image.ndim != 3 or image.shape[0] != 3:
            raise ValueError("Every image must be a CHW RGB tensor")
        if min(image.shape[-2:]) < patch_size * 2 or any(n % (patch_size * 2) for n in image.shape[-2:]):
            raise ValueError("Image dimensions must be positive multiples of twice patch_size")
    return images


def extract_image_features(model, pixel_values):
    """Keep image attention independent and return tokens in image order."""
    images = image_tensors(pixel_values, model.patch_size)
    if not images:
        raise ValueError("Image batch is empty")
    groups = {}
    for index, image in enumerate(images):
        groups.setdefault(tuple(image.shape[-2:]), []).append(index)
    parameter = next(model.vision_model.parameters())
    result = [None] * len(images)
    for (height, width), indices in groups.items():
        pixels = torch.stack([images[i].to(device=parameter.device, dtype=parameter.dtype) for i in indices])
        features = model.vision_model(pixels).features
        hp, wp = height // model.patch_size, width // model.patch_size
        if features.shape[1] != hp * wp:
            raise ValueError("ViT output does not match the whole-image patch grid")
        features = features.to(dtype=model.mlp1[1].weight.dtype).reshape(len(indices), hp, wp, -1).contiguous()
        features = model.pixel_shuffle(features, scale_factor=model.downsample_ratio)
        projected = model.mlp1(features.reshape(len(indices), hp * wp // 4, -1))
        for index, value in zip(indices, projected.unbind(0)):
            result[index] = value
    return torch.cat(result, dim=0)


def get_vision_position_ids(start_position, hp, wp, device=None):
    """Return temporal/row/column positions on the post-shuffle raster grid."""
    if hp < 2 or wp < 2 or hp % 2 or wp % 2:
        raise ValueError("Raw image patch dimensions must be positive and even")
    height, width = hp // 2, wp // 2
    rows = torch.arange(height, device=device).repeat_interleave(width)
    cols = torch.arange(width, device=device).repeat(height)
    return torch.stack((torch.full_like(rows, start_position), rows + start_position, cols + start_position))


def get_rope_index(
    input_ids,
    image_grid_thw=None,
    attention_mask=None,
    img_context_token_id=248056,
    video_context_token_id=248057,
    mm_token_type_ids=None,
    video_grid_thw=None,
):
    """Raw patch grids; reset positions per packed sample, retaining image order."""
    expected_types = torch.zeros_like(input_ids)
    expected_types[input_ids == img_context_token_id] = 1
    expected_types[input_ids == video_context_token_id] = 2
    types = expected_types if mm_token_type_ids is None else mm_token_type_ids
    if types.shape != input_ids.shape or not torch.equal(types, expected_types):
        raise ValueError("Multimodal token type map does not match input_ids")
    grids = [] if image_grid_thw is None else torch.as_tensor(image_grid_thw).tolist()
    video_grids = [] if video_grid_thw is None else torch.as_tensor(video_grid_thw).tolist()
    video_blocks = []
    for tubelets, hp, wp in video_grids:
        if tubelets < 1:
            raise ValueError("Video temporal grid must be positive")
        video_blocks.extend((j, hp, wp) for j in range(tubelets))
    grid_index = video_index = 0
    positions = torch.zeros((3, *input_ids.shape), device=input_ids.device, dtype=torch.long)
    deltas = []
    for batch_index, ids in enumerate(input_ids):
        mask = torch.ones_like(ids) if attention_mask is None else attention_mask[batch_index].long()
        valid = (mask > 0).nonzero(as_tuple=False).flatten()
        sub_ids = mask[valid]
        splits = [0] + ((sub_ids[1:] != sub_ids[:-1]).nonzero(as_tuple=False).flatten() + 1).tolist() + [len(valid)]
        for left, right in zip(splits[:-1], splits[1:]):
            indices = valid[left:right]
            sample_types = types[batch_index, indices].tolist()
            current = 0
            for modality, entries in itertools.groupby(enumerate(sample_types), lambda pair: pair[1]):
                entries = list(entries)
                begin, end = entries[0][0], entries[-1][0] + 1
                count = end - begin
                if modality == 0:
                    value = torch.arange(count, device=ids.device).expand(3, -1) + current
                    current += count
                else:
                    if modality == 1:
                        if grid_index >= len(grids):
                            raise ValueError("Missing image patch grid")
                        temporal, hp, wp = grids[grid_index]
                        grid_index += 1
                        if temporal != 1:
                            raise ValueError("Image grid temporal dimension must equal 1")
                        temporal_index = 0
                    else:
                        if video_index >= len(video_blocks):
                            raise ValueError("Missing video tubelet grid")
                        temporal_index, hp, wp = video_blocks[video_index]
                        video_index += 1
                    value = get_vision_position_ids(current, hp, wp, ids.device)
                    value[0] += temporal_index
                    if value.shape[1] != count:
                        raise ValueError(f"Visual placeholders {count} do not match patch grid {(hp, wp)}")
                    current += max(hp // 2, wp // 2, temporal_index + 1)
                positions[:, batch_index, indices[begin:end]] = value
        deltas.append(int(positions[:, batch_index, valid].max()) + 1 - len(valid) if len(valid) else 0)
    if grid_index != len(grids) or video_index != len(video_blocks):
        raise ValueError("Unused visual patch grids")
    return positions, torch.tensor(deltas, device=input_ids.device).unsqueeze(-1)


def restore_summary_indices(vision_model, vision_config):
    """Rebuild nonpersistent metadata after parameter/buffer materialization."""
    args = vision_config.args or {}
    if args.get("cls_token_per_teacher", False):
        parameter = next(vision_model.parameters())
        vision_model.radio_model.summary_idxs = torch.tensor(
            [i for i, teacher in enumerate(args.get("teachers", [])) if teacher.get("use_summary", True)],
            dtype=torch.long,
            device=parameter.device,
        )


# Video helpers follow the validated HF implementation, retaining clip boundaries.
def video_tensors(pixel_values_videos, patch_size=16):
    """Return clips as a list of FCHW tensors, retaining clip boundaries."""
    if torch.is_tensor(pixel_values_videos):
        clips = [pixel_values_videos] if pixel_values_videos.ndim == 4 else list(pixel_values_videos)
    elif isinstance(pixel_values_videos, (list, tuple)):
        clips = list(pixel_values_videos)
    else:
        raise TypeError("Videos must be FCHW, BFCHW, or a list of FCHW tensors")
    if not clips:
        raise ValueError("Video batch is empty")
    for clip in clips:
        if not torch.is_tensor(clip) or clip.ndim != 4 or clip.shape[0] < 1 or clip.shape[1] != 3:
            raise ValueError("Every clip must be nonempty FCHW RGB")
        if min(clip.shape[-2:]) < patch_size * 2 or any(n % (patch_size * 2) for n in clip.shape[-2:]):
            raise ValueError("Video spatial dimensions must be positive multiples of 32")
    return clips


def extract_video_features(model, pixel_values_videos):
    """Independent two-frame tubelet attention; reuse the image projector."""
    parameter = next(model.vision_model.parameters())
    outputs = []
    for clip in video_tensors(pixel_values_videos, model.patch_size):
        clip = clip.to(device=parameter.device, dtype=parameter.dtype)
        hp, wp = clip.shape[-2] // model.patch_size, clip.shape[-1] // model.patch_size
        features = model.vision_model(clip, num_frames=clip.shape[0]).features
        tubelets = (clip.shape[0] + 1) // 2
        if features.shape[:2] != (tubelets, hp * wp):
            raise ValueError("Video features do not match the tubelet grid")
        features = features.to(dtype=model.mlp1[1].weight.dtype).reshape(tubelets, hp, wp, -1).contiguous()
        features = model.pixel_shuffle(features, scale_factor=model.downsample_ratio)
        outputs.append(model.mlp1(features.reshape(tubelets * hp * wp // 4, -1)))
    return torch.cat(outputs, dim=0)
