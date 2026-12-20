# Copyright (c) ModelScope Contributors. All rights reserved.
import itertools
import torch

from ..base import MaxLengthError, Template
from ..constant import MLLMTemplateType
from ..register import register_template
from ..utils import findall
from .qwen import Qwen3_5Template, QwenTemplateMeta


def get_rope_index(input_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None, mm_token_type_ids=None):
    """Raw 16px grids and timestamp-separated tubelets, matching the ZDTaichu5.1 HF model."""
    types = torch.zeros_like(input_ids)
    types[input_ids == 248056] = 1
    types[input_ids == 248057] = 2
    if mm_token_type_ids is not None and not torch.equal(types, mm_token_type_ids):
        raise ValueError('Multimodal token types disagree with image/video placeholders.')
    images = iter([] if image_grid_thw is None else image_grid_thw.tolist())
    videos = [] if video_grid_thw is None else video_grid_thw.tolist()
    if any(frames < 1 for frames, _, _ in videos):
        raise ValueError('Video temporal grid must be positive.')
    video_blocks = iter((t, h, w) for frames, h, w in videos for t in range(frames))
    positions = torch.zeros((3, *input_ids.shape), dtype=torch.long, device=input_ids.device)
    for batch_index, ids in enumerate(input_ids):
        mask = torch.ones_like(ids) if attention_mask is None else attention_mask[batch_index]
        valid = (mask > 0).nonzero(as_tuple=False).flatten()
        groups = mask[valid]
        boundaries = [0] + ((groups[1:] != groups[:-1]).nonzero().flatten() + 1).tolist() + [len(valid)]
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            indices = valid[left:right]
            current = 0
            for kind, entries in itertools.groupby(enumerate(types[batch_index, indices].tolist()), lambda x: x[1]):
                entries = list(entries)
                begin, end = entries[0][0], entries[-1][0] + 1
                count = end - begin
                if kind == 0:
                    value = torch.arange(count, device=ids.device).expand(3, -1) + current
                    current += count
                else:
                    grid = next(images if kind == 1 else video_blocks, None)
                    if grid is None:
                        raise ValueError('Visual placeholders have no corresponding grid.')
                    temporal, h, w = grid
                    if h < 2 or w < 2 or h % 2 or w % 2 or (kind == 1 and temporal != 1):
                        raise ValueError('Invalid raw image/video patch grid.')
                    temporal = 0 if kind == 1 else temporal
                    rows = torch.arange(h // 2, device=ids.device).repeat_interleave(w // 2)
                    cols = torch.arange(w // 2, device=ids.device).repeat(h // 2)
                    value = torch.stack((torch.full_like(rows, current + temporal), rows + current, cols + current))
                    if value.shape[-1] != count:
                        raise ValueError('Visual token count does not match the raw patch grid.')
                    current += max(h // 2, w // 2, temporal + 1)
                positions[:, batch_index, indices[begin:end]] = value
    if next(images, None) is not None or next(video_blocks, None) is not None:
        raise ValueError('Unused visual grids; tokenization and media metadata differ.')
    return positions


class ZDTaichu51Template(Qwen3_5Template):
    image_token_id = 248056
    video_token_id = 248057
    image_sentinel = -200
    video_sentinel = -201
    use_model = False

    def __init__(self, *args, loss_scale='default', enable_thinking=None, **kwargs):
        # Prefixes are prefilled at inference. Keep reasoning, closing </think>, answers and EOS trainable.
        strategies = loss_scale.split('+')
        for name in ('ignore_empty_think', 'ignore_think_prefix'):
            if name not in strategies:
                strategies.append(name)
        super().__init__(
            *args,
            loss_scale='+'.join(strategies),
            enable_thinking=True if enable_thinking is None else enable_thinking,
            **kwargs)

    def _swift_prepare_inputs(self, inputs):
        Qwen3_5Template._swift_prepare_inputs(self, inputs)

    def replace_tag(self, media_type, index, inputs):
        if self.mode in {'vllm', 'sglang', 'lmdeploy'} and media_type in {'image', 'video'}:
            return [f'<|vision_start|><|{media_type}_pad|><|vision_end|>']
        if media_type == 'image':
            return [[self.image_sentinel]]
        if media_type == 'video':
            return [[self.video_sentinel]]
        raise ValueError('ZDTaichu5.1 supports images and videos, not audio.')

    def _encode(self, inputs):
        encoded = Template._encode(self, inputs)
        ids, labels, scales = (encoded[k] for k in ('input_ids', 'labels', 'loss_scale'))
        if labels is not None:
            # Explicit message loss_scale overrides SWIFT's regex strategies. Keep the
            # prefilled prefix masked even for such weighted assistant responses.
            header = self._tokenize('<|im_start|>assistant\n')
            prefixes = [self._tokenize(text) for text in ('<think>\n\n</think>\n\n', '<think>\n')]
            for index in range(len(ids) - len(header) + 1):
                if ids[index:index + len(header)] != header:
                    continue
                begin = index + len(header)
                for prefix in prefixes:
                    if ids[begin:begin + len(prefix)] == prefix:
                        labels[begin:begin + len(prefix)] = [-100] * len(prefix)
                        if scales is not None:
                            scales[begin:begin + len(prefix)] = [0.] * len(prefix)
                        break
        for kind, sentinel in (('image', self.image_sentinel), ('video', self.video_sentinel)):
            media = getattr(inputs, kind + 's')
            indices = findall(ids, sentinel)
            if len(indices) != len(media):
                raise ValueError(f'{kind} placeholders ({len(indices)}) != media items ({len(media)}).')
            if not media:
                continue
            if kind == 'image':
                result = dict(self.processor.image_processor(images=media, return_tensors='pt'))
                prompts = [
                    '<|vision_start|>' + '<|image_pad|>' * int(n) + '<|vision_end|>' for n in result['num_image_tokens']
                ]
            else:
                result = dict(self.processor.video_processor(videos=media, return_tensors='pt'))
                prompts = [
                    self.processor.get_video_prompt(grid, times)
                    for grid, times in zip(result['video_grid_thw'].tolist(), result['video_timestamps'])
                ]
            tokens = [self._tokenize(prompt) for prompt in prompts]
            ids, labels, scales = self._extend_tokens(ids, labels, scales, indices, tokens.__getitem__)
            for key in ('pixel_values', 'image_grid_thw', 'pixel_values_videos', 'video_grid_thw'):
                if key in result:
                    encoded[key] = result[key]
        # Literal visual tokens in raw text bypass <image>/<video> sentinel validation.
        # Reject these rows before packing, including inputs that bypass prepare_data.py.
        for kind, token_id, pixel_key in (('image', self.image_token_id, 'pixel_values'), ('video', self.video_token_id,
                                                                                           'pixel_values_videos')):
            token_count = ids.count(token_id)
            if encoded.get(pixel_key) is None and token_count:
                raise ValueError(f'{kind} placeholders have no pixel inputs (tokens={token_count}).')
        encoded.update(input_ids=ids, labels=labels, loss_scale=scales)
        encoded['mm_token_type_ids'] = torch.tensor(
            [1 if token == self.image_token_id else 2 if token == self.video_token_id else 0 for token in ids])
        if inputs.is_multimodal and self.max_length is not None and len(ids) > self.max_length:
            # A generic token slice can orphan a grid or split a tubelet. Reject the row explicitly.
            raise MaxLengthError(f'ZDTaichu5.1 media row has {len(ids)} tokens, exceeding {self.max_length}.')
        return encoded

    def _get_position_ids(self, inputs):
        mask = inputs.get('attention_mask_2d')
        if mask is None:
            mask = inputs.get('attention_mask')
        positions = get_rope_index(inputs['input_ids'], inputs.get('image_grid_thw'), inputs.get('video_grid_thw'),
                                   mask, inputs.get('mm_token_type_ids'))
        return {'position_ids': self._concat_text_position_ids(positions)}

    def _data_collator_mm_data(self, batch):
        result = {}
        for key in ('pixel_values', 'pixel_values_videos'):
            values = [value for row in batch for value in row.get(key, [])]
            if values:
                result[key] = values
        for key in ('image_grid_thw', 'video_grid_thw'):
            values = [row[key] for row in batch if row.get(key) is not None]
            if values:
                result[key] = torch.cat(values)
        return result

    def _post_encode(self, model, inputs):
        # The custom HF model and MCore visual wrapper each own feature injection.
        return inputs


register_template(
    QwenTemplateMeta(
        MLLMTemplateType.zdtaichu5_1,
        template_cls=ZDTaichu51Template,
        default_system=None,
        thinking_prefix='<think>\n',
        non_thinking_prefix='<think>\n\n</think>\n\n',
        agent_template='qwen3_5',
        is_thinking=True,
    ))
