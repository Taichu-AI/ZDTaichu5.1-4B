# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib.util
import io
import json
import os
import pytest
import tarfile
import torch
from pathlib import Path
from PIL import Image
from types import SimpleNamespace
from unittest.mock import patch


def load_file(name, relative):
    path = Path(__file__).resolve().parents[2] / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


data = load_file('zdtaichu51_data', 'examples/models/zdtaichu5_1/prepare_data.py')
sample = load_file('zdtaichu51_sample_loss', 'swift/megatron/trainers/sample_loss.py')


def test_standard_data_thinking_and_media(tmp_path):
    record = {
        'id':
        17,
        'images': [{
            'path': 'image.jpg'
        }],
        'messages': [
            {
                'role': 'user',
                'content': '<|image|>what?'
            },
            {
                'role': 'assistant',
                'content': 'reason\n</think>\nanswer',
                'train': 1
            },
            {
                'role': 'user',
                'content': 'again'
            },
            {
                'role': 'assistant',
                'content': 'direct',
                'loss': False
            },
        ],
    }
    row = data.normalize(record, 'source', 'key', tmp_path)
    assert row['images'] == [str(tmp_path / 'image.jpg')]
    assert row['messages'][0]['content'] == '<image>what?'
    assert row['messages'][1] == {'role': 'assistant', 'content': '<think>\nreason\n</think>\nanswer', 'loss': True}
    assert row['messages'][-1] == {'role': 'assistant', 'content': 'direct', 'loss': False}
    assert record['messages'][1]['content'].startswith('reason')
    assert row['source_id'] == '17'
    literal = {'messages': [{'role': 'assistant', 'content': 'HTML <video>example</video>'}]}
    assert data.normalize(literal, 'source', 'key', tmp_path)['messages'] == literal['messages']


def test_conversion_resume_and_rejected_rows(tmp_path):
    path = tmp_path / 'source.tar'
    rows = [
        ('a', {
            'messages': [{
                'role': 'assistant',
                'content': 'answer'
            }]
        }),
        ('b', {
            'messages': [{
                'role': 'assistant',
                'content': '<think>unclosed'
            }]
        }),
    ]
    with tarfile.open(path, 'w') as archive:
        for key, record in rows:
            value = json.dumps(record['messages']).encode()
            info = tarfile.TarInfo(key + '.messages.json')
            info.size = len(value)
            archive.addfile(info, io.BytesIO(value))
    output = tmp_path / 'output'
    output.mkdir()
    state = data.convert_shard(path, output, 'source')
    assert state['stats'] == {'rows': 2, 'accepted': 1, 'rejected': 1, 'media_issues': 0}
    target = Path(state['dataset'])
    before = target.stat().st_mtime_ns
    assert data.convert_shard(path, output, 'source') == state
    assert target.stat().st_mtime_ns == before
    rejected = list((output / 'rejected').glob('*.jsonl'))
    assert json.loads(rejected[0].read_text())['record'] == rows[1][1]
    assert data.expand_range('x-{0001..0003}.tar') == ['x-0001.tar', 'x-0002.tar', 'x-0003.tar']


def test_length_truncated_source_is_retained_as_rejected(tmp_path):
    record = {'messages': [{'role': 'assistant', 'content': 'partial<|FINISH_REASON_LENGTH|>'}]}
    with pytest.raises(ValueError, match='EOS mask'):
        data.normalize(record, 'source', 'key', tmp_path)


@pytest.mark.parametrize('kind', ['image', 'video'])
@pytest.mark.parametrize('role', ['user', 'assistant', 'system'])
def test_conversion_rejects_visual_tokens_without_media(tmp_path, kind, role):
    record = {'messages': [{'role': role, 'content': f'Explain <|{kind}_pad|>.'}]}
    with pytest.raises(ValueError, match=f'{kind} placeholders have no pixel inputs'):
        data.normalize(record, 'source', 'key', tmp_path)


def test_orphan_visual_token_source_is_retained_as_rejected(tmp_path):
    record = {'messages': [{'role': 'assistant', 'content': 'answer', 'reasoning_content': '<|image_pad|>'}]}
    path = tmp_path / 'source.jsonl'
    path.write_text(json.dumps(record) + '\n')
    output = tmp_path / 'output'
    output.mkdir()
    state = data.convert_shard(path, output, 'source')
    assert state['stats'] == {'rows': 1, 'accepted': 0, 'rejected': 1, 'media_issues': 0}
    rejected = json.loads((output / 'rejected' / Path(state['dataset']).name).read_text())
    assert rejected['record'] == record
    assert rejected['source_key'] == 'source.jsonl:1'
    assert 'image placeholders have no pixel inputs' in rejected['error']

    # Older completed shards must not bypass the newly added validation on resume.
    state['identity']['format_version'] = 2
    state_path = output / 'state' / (Path(state['dataset']).stem + '.json')
    state_path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match='Input/options changed'):
        data.convert_shard(path, output, 'source')


def test_sample_loss_equal_sample_weights_and_masking():
    losses = torch.tensor([[1., 3., 10., 10., 10., 99.]], requires_grad=True)
    labels = torch.tensor([[1, 1, 1, 1, 1, -100]])
    groups = torch.tensor([[0, 0, 1, 1, 1, 1]])
    loss, count, metrics = sample.sample_loss_stats(losses, labels, groups, 2)
    assert count.item() == 2
    assert loss.item() == 12  # (1+3)/2 + (10+10+10)/3
    (loss / count).backward()
    torch.testing.assert_close(losses.grad, torch.tensor([[.25, .25, 1 / 6, 1 / 6, 1 / 6, 0.]]))
    torch.testing.assert_close(metrics, torch.tensor([12., 2.]))


def test_sample_loss_cp_global_counts_and_single_count_owner():
    counts = torch.tensor([2., 4.])
    gradients, total_loss, total_count = [], 0., 0
    for rank, values in enumerate(([1., 10., 20.], [3., 30., 40.])):
        losses = torch.tensor([values], requires_grad=True)
        labels = torch.ones_like(losses, dtype=torch.long)
        ids = torch.tensor([[0, 1, 1]])
        with patch.object(sample.dist, 'all_reduce', side_effect=lambda tensor, **kw: tensor.copy_(counts)):
            loss, count, _ = sample.sample_loss_stats(losses, labels, ids, 2, cp_size=2, cp_rank=rank)
        total_loss += loss.item()
        total_count += count.item()
        (loss / 2).backward()
        gradients.append(losses.grad)
    assert total_loss == 27  # mean(1,3) + mean(10,20,30,40)
    assert total_count == 2
    for gradient in gradients:
        torch.testing.assert_close(gradient, torch.tensor([[.25, .125, .125]]))


def test_loader_preserves_exported_processor_defaults(monkeypatch):
    from swift.model.models.zdtaichu5_1 import ZDTaichu51Loader
    from swift.model.register import ModelLoader
    for name in ('MIN_NUM_PATCHES', 'MAX_NUM_PATCHES', 'VIDEO_FPS', 'VIDEO_MAXLEN', 'VIDEO_TARGET_NUM_PATCHES'):
        monkeypatch.delenv('ZDTAICHU_' + name, raising=False)
    saved = SimpleNamespace(
        image_processor=SimpleNamespace(min_num_patches=64, max_num_patches=2048),
        video_processor=SimpleNamespace(
            video_fps=1., video_maxlen=32, video_target_num_patches=256, video_temporal_patch_size=2))
    loader = ZDTaichu51Loader.__new__(ZDTaichu51Loader)
    with patch.object(ModelLoader, 'get_processor', return_value=saved):
        result = loader.get_processor('export', None)
    assert result.image_processor.min_num_patches == 64
    assert result.video_processor.video_maxlen == 32
    monkeypatch.setenv('ZDTAICHU_MIN_NUM_PATCHES', '4')
    with patch.object(ModelLoader, 'get_processor', return_value=saved):
        assert loader.get_processor('export', None).image_processor.min_num_patches == 4


@pytest.fixture(scope='module')
def processor():
    from swift.model import get_processor
    path = os.environ.get('ZDTAICHU51_TEST_MODEL')
    if not path:
        pytest.skip('Set ZDTAICHU51_TEST_MODEL to run checkpoint-owned processor integration tests.')
    return get_processor(path, model_type='zdtaichu5_1')


def make_template(processor, training=True, **kwargs):
    from swift.template import get_template
    template = get_template(processor, template_type='zdtaichu5_1', **kwargs)
    template.set_mode('train' if training else 'transformers')
    return template


@pytest.mark.parametrize('content', ['<think>\nreasoning\n</think>\n\nanswer', 'answer'])
def test_template_prefix_labels(processor, content):
    template = make_template(processor)
    encoded = template.encode(
        {'messages': [{
            'role': 'user',
            'content': 'question'
        }, {
            'role': 'assistant',
            'content': content
        }]})
    tokenizer = processor.tokenizer
    supervised = tokenizer.decode([token for token in encoded['labels'] if token >= 0])
    assert '<think>' not in supervised
    assert 'answer' in supervised
    assert ('</think>' in supervised) == content.startswith('<think>')
    text = tokenizer.decode(encoded['input_ids'])
    assert text.count('<think>') == 1


@pytest.mark.parametrize('thinking', [True, False])
def test_inference_prefix_matches_hf_template(processor, thinking):
    template = make_template(processor, training=False, enable_thinking=thinking)
    messages = [{'role': 'user', 'content': 'question'}]
    encoded = template.encode({'messages': messages})
    expected = processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    assert processor.tokenizer.decode(encoded['input_ids']) == expected


@pytest.mark.parametrize('content', ['<think>\nreasoning\n</think>\n\nanswer', 'answer'])
def test_weighted_response_still_masks_fixed_prefix(processor, content):
    template = make_template(processor, is_binary_loss_scale=False)
    encoded = template.encode({
        'messages': [{
            'role': 'user',
            'content': 'question'
        }, {
            'role': 'assistant',
            'content': content,
            'loss_scale': .5
        }]
    })
    supervised = processor.tokenizer.decode([token for token in encoded['labels'] if token >= 0])
    assert '<think>' not in supervised
    assert ('</think>' in supervised) == content.startswith('<think>')
    assert .5 in encoded['loss_scale']


def test_heterogeneous_images_video_and_packing(processor):
    template = make_template(processor, padding_free=True)
    template.use_megatron = True
    images = [Image.new('RGB', (64, 32), 'red'), Image.new('RGB', (32, 64), 'blue')]
    frames = ([Image.new('RGB', (32, 32), 'green')] * 3, {'timestamps': [0., .5, 1.]})
    row = template.encode(
        {
            'messages': [{
                'role': 'user',
                'content': '<image><image><video>describe'
            }, {
                'role': 'assistant',
                'content': 'answer'
            }],
            'images':
            images,
            'videos': [frames]
        },
        return_length=True)
    assert row['input_ids'].count(248056) == int(row['image_grid_thw'].prod(-1).sum()) // 4
    assert row['input_ids'].count(248057) == int(row['video_grid_thw'].prod(-1).sum()) // 4
    plain = template.encode({'messages': [{
        'role': 'user',
        'content': 'q'
    }, {
        'role': 'assistant',
        'content': 'a'
    }]},
                            return_length=True)
    packed = template.packing_row([row, plain])
    assert packed['position_ids'][0, 0, len(row['input_ids'])].item() == 0
    batch = template.data_collator([row, plain])
    assert len(batch['pixel_values']) == 2
    assert len(batch['pixel_values_videos']) == 1
    assert batch['position_ids'].shape[0] == 3


@pytest.mark.parametrize('kind', ['image', 'video'])
@pytest.mark.parametrize('role', ['user', 'assistant', 'system'])
def test_template_rejects_visual_tokens_without_pixels(processor, kind, role):
    template = make_template(processor)
    messages = [{'role': 'user', 'content': 'question'}, {'role': 'assistant', 'content': 'answer'}]
    if role == 'system':
        messages.insert(0, {'role': role, 'content': f'Explain <|{kind}_pad|>.'})
    else:
        next(message for message in messages if message['role'] == role)['content'] += f'<|{kind}_pad|>'
    with pytest.raises(ValueError, match=f'{kind} placeholders have no pixel inputs'):
        template.encode({'messages': messages})


def test_image_sample_rejects_video_tokens_without_pixels(processor):
    template = make_template(processor)
    with pytest.raises(ValueError, match='video placeholders have no pixel inputs'):
        template.encode({
            'messages': [{
                'role': 'user',
                'content': '<image>Explain <|video_pad|>.'
            }, {
                'role': 'assistant',
                'content': 'answer'
            }],
            'images': [Image.new('RGB', (32, 32))]
        })


@pytest.mark.parametrize('strict', [False, True])
def test_streaming_packing_handles_orphan_visual_tokens(processor, strict):
    from swift.dataset.packing import IterablePackingDataset
    template = make_template(processor)
    rows = iter(
        enumerate([
            {
                'messages': [{
                    'role': 'user',
                    'content': '<|image_pad|>'
                }, {
                    'role': 'assistant',
                    'content': 'answer'
                }]
            },
            {
                'messages': [{
                    'role': 'user',
                    'content': 'question'
                }, {
                    'role': 'assistant',
                    'content': 'answer'
                }]
            },
        ]))
    output = []
    in_queue = SimpleNamespace(get=lambda: next(rows))
    out_queue = SimpleNamespace(put=output.append)
    if strict:
        with pytest.raises(ValueError, match='image placeholders have no pixel inputs'):
            IterablePackingDataset._processor(in_queue, out_queue, template, strict)
        assert output == []
    else:
        with pytest.raises(StopIteration):
            IterablePackingDataset._processor(in_queue, out_queue, template, strict)
        assert output[0] == (0, {})
        assert output[1][0] == 1
        assert template.image_token_id not in output[1][1]['input_ids']


def test_overlong_media_rejected(processor):
    from swift.template.base import MaxLengthError
    template = make_template(processor, max_length=16, truncation_strategy='right')
    with pytest.raises(MaxLengthError):
        template.encode({
            'messages': [{
                'role': 'user',
                'content': '<image>describe'
            }, {
                'role': 'assistant',
                'content': 'answer'
            }],
            'images': [Image.new('RGB', (32, 32))]
        })


def test_saved_processor_retains_training_overrides(processor, tmp_path):
    from swift.model import save_checkpoint
    image, video = processor.image_processor, processor.video_processor
    before = image.min_num_patches, video.video_maxlen
    try:
        image.min_num_patches = 4
        video.video_maxlen = 256
        save_checkpoint(
            None,
            processor,
            str(tmp_path),
            model_dirs=[processor.model_info.model_dir],
            additional_saved_files=processor.model_meta.additional_saved_files)
        assert json.loads((tmp_path / 'preprocessor_config.json').read_text())['min_num_patches'] == 4
        assert json.loads((tmp_path / 'video_preprocessor_config.json').read_text())['video_maxlen'] == 256
        assert (tmp_path / 'vision_features.py').is_file()
    finally:
        image.min_num_patches, video.video_maxlen = before
