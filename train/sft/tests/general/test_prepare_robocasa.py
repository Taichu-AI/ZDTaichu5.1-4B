# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import importlib.util
import json
import pytest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'prepare_robocasa',
    Path(__file__).resolve().parents[2] / 'examples/models/zdtaichu5_1/prepare_robocasa.py')
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


def episode(key='episode-1', split='train'):
    return {
        'id':
        key,
        'split':
        split,
        'metadata': {
            'source': {
                'episode': 1
            }
        },
        'tools': [{
            'type': 'function',
            'function': {
                'name': 'python',
                'parameters': {
                    'type': 'object'
                }
            }
        }],
        'messages': [
            {
                'role': 'user',
                'content': [{
                    'type': 'text',
                    'text': 'Task'
                }, {
                    'type': 'image_ref',
                    'image_ref': 'first.png'
                }]
            },
            {
                'role':
                'assistant',
                'content':
                None,
                'reasoning_content':
                'Move to the target.',
                'tool_calls': [{
                    'id': 'call-1',
                    'function': {
                        'name': 'python',
                        'arguments': json.dumps({'code': 'robo.move_pose([0.1, 0.2, 0.3])'})
                    }
                }]
            },
            {
                'role': 'tool',
                'tool_call_id': 'call-1',
                'content': '{"ok":true}'
            },
            {
                'role': 'user',
                'content': [{
                    'type': 'image_ref',
                    'image_ref': 'last.png'
                }]
            },
            {
                'role': 'assistant',
                'content': None,
                'tool_calls': [{
                    'id': 'finish',
                    'function': {
                        'name': 'finish',
                        'arguments': '{"status":"success"}'
                    }
                }]
            },
            {
                'role': 'tool',
                'tool_call_id': 'finish',
                'content': 'done'
            },
        ],
    }


def test_normalize_preserves_reasoning_calls_images_and_provenance(tmp_path):
    source = tmp_path / 'messages.jsonl'
    raw = episode()
    before = copy.deepcopy(raw)
    row, stats = converter.normalize_record(raw, source, 3, 128, 256, check_media=True)
    assert raw == before
    assert row['images'] == [str(tmp_path / 'first.png'), str(tmp_path / 'last.png')]
    assert [m['role'] for m in row['messages']
            ] == ['user', 'assistant', 'tool_call', 'tool_response', 'tool_call', 'tool_response']
    assert row['messages'][1]['content'] == '<think>\nMove to the target.\n</think>\n\n'
    assert json.loads(row['messages'][2]['content'])['arguments']['code'] == 'robo.move_pose([0.1, 0.2, 0.3])'
    assert row['messages'][3]['content'] == '{"ok":true}\n<image>'
    assert json.loads(row['source_message_map'])[3] == [2, 3]
    assert json.loads(row['source_tool_call_map'])[0]['id'] == 'call-1'
    assert json.loads(row['source_metadata']) == raw['metadata']
    assert json.loads(row['tools']) == raw['tools']
    assert row['source_line'] == 3 and row['source_byte_offset'] == 128
    assert stats['reasoning_turns'] == 1 and stats['missing_reasoning_turns'] == 1
    assert stats['media_issues'] == 2


def test_shards_split_resume_and_reject_source_rows(tmp_path):
    source = tmp_path / 'messages.jsonl'
    bad = episode('bad')
    bad['messages'][2]['tool_call_id'] = 'wrong'
    rows = [episode(), episode('episode-2', 'val'), bad]
    source.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    output = tmp_path / 'converted'
    central = tmp_path / 'manifest.json'
    manifest = converter.convert(source, output, rows_per_shard=2, manifest_path=central)
    assert manifest['stats']['source_rows'] == 3
    assert manifest['stats']['train'] == manifest['stats']['val'] == manifest['stats']['rejected'] == 1
    assert manifest['datasets'] == [str(output / 'train/data')]
    assert manifest['validation_datasets'] == [str(output / 'val/data')]
    assert json.loads(central.read_text()) == manifest
    rejected, = (output / 'rejected').glob('*.jsonl')
    assert json.loads(json.loads(rejected.read_text())['raw_record']) == bad
    shards = list((output / 'train/data').glob('*.jsonl')) + list((output / 'val/data').glob('*.jsonl'))
    mtimes = {p: p.stat().st_mtime_ns for p in shards}
    assert converter.convert(source, output, rows_per_shard=2) == manifest
    assert {p: p.stat().st_mtime_ns for p in shards} == mtimes
    with pytest.raises(ValueError, match='Input/options changed'):
        converter.convert(source, output, rows_per_shard=1)


@pytest.mark.parametrize('change', ['unknown_split', 'orphan_call', 'invalid_block', 'orphan_image_token'])
def test_malformed_episode_is_explicitly_rejected(tmp_path, change):
    raw = episode()
    if change == 'unknown_split':
        raw['split'] = 'other'
    elif change == 'orphan_call':
        raw['messages'].pop()
    elif change == 'invalid_block':
        raw['messages'][0]['content'][1]['type'] = 'unsupported'
    else:
        raw['messages'][0]['content'][0]['text'] += '<image>'
    with pytest.raises(ValueError):
        converter.normalize_record(raw, tmp_path / 'messages.jsonl', 1)


def test_token_statistics_resume_and_eligibility_without_rewriting_data(tmp_path, monkeypatch):
    from collections import Counter
    from types import SimpleNamespace

    class CounterStub:
        images = SimpleNamespace(image_sizes=Counter())

        def count(self, row):
            if row['id'] == 'missing':
                raise FileNotFoundError('missing.png')
            return dict(tokens=row['length'], text_tokens=row['length'] - 64, image_tokens=64, loss_tokens=10, images=1)

    monkeypatch.setattr(converter, 'init_token_counter', lambda *args: None)
    monkeypatch.setattr(converter, '_token_counter', CounterStub())
    data_dir = tmp_path / 'train/data'
    data_dir.mkdir(parents=True)
    shard = data_dir / 'part-000000.jsonl'
    shard.write_text(''.join(
        json.dumps(dict(id=key, length=length)) + '\n'
        for key, length in [('fits', 100), ('long', 101), ('missing', 1)]))
    original = shard.read_bytes(), shard.stat().st_mtime_ns
    model = tmp_path / 'model'
    model.mkdir()
    model.joinpath('config.json').write_text('{}')
    report = converter.token_statistics(tmp_path, model, max_length=100, data_dir=data_dir)
    split = report['splits']['train']
    assert split['source_rows'] == 3 and split['errors'] == 1
    assert split['all']['tokens'] == 201
    assert split['eligible']['tokens'] == 100 and split['eligible']['rows'] == 1
    assert split['overlength']['tokens'] == 101 and split['overlength']['rows'] == 1
    sidecar = Path(report['shards'][0]['rows_path'])
    rows = [json.loads(raw) for raw in sidecar.read_text().splitlines()]
    assert rows[-1]['id'] == 'missing' and rows[-1]['error'].startswith('FileNotFoundError:')
    mtime = sidecar.stat().st_mtime_ns
    assert converter.token_statistics(tmp_path, model, max_length=100) == report
    assert sidecar.stat().st_mtime_ns == mtime
    # Changing the training context must recalculate, while preserving input data.
    report = converter.token_statistics(tmp_path, model, max_length=101)
    assert report['splits']['train']['eligible']['rows'] == 2
    assert (shard.read_bytes(), shard.stat().st_mtime_ns) == original


def test_geometry_tokens_use_real_image_sizes(tmp_path):
    from PIL import Image

    class Grids:

        def get_patch_grids(self, sizes):
            return [(h // 16, w // 16) for w, h in sizes]

    image = tmp_path / 'sample.png'
    Image.new('RGB', (256, 128)).save(image)
    processor = converter.GeometryImageProcessor(Grids())
    assert processor([str(image)] * 2)['num_image_tokens'] == [1, 1]
    assert processor.image_tokens == 64  # 32 real visual tokens per image.
    assert processor.image_sizes == {'256x128': 2}
    with pytest.raises(FileNotFoundError):
        processor([str(tmp_path / 'missing.png')])


def test_token_job_boundaries_preserve_utf8_rows_and_final_unterminated_line(tmp_path):
    shard = tmp_path / 'part-000000.jsonl'
    raw = '\n'.join(json.dumps({'id': i, 'text': '中文' * (i % 4)}, ensure_ascii=False) for i in range(2001)).encode()
    shard.write_bytes(raw)
    jobs = converter.token_jobs([(shard, 'train')], tmp_path, {}, False)
    assert [job[3]['first_line'] for job in jobs] == [1, 1001, 2001]
    pieces = []
    for _, _, _, identity in jobs:
        with shard.open('rb') as handle:
            handle.seek(identity['start_offset'])
            pieces.append(handle.read(identity['end_offset'] - identity['start_offset']))
    assert [len(piece.splitlines()) for piece in pieces] == [1000, 1000, 1]
    assert b''.join(pieces) == raw
