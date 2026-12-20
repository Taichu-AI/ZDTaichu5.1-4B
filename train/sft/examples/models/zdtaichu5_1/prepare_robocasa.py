# Copyright (c) ModelScope Contributors. All rights reserved.
"""Convert RoboCasa image_ref/tool-call episodes to SWIFT JSONL and a manifest.

Conversion uses only the standard library; optional token statistics require SWIFT.
Images remain references to the original PNGs.
Completed source chunks are resumable; rejected records retain their raw input.
"""
import argparse
import collections
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

FORMAT_VERSION = 1


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


@lru_cache(maxsize=16384)
def media_exists(path):
    return Path(path).is_file()


def normalize_record(record, source, line, byte_offset=0, byte_length=0, check_media=False):
    """Keep one episode, ordered images, reasoning and canonical tool calls."""
    if not isinstance(record.get('id'), str) or not record['id']:
        raise ValueError('Expected a nonempty episode id.')
    if record.get('split') not in {'train', 'val'}:
        raise ValueError('Expected the original train/val episode split.')
    if record.get('images') or record.get('videos') or record.get('audios'):
        raise ValueError('Expected image_ref blocks without separate media fields.')
    images, messages, message_map, call_map = [], [], [], []
    pending = []
    stats = collections.Counter()
    missing = []

    def content_text(content):
        if content is None:
            return ''
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            raise ValueError('Expected string, null or multimodal content blocks.')
        parts = []
        for block in content:
            if block.get('type') == 'text':
                if not isinstance(block.get('text'), str):
                    raise ValueError('Text block has no string text.')
                parts.append(block['text'])
            elif block.get('type') == 'image_ref':
                value = block.get('image_ref')
                if not isinstance(value, str) or not value:
                    raise ValueError('image_ref has no path.')
                path = Path(value)
                path = str(path if path.is_absolute() else (source.parent / path).resolve())
                images.append(path)
                parts.append('<image>')
                if check_media and not media_exists(path):
                    missing.append(path)
            else:
                raise ValueError(f"Unsupported content block: {block.get('type')!r}")
        return ''.join(parts)

    def append(role, content, source_index, original=None):
        # A tool result followed by a user image observation is one query in SWIFT.
        # Preserve chronological order and do not create a spurious assistant target.
        if role == 'user' and messages and messages[-1]['role'] in {'user', 'tool_response'}:
            messages[-1]['content'] += '\n' + content
            message_map[-1].append(source_index)
            stats['merged_observations'] += 1
            return
        message = {'role': role, 'content': content}
        for name in ('loss', 'loss_scale'):
            if original is not None and name in original:
                message[name] = original[name]
        messages.append(message)
        message_map.append([source_index])

    raw_messages = record.get('messages')
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError('Empty or invalid messages.')
    for index, original in enumerate(raw_messages):
        role = original.get('role')
        content = content_text(original.get('content'))
        if '<|image_pad|>' in content or '<|video_pad|>' in content:
            raise ValueError('Raw messages contain reserved visual padding tokens.')
        if role == 'assistant':
            if pending:
                raise ValueError('Assistant acts before all prior tool results.')
            stats['assistant_turns'] += 1
            reasoning = original.get('reasoning_content') or ''
            if not isinstance(reasoning, str):
                raise ValueError('reasoning_content must be a string or null.')
            if reasoning:
                if '<think>' in content or '</think>' in content:
                    raise ValueError('Ambiguous reasoning in both content and reasoning_content.')
                content = '<think>\n' + reasoning + '\n</think>\n\n' + content
                stats['reasoning_turns'] += 1
            else:
                stats['missing_reasoning_turns'] += 1
            if content:
                append('assistant', content, index, original)
            calls = original.get('tool_calls') or []
            if not calls and not content:
                raise ValueError('Assistant has neither content nor tool calls.')
            for call in calls:
                function = call['function']
                arguments = function['arguments']
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError('Tool arguments must be a JSON object.')
                call_id = call['id']
                if not isinstance(call_id, str) or not call_id or call_id in pending:
                    raise ValueError('Missing or duplicate pending tool-call id.')
                call_map.append({'source_message': index, 'id': call_id, 'output_message': len(messages)})
                append('tool_call', dump({'name': function['name'], 'arguments': arguments}), index, original)
                pending.append(call_id)
                stats['tool_calls'] += 1
        elif role == 'tool':
            call_id = original.get('tool_call_id')
            if not pending or call_id != pending[0]:
                raise ValueError(f'Unexpected or out-of-order tool response: {call_id!r}')
            pending.pop(0)
            append('tool_response', content, index)
            stats['tool_responses'] += 1
        elif role in {'user', 'system'}:
            if pending:
                raise ValueError('Observation arrives before the matching tool result.')
            if role == 'system' and messages:
                raise ValueError('System message must precede the conversation.')
            append(role, content, index)
        else:
            raise ValueError(f'Unsupported role: {role!r}')
    if pending:
        raise ValueError('Missing final tool results.')
    if sum(m['content'].count('<image>') for m in messages) != len(images):
        raise ValueError('Image placeholders and ordered media references differ.')
    tools = record.get('tools')
    if isinstance(tools, str):
        tools = json.loads(tools)
    if not isinstance(tools, list) or not tools:
        raise ValueError('Expected inline tool definitions.')
    stats['images'] = len(images)
    stats['media_issues'] = len(missing)
    row = {
        'id': record['id'],
        'split': record['split'],
        'messages': messages,
        'images': images,
        'tools': dump(tools),
        'source_id': record['id'],
        'source_file': str(source),
        'source_line': line,
        'source_byte_offset': byte_offset,
        'source_byte_length': byte_length,
        # Serialize heterogeneous metadata and call traces for Arrow compatibility.
        'source_metadata': dump(record.get('metadata', {})),
        'source_message_map': dump(message_map),
        'source_tool_call_map': dump(call_map),
    }
    if missing:
        row['media_issues'] = missing
    return row, stats


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


class GeometryImageProcessor:
    """Read image headers and reuse the checkpoint's grid policy without decoding pixels."""

    def __init__(self, processor):
        self.processor = processor
        self.image_tokens = 0
        self.image_sizes = collections.Counter()

    @lru_cache(maxsize=65536)
    def image_size(self, path):
        from PIL import Image
        with Image.open(path) as image:
            return image.size

    @lru_cache(maxsize=4096)
    def tokens_for_size(self, size):
        height, width = self.processor.get_patch_grids([size])[0]
        return height * width // 4

    def __call__(self, images, return_tensors=None):
        sizes = [self.image_size(path) for path in images]
        self.image_tokens = sum(self.tokens_for_size(size) for size in sizes)
        self.image_sizes.update(f'{w}x{h}' for w, h in sizes)
        # One masked placeholder per image is sufficient to tokenize the real
        # conversation and its vision delimiters. Expand lengths arithmetically.
        return {'num_image_tokens': [1] * len(images), 'pixel_values': []}


def extend_image_tokens(input_ids, labels, loss_scale, indices, get_new_tokens):
    """Equivalent sentinel expansion in one pass, avoiding a full copy per image."""
    ids, targets, scales = [], [] if labels is not None else None, [] if loss_scale is not None else None
    start = 0
    for i, index in enumerate(indices):
        tokens = get_new_tokens(i)
        ids.extend(input_ids[start:index])
        ids.extend(tokens)
        if targets is not None:
            targets.extend(labels[start:index])
            targets.extend([-100] * len(tokens))
        if scales is not None:
            scales.extend(loss_scale[start:index])
            scales.extend([loss_scale[index]] * len(tokens))
        start = index + 1
    ids.extend(input_ids[start:])
    if targets is not None:
        targets.extend(labels[start:])
    if scales is not None:
        scales.extend(loss_scale[start:])
    return ids, targets, scales


class TokenCounter:

    def __init__(self, model, min_num_patches=4, max_num_patches=13312):
        import torch

        from swift.model import get_processor
        from swift.template import get_template

        torch.set_num_threads(1)
        processor = get_processor(str(model), model_type='zdtaichu5_1')
        processor.image_processor.min_num_patches = min_num_patches
        processor.image_processor.max_num_patches = max_num_patches
        self.images = GeometryImageProcessor(processor.image_processor)
        processor.image_processor = self.images
        self.template = get_template(
            processor,
            template_type='zdtaichu5_1',
            padding_free=True,
            max_length=None,
            loss_scale='default+ignore_empty_think+ignore_think_prefix',
            preserve_thinking=True)
        self.template.set_mode('train')
        self.template.use_megatron = True
        # get_template resolves None to the model's context limit. Count even
        # episodes beyond that limit, then classify them without truncation.
        self.template.max_length = None
        self.template.load_images = False
        self.template._extend_tokens = extend_image_tokens
        # Qwen's path loader may decode even with load_images=False (e.g. long
        # paths). The geometry processor above owns file access for this audit.
        self.template._load_image = lambda image, load_images: image

    def count(self, row):
        if row.get('videos') or row.get('audios'):
            raise ValueError('RoboCasa token statistics support image episodes only.')
        self.images.image_tokens = 0
        encoded = self.template.encode(row)
        ids, labels = encoded['input_ids'], encoded['labels']
        image_count = ids.count(self.template.image_token_id)
        if image_count != len(row.get('images', [])):
            raise ValueError('Compressed image placeholder count differs from media count.')
        if any(label != -100 for token, label in zip(ids, labels) if token == self.template.image_token_id):
            raise ValueError('Image placeholders unexpectedly contribute to loss.')
        text_tokens = len(ids) - image_count
        return {
            'tokens': text_tokens + self.images.image_tokens,
            'text_tokens': text_tokens,
            'image_tokens': self.images.image_tokens,
            'loss_tokens': sum(label != -100 for label in labels),
            'images': image_count,
        }


def summarize_tokens(rows):
    result = {
        key: sum(row[key] for row in rows)
        for key in ('tokens', 'text_tokens', 'image_tokens', 'loss_tokens', 'images')
    }
    lengths = sorted(row['tokens'] for row in rows)
    result.update(rows=len(rows), min_tokens=min(lengths, default=0), max_tokens=max(lengths, default=0))
    result['mean_tokens'] = result['tokens'] / len(rows) if rows else 0
    result['percentiles'] = {
        str(p): lengths[math.ceil(len(lengths) * p / 100) - 1] if lengths else 0
        for p in (50, 90, 95, 99)
    }
    return result


_token_counter = None


def init_token_counter(model, minimum, maximum):
    global _token_counter
    _token_counter = TokenCounter(model, minimum, maximum)


def count_token_shard(job):
    path, split, stats_dir, identity = job
    info = path.stat()
    identity = dict(identity, path=str(path), bytes=info.st_size, mtime_ns=info.st_mtime_ns)
    stem = split + '-' + path.stem + f"-{identity['first_line']:06d}"
    report_path = stats_dir / (stem + '.json')
    rows_path = stats_dir / (stem + '.jsonl')
    if not identity.pop('force', False) and report_path.exists() and rows_path.exists():
        report = json.loads(report_path.read_text())
        if report['identity'] == identity and report['rows_bytes'] == rows_path.stat().st_size:
            print('Token statistics cached:', path, flush=True)
            return report
    rows, errors = [], 0
    temporary = rows_path.with_suffix('.jsonl.part')
    before_sizes = _token_counter.images.image_sizes.copy()
    with path.open('rb') as handle, temporary.open('w', buffering=1) as writer:
        handle.seek(identity['start_offset'])
        line = identity['first_line'] - 1
        while handle.tell() < identity['end_offset']:
            raw = handle.readline()
            line += 1
            if not raw.strip():
                continue
            record = json.loads(raw)
            result = {'id': record.get('id'), 'source_line': record.get('source_line'), 'line': line, 'split': split}
            try:
                result.update(_token_counter.count(record))
                result['eligible'] = result['tokens'] <= identity['max_length'] and result['loss_tokens'] > 0
                rows.append(result)
            except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
                result['error'] = type(exc).__name__ + ': ' + str(exc)
                errors += 1
            writer.write(dump(result) + '\n')
            if line % 1000 == 0:
                print(dump({'token_shard': path.name, 'rows': line, 'errors': errors}), flush=True)
    current = path.stat()
    if (current.st_size, current.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
        raise ValueError(f'Dataset changed during token counting: {path}')
    os.replace(temporary, rows_path)
    report = {
        'identity': identity,
        'rows_path': str(rows_path),
        'rows_bytes': rows_path.stat().st_size,
        'all': summarize_tokens(rows),
        'eligible': summarize_tokens([r for r in rows if r['eligible']]),
        'overlength': summarize_tokens([r for r in rows if r['tokens'] > identity['max_length']]),
        'errors': errors,
        'image_sizes': dict(_token_counter.images.image_sizes - before_sizes),
    }
    atomic_json(report_path, report)
    print('Token statistics complete:', path, flush=True)
    return report


def token_jobs(paths, stats_dir, identity, force):
    """Split work at row boundaries so a large shard can use multiple CPU workers."""
    jobs = []
    for path, split in paths:
        with path.open('rb') as handle:
            start, first_line, line = 0, 1, 0
            while handle.readline():
                line += 1
                if line % 1000 == 0:
                    end = handle.tell()
                    job_identity = dict(
                        identity, force=force, first_line=first_line, start_offset=start, end_offset=end)
                    jobs.append((path, split, stats_dir, job_identity))
                    start, first_line = end, line + 1
            if handle.tell() > start:
                job_identity = dict(
                    identity, force=force, first_line=first_line, start_offset=start, end_offset=handle.tell())
                jobs.append((path, split, stats_dir, job_identity))
    return jobs


def token_statistics(output, model, max_length=76800, workers=1, minimum=4, maximum=13312, data_dir=None, force=False):
    """Audit existing shards; store per-episode sidecars without rewriting training data."""
    output, model = output.resolve(), model.resolve()
    if max_length < 1 or workers < 1 or not 4 <= minimum <= maximum:
        raise ValueError('Expected positive max_length/workers and 4 <= minimum <= maximum.')
    if not model.is_dir():
        raise ValueError('Token statistics require a local checkpoint directory for --model.')
    stats_dir = output / 'token_stats'
    stats_dir.mkdir(parents=True, exist_ok=True)
    paths = [(p, data_dir.parent.name) for p in sorted(data_dir.resolve().glob('*.jsonl'))] if data_dir else [
        (p, split) for split in ('train', 'val') for p in sorted((output / split / 'data').glob('*.jsonl'))
    ]
    if not paths:
        raise ValueError('No converted JSONL shards found.')
    # Model/tokenizer and local template changes invalidate previously completed audits.
    repo = Path(__file__).resolve().parents[3]
    dependencies = [p for p in model.iterdir() if p.suffix in {'.json', '.py', '.jinja'}]
    for directory in ('template', 'agent_template', 'loss_scale'):
        dependencies.extend((repo / 'swift' / directory).rglob('*.py'))
    dependencies.extend((repo / 'swift/loss_scale/config').glob('*.json'))
    dependencies.append(Path(__file__))
    identity = {
        'version': 1,
        'model': str(model),
        'max_length': max_length,
        'min_num_patches': minimum,
        'max_num_patches': maximum,
        'dependencies': {
            str(p): [p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(dependencies)
        },
    }
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    with (stats_dir / '.stats.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = token_jobs(paths, stats_dir, identity, force)
        if workers == 1:
            init_token_counter(model, minimum, maximum)
            reports = [count_token_shard(job) for job in jobs]
        else:
            with ProcessPoolExecutor(
                    max_workers=min(workers, len(jobs)),
                    mp_context=multiprocessing.get_context('spawn'),
                    initializer=init_token_counter,
                    initargs=(model, minimum, maximum)) as pool:
                reports = list(pool.map(count_token_shard, jobs))
        splits = {}
        for split in sorted({s for _, s in paths}):
            rows = []
            for report in reports:
                if report['identity']['path'] in {str(p) for p, s in paths if s == split}:
                    with Path(report['rows_path']).open() as handle:
                        rows.extend(json.loads(raw) for raw in handle)
            valid = [r for r in rows if 'error' not in r]
            splits[split] = {
                'source_rows': len(rows),
                'all': summarize_tokens(valid),
                'eligible': summarize_tokens([r for r in valid if r['eligible']]),
                'overlength': summarize_tokens([r for r in valid if r['tokens'] > max_length]),
                'errors': len(rows) - len(valid),
            }
        report = {
            'identity': identity,
            'method': 'SWIFT training template; real image headers and checkpoint grids; no pixel decoding',
            'text_tokens_include': 'system/tools, role delimiters, thinking prefixes, EOS and vision delimiters',
            'loss_tokens': 'labels != -100; default+ignore_empty_think+ignore_think_prefix; preserve_thinking=true',
            'media_validation': 'Headers only; pixel decodability is not checked. Packing/padding tokens excluded.',
            'splits': splits,
            'shards': reports,
        }
        atomic_json(stats_dir / 'summary.json', report)
    print(dump({'token_statistics': str(stats_dir / 'summary.json'), 'splits': splits}), flush=True)
    return report


def convert(source, output, rows_per_shard=1000, limit=0, check_media=False, manifest_path=None):
    source, output = source.resolve(), output.resolve()
    if rows_per_shard < 1 or limit < 0:
        raise ValueError('rows_per_shard must be positive; limit must be nonnegative.')
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.conversion.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for directory in ('train/data', 'val/data', 'rejected', 'state'):
            (output / directory).mkdir(parents=True, exist_ok=True)
        info = source.stat()
        identity = {
            'source': str(source),
            'size': info.st_size,
            'mtime_ns': info.st_mtime_ns,
            'format_version': FORMAT_VERSION,
            'rows_per_shard': rows_per_shard,
            'limit': limit,
            'check_media': check_media,
        }
        identity_path = output / 'state/identity.json'
        if identity_path.exists():
            if json.loads(identity_path.read_text()) != identity:
                raise ValueError('Input/options changed. Use a new output directory.')
        else:
            if any((output / 'state').glob('chunk-*.json')):
                raise ValueError('Chunk states exist without an identity file.')
            atomic_json(identity_path, identity)
        totals = collections.Counter({'source_rows': 0, 'train': 0, 'val': 0, 'rejected': 0})
        files, seen = [], set()
        offset = line = chunk = 0
        for state_path in sorted((output / 'state').glob('chunk-*.json')):
            state = json.loads(state_path.read_text())
            if state['chunk'] != chunk or state['start_offset'] != offset:
                raise ValueError(f'Noncontiguous resume state: {state_path}')
            for item in state['files']:
                path = Path(item['path'])
                if not path.is_file() or path.stat().st_size != item['bytes']:
                    raise ValueError(f'Completed output is missing or changed: {path}')
            totals.update(state['stats'])
            files.extend(state['files'])
            seen.update(state['ids'])
            offset, line = state['end_offset'], state['end_line']
            chunk += 1
        with source.open('rb') as handle:
            handle.seek(offset)
            while offset < info.st_size and (not limit or line < limit):
                start = offset
                stats = collections.Counter()
                ids, writers, counts, hashes, paths = [], {}, collections.Counter(), {}, {}
                for split in ('train', 'val', 'rejected'):
                    directory = output / (split + '/data' if split != 'rejected' else split)
                    path = directory / f'part-{chunk:06d}.jsonl'
                    paths[split] = path
                    writers[split] = path.with_suffix('.jsonl.part').open('wb')
                    hashes[split] = hashlib.sha256()
                try:
                    for _ in range(rows_per_shard):
                        if limit and line >= limit:
                            break
                        byte_offset = handle.tell()
                        raw = handle.readline()
                        if not raw:
                            break
                        line += 1
                        if not raw.strip():
                            continue
                        stats['source_rows'] += 1
                        try:
                            record = json.loads(raw)
                            if not isinstance(record, dict):
                                raise ValueError('Expected a JSON object for an episode.')
                            if record.get('id') in seen:
                                raise ValueError('Duplicate source episode id.')
                            row, row_stats = normalize_record(record, source, line, byte_offset, len(raw), check_media)
                            split = record['split']
                            seen.add(row['id'])
                            ids.append(row['id'])
                            stats.update(row_stats)
                            stats[split] += 1
                        except (ValueError, TypeError, KeyError) as exc:
                            split = 'rejected'
                            row = {
                                'source_file': str(source),
                                'source_line': line,
                                'source_byte_offset': byte_offset,
                                'error': str(exc),
                                'raw_record': raw.decode('utf-8')
                            }
                            stats['rejected'] += 1
                        data = (dump(row) + '\n').encode('utf-8')
                        writers[split].write(data)
                        hashes[split].update(data)
                        counts[split] += 1
                finally:
                    for writer in writers.values():
                        writer.close()
                completed = []
                for split, path in paths.items():
                    temporary = path.with_suffix('.jsonl.part')
                    if counts[split]:
                        os.replace(temporary, path)
                        completed.append({
                            'path': str(path),
                            'split': split,
                            'rows': counts[split],
                            'bytes': path.stat().st_size,
                            'sha256': hashes[split].hexdigest()
                        })
                    else:
                        temporary.unlink()
                offset = handle.tell()
                state = {
                    'chunk': chunk,
                    'start_offset': start,
                    'end_offset': offset,
                    'end_line': line,
                    'stats': dict(stats),
                    'ids': ids,
                    'files': completed
                }
                atomic_json(output / 'state' / f'chunk-{chunk:06d}.json', state)
                totals.update(stats)
                files.extend(completed)
                chunk += 1
                print(
                    dump({
                        'source_line': line,
                        'source_bytes': offset,
                        'total_bytes': info.st_size,
                        'stats': dict(totals)
                    }),
                    flush=True)
        current = source.stat()
        if current.st_size != info.st_size or current.st_mtime_ns != info.st_mtime_ns:
            raise ValueError('Source changed during conversion; no new manifest published.')
        if not totals['train']:
            raise ValueError('No train episodes. Inspect rejected output.')
        manifest = {
            'format': 'swift-standard',
            'media': 'absolute-path-references',
            'datasets': [str(output / 'train/data')],
            'weights': [1.0],
            'validation_datasets': [str(output / 'val/data')] if totals['val'] else [],
            'pilot': bool(limit),
            'source': identity,
            'stats': dict(totals),
            'shards': files,
            'eligibility': {
                'media_paths_checked': check_media,
                'token_lengths_checked': False,
                'overlength_policy': 'Retained here; training template rejects overlength media episodes.'
            },
        }
        atomic_json(output / 'manifest.json', manifest)
        if manifest_path is not None:
            manifest_path = manifest_path.resolve()
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(manifest_path, manifest)
        print('Manifest:', output / 'manifest.json', flush=True)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='Original RoboCasa messages.jsonl; required for conversion.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, help='Also publish the manifest at this path after conversion.')
    parser.add_argument('--rows-per-shard', type=int, default=10000)
    parser.add_argument('--limit', type=int, default=0, help='Pilot only; use a separate output directory.')
    parser.add_argument('--check-media', action='store_true', help='Record missing image paths, retaining each row.')
    parser.add_argument('--stats-only', action='store_true', help='Audit existing converted shards without conversion.')
    parser.add_argument('--data-dir', type=Path, help='Audit only this directory of converted JSONL shards.')
    parser.add_argument('--model', type=Path, help='Local ZDTaichu5.1 checkpoint; enables token statistics.')
    parser.add_argument(
        '--max-length', type=int, default=76800, help='Training eligibility threshold, without truncation.')
    parser.add_argument(
        '--workers', type=int, default=1, help='Parallel token-counting processes; work chunks are 1000 rows.')
    parser.add_argument(
        '--force-stats', action='store_true', help='Recount cached shards, e.g. after media replacement.')
    parser.add_argument('--min-num-patches', type=int, default=int(os.getenv('ZDTAICHU_MIN_NUM_PATCHES', '4')))
    parser.add_argument('--max-num-patches', type=int, default=int(os.getenv('ZDTAICHU_MAX_NUM_PATCHES', '13312')))
    args = parser.parse_args()
    if args.stats_only:
        if args.model is None:
            parser.error('--stats-only requires --model.')
    elif args.input is None:
        parser.error('Conversion requires --input.')
    else:
        convert(args.input, args.output, args.rows_per_shard, args.limit, args.check_media, args.manifest)
    if args.data_dir and args.model is None:
        parser.error('--data-dir requires --model.')
    if args.model:
        report = token_statistics(args.output, args.model, args.max_length, args.workers, args.min_num_patches,
                                  args.max_num_patches, args.data_dir, args.force_stats)
        if any(split['errors'] for split in report['splits'].values()):
            raise SystemExit('Token counting errors found; inspect token_stats/*.jsonl.')


if __name__ == '__main__':
    main()
