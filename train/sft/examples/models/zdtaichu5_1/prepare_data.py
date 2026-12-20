# Copyright (c) ModelScope Contributors. All rights reserved.
"""Stream reference-path Energon shards or JSONL into standard SWIFT messages.

Each input shard is an atomic, resumable unit. Media are referenced, never copied
or re-encoded. Rows that cannot be normalized are retained in rejected JSONL.
"""
import argparse
import copy
import fcntl
import hashlib
import json
import os
import re
import tarfile
import yaml
from pathlib import Path


def normalize(record, source, key, base_dir):
    if record.get('audios'):
        raise ValueError('ZDTaichu5.1 does not support audio inputs.')
    result = {}
    messages = copy.deepcopy(record['messages'])
    if not messages:
        raise ValueError('Empty conversation.')
    if record.get('system') and messages[0]['role'] != 'system':
        messages.insert(0, {'role': 'system', 'content': record['system']})
    for kind in ('images', 'videos'):
        paths = []
        for item in record.get(kind) or []:
            value = item if isinstance(item, str) else item['path']
            if not isinstance(value, str):
                raise ValueError(f'{kind} requires path references.')
            if not value.startswith(('http://', 'https://', 'data:')):
                path = Path(value)
                value = str(path if path.is_absolute() else (base_dir / path).resolve())
            paths.append(value)
        if paths:
            result[kind] = paths
    normalized = []
    for message in messages:
        role = {'observation': 'tool_response', 'function': 'tool_call'}.get(message['role'], message['role'])
        if role not in {'system', 'user', 'assistant', 'tool', 'tool_response', 'tool_call'}:
            raise ValueError(f'Unsupported role: {role}')
        content = message.get('content')
        if not isinstance(content, str):
            raise ValueError('Expected string content; normalize structured source messages first.')
        for kind, tag in (('images', 'image'), ('videos', 'video')):
            if result.get(kind):
                content = content.replace(f'<|{tag}|>', f'<{tag}>')
        if role == 'assistant':
            if content.endswith('<|FINISH_REASON_LENGTH|>'):
                raise ValueError('Length-truncated source response requires an explicit EOS mask; retained for review.')
            reasoning = message.get('reasoning_content')
            if isinstance(reasoning, str) and reasoning.strip() and '</think>' not in content:
                content = '<think>\n' + reasoning.strip() + '\n</think>\n\n' + content
            elif '</think>' in content and not content.startswith('<think>'):
                # Bridge Template_Think_v2 supplied the opening tag outside assistant content.
                content = '<think>\n' + content.lstrip('\n')
            if content.startswith('<think>') and '</think>' not in content:
                raise ValueError('Unclosed thinking block in source response.')
        turn = {'role': role, 'content': content}
        if 'loss' in message or 'train' in message:
            value = message.get('loss', message.get('train'))
            if value not in (True, False, 0, 1):
                raise ValueError('Expected binary loss/train flag.')
            if 'loss' in message and 'train' in message and bool(message['loss']) != bool(message['train']):
                raise ValueError('Conflicting loss and train flags.')
            turn['loss'] = bool(value)
        for name in ('loss_scale', 'tool_calls', 'tool_call_id', 'name'):
            if name in message:
                turn[name] = message[name]
        normalized.append(turn)
    for kind, tag in (('images', 'image'), ('videos', 'video')):
        token_count = sum(m['content'].count(f'<|{tag}_pad|>') for m in normalized)
        if not result.get(kind) and token_count:
            raise ValueError(f'{tag} placeholders have no pixel inputs (tokens={token_count}).')
        if result.get(kind):
            count = sum(m['content'].count(f'<{tag}>') for m in normalized)
            if count != len(result[kind]):
                raise ValueError(f'{tag} placeholders ({count}) != media ({len(result[kind])}).')
    result.update(messages=normalized, source_id=str(record.get('id', key)), source_dataset=source, source_key=key)
    for name in ('tools', 'objects'):
        if name in record:
            result[name] = record[name]
    if 'tools' in result and not isinstance(result['tools'], str):
        result['tools'] = json.dumps(result['tools'], ensure_ascii=False)
    return result


def read_tar(path):
    current_key, parts = None, {}
    fields = {
        'messages.json': 'messages',
        'images.json': 'images',
        'videos.json': 'videos',
        'tools.json': 'tools',
        'system.json': 'system',
        'metadata.json': 'source_metadata'
    }
    with tarfile.open(path, 'r|*') as archive:
        for member in archive:
            if not member.isfile():
                continue
            matched = next((suffix for suffix in fields if member.name.endswith('.' + suffix)), None)
            if matched is None:
                continue
            key = member.name[:-len(matched) - 1]
            if current_key is not None and key != current_key:
                yield current_key, parts
                parts = {}
            current_key = key
            parts[fields[matched]] = json.load(archive.extractfile(member))
        if current_key is not None:
            yield current_key, parts


def read_jsonl(path):
    with path.open(encoding='utf-8') as handle:
        for index, line in enumerate(handle, 1):
            if line.strip():
                yield f'{path.name}:{index}', json.loads(line)


def expand_range(pattern):
    match = re.search(r'\{(\d+)\.\.(\d+)\}', pattern)
    if match is None:
        return [pattern]
    start, end = match.groups()
    return [
        value for i in range(int(start),
                             int(end) + 1)
        for value in expand_range(pattern[:match.start()] + str(i).zfill(len(start)) + pattern[match.end():])
    ]


def train_shards(directory):
    split = directory / '.nv-meta/split.yaml'
    if not split.is_file():
        raise FileNotFoundError(f'Missing Energon train split: {split}')
    patterns = yaml.safe_load(split.read_text())['split_parts']['train']
    shards = [directory / value for pattern in patterns for value in expand_range(pattern)]
    if len(set(shards)) != len(shards):
        raise ValueError(f'Duplicate train shards in {split}')
    return shards


def convert_shard(path, output, source, limit=0, check_media=False):
    digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]
    for name in ('data', 'rejected', 'state'):
        (output / name).mkdir(exist_ok=True)
    target = output / 'data' / f'{path.stem}-{digest}.jsonl'
    rejected = output / 'rejected' / target.name
    state_path = output / 'state' / (target.stem + '.json')
    identity = {
        'input': str(path.resolve()),
        'size': path.stat().st_size,
        'mtime_ns': path.stat().st_mtime_ns,
        'limit': limit,
        'check_media': check_media,
        'format_version': 3
    }
    if state_path.is_file():
        state = json.loads(state_path.read_text())
        if state['identity'] != identity:
            raise ValueError(f'Input/options changed since conversion: {state_path}')
        if target.is_file() and rejected.is_file():
            return state
    stats = {'rows': 0, 'accepted': 0, 'rejected': 0, 'media_issues': 0}
    iterator = read_jsonl(path) if path.suffix == '.jsonl' else read_tar(path)
    with target.with_suffix('.jsonl.part').open('w', encoding='utf-8') as good, \
            rejected.with_suffix('.jsonl.part').open('w', encoding='utf-8') as bad:
        for key, record in iterator:
            stats['rows'] += 1
            try:
                row = normalize(record, source, key, path.parent)
                if check_media:
                    missing = [
                        p for kind in ('images', 'videos') for p in row.get(kind, [])
                        if not p.startswith(('http://', 'https://', 'data:')) and not Path(p).is_file()
                    ]
                    if missing:
                        # Keep the source row; training eligibility is reported separately.
                        row['media_issues'] = missing
                        stats['media_issues'] += 1
                good.write(json.dumps(row, ensure_ascii=False) + '\n')
                stats['accepted'] += 1
            except (KeyError, TypeError, ValueError) as exc:
                bad.write(
                    json.dumps({
                        'source_key': key,
                        'error': str(exc),
                        'record': record
                    }, ensure_ascii=False) + '\n')
                stats['rejected'] += 1
            if limit and stats['rows'] >= limit:
                break
    os.replace(target.with_suffix('.jsonl.part'), target)
    os.replace(rejected.with_suffix('.jsonl.part'), rejected)
    state = {'identity': identity, 'dataset': str(target.resolve()), 'stats': stats}
    temp_state = state_path.with_suffix('.json.part')
    temp_state.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
    os.replace(temp_state, state_path)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--mixture', type=Path, help='Existing Energon MetadatasetV2 YAML.')
    inputs.add_argument('--jsonl', type=Path, nargs='+', help='Original standard or Bridge-style JSONL.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit-per-shard', type=int, default=0, help='Pilot only; zero converts all rows.')
    parser.add_argument('--max-shards-per-source', type=int, default=0)
    parser.add_argument('--check-media', action='store_true')
    args = parser.parse_args()
    if args.limit_per_shard < 0 or args.max_shards_per_source < 0:
        parser.error('Pilot limits must be nonnegative.')
    args.output.mkdir(parents=True, exist_ok=True)
    conversion_lock = (args.output / '.conversion.lock').open('a')
    try:
        fcntl.flock(conversion_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another converter is using this output directory.')
    if args.mixture:
        sources = yaml.safe_load(args.mixture.read_text())['splits']['train']['blend']
    else:
        sources = [{'path': str(p.resolve()), 'weight': 1} for p in args.jsonl]
    manifest = {
        'format': 'swift-standard',
        'media': 'absolute-path-references',
        'datasets': [],
        'weights': [],
        'pilot': bool(args.limit_per_shard or args.max_shards_per_source),
        'sources': []
    }
    total_weight = sum(float(s['weight']) for s in sources)
    if total_weight <= 0 or any(float(s['weight']) <= 0 for s in sources):
        raise ValueError('Mixture weights must be positive.')
    for index, source in enumerate(sources):
        path = Path(source['path'])
        if args.mixture and not path.is_absolute():
            path = args.mixture.resolve().parent / path
        path = path.resolve()
        name = f'{index:02d}-{path.name}'
        directory = args.output / name
        directory.mkdir(exist_ok=True)
        shards = [path] if path.is_file() else train_shards(path)
        if args.max_shards_per_source:
            shards = shards[:args.max_shards_per_source]
        states = [convert_shard(p, directory, str(path), args.limit_per_shard, args.check_media) for p in shards]
        expected_files = {Path(state['dataset']).resolve() for state in states}
        existing_files = {p.resolve() for p in (directory / 'data').glob('*.jsonl')}
        if existing_files != expected_files:
            raise ValueError(f'Train shard selection changed in {directory}; use a new output directory.')
        active = [s for s in states if s['stats']['accepted']]
        accepted = sum(s['stats']['accepted'] for s in active)
        if not accepted:
            raise ValueError(f'No usable rows in source {path}; inspect rejected JSONL.')
        # Each source is one local HF JSON dataset directory, preserving source-level blend weights.
        manifest['datasets'].append(str((directory / 'data').resolve()))
        manifest['weights'].append(float(source['weight']) / total_weight)
        manifest['sources'].append({'path': str(path), 'weight': source['weight'], 'shards': states})
        print(json.dumps({'source': str(path), 'accepted': accepted, 'shards': len(states)}, ensure_ascii=False))
    temporary = args.output / 'manifest.json.part'
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, args.output / 'manifest.json')


if __name__ == '__main__':
    main()
