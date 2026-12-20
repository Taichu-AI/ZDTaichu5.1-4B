# Copyright (c) ModelScope Contributors. All rights reserved.
"""Validate standard-data loading, real media decoding, token masks and CP padding on CPU."""
import argparse
import itertools
import json
from pathlib import Path

from swift.dataset import load_dataset
from swift.model import get_processor
from swift.template import get_template


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--samples-per-source', type=int, default=4)
    parser.add_argument('--max-length', type=int, default=76800)
    parser.add_argument('--cp-size', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.samples_per_source < 1 or args.cp_size < 1:
        parser.error('samples-per-source and cp-size must be positive.')
    manifest = json.loads(args.manifest.read_text())
    processor = get_processor(args.model, model_type='zdtaichu5_1')
    template = get_template(
        processor,
        template_type='zdtaichu5_1',
        padding_free=True,
        sequence_parallel_size=args.cp_size,
        max_length=args.max_length)
    template.set_mode('train')
    template.use_megatron = True
    report = {
        'validation': 'cpu-processor-and-collator',
        'model': args.model,
        'max_length': args.max_length,
        'cp_size': args.cp_size,
        'rows': []
    }
    report['processor'] = {
        'min_num_patches': processor.image_processor.min_num_patches,
        'max_num_patches': processor.image_processor.max_num_patches,
        'video_fps': processor.video_processor.video_fps,
        'video_maxlen': processor.video_processor.video_maxlen,
        'video_target_num_patches': processor.video_processor.video_target_num_patches,
    }
    for path in manifest['datasets']:
        dataset, _ = load_dataset([path], streaming=True, split_dataset_ratio=0, shuffle=False, strict=True)
        for index, row in enumerate(itertools.islice(dataset, args.samples_per_source)):
            result = {'dataset': path, 'row': index}
            try:
                encoded = template.encode(row, return_length=True)
                tokens = len(encoded['input_ids'])
                loss_tokens = sum(token >= 0 for token in encoded['labels'])
                if not loss_tokens:
                    raise ValueError('Sample has no trainable tokens.')
                batch = template.data_collator([encoded], padding_to=args.cp_size * 2)
                result.update(
                    tokens=tokens,
                    loss_tokens=loss_tokens,
                    images=len(batch.get('pixel_values', [])),
                    videos=len(batch.get('pixel_values_videos', [])))
            except (ValueError, RuntimeError, OSError) as exc:
                result['error'] = type(exc).__name__ + ': ' + str(exc)
            report['rows'].append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    report['errors'] = sum('error' in row for row in report['rows'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    raise SystemExit(int(report['errors'] > 0))


if __name__ == '__main__':
    main()
