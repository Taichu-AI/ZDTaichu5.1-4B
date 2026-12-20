#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=train_config.sh
CONFIG_FILE="${CONFIG_FILE:-$SCRIPT_DIR/train_config.sh}"
source "$CONFIG_FILE"
# Keep the auto cap consistent with an explicit CLI epoch override too.
previous_argument=''
for argument in "$@"; do
    if [[ "$previous_argument" == --num_train_epochs ]]; then
        NUM_TRAIN_EPOCHS="$argument"
    elif [[ "$argument" == --num_train_epochs=* ]]; then
        NUM_TRAIN_EPOCHS="${argument#*=}"
    fi
    previous_argument="$argument"
done
if [[ "$previous_argument" == --num_train_epochs ]]; then
    echo 'ERROR: --num_train_epochs requires a positive integer.' >&2
    exit 1
fi
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
for name in NNODES NPROC_PER_NODE TP PP CP MICRO_BATCH_SIZE GLOBAL_BATCH_SIZE SEQ_LENGTH NUM_TRAIN_EPOCHS SAVE_STEPS MASTER_PORT; do
    if [[ ! "${!name}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: $name must be a positive integer." >&2
        exit 1
    fi
done
if ((MASTER_PORT > 65535)); then
    echo 'ERROR: MASTER_PORT must be in [1, 65535].' >&2
    exit 1
fi
if [[ ! "$NODE_RANK" =~ ^(0|[1-9][0-9]*)$ ]] || ((NODE_RANK >= NNODES)); then
    echo 'ERROR: NODE_RANK must be in [0, NNODES).' >&2
    exit 1
fi
world_size=$((NNODES * NPROC_PER_NODE))
parallel_size=$((TP * PP * CP))
if ((parallel_size < 1 || world_size % parallel_size != 0)); then
    echo 'TP*PP*CP must be positive and divide NNODES*NPROC_PER_NODE.' >&2
    exit 1
fi
dp=$((world_size / parallel_size))
if ((GLOBAL_BATCH_SIZE % (dp * MICRO_BATCH_SIZE) != 0)); then
    echo 'GLOBAL_BATCH_SIZE must be divisible by DP*MICRO_BATCH_SIZE.' >&2
    exit 1
fi
args=(
    --model "$MODEL" --model_type zdtaichu5_1 --template zdtaichu5_1
    --bridge_backend mcore-bridge --tuner_type full --torch_dtype bfloat16
    --tensor_model_parallel_size "$TP" --pipeline_model_parallel_size "$PP" --context_parallel_size "$CP"
    --cp_partition_mode zigzag --sequence_parallel true
    --micro_batch_size "$MICRO_BATCH_SIZE" --global_batch_size "$GLOBAL_BATCH_SIZE"
    --num_train_epochs "$NUM_TRAIN_EPOCHS" --max_length "$SEQ_LENGTH" --packing_length "$SEQ_LENGTH"
    --packing true --padding_free true --streaming true --split_dataset_ratio 0
    --dataset_num_proc 16   
    --dataloader_prefetch_factor 16
    --stopping_strategy all_exhausted --shuffle_buffer_size 1000 --dataloader_num_workers 8
    --sft_loss_normalization sample --calculate_per_token_loss false
    --loss_scale default+ignore_empty_think+ignore_think_prefix --preserve_thinking true
    --freeze_llm false --freeze_vit false --freeze_aligner false --vit_gradient_checkpointing true
    --recompute_granularity full --recompute_method uniform --recompute_num_layers 1
    --mtp_num_layers 0 --cross_entropy_loss_fusion true --cross_entropy_fusion_impl te
    --gradient_accumulation_fusion false
    --lr 2e-5 --min_lr 5e-6 --lr_warmup_iters 300 --lr_decay_style cosine
    --weight_decay 0.033 --adam_beta1 0.9 --adam_beta2 0.95 --adam_eps 1e-5 --clip_grad 1
    --output_dir "$OUTPUT_DIR" --add_version false --save_steps "$SAVE_STEPS" --eval_iters 0
    --finetune "$FINETUNE" --save_safetensors true --logging_steps 1
)
if [[ -n "$MCORE_MODEL" ]]; then
    args+=(--mcore_model "$MCORE_MODEL")
fi
export DATA_MANIFEST SEQ_LENGTH MODEL TP CP NUM_TRAIN_EPOCHS GLOBAL_BATCH_SIZE
mapfile -d '' -t dataset_args < <(python - <<'PY'
import importlib.metadata
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from packaging.version import Version

try:
    bridge_version = importlib.metadata.version('mcore-bridge')
except importlib.metadata.PackageNotFoundError:
    bridge_version = None
if (importlib.util.find_spec('mcore_bridge') is None or bridge_version is None
        or Version(bridge_version) < Version('1.6.5')):
    raise SystemExit(
        f'Python environment {sys.executable} requires mcore-bridge>=1.6.5 '
        f'(installed: {bridge_version or "missing"}). Install with:\n'
        f'{sys.executable} -m pip install "mcore-bridge>=1.6.5"')

path = Path(os.environ['DATA_MANIFEST'])
if not path.is_file():
    raise SystemExit(f'Missing {path}. Run prepare_data.py first.')
manifest = json.loads(path.read_text())
if manifest.get('format') != 'swift-standard' or not manifest['datasets']:
    raise SystemExit('Expected a nonempty swift-standard manifest.')
if len(manifest['datasets']) != len(manifest['weights']):
    raise SystemExit('Dataset and weight counts differ.')
config = json.loads((Path(os.environ['MODEL']) / 'config.json').read_text())
if config.get('model_type') != 'zdtaichu5_1':
    raise SystemExit('MODEL must be a ZDTaichu5.1 HF export.')
if int(os.environ['SEQ_LENGTH']) > config['llm_config']['max_position_embeddings']:
    raise SystemExit('Requested length exceeds the checkpoint position limit.')
head_shards = int(os.environ['TP']) * int(os.environ['CP'])
if any(config['llm_config'][key] % head_shards for key in ('linear_num_key_heads', 'linear_num_value_heads')):
    raise SystemExit('TP*CP must divide the GDN key and value head counts.')
values = ['--dataset', *manifest['datasets'], '--interleave_prob', *map(str, manifest['weights'])]


def count_rows(dataset):
    path = Path(dataset)
    files = sorted(path.rglob('*.jsonl')) if path.is_dir() else [path]
    if not files or any(not p.is_file() or p.suffix != '.jsonl' for p in files):
        raise SystemExit(f'Cannot determine finite JSONL row count for epoch training: {path}')
    count = 0
    for file in files:
        with file.open('rb') as handle:
            count += sum(bool(line.strip()) for line in handle)
    return count


if len(manifest['datasets']) == 1 and manifest.get('stats', {}).get('train') is not None:
    source_rows = int(manifest['stats']['train'])
    epoch_rows = source_rows
else:
    if len(manifest.get('sources', [])) == len(manifest['datasets']):
        counts = [sum(shard['stats']['accepted'] for shard in source['shards']) for source in manifest['sources']]
    else:
        counts = [count_rows(dataset) for dataset in manifest['datasets']]
    source_rows = sum(counts)
    if len(counts) == 1:
        epoch_rows = source_rows
    else:
        # all_exhausted interleaving may repeat smaller sources. Its epoch
        # length is random; leave generous headroom above expected draws.
        weights = [float(w) for w in manifest['weights']]
        if any(w <= 0 or not math.isfinite(w) for w in weights):
            raise SystemExit('Expected finite positive dataset weights.')
        epoch_rows = math.ceil(10 * max(n * sum(weights) / w for n, w in zip(counts, weights)))
if source_rows < 1:
    raise SystemExit('No training rows found for epoch training.')
epochs = int(os.environ['NUM_TRAIN_EPOCHS'])
batch = int(os.environ['GLOBAL_BATCH_SIZE'])
# Each intact episode produces at most one pack; filtering/packing only
# decrease the single-source count. Allow epoch-boundary rounding/extra step.
# Keep the cap beyond the existing 300-step warmup even for a tiny pilot.
train_iters = max((epoch_rows * epochs + batch - 1) // batch + epochs + 1, 301)
values += ['--train_iters', str(train_iters)]
print(f'Streaming epoch training: epochs={epochs}, source_rows={source_rows}, '
      f'auto_train_iters={train_iters} (safety cap; packed epoch length is unknown).', file=sys.stderr)
for value in values:
    sys.stdout.buffer.write(value.encode() + b'\0')
PY
)
# Process-substitution failures do not propagate through mapfile.
if ((${#dataset_args[@]} == 0)); then
    exit 1
fi
args+=("${dataset_args[@]}")
if [[ "${1:-}" == '--dry-run' ]]; then
    printf 'NNODES=%s NODE_RANK=%s NPROC_PER_NODE=%s MASTER_ADDR=%s MASTER_PORT=%s\n' \
        "$NNODES" "$NODE_RANK" "$NPROC_PER_NODE" "$MASTER_ADDR" "$MASTER_PORT"
    printf 'DP=%s accumulation=%s\n' "$dp" "$((GLOBAL_BATCH_SIZE / (dp * MICRO_BATCH_SIZE)))"
    printf '%q ' megatron sft "${args[@]}"
    printf '\n'
    exit 0
fi
exec megatron sft "${args[@]}" "$@"
