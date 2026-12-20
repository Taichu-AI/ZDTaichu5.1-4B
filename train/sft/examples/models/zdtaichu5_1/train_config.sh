#!/usr/bin/env bash
# Shared configuration for train_control.sh and per-node run_train.sh.
# /path/to paths, node-a/node-b, trainer and eth0 are deployment placeholders.
# Like the Bridge controller, SSH logs in as root and switches to SSH_USER.
CONFIG_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NODES="${NODES:-node-a node-b}"
SSH_USER="${SSH_USER:-trainer}"
STOP_TIMEOUT="${STOP_TIMEOUT:-10}"
WORKDIR="${WORKDIR:-$CONFIG_DIR}"
LOG_DIR="${LOG_DIR:-}"
# VENV_PATH takes priority; an empty CONDA_ENV keeps the remote login environment.
VENV_PATH="${VENV_PATH:-}"
CONDA_ENV="${CONDA_ENV-ms_swift}"
CONDA_SH="${CONDA_SH:-/path/to/miniforge3/etc/profile.d/conda.sh}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
MODEL="${MODEL:-/path/to/models/taichu5_1_sft}"
DATA_MANIFEST="${DATA_MANIFEST:-/path/to/swift_data/manifest.json}"
SEQ_LENGTH="${SEQ_LENGTH:-131072}"
TP="${TP:-2}"
PP="${PP:-1}"
CP="${CP:-1}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-16}"
# Streaming epochs stop on iterator exhaustion; the launcher derives the backend's safety step cap.
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-2}"
SAVE_STEPS="${SAVE_STEPS:-100}"
OUTPUT_DIR="${OUTPUT_DIR:-$CONFIG_DIR/output/seq${SEQ_LENGTH}_tp${TP}_pp${PP}_cp${CP}}"
# Set MCORE_MODEL to a SWIFT MCore checkpoint to load it. FINETUNE=false resumes its training state.
MCORE_MODEL="${MCORE_MODEL:-}"
FINETUNE="${FINETUNE:-true}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
# Empty selects NODES[0] in train_control.sh, or loopback in run_train.sh.
export MASTER_PORT="${MASTER_PORT:-9913}"
export USE_MCORE_GDN=1
export ZDTAICHU_MIN_NUM_PATCHES="${ZDTAICHU_MIN_NUM_PATCHES:-4}"
export ZDTAICHU_MAX_NUM_PATCHES="${ZDTAICHU_MAX_NUM_PATCHES:-13312}"
export ZDTAICHU_VIDEO_FPS="${ZDTAICHU_VIDEO_FPS:-2.0}"
export ZDTAICHU_VIDEO_MAXLEN="${ZDTAICHU_VIDEO_MAXLEN:-256}"
export ZDTAICHU_VIDEO_TARGET_NUM_PATCHES="${ZDTAICHU_VIDEO_TARGET_NUM_PATCHES:-1024}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
