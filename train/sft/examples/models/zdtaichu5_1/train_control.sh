#!/usr/bin/env bash
# SSH controller following the Bridge start/stop/status workflow.
set -Eeuo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CONFIG_FILE="${CONFIG_FILE:-$SCRIPT_DIR/train_config.sh}"
# shellcheck source=train_config.sh
source "$CONFIG_FILE"
CONTROL_SCRIPT="$SCRIPT_DIR/train_control.sh"
RUN_TRAIN="$SCRIPT_DIR/run_train.sh"
REPO_DIR=$(cd "$SCRIPT_DIR/../../.." && pwd)
STATE_DIR="$OUTPUT_DIR/.train_control"

# Freeze environment overrides as well as the source configuration for all nodes.
# NNODES/NODE_RANK/MASTER_ADDR come from __worker arguments instead.
CONFIG_VARS=(
    NODES SSH_USER STOP_TIMEOUT WORKDIR LOG_DIR VENV_PATH CONDA_ENV CONDA_SH
    MODEL DATA_MANIFEST SEQ_LENGTH TP PP CP MICRO_BATCH_SIZE GLOBAL_BATCH_SIZE NUM_TRAIN_EPOCHS SAVE_STEPS
    OUTPUT_DIR MCORE_MODEL FINETUNE NPROC_PER_NODE MASTER_PORT USE_MCORE_GDN
    CUDA_HOME TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR
    GLOO_SOCKET_IFNAME NCCL_SOCKET_IFNAME CUDA_DEVICE_MAX_CONNECTIONS PYTORCH_CUDA_ALLOC_CONF
    ZDTAICHU_MIN_NUM_PATCHES ZDTAICHU_MAX_NUM_PATCHES ZDTAICHU_VIDEO_FPS
    ZDTAICHU_VIDEO_MAXLEN ZDTAICHU_VIDEO_TARGET_NUM_PATCHES
)

usage() {
    echo "Usage: $0 [start [--dry-run]|stop|status]"
    echo "Configure nodes, SSH user, Python environment and training in $CONFIG_FILE"
}

load_nodes() {
    read -r -a NODE_ARR <<< "$NODES"
    ((${#NODE_ARR[@]})) || { echo 'ERROR: NODES must not be empty.' >&2; exit 1; }
    local node
    local -A seen=()
    for node in "${NODE_ARR[@]}"; do
        if [[ ! "$node" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ || -n "${seen[$node]:-}" ]]; then
            echo "ERROR: Invalid or duplicate node: $node" >&2
            exit 1
        fi
        seen[$node]=1
    done
    [[ "$STOP_TIMEOUT" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'ERROR: Invalid STOP_TIMEOUT.' >&2; exit 1; }
}

require_root() {
    [[ $(id -u) == 0 ]] || { echo 'ERROR: start/stop/status require root, as in the Bridge controller.' >&2; exit 1; }
}

activate_python_env() {
    set +u
    if [[ -n "$VENV_PATH" ]]; then
        source "$VENV_PATH/bin/activate"
    elif [[ -n "$CONDA_ENV" ]]; then
        source "$CONDA_SH"
        conda activate "$CONDA_ENV"
    fi
    set -u
    command -v python >/dev/null || {
        echo "ERROR: No python after environment activation (VENV_PATH=$VENV_PATH, CONDA_ENV=$CONDA_ENV)." >&2
        exit 1
    }
    export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
    local prefix="${VIRTUAL_ENV:-${CONDA_PREFIX:-}}"
    if [[ -n "$prefix" ]]; then
        export LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
    fi
    # Configure a CUDA toolkit compatible with the installed training dependencies.
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    export PATH="$CUDA_HOME/bin${prefix:+:$prefix/bin}:$PATH"
    export NCCL_LIB="$prefix/lib/python3.12/site-packages/nvidia/nccl/lib"
    export CUDNN_LIB="$prefix/lib/python3.12/site-packages/nvidia/cudnn/lib"
    export LD_LIBRARY_PATH="$NCCL_LIB:$CUDNN_LIB:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
    export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/triton}
    export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/torchinductor}
    export TZ=UTC-8
}

ssh_node() {
    local node=$1
    shift
    ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=no "root@$node" "$@"
}

user_command() {
    local inner
    printf -v inner '%q ' "$@"
    printf 'su - %q -s /bin/bash -c %q' "$SSH_USER" "$inner"
}

# Match the saved PID, process start time, session and job marker. Never pgrep
# the shared SWIFT sft.py entrypoint: it can belong to other training jobs.
worker_running() {
    local rank=$1 stat tail entry pgid
    local -a fields
    [[ -r "$STATE_DIR/rank${rank}.pid" ]] || return 1
    read -r WORKER_PID WORKER_STARTED WORKER_MARKER < "$STATE_DIR/rank${rank}.pid" || return 1
    [[ "$WORKER_PID" =~ ^[1-9][0-9]*$ ]] || return 1
    [[ -r "/proc/$WORKER_PID/stat" ]] || return 1
    stat=$(cat "/proc/$WORKER_PID/stat") || return 1
    tail=${stat##*) }
    read -r -a fields <<< "$tail"
    [[ "${fields[0]}" != Z && "${fields[19]}" == "$WORKER_STARTED" ]] || return 1
    pgid=$(ps -o pgid= -p "$WORKER_PID") || return 1
    [[ "${pgid// /}" == "$WORKER_PID" ]] || return 1
    while IFS= read -r -d '' entry; do
        [[ "$entry" == "ZDTAICHU_SWIFT_WORKER=$WORKER_MARKER" ]] && return 0
    done < "/proc/$WORKER_PID/environ"
    return 1
}

run_worker() {
    local mode=$1 rank=$2 nnodes=$3 master=$4 job_id=$5 log_dir=$6
    activate_python_env
    export NNODES="$nnodes" NODE_RANK="$rank" MASTER_ADDR="$master"
    export NPROC_PER_NODE MASTER_PORT GLOO_SOCKET_IFNAME NCCL_SOCKET_IFNAME
    command -v megatron >/dev/null || { echo 'ERROR: megatron CLI is missing in the configured environment.' >&2; exit 1; }
    cd "$WORKDIR"
    bash "$RUN_TRAIN" --dry-run
    if worker_running "$rank"; then
        echo "ERROR: rank=$rank is already running, pid=$WORKER_PID." >&2
        exit 1
    fi
    [[ "$mode" == check ]] && return 0
    mkdir -p "$STATE_DIR" "$log_dir"
    # Keep a per-rank lock for the launcher lifetime, including simultaneous starts.
    exec 9>"$STATE_DIR/rank${rank}.lock"
    flock -n 9 || { echo "ERROR: rank=$rank is already locked." >&2; exit 1; }
    local pgid stat tail
    local -a fields
    pgid=$(ps -o pgid= -p "$$")
    [[ "${pgid// /}" == "$$" ]] || { echo 'ERROR: __worker must be launched with setsid.' >&2; exit 1; }
    stat=$(cat "/proc/$$/stat")
    tail=${stat##*) }
    read -r -a fields <<< "$tail"
    printf '%s %s %s\n' "$$" "${fields[19]}" "$job_id:$rank" > "$STATE_DIR/rank${rank}.pid.tmp.$$"
    mv -- "$STATE_DIR/rank${rank}.pid.tmp.$$" "$STATE_DIR/rank${rank}.pid"
    echo "Node: $(hostname)  Rank: $rank/$nnodes  Master: $master:$MASTER_PORT  User: $(id -un)"
    exec bash "$RUN_TRAIN"
}

stop_worker() {
    local rank=$1 expected_job=${2:-} second
    worker_running "$rank" || return 0
    [[ -z "$expected_job" || "$WORKER_MARKER" == "$expected_job:$rank" ]] || return 0
    echo "Stopping rank=$rank process group=$WORKER_PID"
    kill -TERM -- "-$WORKER_PID" 2>/dev/null || true
    for ((second=0; second<STOP_TIMEOUT; second++)); do
        kill -0 -- "-$WORKER_PID" 2>/dev/null || return 0
        sleep 1
    done
    kill -KILL -- "-$WORKER_PID" 2>/dev/null || true
}

start_training() {
    local dry=${1:-} nnodes master job_id log_dir backup_dir resolved source_backup name
    local rank node train_log ssh_log worker inner remote failed=0
    local -a pids=()
    load_nodes
    nnodes=${#NODE_ARR[@]}
    master=${MASTER_ADDR:-${NODE_ARR[0]}}
    job_id="ssh$(date +%Y%m%d%H%M%S)_$$"
    log_dir=${LOG_DIR:-$OUTPUT_DIR/run_logs}
    backup_dir="$OUTPUT_DIR/config_backups"
    source_backup="$backup_dir/${job_id}_train_config.sh"
    resolved="$backup_dir/${job_id}_resolved.sh"
    # Root login shells may have no Python. Use the configured environment for
    # local validation too; keep activation isolated from the controller's shell.
    (
        activate_python_env
        NNODES="$nnodes" NODE_RANK=0 MASTER_ADDR="$master" bash "$RUN_TRAIN" --dry-run
    )
    echo "Nodes: $NODES"
    echo "Master: $master:$MASTER_PORT  User: $SSH_USER  Output: $OUTPUT_DIR"
    echo "Config: $source_backup  Resolved config: $resolved"
    if [[ "$dry" != --dry-run ]]; then
        require_root
        mkdir -p "$OUTPUT_DIR" "$log_dir" "$backup_dir" "$STATE_DIR"
        cp -- "$CONFIG_FILE" "$source_backup"
        for name in "${CONFIG_VARS[@]}"; do
            printf 'export %s=%q\n' "$name" "${!name-}"
        done > "$resolved"
        chown -- "$SSH_USER" "$OUTPUT_DIR" "$log_dir" "$backup_dir" "$STATE_DIR" "$source_backup" "$resolved"
        echo '[Preflight] Checking every node before dispatch...'
        for rank in "${!NODE_ARR[@]}"; do
            remote=$(user_command env "CONFIG_FILE=$resolved" bash "$CONTROL_SCRIPT" \
                __check "$rank" "$nnodes" "$master" "$job_id" "$log_dir")
            ssh_node "${NODE_ARR[$rank]}" "$remote"
        done
    fi
    for rank in "${!NODE_ARR[@]}"; do
        node=${NODE_ARR[$rank]}
        train_log="$log_dir/${job_id}_rank${rank}.log"
        ssh_log="$log_dir/${job_id}_node_${node}_rank${rank}.ssh.log"
        # Set the marker before exec so it remains visible through /proc/PID/environ.
        printf -v worker '%q ' env "CONFIG_FILE=$resolved" "ZDTAICHU_SWIFT_WORKER=$job_id:$rank" \
            bash "$CONTROL_SCRIPT" __worker "$rank" "$nnodes" "$master" "$job_id" "$log_dir"
        printf -v inner 'nohup setsid %s > %q 2>&1 </dev/null & echo launched' "$worker" "$train_log"
        printf -v remote 'su - %q -s /bin/bash -c %q' "$SSH_USER" "$inner"
        echo "[Launch] rank=$rank host=$node log=$train_log"
        if [[ "$dry" == --dry-run ]]; then
            printf '%q ' ssh "root@$node" "$remote"
            printf '\n'
        else
            ssh_node "$node" "$remote" > "$ssh_log" 2>&1 &
            pids+=("$!")
        fi
    done
    [[ "$dry" == --dry-run ]] && return 0
    for rank in "${!pids[@]}"; do
        if ! wait "${pids[$rank]}"; then
            echo "ERROR: SSH dispatch failed for ${NODE_ARR[$rank]}; see $log_dir." >&2
            failed=1
        fi
    done
    if ((failed)); then
        # Roll back only this dispatch, never an older job from this output directory.
        for rank in "${!NODE_ARR[@]}"; do
            remote=$(user_command env "CONFIG_FILE=$resolved" bash "$CONTROL_SCRIPT" __stop "$rank" "$job_id")
            ssh_node "${NODE_ARR[$rank]}" "$remote" || true
        done
        return 1
    fi
    echo "Dispatched all nodes in the background. Use '$0 status' and inspect $log_dir/${job_id}_rank*.log."
}

manage_training() {
    local mode=$1 rank remote code running=0 failed=0
    require_root
    load_nodes
    for rank in "${!NODE_ARR[@]}"; do
        echo "[${NODE_ARR[$rank]}] rank=$rank"
        remote=$(user_command env "CONFIG_FILE=$CONFIG_FILE" "OUTPUT_DIR=$OUTPUT_DIR" \
            bash "$CONTROL_SCRIPT" "__$mode" "$rank")
        if ssh_node "${NODE_ARR[$rank]}" "$remote"; then
            running=1
        else
            code=$?
            [[ "$mode" == status && "$code" == 1 ]] || failed=1
        fi
    done
    ((failed == 0)) || return 2
    [[ "$mode" == stop ]] || ((running))
}

case "${1:-start}" in
    start)
        [[ $# -le 2 && ( $# -lt 2 || "$2" == --dry-run ) ]] || { usage >&2; exit 2; }
        start_training "${2:-}"
        ;;
    stop|status)
        [[ $# == 1 ]] || { usage >&2; exit 2; }
        manage_training "$1"
        ;;
    __worker|__check)
        [[ $# == 6 ]] || exit 2
        mode=${1#__}
        shift
        run_worker "$mode" "$@"
        ;;
    __status)
        [[ $# == 2 ]] || exit 2
        if worker_running "$2"; then echo "Running: pid=$WORKER_PID job=$WORKER_MARKER"; else echo 'Not running.'; exit 1; fi
        ;;
    __stop)
        [[ $# == 2 || $# == 3 ]] || exit 2
        stop_worker "$2" "${3:-}"
        ;;
    -h|--help|help) usage ;;
    *) usage >&2; exit 2 ;;
esac
