#!/usr/bin/env bash
# Portable RoboHarness + RoboDojo evaluation launcher (single-machine).
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# ===== Model & Evaluation Configuration =====
export ROBOHARNESS_BASE_URL="${ROBOHARNESS_BASE_URL:-http://127.0.0.1:8000/v1}"
export ROBOHARNESS_MODEL="${ROBOHARNESS_MODEL:-taichu}"
export ROBOHARNESS_THINK="${ROBOHARNESS_THINK:-false}"
export ROBOHARNESS_GPUS="${ROBOHARNESS_GPUS:-0,1,2,3}"
export ROBOHARNESS_WORKERS_PER_GPU="${ROBOHARNESS_WORKERS_PER_GPU:-4}"
export ROBOHARNESS_ACTOR_CALLS="${ROBOHARNESS_ACTOR_CALLS:-200}"
export ROBOHARNESS_MAX_TOKENS="${ROBOHARNESS_MAX_TOKENS:-16384}"
export TAICHU_THINKING_TOKEN_BUDGET="${TAICHU_THINKING_TOKEN_BUDGET:-32768}"
export ROBOHARNESS_TEMPERATURE="${ROBOHARNESS_TEMPERATURE:-0}"
export ROBOHARNESS_CASE_COUNT="${ROBOHARNESS_CASE_COUNT:-2100}" # 210 or 2100

# ===== Required External Paths (override in env before running) =====
# ROBODOJO_ASSETS_PATH=/path/to/robodojo/Assets
# ROBODOJO_NATIVE_SOURCE=/path/to/RoboDojo
# ROBOHARNESS_SIMULATION_PYTHON=/path/to/robodojo-sim/bin/python
# SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
# ROBOHARNESS_DA3_CONFIG=/path/to/da3.json
# POLICY_PYTHON=/path/to/pyrualean-robodojo/bin/python

usage() {
    cat <<'EOF'
Usage: bash run_robodojo.sh [plan|check|smoke|launch|status|stop] [OUTPUT_DIR] [options]

Actions:
  plan     Validate the frozen seed-2 manifest and print the execution plan.
  check    Run RoboHarness preflight checks against local env/assets/model endpoint.
  smoke    Run 1 RoboDojo case with 1 actor call.
  launch   Run the full selected manifest (210 or 2100 cases).
  status   Show batch counts and success rate in OUTPUT_DIR.
  stop     Stop a running batch in OUTPUT_DIR.

Options:
  --gpus GPU[,GPU...]   Comma-separated physical GPU indices.
  --workers-per-gpu N   Concurrent workers per GPU (1..8).
EOF
}

action="launch"
if [[ $# -gt 0 && "$1" != --* ]]; then
    action="$1"
    shift
fi

out=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --gpus|--workers-per-gpu)
            if [[ $# -lt 2 || -z "$2" ]]; then
                printf '%s requires a value.\n' "$1" >&2; exit 2
            fi
            case "$1" in
                --gpus) export ROBOHARNESS_GPUS="$2" ;;
                --workers-per-gpu) export ROBOHARNESS_WORKERS_PER_GPU="$2" ;;
            esac
            shift 2
            ;;
        --*) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
        *)
            if [[ -n "$out" ]]; then
                printf 'Expected at most one OUTPUT_DIR.\n' >&2; exit 2
            fi
            out="$1"
            shift
            ;;
    esac
done

if [[ "$action" == status || "$action" == stop ]]; then
    if [[ -z "$out" ]]; then
        printf '%s requires OUTPUT_DIR.\n' "$action" >&2; exit 2
    fi
fi

if [[ -z "$out" ]]; then
    out="$PWD/runs/robodojo-$(date +%Y%m%d-%H%M%S)"
fi
if [[ "$out" != /* ]]; then
    out="$PWD/$out"
fi

python_bin="${POLICY_PYTHON:-python3}"
if [[ "$action" == stop ]]; then
    exec "$python_bin" "$HERE/stop_robodojo.py" "$out"
fi

exec "$python_bin" -Bu "$HERE/run_robodojo.py" "$action" "$out"
