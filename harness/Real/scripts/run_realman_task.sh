#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"

usage() {
    cat <<'HELP'
Usage: ./scripts/run_realman_task.sh [OPTIONS] 'Task description'
By default, connects to the real robot to read observations and pre-check actions without sending commands.

  --task TEXT          Task description can also be provided via this option
  --execute            Enable real robot actions; requires a calibrated configuration
  --config FILE        Specify RealMan YAML config; defaults to scripts/configs/realman.yaml
  --out DIR            New run directory; defaults to runs/realman-date-time-pid
  --model NAME         Model name; defaults to taichu
  --base-url URL       OpenAI-compatible service URL
  --sam3-endpoint URL  SAM3 segmentation service endpoint
  --max-turns N        Tool call budget; defaults to 60 turns
  --budget-s N         Total time budget; defaults to 3600 seconds
  --openai-temperature N  Sampling temperature; defaults to 0
  --openai-max-tokens N   Max tokens per response; defaults to 16384
  --openai-timeout-s N    Timeout for a single model request; defaults to 600 seconds
  --max-episode-steps N   Instruction budget; defaults to 10000
  --realman-config     Equivalent to --config
HELP
}

fail() { echo "Error: $*" >&2; exit 2; }

task= config="${REALMAN_CONFIG:-$root/scripts/configs/realman.yaml}"
out="$root/runs/realman-$(date +%Y%m%d-%H%M%S)-$$"
execute=false
model="${REALMAN_MODEL:-taichu}"
local_url=http://127.0.0.1:8000/v1
base_url="$local_url"
sam3_endpoint="${SAM3_ENDPOINT:-127.0.0.1:8790}"
temperature=0
max_tokens=16384
max_turns=60
budget_s=3600
timeout_s=600
options=()
(( $# )) || { usage; exit 0; }
while (($#)); do
    if [[ "$1" == --*=* ]]; then
        option="${1%%=*}"
        value="${1#*=}"
        shift
        case "$option" in
            --execute|--help) fail "$option does not take arguments" ;;
        esac
        set -- "$option" "$value" "$@"
    fi
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --execute) execute=true ;;
        --config|--realman-config|--out|--model|--base-url|--sam3-endpoint|--max-turns|--budget-s|--openai-temperature|--openai-max-tokens|--openai-timeout-s|--task)
            [[ -n "${2:-}" && "$2" != --* ]] || fail "$1 requires an argument"
            case "$1" in
                --config|--realman-config) config="$2" ;;
                --out) out="$2" ;;
                --model) model="$2" ;;
                --base-url) base_url="$2" ;;
                --task) [[ -z "$task" ]] || fail "Only one task is allowed"; task="$2" ;;
                --sam3-endpoint) sam3_endpoint="$2" ;;
                --max-turns) max_turns="$2" ;;
                --budget-s) budget_s="$2" ;;
                --openai-temperature) temperature="$2" ;;
                --openai-max-tokens) max_tokens="$2" ;;
                --openai-timeout-s) timeout_s="$2" ;;
            esac
            shift ;;
        --max-episode-steps|--openai-extra-body|--openai-tool-choice|--image-max-side|--openai-nudges|--max-consecutive-timeouts|--api-key-env)
            [[ -n "${2:-}" && "$2" != --* ]] || fail "$1 requires an argument"
            options+=("$1" "$2")
            shift ;;
        -*) fail "Unknown option $1; use --help" ;;
        *) [[ -z "$task" ]] || fail "Please wrap the task description in quotes"; task="$1" ;;
    esac
    shift
done
[[ "$task" =~ [^[:space:]] ]] || fail "Please provide a task description"
[[ ! -e "$out" ]] || fail "Output directory already exists: $out"
[[ -f "$config" && -r "$config" ]] || fail "Cannot read config $config"
# Read the config with the available base Python/PyYAML, then launch the real-robot Python specified in the YAML.
environment_args=(--config "$config" --robot realman)
environment_values="$(PYTHONPATH="$root/src:$root:${PYTHONPATH:-}" \
    "${PYRUA_CONFIG_PYTHON:-python3}" -B "$root/launch.py" environment \
    "${environment_args[@]}")" || fail "Failed to parse environment config $config (PyYAML must be installed in the base Python)"
mapfile -t robot_environment <<< "$environment_values"
python_bin="${robot_environment[0]}"
if [[ -n "${robot_environment[1]:-}" ]]; then
    export PYTHONPATH="${robot_environment[1]}${PYTHONPATH:+:$PYTHONPATH}"
fi
[[ -x "$python_bin" ]] || fail "Cannot run $python_bin; check environment.python or REALMAN_PYTHON"
[[ -f "$config" && -r "$config" ]] || fail "Cannot read config $config"
common=(--task "$task" --out "$out" --budget-s "$budget_s" --max-turns "$max_turns"
        --realman-config "$config")
# The RealMan live task environment is initialized uniformly in this script.
for setup in "${robot_environment[@]:2}"; do
    [[ -r "$setup" ]] || fail "Cannot read environment setup script $setup; check environment configuration"
    source "$setup"
done
export PYTHONPATH="$root/src:$root:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if $execute; then
    echo "Real robot execution requested for RealMan right arm; validating config $config"
    options+=(--execute)
fi
if [[ "${base_url%/}" == "$local_url" && -n "${REALMAN_LOCAL_API_KEY:-}" ]]; then
    options=(--api-key-env REALMAN_LOCAL_API_KEY "${options[@]}")
fi
exec "$python_bin" -B -u "$root/launch.py" --robot libero --realman --primitives no-vla \
    --arm cells --runtime openai --images on-demand --feedback pure \
    --openai-temperature "$temperature" --openai-max-tokens "$max_tokens" \
    --openai-timeout-s "$timeout_s" --openai-nudges 10 --sam3-endpoint "$sam3_endpoint" \
    --model "$model" --base-url "$base_url" "${common[@]}" "${options[@]}"
