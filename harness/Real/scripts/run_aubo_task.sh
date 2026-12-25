#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"

usage() {
    cat <<'HELP'
Usage: ./scripts/run_aubo_task.sh [OPTIONS] 'Task description'
By default, connects to the real robot to read observations and pre-check actions without sending commands.

  --execute            Enable real robot actions; requires a config with measured frames
  --config FILE        Specify Aubo YAML config; defaults to scripts/configs/aubo.yaml
  --out DIR            New run directory; defaults to runs/aubo-date-time-pid
  --model NAME         Model name; defaults to taichu
  --base-url URL       OpenAI-compatible service URL
  --sam3-endpoint URL  SAM3 segmentation service endpoint
  --max-turns N        Tool call budget; defaults to 60 turns
  --budget-s N         Total time budget; defaults to 3600 seconds
  --openai-temperature N  Sampling temperature; defaults to 0
  --openai-max-tokens N   Max tokens per response; defaults to 16384
  --openai-timeout-s N    Timeout for a single model request; defaults to 600 seconds
HELP
}

fail() { echo "Error: $*" >&2; exit 2; }

task= config="${AUBO_CONFIG:-$root/scripts/configs/aubo.yaml}"
out="$root/runs/aubo-$(date +%Y%m%d-%H%M%S)-$$"
execute=false
model="${AUBO_MODEL:-taichu}"
local_url=http://127.0.0.1:8000/v1
base_url="$local_url"
sam3_endpoint="${SAM3_ENDPOINT:-127.0.0.1:8790}"
temperature=0
max_tokens=16384
max_turns=60
budget_s=3600
timeout_s=600
options=()
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --execute) execute=true ;;
        --config|--aubo-config|--out|--model|--base-url|--sam3-endpoint|--max-turns|--budget-s|--openai-temperature|--openai-max-tokens|--openai-timeout-s|--task)
            [[ -n "${2:-}" && "$2" != --* ]] || fail "$1 requires an argument"
            case "$1" in
                --config|--aubo-config) config="$2" ;;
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
        -*) fail "Unknown option $1; use --help" ;;
        *) [[ -z "$task" ]] || fail "Please wrap the task description in quotes"; task="$1" ;;
    esac
    shift
done
[[ "$task" =~ [^[:space:]] ]] || fail "Please provide a task description"
[[ ! -e "$out" ]] || fail "Output directory already exists: $out"
[[ -f "$config" && -r "$config" ]] || fail "Cannot read config $config"
# Read the config with the available base Python/PyYAML, then launch the real-robot Python specified in the YAML.
environment_args=(--config "$config" --robot aubo)
environment_values="$(PYTHONPATH="$root/src:$root:${PYTHONPATH:-}" \
    "${PYRUA_CONFIG_PYTHON:-python3}" -B "$root/launch.py" environment \
    "${environment_args[@]}")" || fail "Failed to parse environment config $config (PyYAML must be installed in the base Python)"
mapfile -t robot_environment <<< "$environment_values"
python_bin="${robot_environment[0]}"
if [[ -n "${robot_environment[1]:-}" ]]; then
    export PYTHONPATH="${robot_environment[1]}${PYTHONPATH:+:$PYTHONPATH}"
fi
[[ -x "$python_bin" ]] || fail "Cannot run $python_bin; check environment.python or AUBO_PYTHON"
common=(--task "$task" --out "$out" --budget-s "$budget_s" --max-turns "$max_turns")
if [[ -n "$config" ]]; then
    [[ -r "$config" ]] || fail "Cannot read config $config"
    common+=(--aubo-config "$config")
fi
for setup in "${robot_environment[@]:2}"; do
    [[ -r "$setup" ]] || fail "Cannot read environment setup script $setup; check environment configuration"
    source "$setup"
done
export PYTHONPATH="$root/src:$root:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "Output directory: $out"
if $execute; then
    echo "Real robot execution requested for Aubo; validating config $config"
    options+=(--execute)
fi
if [[ "${base_url%/}" == "$local_url" ]]; then
    options+=(--api-key-env AUBO_LOCAL_API_KEY)
fi
exec "$python_bin" -B -u "$root/launch.py" --robot libero --aubo --primitives no-vla \
    --arm cells --runtime openai --images on-demand --feedback pure \
    --openai-temperature "$temperature" --openai-max-tokens "$max_tokens" \
    --openai-timeout-s "$timeout_s" --openai-nudges 10 --sam3-endpoint "$sam3_endpoint" \
    --model "$model" --base-url "$base_url" "${common[@]}" "${options[@]}"
