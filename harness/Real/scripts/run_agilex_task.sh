#!/bin/bash
set -e
root="$(cd "$(dirname "$0")/.." && pwd)"

usage() {
    cat <<'HELP'
Usage: ./scripts/run_agilex_task.sh [OPTIONS] 'Task description'
By default, connects to the real robot to read observations and pre-check actions without sending commands.

  --task TEXT          Task description can also be provided via this option
  --execute            Enable real robot actions; requires a calibrated configuration
  --config FILE        Specify AgileX YAML config; defaults to scripts/configs/agilex.yaml
                       (--calibration is an alias; can also be set via AGILEX_CONFIG by default)
  --out DIR            New run directory; defaults to runs/agilex-date-time-pid
  --model NAME         Model name; defaults to taichu
  --base-url URL       OpenAI-compatible service URL
  --api-key-env NAME   Environment variable name for the model API key
  --max-turns N        Tool call budget; defaults to 60 turns
  --budget-s N         Total time budget; defaults to 3600 seconds
  --openai-temperature N  Sampling temperature; defaults to 0
  --openai-max-tokens N   Max tokens per response; defaults to 16384
  --openai-timeout-s N    Timeout for a single model request; defaults to 900 seconds
  --max-episode-steps N   Instruction budget; defaults to 10000
  --feedback MODE      Feedback mode: rich or pure; defaults to rich
  --images MODE        Image policy; defaults to on-demand
  --cuda-device N      Specify CUDA device index
HELP
}

config="${AGILEX_CONFIG:-$root/scripts/configs/agilex.yaml}"
args=("$@")
set --
live=true
fail() { echo "Error: $*" >&2; exit 2; }
for ((i=0; i<${#args[@]}; i++)); do
    case "${args[i]}" in
        -h|--help) usage; exit 0 ;;
        --snapshot|--snapshot=*|--agilex-snapshot|--agilex-snapshot=*|--offline|--calls|--calls=*)
            fail "${args[i]} has been removed; please run a live real-robot task" ;;
        --config|--calibration)
            [[ -n "${args[i+1]:-}" && "${args[i+1]}" != --* ]] || fail "${args[i]} requires an argument"
            config="${args[i+1]}" ;;
        --config=*|--calibration=*) config="${args[i]#*=}" ;;
    esac
done
environment_args=(--config "$config" --robot agilex)
$live || environment_args+=(--no-setup)
environment_values="$(PYTHONPATH="$root/src:$root:${PYTHONPATH:-}" \
    "${PYRUA_CONFIG_PYTHON:-python3}" -B "$root/launch.py" environment \
    "${environment_args[@]}")" || fail "Failed to parse environment config $config (PyYAML must be installed in the base Python)"
mapfile -t robot_environment <<< "$environment_values"
python_bin="${robot_environment[0]}"
[[ -x "$python_bin" ]] || fail "Cannot run $python_bin; check environment.python or AGILEX_PYTHON"
if [[ -n "${robot_environment[1]:-}" ]]; then
    export PYTHONPATH="${robot_environment[1]}${PYTHONPATH:+:$PYTHONPATH}"
fi
if $live; then
    for setup in "${robot_environment[@]:2}"; do
        [[ -r "$setup" ]] || fail "Cannot read environment setup script $setup; check environment configuration"
        source "$setup"
    done
fi
export PYTHONPATH="$root/src:$root:${PYTHONPATH:-}" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
exec "$python_bin" -B -u "$root/launch.py" \
    --robot robotwin --agilex --arm cells --config "$config" "${args[@]}"
