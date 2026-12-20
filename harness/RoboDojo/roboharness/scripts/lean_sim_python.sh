#!/usr/bin/env bash
set -euo pipefail
lean_repo="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
lean_python="${ROBOHARNESS_PYTHON:-python3}"
for lean_arg in "$@"; do
    if [[ "$lean_arg" == "src/eval_client/main.py" ]]; then
        lean_python="${ROBOHARNESS_SIMULATION_PYTHON:-$lean_python}"
        if [[ -n "${ROBOHARNESS_SIMULATION_PYTHONPATH:-}" ]]; then
            export PYTHONPATH="$ROBOHARNESS_SIMULATION_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
        fi
        lean_extra=()
        if [[ -n "${ROBOHARNESS_SIMULATION_EXPERIENCE:-}" ]]; then
            lean_extra=(--experience "$ROBOHARNESS_SIMULATION_EXPERIENCE")
        fi
        # Download routing is confined to the simulator subprocess, never the
        # policy/model connection or the user's Codex shell.
        if [[ -n "${LEAN_SIM_DOWNLOAD_PROXY:-}" ]]; then
            export http_proxy="$LEAN_SIM_DOWNLOAD_PROXY" https_proxy="$LEAN_SIM_DOWNLOAD_PROXY"
            export HTTP_PROXY="$LEAN_SIM_DOWNLOAD_PROXY" HTTPS_PROXY="$LEAN_SIM_DOWNLOAD_PROXY"
        fi
        exec "$lean_python" "$lean_repo/scripts/lean_native_resources.py" "$@" "${lean_extra[@]}"
    fi
done
exec "$lean_python" "$@"
