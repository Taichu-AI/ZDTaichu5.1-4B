#!/usr/bin/env bash
# EpisodeProcess invokes the configured interpreter with the PyRUA or pooled worker module.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="${root}:${PYRUA_CAPTAIN_SRC:?}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ "${1:-}" == "-u" && "${2:-}" == "-m" && "${3:-}" == "pyrualean.integrations.verl.worker" ]]; then
    shift 3
    exec "${LIBERO_SIM_PYTHON:?}" -u -m examples.taichu.libero.simulator worker "$@"
elif [[ "${1:-}" == "-u" && "${2:-}" == "-m" && "${3:-}" == "examples.taichu.libero.simulator" && "${4:-}" == "pooled-worker" ]]; then
    shift 4
    exec "${LIBERO_SIM_PYTHON:?}" -u -m examples.taichu.libero.simulator pooled-worker "$@"
else
    echo "Expected a PyRUA or pooled LIBERO episode worker command" >&2
    exit 2
fi
