#!/usr/bin/env bash
# Portable PyRUA-Lean evaluation launcher (no cluster/Slurm dependencies).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ===== Editable defaults (can also be overridden via env vars or CLI flags) =====
MODEL="${MODEL:-taichu}"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000/v1}"
BENCHMARK="${BENCHMARK:-all}"            # libero-pro | robocasa | robotwin | all
PRIMITIVES="${PRIMITIVES:-full}"         # full | no-vla
WORKERS="${WORKERS:-1}"
GPUS="${GPUS:-0}"                        # e.g. 0,1,2,3
THINK="${THINK:-auto}"                   # auto | true | false
THINKING_TOKEN_BUDGET="${THINKING_TOKEN_BUDGET:-32768}"
MAX_TOKENS="${MAX_TOKENS:-40960}"
TEMPERATURE="${TEMPERATURE:-0.0}"
MAX_TURNS="${MAX_TURNS:-100}"
ROBOCASA_COMPOSITE_MAX_TURNS="${ROBOCASA_COMPOSITE_MAX_TURNS:-200}"
BUDGET_S="${BUDGET_S:-14400}"
OPENAI_TIMEOUT_S="${OPENAI_TIMEOUT_S:-3600}"
API_KEY_ENV="${API_KEY_ENV:-OPENAI_API_KEY}"

# Optional per-robot Python paths when benchmarks use separate conda environments:
# LIBERO_PYTHON=/path/to/libero/bin/python
# ROBOCASA_PYTHON=/path/to/robocasa/bin/python
# ROBOTWIN_PYTHON=/path/to/robotwin/bin/python

cmd=(
    python3 "$HERE/run_eval.py"
    --benchmark "$BENCHMARK"
    --model "$MODEL"
    --base-url "$BASE_URL"
    --api-key-env "$API_KEY_ENV"
    --primitives "$PRIMITIVES"
    --workers "$WORKERS"
    --gpus "$GPUS"
    --think "$THINK"
    --thinking-token-budget "$THINKING_TOKEN_BUDGET"
    --max-tokens "$MAX_TOKENS"
    --temperature "$TEMPERATURE"
    --max-turns "$MAX_TURNS"
    --robocasa-composite-max-turns "$ROBOCASA_COMPOSITE_MAX_TURNS"
    --budget-s "$BUDGET_S"
    --openai-timeout-s "$OPENAI_TIMEOUT_S"
)

if [[ -n "${OUTPUT_DIR:-}" ]]; then cmd+=(--output-dir "$OUTPUT_DIR"); fi
if [[ -n "${RPENT_ROOT:-}" ]]; then cmd+=(--rpent-root "$RPENT_ROOT"); fi
if [[ -n "${VLA_ENDPOINT:-}" ]]; then cmd+=(--vla-endpoint "$VLA_ENDPOINT"); fi
if [[ -n "${SAM3_ENDPOINT:-}" ]]; then cmd+=(--sam3-endpoint "$SAM3_ENDPOINT"); fi
if [[ -n "${LIBERO_PYTHON:-}" ]]; then cmd+=(--libero-python "$LIBERO_PYTHON"); fi
if [[ -n "${ROBOCASA_PYTHON:-}" ]]; then cmd+=(--robocasa-python "$ROBOCASA_PYTHON"); fi
if [[ -n "${ROBOTWIN_PYTHON:-}" ]]; then cmd+=(--robotwin-python "$ROBOTWIN_PYTHON"); fi

exec "${cmd[@]}" "$@"
