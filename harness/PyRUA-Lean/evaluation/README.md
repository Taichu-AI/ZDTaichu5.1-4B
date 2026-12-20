# Evaluation Guide

This directory packages the fixed benchmark manifests and a portable local runner on top of upstream **PyRUA-Lean** (`e8a85df`) with two minimal runtime fixes:

1. **`--primitives no-vla` skips VLA server startup** (`play.py`, `rpent_libero.py`): LIBERO keeps only the simulator + SAM3, and RoboCasa / RoboTwin boot only the simulator (`env_only=True`), without modifying `RPent`.
2. **Dynamic `--guides` prompt note** (`arms.py`, `play.py`): renders the actual staged guide filenames (e.g. `GUIDE_RPENT.md` on RoboTwin) instead of hardcoding LIBERO's three guide filenames.

## Prerequisites

Follow the upstream [PyRUA-Lean installation docs](https://dagroup-pku.github.io/PyRUA-Lean/docs/getting-started/quickstart/) and each robot page ([LIBERO-PRO](https://dagroup-pku.github.io/PyRUA-Lean/docs/robots/libero/), [RoboCasa365](https://dagroup-pku.github.io/PyRUA-Lean/docs/robots/robocasa/), [RoboTwin 2.0](https://dagroup-pku.github.io/PyRUA-Lean/docs/robots/robotwin/)) to install `RPent`, simulator environments, assets, and (for `--primitives full`) the frozen VLA checkpoints.

- Ensure `RPENT_ROOT` is set (or `--rpent-root` is passed) if `RPent` is not installed as a package in the target environment.
- Ensure your OpenAI-compatible model endpoint is serving at `--base-url` (see the prebuilt `vllm-openai` Docker images for x86_64 / ARM64 / Hygon DCU in the [root README](../../../README.md#3-online-serving-with-vllm-docker)).

## Manifests

Located under [`manifests/`](manifests/):

| File | Rows | Scope |
| --- | ---: | --- |
| `libero-pro.jsonl` | 200 | 4 swap suites × 10 tasks × 5 seeds |
| `robocasa.jsonl` | 250 | Target50 × 5 seeds (`CoffeeSetupMug` seed 4 replaced with 6) |
| `robotwin.jsonl` | 250 | 50 `demo_randomized` tasks × 5 verified seeds |
| `all.jsonl` | 700 | Combined 700-episode main benchmark |

## Quick Start

1. **Inspect the plan (dry-run):**

```bash
python3 evaluation/run_eval.py \
  --benchmark libero-pro \
  --model taichu \
  --base-url http://127.0.0.1:8000/v1 \
  --primitives full \
  --plan
```

2. **Smoke test (4 episodes, 300s / 8 turns each):**

```bash
python3 evaluation/run_eval.py \
  --benchmark libero-pro \
  --model taichu \
  --base-url http://127.0.0.1:8000/v1 \
  --primitives no-vla \
  --python /path/to/pyrualean-libero/bin/python \
  --smoke
```

3. **Run a full benchmark (or all 700 episodes with per-robot conda Pythons):**

```bash
MODEL=taichu \
BASE_URL=http://127.0.0.1:8000/v1 \
BENCHMARK=all \
PRIMITIVES=full \
WORKERS=4 \
GPUS=0,1,2,3 \
LIBERO_PYTHON=/path/to/pyrualean-libero/bin/python \
ROBOCASA_PYTHON=/path/to/pyrualean-robocasa/bin/python \
ROBOTWIN_PYTHON=/path/to/pyrualean-robotwin/bin/python \
bash evaluation/run_eval.sh
```

## Protocol Defaults

- **Arm & Runtime**: `--arm cells --runtime openai`
- **Observation & Feedback**: `--images on-demand --feedback pure --image-max-side 0`
- **Guides**: `--guides` enabled for LIBERO-PRO and RoboTwin 2.0; disabled for RoboCasa365
- **Budgets**: `max_turns=100` (`200` for RoboCasa composite tasks), `budget_s=14400`, `max_tokens=40960`, `temperature=0.0`, `thinking_token_budget=32768` (pass `--think false` to disable thinking and omit `thinking_token_budget`)
- **Resume & Summary**: existing valid `result.json` files are skipped automatically (`--no-skip-existing` forces re-run); results are written to `<output-dir>/summary.json` using `pyrualean.evaluation.metrics` with both manifest-denominator (`sr_over_manifest`) and valid-outcome (`sr_over_valid`) success rates.
