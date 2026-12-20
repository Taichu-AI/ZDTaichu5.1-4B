# RoboDojo Evaluation

This directory provides a standalone, portable launcher and the bundled formal **PyRUA-RoboDojo** runtime (`roboharness/`, with the `no-public-format-v1` template and multi-worker GPU capacity merged directly) for evaluating OpenAI-compatible models on **RoboDojo (seed 2)**.

> **Note:** Unlike [`../PyRUA-Lean`](../PyRUA-Lean/), which runs RoboDojo through `XPolicyLab`, this workflow uses the **RoboHarness** execution engine (`roboharness/modes/base/batch.py` + `roboharness/modes/repair_rollout`). It shares RoboDojo's simulation environment and assets with `PyRUA-Lean`, plus `Depth-Anything-3 (DA3)` on the perception side.

---

## Pinned Upstream Versions

The frozen evaluation manifests (`manifests/robodojo-210-seed2.jsonl` and `manifests/robodojo-2100-seed2.json`) verify every layout file by **SHA256 of its file contents**. To avoid `Layout SHA256 mismatch` errors, use the pinned upstream revisions below:

| Component | Repository / Source | Pinned Revision / Version |
| --- | --- | --- |
| **RoboDojo code** | `https://github.com/RoboDojo-Benchmark/RoboDojo` | `09bd5f5e762b949f5858ece31347ce62057b3a5e` |
| **XPolicyLab** | `https://github.com/XPolicyLab/XPolicyLab` | `53c5da5a01bc720d1cf0e6ab6ed212e8cef0eda2` |
| **RoboDojo Assets** | Hugging Face dataset `RoboDojo-Benchmark/RoboDojo` (`Assets/`) | `35efbc7dedfdbeeb6e95fb749bd885d73d483e41` |
| **Depth-Anything-3 (DA3)** | `depth-anything-3` source + `DA3NESTED-GIANT-LARGE-1.1` | source `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4` |
| **SAM3** | Hugging Face `facebook/sam3` (`sam3.pt`) | latest compatible `sam3.pt` |

> **Important:** Upstream RoboDojo Assets updated `Eval_Layout (seeds 0-2)` in `2026.12.01` (`2026-12-01`). Downloading the latest `main` branch of the Assets dataset will fail the frozen `layout_sha256` check. Always pin revision `35efbc7dedfdbeeb6e95fb749bd885d73d483e41` to reproduce the frozen seed-2 protocol.

---

## Step-by-Step Setup

### 1. RoboDojo Source & Pinned Assets
1. Clone RoboDojo and checkout the pinned commit (and its `XPolicyLab` submodule):
   ```bash
   git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git /path/to/RoboDojo
   cd /path/to/RoboDojo
   git checkout 09bd5f5e762b949f5858ece31347ce62057b3a5e
   git submodule update --init --recursive
   git -C XPolicyLab checkout 53c5da5a01bc720d1cf0e6ab6ed212e8cef0eda2
   ```
2. Download the pinned RoboDojo Assets revision (make sure you do not end up with Git LFS pointer files):
   ```bash
   hf download --repo-type dataset RoboDojo-Benchmark/RoboDojo \
     --revision 35efbc7dedfdbeeb6e95fb749bd885d73d483e41 \
     --include "Assets/*" \
     --local-dir /path/to/robodojo-assets
   ```
   Verify that `ROBODOJO_ASSETS_PATH` points to the `Assets` directory itself (it must contain `Eval_Layout/RoboDojo/arx_x5/2/` and `Robots/x5/curobo.yml`):
   ```bash
   ls /path/to/robodojo-assets/Assets/Eval_Layout/RoboDojo/arx_x5/2/align_blocks_2.json
   ls /path/to/robodojo-assets/Assets/Robots/x5/curobo.yml
   ```

### 2. Simulator & Policy Python Environments
Follow [PyRUA-Lean's RoboDojo guide](../PyRUA-Lean/docs/robots/robodojo.md) to prepare the two Python environments:
- **Simulator environment (`ROBOHARNESS_SIMULATION_PYTHON`)**: Isaac Sim + Isaac Lab + cuRobo Python environment required by RoboDojo. Ensure `gcc` is available on the host (used once by `scripts/lean_native_resources.py` to compile `scripts/native_tools/image_thread_limit.c`).
- **Policy environment (`POLICY_PYTHON`)**: Python environment with `PyRUA-Lean` dependencies, `cloudpickle`, `imageio-ffmpeg` (or specify `ROBOHARNESS_FFMPEG_BIN`), and the SAM3 checkpoint (`SAM3_CHECKPOINT_PATH`, downloaded via `../PyRUA-Lean/integrations/xpolicylab/PyRUA_Lean/download_assets.sh`).

### 3. Depth-Anything-3 (DA3) Setup
1. Prepare an isolated Python environment for `depth-anything-3` and checkout the pinned source revision (`3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`).
2. Download the `DA3NESTED-GIANT-LARGE-1.1` checkpoint (`model.safetensors`, expected SHA256 `8ebe871a022ed58d2fc8fdfb2ebdb31d57b60fe39611c849095851a7b7c6020c`) and its `config.json`.
3. Copy [`roboharness/configs/physical-da3.example.json`](roboharness/configs/physical-da3.example.json) to a local path (e.g. `/path/to/da3.json`) and fill in your local paths:
   - `python`: path to the DA3 Python executable
   - `source`: path to the pinned DA3 source directory
   - `checkpoint`: path to `DA3NESTED-GIANT-LARGE-1.1/model.safetensors`
   - `model_config`: path to `DA3NESTED-GIANT-LARGE-1.1/config.json`
   - `dependency_paths`: optional list of extra `sys.path` directories (remove or leave `[]` if unused)

   You can also override individual DA3 paths via environment variables (`ROBOHARNESS_DA3_PYTHON`, `ROBOHARNESS_DA3_SOURCE`, `ROBOHARNESS_DA3_CHECKPOINT`, `ROBOHARNESS_DA3_MODEL_CONFIG`).

---

## Environment Variables

### Required
```bash
export ROBODOJO_ASSETS_PATH=/path/to/robodojo-assets/Assets
export ROBODOJO_NATIVE_SOURCE=/path/to/RoboDojo
export ROBOHARNESS_SIMULATION_PYTHON=/path/to/isaacsim-env/bin/python
export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
export ROBOHARNESS_DA3_CONFIG=/path/to/da3.json
export POLICY_PYTHON=/path/to/policy-env/bin/python

# OpenAI-compatible model endpoint
export ROBOHARNESS_BASE_URL=http://127.0.0.1:8000/v1
export ROBOHARNESS_MODEL=taichu
# Optional API key (read by RoboHarness when set)
# export ROBOHARNESS_MODEL_API_KEY=...
```

### Common Optional Settings
| Variable | Default | Description |
| --- | --- | --- |
| `ROBOHARNESS_CASE_COUNT` | `2100` (in `run_robodojo.sh`) | `210` (seed-2 subset) or `2100` (full seed-2 set) |
| `ROBOHARNESS_GPUS` | `0,1,2,3` | Comma-separated physical GPU indices |
| `ROBOHARNESS_WORKERS_PER_GPU` | `4` | Concurrent workers per GPU (`1`–`8`) |
| `ROBOHARNESS_THINK` | `false` | Enable reasoning/thinking mode (`true` / `false`) |
| `TAICHU_THINKING_TOKEN_BUDGET` | `32768` | Thinking token budget when `ROBOHARNESS_THINK=true` (`0` or empty omits it) |
| `ROBOHARNESS_RESUME_FROM` | *(unset)* | Resume `queued` / `infrastructure` cases from a previous output directory |
| `ROBODOJO_XPOLICYLAB_ROOT` | `$ROBODOJO_NATIVE_SOURCE/XPolicyLab` | Custom `XPolicyLab` directory path |
| `ROBOHARNESS_EXTRAS_DIR` / `ROBOHARNESS_SIMULATION_PYTHONPATH` | *(unset)* | Extra Isaac Lab 3 / cuRobo / policy wheel paths if installed outside `site-packages` |
| `ROBOHARNESS_FFMPEG_BIN` | from `imageio_ffmpeg` | Explicit `ffmpeg` binary path |

---

## Usage

```bash
# 1. Verify frozen manifest & layout SHA256 hashes (no GPU or endpoint calls)
bash run_robodojo.sh plan ./runs/demo-plan

# 2. Run preflight checks on assets, cuRobo URDF, DA3, simulator, and model endpoint
bash run_robodojo.sh check ./runs/demo-check

# 3. Smoke test (1 case, 1 actor call, 1 GPU)
bash run_robodojo.sh smoke ./runs/demo-smoke --gpus 0

# 4. Launch full 2100-case (or ROBOHARNESS_CASE_COUNT=210) evaluation
bash run_robodojo.sh launch ./runs/full-seed2 --gpus 0,1,2,3 --workers-per-gpu 4

# 5. Check status or stop
bash run_robodojo.sh status ./runs/full-seed2
bash run_robodojo.sh stop ./runs/full-seed2
```

---

## Troubleshooting

- **`Layout SHA256 mismatch`**:
  - SHA256 is computed on the **binary file contents** (independent of the download directory path).
  - Most commonly caused by downloading newer RoboDojo Assets (e.g. `2026.12.01`, which updated `Eval_Layout`). Re-download revision `35efbc7dedfdbeeb6e95fb749bd885d73d483e41`.
  - Also check that the JSON files are not Git LFS pointer files (`head -n 5 ...`).
- **`FileNotFoundError` for `Eval_Layout/RoboDojo/arx_x5/2/...`**:
  - Ensure `ROBODOJO_ASSETS_PATH` points to the `Assets` directory containing `Eval_Layout/`, not `Assets/Eval_Layout`.
- **`preflight missing ...` during `check`**:
  - `check` validates `Assets/Robots/x5/curobo.yml`, `X5A.urdf` + meshes, `SAM3_CHECKPOINT_PATH`, and every path inside `ROBOHARNESS_DA3_CONFIG` (including `dependency_paths`). Remove placeholder entries in `dependency_paths` if you do not need extra directories.
