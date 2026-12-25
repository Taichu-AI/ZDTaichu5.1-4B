# Real-Robot Deployment and Task Execution

English | [中文](README_CN.md)

`Real` is a real-robot task extension built on **PyRUA-Lean**, supporting **AgileX ALOHA (Piper dual-arm)**, **Aubo C5**, and **RealMan RM65-B**. This directory provides robot driver integration, observation adapters, calibration configurations, and launch scripts, while reusing the model loop, Python tools, and task logging directly from the adjacent `../PyRUA-Lean`. `PyRUA-Lean` requires no modifications and does not need to be installed into a Python environment. `Real` uses its own package name, `pyrualean_real`, so it does not overwrite the official package.

## Supported Robots

| Robot Platform | Configuration | Gripper | Cameras | ROS Environment |
| --- | --- | --- | --- | --- |
| AgileX ALOHA (Piper) | Dual-arm | Built-in gripper | Head, left wrist, right wrist (RGB-D) | ROS 1 Noetic |
| Aubo C5 | Single-arm | Pika | Wrist (RGB-D) | ROS 2 Humble |
| RealMan RM65-B | Single-arm | Pika | Wrist (RGB-D) | ROS 2 Humble |

https://github.com/user-attachments/assets/57d5e49d-b9d7-41b9-9b04-e4b4a4f3e7fd

## Directory Structure and Call Chain

```text
harness/
├── PyRUA-Lean/                         
│   └── src/pyrualean/
│       ├── play.py                     # play_episode task loop
│       ├── arms.py                     # ArmToolkit and code tool execution
│       └── openai_runtime.py           # Model and tool-calling loop
└── Real/
    ├── launch.py                       # Real-robot entry point; locates and loads the official package
    ├── scripts/
    │   ├── run_agilex_task.sh          # AgileX launch script
    │   ├── run_aubo_task.sh            # Aubo launch script
    │   ├── run_realman_task.sh         # RealMan launch script
    │   └── configs/                    # Per-robot YAML configurations
    ├── src/pyrualean_real/
    │   ├── bootstrap.py                # Official package discovery and origin checks
    │   ├── play.py                     # Real-robot CLI
    │   ├── runtime.py                  # Backend selection, diagnostics, and result aggregation
    │   └── hosts/                      # Per-robot backends, adapters, and shared modules
    └── docs/                           # ROS driver installation guides
```

The call chain for a single task is:

```text
run_<robot>_task.sh
  → launch.py → pyrualean_real.play
  → pyrualean.play.play_episode
  → ArmToolkit / OpenAI model loop
  → Corresponding robot Backend / Hardware in Real
```

---

## 1. Environment Preparation

### 1.1 Directory Layout and Base Python

1. Keep `Real` and `PyRUA-Lean` as sibling directories. If the official repository is located elsewhere, set the environment variable to point to its repository root (which must contain `src/pyrualean/`):

   ```bash
   export PYRUALEAN_OFFICIAL_ROOT=/path/to/PyRUA-Lean
   ```

2. Prepare a base **Python 3.10+** interpreter with `PyYAML` installed; the launch scripts use it to read the YAML configuration. `python3` is used by default, and can be overridden via `PYRUA_CONFIG_PYTHON`:

   ```bash
   python3 -m pip install PyYAML
   ```

3. Prepare the real-robot Python environment for running tasks (specified by `environment.python` in YAML). It requires Python ≥ 3.10 and must be ABI-compatible with ROS, vendor SDKs, and binary libraries. The launch scripts do not require `pip install`-ing this project or the official repository beforehand.

### 1.2 ROS and Robot Drivers

Install and configure the corresponding ROS environment and drivers for your target robot:

| Robot | ROS / Driver Setup Docs | Main Components Required at Runtime |
| --- | --- | --- |
| AgileX ALOHA | [AgileX ALOHA ROS1 Setup](docs/agilex-ros.md) | ROS Noetic, Piper control workspace, camera workspace, CAN interface configuration |
| Aubo C5 | [Pika ROS2 Setup](docs/pika-ros.md) | ROS 2 Humble, Pika workspace (including `data_msgs`), gripper and camera nodes, `pyaubo_sdk`, Pinocchio |
| RealMan RM65-B | [Pika ROS2 Setup](docs/pika-ros.md), [RealMan RM65 ROS2 Setup](docs/realman-ros.md) | ROS 2 Humble, Pika workspace, `rm_ros_interfaces`, `rm_driver`, RealMan controller, and `rm65b_cascade` kinematics library |

Before launching a task, verify that:

- The robot arm, gripper, and RGB-D camera nodes are running and publishing state and image topics normally.
- The AgileX CAN interface is up; for Aubo / RealMan, network or serial connections to the arm, controller, and cameras are working properly.
- Vendor Python SDKs are installed in the task Python environment, or their parent directories are listed in `environment.sdk_python_dirs` in YAML so they can be imported.
- Any additional `.so` shared libraries required by vendor SDKs can be found via system library paths or `LD_LIBRARY_PATH` set before launch. For RealMan's `rm65b_cascade`, the library directory can also be specified via `REALMAN_CASCADE_LIB` or `RM65B_CASCADE_LIB`.

See [Runtime Dependencies](docs/runtime-dependencies.md) for the full dependency list. This project does not automatically download or install vendor dependencies.

### 1.3 Task Python Dependencies

Install the common dependencies into the task Python environment specified by `environment.python` in YAML (replace the path below with your actual interpreter path):

```bash
/path/to/task-python -m pip install \
  numpy scipy "Pillow>=9.1" PyYAML "opencv-python-headless>=4.8" \
  httpx "mcp>=1.8,<2" uvicorn
```

Make sure `mcp` and `pydantic` versions in the environment are mutually compatible and importable. If OpenCV is already installed on site (such as the `opencv-python` package used in the Pika environment), there is no need to install a conflicting OpenCV package again.

### 1.4 Model and Segmentation Services

- **Planning model**: The task process calls a VLM via an OpenAI-compatible HTTP endpoint, configurable with `--base-url` and `--model`.
- **Segmentation service**: The grasping/segmentation tools for Aubo and RealMan depend on a SAM3 HTTP service, whose default address is `127.0.0.1:8790`. Override it with `--sam3-endpoint` or the environment variable `SAM3_ENDPOINT` to match your on-site service address.
- **API authentication**: Pass API keys via environment variables; do not write them into YAML. All three robots use `--api-key-env NAME` to specify the environment variable name, defaulting to `OPENAI_API_KEY` when unspecified (`run_aubo_task.sh` passes `--api-key-env AUBO_LOCAL_API_KEY` when accessing its local default service; `run_realman_task.sh` passes `--api-key-env REALMAN_LOCAL_API_KEY` when accessing its local default service and `REALMAN_LOCAL_API_KEY` is set).

---

## 2. Configuration

Configuration files are located in [`scripts/configs/`](scripts/configs/):

| Robot | Default Config File | Env Variable for Custom Config File | Env Variable to Override Task Python |
| --- | --- | --- | --- |
| AgileX | `scripts/configs/agilex.yaml` | `AGILEX_CONFIG` | `AGILEX_PYTHON` |
| Aubo | `scripts/configs/aubo.yaml` | `AUBO_CONFIG` | `AUBO_PYTHON` |
| RealMan | `scripts/configs/realman.yaml` | `REALMAN_CONFIG` | `REALMAN_PYTHON` |

You can also pass a custom configuration at runtime via `--config FILE`.

> **Important**: Python/ROS paths, camera intrinsics and extrinsics, coordinate transforms, and workspace bounds in the repository YAML files are example values from the reference deployment environment. When deploying on your own real robot, you must verify and modify each item according to your actual setup; recalibrate whenever cameras, lenses, mounting positions, or grippers are changed.

Key configuration fields:

| Field | Description |
| --- | --- |
| `environment.python` | Absolute path to the Python interpreter used by the task process |
| `environment.ros_setup` | Path to `setup.bash` of the main ROS environment |
| `environment.workspace_setups` | Ordered list of `setup.bash` files for robot, camera, gripper, and other workspaces |
| `environment.sdk_python_dirs` | Parent directories for importing vendor SDK / kinematics packages; set to `null` if already installed in the task Python environment |
| `calibration` | Camera intrinsics/extrinsics, image dimensions, and reference orientation; see also `hosts/agilex_real/config.py` for motion parameters |
| `frames` | Transform matrices from base to world and from virtual EEF to real TCP for Aubo / RealMan |
| `workspace` | TCP workspace bounds in the native base frame; RealMan additionally includes table-contact calibration records |
| `ros`, `motion`, `planner`, etc. | Topic names, joint step/velocity limits, motion convergence thresholds, and controller planning parameters |

Asset and path notes:

- Relative asset paths in YAML are resolved relative to the **`Real/` root directory**, independent of the terminal's current working directory.
- `urdf_path` in the Aubo configuration points to the calibrated URDF (or a directory containing the default model), and `meshes` points to the actual mesh directory. A default URDF and set of meshes are bundled in the repository:
  - `urdf_path`: `src/pyrualean_real/hosts/aubo_real/description/urdf/aubo_C5_10_calibrated_pika_gripper.urdf`
  - `meshes`: `src/pyrualean_real/hosts/aubo_real/description/meshes`
- When customizing Aubo's `meshes`, the directory name must be `meshes` (e.g., `description/meshes`). The loader uses its parent directory to resolve `package://aubo_description/...` references in the URDF; providing only a URDF file without mesh assets will cause model loading to fail.

---

## 3. Running Tasks

Run the following commands from the `harness/Real` directory (or invoke the scripts by their absolute paths from any other directory):

```bash
cd /path/to/ZDTaichu5.1-4B/harness/Real
```

Recommended sequence: **check help → live preview → small-amplitude single-step execution on the real robot**.

### 3.1 View Arguments (No Device Connection)

```bash
./scripts/run_agilex_task.sh --help
./scripts/run_aubo_task.sh --help
./scripts/run_realman_task.sh --help
```

### 3.2 Live Preview (Default Mode)

Without `--execute`, the task connects to and runs on the real robot, but **does not issue motion commands**:

```bash
# AgileX
./scripts/run_agilex_task.sh 'Move the left arm 5 mm along world +Y while keeping its orientation'

# Aubo
./scripts/run_aubo_task.sh 'Pick up the red cylinder'

# RealMan
export REALMAN_CASCADE_LIB=~/realman_dual_6D/Dual_RM65/rm65b_cascade/lib
./scripts/run_realman_task.sh 'Grasp the yellow cylinder and place it on the plate'
```

Preview notes:

- Preview is not offline simulation: it requires real joint feedback, camera images, kinematics models, and an available model service.
- **AgileX**: Exits after the first action passes preview, with output status `preview`.
- **Aubo / RealMan**: In preview mode, continues advancing model turns according to the task budget until the budget is exhausted or the model finishes the task.

### 3.3 Real-Robot Execution (`--execute`)

YAML does not provide an auto-execution switch; physical robot motion only occurs when `--execute` is explicitly passed. Before executing, confirm that:

1. The motion area is clear of obstacles and bystanders, the on-site hardware emergency stop is accessible and functional, and control ownership of the robot arm is correct.
2. Camera calibration, TCP/EEF transforms, and workspace boundaries match this machine.
3. Initial tests use small-amplitude motions and a small `--max-turns` budget.

```bash
# AgileX
./scripts/run_agilex_task.sh --execute --max-turns 1 'Move the left arm 5 mm along world +Y while keeping its orientation'

# Aubo
./scripts/run_aubo_task.sh --execute --max-turns 1 'Pick up the red cylinder'

# RealMan
export REALMAN_CASCADE_LIB=~/realman_dual_6D/Dual_RM65/rm65b_cascade/lib
./scripts/run_realman_task.sh --execute --max-turns 1 'Grasp the yellow cylinder and place it on the plate'
```

Example with a custom model service, budget, and output directory:

```bash
./scripts/run_realman_task.sh \
  --config scripts/configs/realman.yaml \
  --model taichu \
  --base-url http://127.0.0.1:8000/v1 \
  --max-turns 3 \
  --budget-s 600 \
  --openai-timeout-s 120 \
  --out runs/realman-check-001 \
  'Observe the plate position and describe the current gripper state'
```

Common CLI options:

| Option | Description and Default |
| --- | --- |
| `--config FILE` | Specify the robot YAML configuration |
| `--out DIR` | Output directory; **must be a new directory that does not yet exist**; defaults to `runs/<robot>-<timestamp>-<pid>/` |
| `--model NAME` | Model name |
| `--base-url URL` | Model API endpoint URL |
| `--sam3-endpoint URL` | SAM3 segmentation service URL |
| `--max-turns N` | Maximum number of tool-calling turns; default `60` |
| `--budget-s N` | Total task time budget in seconds; default `3600` |
| `--max-episode-steps N` | Maximum number of environment instructions; default `10000` |
| `--openai-timeout-s N` | Timeout per model request in seconds; default `900` for AgileX, `600` for Aubo / RealMan |
| `--execute` | Enable real-robot motion; omit for preview mode |

---

## 4. Outputs and Stopping

Run records are saved by default under `runs/<robot>-<timestamp>-<pid>/`. Main files include:

- `result.json`: Final task status, error messages, model configuration, and code paths; `host.real_machine` identifies the target robot.
- `prompt.txt`, `card.json`, `card/`: Initial prompt and task card.
- `calls.jsonl`, `tool_turns.json`: Primitive operation logs, code tool invocations, and diagnostic info.
- `openai_events.jsonl`, `messages.json`, `images/`: Model request/response events, full message history, and image records; `openai_stderr.txt` records stderr output.
- `workspace/cell_*.py`: Python code generated by the model.
  - AgileX additionally saves `events.jsonl`, `step-*/rgbd/`, and `step-*/observation/`.
  - Aubo / RealMan save intermediate process data under `steps/`.
- RealMan additionally saves `intents.jsonl` (motion targets) and `joint_feedback.jsonl` (joint feedback); if interrupted due to a hardware fault, the result status is marked `motion_aborted`.

**Result Verification and Safe Stopping Notes:**

- The real-robot backends do not provide automatic task-success evaluation; `environment_success` remains `false` by default. Results reported by the model via the `finish` tool must be verified manually on site.
- On `Ctrl+C`, receipt of a termination signal, or detection of abnormal feedback, the program stops publishing further task commands. The RealMan controller path requests the controller to stop and waits for an acknowledgment upon interruption.
- **Stopping command publication does not guarantee that the robot arm stops immediately.** Always keep hardware emergency stop devices available on site and continuously supervise the motion workspace during operation.

---

## Related Documentation

- [Runtime Dependencies](docs/runtime-dependencies.md)
- [AgileX ALOHA ROS1 Setup](docs/agilex-ros.md)
- [Pika ROS2 Software Setup](docs/pika-ros.md)
- [RealMan RM65 ROS2 Setup](docs/realman-ros.md)
- [Official PyRUA-Lean Documentation](../PyRUA-Lean/README.md)
- License and attribution: see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) in this directory
