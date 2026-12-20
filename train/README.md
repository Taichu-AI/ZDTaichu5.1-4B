# ZDTaichu5.1 training

English | [中文](README_CN.md)

This directory contains supervised fine-tuning (SFT) and robot reinforcement learning (RL) source code for ZDTaichu5.1. Both integrate custom components into their upstream frameworks. Install the local source from the appropriate subdirectory.

| Directory | Purpose | Training entry | Model bridge |
| --- | --- | --- | --- |
| [`sft/`](sft/README.md) | Full-parameter SFT on text, images, videos and tool-call conversations | `examples/models/zdtaichu5_1/run_train.sh` | MS-SWIFT + `mcore-bridge` |
| [`rl/`](rl/README.md) | Fully asynchronous LIBERO / RoboTwin RL | `examples/taichu/*_submit_megatron_async.sh` | verl + NVIDIA Megatron Bridge, vLLM rollout |
| [`data/`](data/README.md) | Separate dataset release location | Configure paths for the downloaded data | SFT dataset: `TaichuAI/ZDTaichu5.1-RUA-SFT` ([HF](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT) / [MS](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT)); RL start manifests: `TaichuAI/ZDTaichu5.1-RUA-RL` ([HF](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-RL) / [MS](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-RL)) |

All `/path/to/...`, `192.0.2.*`, `*.example.com` and `node-a/node-b` values are placeholders. Models, media, simulator resources and output locations must be accessible at their configured paths on the nodes that use them. Separate Python 3.12 environments are recommended for SFT, RL and simulation; the current RL launchers include `python3.12` in their NCCL/cuDNN paths.

Use complete Hugging Face exports containing weights, `config.json`, tokenizer, processor and their custom Python files. SFT and RL use different bridge libraries: a compatible SFT HF export can be supplied as RL's `MODEL_PATH`; native MCore checkpoints and optimizer state must be resumed through their respective frameworks.

## 1. SFT

### 1.1 Environment dependencies

First prepare CUDA/PyTorch, Transformer Engine and the required FlashAttention/GDN kernels compatible with your GPU driver. Then install the Python dependencies. Megatron Core needs the relevant GDN CP/THD implementation; its version number alone does not establish long-context parallel support.

| Dependency or constraint | Adapter requirement |
| --- | --- |
| Transformers | `>=5.17,<5.20` |
| `mcore-bridge` | `>=1.6.5`; this is the SFT bridge package |
| Megatron Core | Dependency declaration is `>=0.16`; the implementation must match the GDN, packing and TP/CP configuration |
| Visual processing | `timm` and the processor source in the model export (`decord` is only needed to decode video files; optional for image-only SFT) |
| Model configuration | `model_type=zdtaichu5_1`, `image_resolution_mode=nemotron_dynamic`, MTP=0, `video_pruning_rate=0` |
| GDN | `USE_MCORE_GDN=1`, already set by the example configuration |

Open a dedicated SFT shell at the repository root, activate its environment, then run:

```bash
cd train/sft
python -m pip install -e '.[megatron]'
python -m pip install 'transformers>=5.17,<5.20' timm decord
```

### 1.2 Launch, validate and resume

Continue in `train/sft` after installation. Replace paths and network interfaces (see [`train_config.sh`](sft/examples/models/zdtaichu5_1/train_config.sh) and [`data/README.md`](data/README.md) for all configurable parameters and data formatting); this example uses one node with eight GPUs.

```bash
export MODEL=/path/to/models/taichu5_1_sft
export DATA_MANIFEST=/path/to/swift_data/manifest.json
export OUTPUT_DIR=/path/to/outputs/sft-run
export NPROC_PER_NODE=8 TP=2 PP=1 CP=1
export SEQ_LENGTH=131072 GLOBAL_BATCH_SIZE=16 NUM_TRAIN_EPOCHS=2
export GLOO_SOCKET_IFNAME=eth0 NCCL_SOCKET_IFNAME=eth0

# Read the model configuration/manifest and print arguments without training.
NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 \
  bash examples/models/zdtaichu5_1/run_train.sh --dry-run

# Start training.
NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 \
  bash examples/models/zdtaichu5_1/run_train.sh
```

For multiple nodes, use matching model/data/output paths, GPU topology and environments. Set the same `NNODES`, `MASTER_ADDR` and `MASTER_PORT`, with a distinct `NODE_RANK` on each node. For two nodes, run these commands separately:

```bash
# Node A: replace 192.0.2.10 with the actual master address.
NNODES=2 NODE_RANK=0 MASTER_ADDR=192.0.2.10 \
  bash examples/models/zdtaichu5_1/run_train.sh
# Node B: execute on the other node.
NNODES=2 NODE_RANK=1 MASTER_ADDR=192.0.2.10 \
  bash examples/models/zdtaichu5_1/run_train.sh
```

The optional SSH controller is `train_control.sh`. Configure `NODES`, `SSH_USER`, and `VENV_PATH` or `CONDA_SH/CONDA_ENV` in `train_config.sh`. It requires root, logs in through `root@node` and switches to the training account. Inspect `train_control.sh start --dry-run` before using `start/status/stop`. Direct `run_train.sh` execution uses the current environment and does not require this controller.

Once models and media are available, optionally check real decoding, templates and collation for a few rows:

```bash
python examples/models/zdtaichu5_1/validate_data.py \
  --manifest "$DATA_MANIFEST" --model "$MODEL" \
  --max-length "$SEQ_LENGTH" --cp-size "$CP" --output /path/to/data-check.json
```

Neither `--dry-run` nor CPU data validation runs model forward/backward. Validate a short GPU sequence before increasing sequence length and TP/CP.

To resume training state saved by this framework, retain the original output directory, datasets and parallel configuration:

```bash
MCORE_MODEL=/path/to/swift-checkpoint FINETUNE=false \
  bash examples/models/zdtaichu5_1/run_train.sh
```

The number of packed steps in a streaming epoch is unknown in advance. The launcher derives a `train_iters` safety cap, which also drives cosine scheduling. HF initialization restores model weights only; verify streaming-data resume position separately.

## 2. RL: LIBERO / RoboTwin

### 2.1 Environment and external dependencies

In a separate RL environment, first install a compatible GPU model runtime stack. Then, from a fresh shell at the repository root:

```bash
cd train/rl
python -m pip install -e .
python -m pip install PyYAML timm swanlab
cp examples/taichu/runtime_env_async.example.yaml examples/taichu/runtime_env_async.yaml
```

| Dependency | Purpose and configuration |
| --- | --- |
| CUDA/PyTorch, NCCL, cuDNN, Transformer Engine, FlashAttention/GDN kernels | Megatron training; configure `CUDA_HOME` and compatible stacks on all nodes |
| NVIDIA Megatron Bridge + Megatron Core | Official Megatron Bridge (e.g. `0.4.0`) works directly; ZDTaichu5.1 model and bridge are bundled in `verl.models.mcore.zdtaichu5_1` (default `MBRIDGE_EXTERNAL_LIB=verl.models.mcore.zdtaichu5_1`) and auto-register on load |
| vLLM supporting `ZDTaichu5_1_ForConditionalGeneration` | Rollout inference with the corresponding model/multimodal implementation (prebuilt `vllm-openai` Docker images for x86_64 / ARM64 / Hygon DCU are listed in the [root README](../README.md#3-online-serving-with-vllm-docker)) |
| Ray | Match submitter, head and worker versions; start the cluster beforehand and expose its Dashboard/Jobs HTTP address |
| CuPy | Required by the default NCCL checkpoint/weight-sync backend; install a CUDA-compatible build or set `CUPY_PACKAGE_ROOT` to existing compatible CuPy packages |
| PyRUA-Lean, RPent | Tool calls, robot episodes and simulation integration; set `PYRUA_ROOT` (e.g. `../../harness/PyRUA-Lean`) / `RPENT_ROOT` and follow their installation instructions for each required environment |
| Simulator environments/resources | Separate LIBERO/LIBERO-PRO or RoboTwin Python, initial states, rendering and assets, as listed below |
| Node.js, DSH CLI and critic service | Training critic is enabled by default; configure executables, endpoint and credentials readable on the nodes |
| SwanLab | Default logging is `[console,swanlab]`; use `TRAINER_LOGGER='[console]'` for console-only logging |

The external bridge, matching vLLM model implementation, PyRUA/RPent, simulator assets and service credentials are not bundled. Installing verl alone does not deploy these resources.

For environment reproduction, package metadata on the inspection host reports PyTorch `2.11.0`, Transformers `5.18.0`, vLLM `0.26.0`, Ray `2.59.0`, Megatron Core `0.18.0rc0`, NVIDIA Megatron Bridge `0.4.0` and FlashAttention `2.8.3`. Version numbers do not identify external custom patches or constitute an end-to-end GPU validation in this documentation update. The generic `vllm` extra in `rl/setup.py` still constrains vLLM to `<=0.12.0`; account for this difference when reusing the matching runtime stack and avoid replacing a configured vLLM through that extra.

### 2.2 Submit training

Continue in `train/rl` after installation. First configure node/GPU/simulator concurrency settings in the [LIBERO](rl/examples/taichu/libero_submit_megatron_async.sh) or [RoboTwin](rl/examples/taichu/robotwin_submit_megatron_async.sh) submit script (download `TaichuAI/ZDTaichu5.1-RUA-RL` via [`data/README.md`](data/README.md) and set `DATA_ROOT`), then set common dependencies and the critic:

```bash
export VERL_ENV_PREFIX=/path/to/envs/verl
export PYRUA_ROOT=/path/to/PyRUA-Lean
export RPENT_ROOT=/path/to/RPent
export MODEL_PATH=/path/to/models/taichu5_1_sft
export CUDA_HOME=/usr/local/cuda
export RAY_JOB_ADDRESS=http://ray-head.example.com:8265
export TRAIN_NODE_ADDRS_JSON='["192.0.2.10"]'
export ROLLOUT_NODE_ADDRS_JSON='["192.0.2.11","192.0.2.12","192.0.2.13","192.0.2.14"]'
export TRAIN_NNODES=1 ROLLOUT_NNODES=4
export N_GPUS_TRAINING=8 N_GPUS_ROLLOUT=8
export DSH_ENDPOINT=http://critic.example.com:18009/v1
export DSH_BIN=/path/to/bin/dsh
export DSH_NODE_BIN_DIR=/path/to/node/bin
export DSH_CREDENTIAL_FILE=/path/to/private/credentials.yaml
```

LIBERO:

```bash
export CAPTAIN_ROOT=/path/to/libero-resources
export LIBERO_CONFIG_PATH=/path/to/libero-config
export LIBERO_START_POOL=/path/to/libero/start-pool.json
export LIBERO_SIM_PYTHON=/path/to/envs/libero/bin/python
export LIBERO_SAM3_ENDPOINT=http://sam3.example.com:28000
export RUN_NAME=libero-first-run

DRY_RUN_CONFIG=True bash examples/taichu/libero_submit_megatron_async.sh
bash examples/taichu/libero_submit_megatron_async.sh
```

RoboTwin, using its own run name and script configuration matched to your allocation:

```bash
export ROBOTWIN_SIM_PYTHON=/path/to/envs/robotwin/bin/python
export ROBOTWIN_ASSETS_PATH=/path/to/assets/robotwin
export RUN_NAME=robotwin-first-run

DRY_RUN_CONFIG=True bash examples/taichu/robotwin_submit_megatron_async.sh
bash examples/taichu/robotwin_submit_megatron_async.sh
```

`DRY_RUN_CONFIG=True` generates and prints configuration without submitting a Ray job. It still reads runtime YAML and executes Python configuration preparation; LIBERO also reads resource configuration and invokes its simulator interpreter to locate LIBERO-PRO. Prepare dependencies/resources first. `RAY_JOB_ADDRESS` can be omitted for configuration inspection.

The scripts call `ray job submit` directly and do not start, stop or rebuild the Ray cluster. `launch_config.py` creates `agent_loop.yaml`, runtime and related simulator configurations in the run directory. Referenced Python, external libraries, output paths and credential files must be accessible on target nodes. Keep authentication in local unpublished runtime YAML or credential files.

### 2.3 Logs, validation and resume

Set `RAY_JOB_ID` to choose a submission ID, or let Ray generate one. Use the Ray CLI after submission:

```bash
submission_id=your-submission-id
ray job status --address="$RAY_JOB_ADDRESS" "$submission_id"
ray job logs --address="$RAY_JOB_ADDRESS" --follow "$submission_id"
ray job stop --address="$RAY_JOB_ADDRESS" "$submission_id"
```

Outputs are stored under each script's `OUTPUT_ROOT/RUN_NAME`, including configurations, episodes, checkpoints and replay/difficulty state. Use a new run name for the current training policy. To resume a compatible run created by this version, retain its `OUTPUT_ROOT`, `RUN_NAME` and related state:

```bash
RESUME_MODE=auto bash examples/taichu/libero_submit_megatron_async.sh
# Use robotwin_submit_megatron_async.sh for RoboTwin; it also accepts RESUME_STEP/RESUME_FROM_PATH.
```

Validation uses fixed held-out starts, reports native success and does not invoke the LLM critic. See the [LIBERO](rl/examples/taichu/libero.md), [RoboTwin](rl/examples/taichu/robotwin.md) and [existing validation records](rl/docs/VALIDATION.md).

## 3. Publication scope

Both subdirectories retain upstream licenses and attribution: [SFT LICENSE](sft/LICENSE), [RL LICENSE](rl/LICENSE), [RL Notice](rl/Notice.txt). Training outputs, weights, datasets, machine-local environments and credentials are excluded; SFT and RL datasets are hosted separately on Hugging Face and ModelScope (see [`data/README.md`](data/README.md)). External model bridges, simulator resources and services still require deployment.
