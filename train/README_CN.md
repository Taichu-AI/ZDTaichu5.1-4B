# ZDTaichu5.1 训练代码

[English](README.md) | 中文

本目录包含 ZDTaichu5.1 的监督微调（SFT）与机器人强化学习（RL）源码。两部分均在原框架中接入定制能力，使用时需要从对应子目录安装本地源码。

| 目录 | 用途 | 训练入口 | 模型桥接 |
| --- | --- | --- | --- |
| [`sft/`](sft/README_CN.md) | 文本、图像、视频与工具调用对话的全参数 SFT | `examples/models/zdtaichu5_1/run_train.sh` | MS-SWIFT + `mcore-bridge` |
| [`rl/`](rl/README.md) | LIBERO / RoboTwin 完全异步机器人 RL | `examples/taichu/*_submit_megatron_async.sh` | verl + NVIDIA Megatron Bridge，vLLM 采样 |
| [`data/`](data/README.md) | 独立数据发布位置 | 按实际下载的数据设置路径 | SFT 数据集：`TaichuAI/ZDTaichu5.1-RUA-SFT`（[HF](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT) / [MS](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT)）；RL 起点清单：`TaichuAI/ZDTaichu5.1-RUA-RL`（[HF](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-RL) / [MS](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-RL)） |

所有 `/path/to/...`、`192.0.2.*`、`*.example.com`、`node-a/node-b` 均为占位配置。模型、媒体、仿真资源和输出目录需要在使用它们的节点上以配置中的路径可访问。建议分别建立 Python 3.12 的 SFT、RL 和仿真环境；当前 RL 启动器的 NCCL/cuDNN 路径包含 `python3.12`。

模型使用完整的 Hugging Face 导出目录，包含权重、`config.json`、tokenizer、processor 及其自定义 Python 文件。SFT 与 RL 使用不同桥接库：后续 RL 可以将兼容的 SFT HF 导出设置为 `MODEL_PATH`，原生 MCore checkpoint 和 optimizer 状态需要按各自框架恢复。

## 1. SFT

### 1.1 环境依赖

先准备与 GPU 驱动匹配的 CUDA/PyTorch、Transformer Engine 和所需的 FlashAttention/GDN 内核，再安装 Python 层依赖。Megatron Core 需包含 GDN CP/THD 实现，单看版本号不能保证长序列并行能力。

| 依赖或约束 | 当前适配要求 |
| --- | --- |
| Transformers | `>=5.17,<5.20` |
| `mcore-bridge` | `>=1.6.5`；SFT 使用该包 |
| Megatron Core | 依赖声明 `>=0.16`；具体实现需与 GDN、packing、TP/CP 配置匹配 |
| 视觉处理 | `timm`、模型导出内的 processor 源码（`decord` 仅在视频训练时用于解码，纯图像 SFT 可选） |
| 模型配置 | `model_type=zdtaichu5_1`、`image_resolution_mode=nemotron_dynamic`、`MTP=0`、`video_pruning_rate=0` |
| GDN | `USE_MCORE_GDN=1`，示例配置已设置 |

在仓库根目录打开 SFT 专用终端，激活环境后执行：

```bash
cd train/sft
python -m pip install -e '.[megatron]'
python -m pip install 'transformers>=5.17,<5.20' timm decord
```

### 1.2 启动、验证与恢复

以下命令接续 SFT 安装步骤，在 `train/sft` 执行。将路径和网卡改为实际值（完整可配参数见 [`train_config.sh`](sft/examples/models/zdtaichu5_1/train_config.sh)，数据下载与格式见 [`data/README.md`](data/README.md)）；示例使用单机 8 卡。

```bash
export MODEL=/path/to/models/taichu5_1_sft
export DATA_MANIFEST=/path/to/swift_data/manifest.json
export OUTPUT_DIR=/path/to/outputs/sft-run
export NPROC_PER_NODE=8 TP=2 PP=1 CP=1
export SEQ_LENGTH=131072 GLOBAL_BATCH_SIZE=16 NUM_TRAIN_EPOCHS=2
export GLOO_SOCKET_IFNAME=eth0 NCCL_SOCKET_IFNAME=eth0

# 读取模型配置和数据清单，打印启动参数；不启动训练。
NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 \
  bash examples/models/zdtaichu5_1/run_train.sh --dry-run

# 正式训练。
NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 \
  bash examples/models/zdtaichu5_1/run_train.sh
```

多机时，各节点配置相同的模型、数据、输出目录、GPU 拓扑和环境，设置相同的 `NNODES` / `MASTER_ADDR` / `MASTER_PORT`，以及不同的 `NODE_RANK`，分别执行入口。例如两台机器分别执行：

```bash
# 节点 A：192.0.2.10 需要换成实际主节点地址。
NNODES=2 NODE_RANK=0 MASTER_ADDR=192.0.2.10 \
  bash examples/models/zdtaichu5_1/run_train.sh
# 节点 B：在另一个节点执行。
NNODES=2 NODE_RANK=1 MASTER_ADDR=192.0.2.10 \
  bash examples/models/zdtaichu5_1/run_train.sh
```

可选 SSH 控制器为 `train_control.sh`。先在 `train_config.sh` 配置 `NODES`、`SSH_USER`、`VENV_PATH` 或 `CONDA_SH/CONDA_ENV`；脚本要求以 root 执行，通过 `root@node` 登录后切换训练账户。先用 `train_control.sh start --dry-run` 查看派发命令，再使用 `start/status/stop`。直接执行 `run_train.sh` 使用当前环境，无需这个控制器。

模型与媒体准备好后，可额外检查前几条数据的真实解码、模板和 collation：

```bash
python examples/models/zdtaichu5_1/validate_data.py \
  --manifest "$DATA_MANIFEST" --model "$MODEL" \
  --max-length "$SEQ_LENGTH" --cp-size "$CP" --output /path/to/data-check.json
```

`--dry-run` 和 CPU 数据检查不执行模型 forward/backward。短序列 GPU 检查通过后再扩大序列长度与 TP/CP。

恢复本框架保存的训练状态时，保留原输出目录、数据和并行配置：

```bash
MCORE_MODEL=/path/to/swift-checkpoint FINETUNE=false \
  bash examples/models/zdtaichu5_1/run_train.sh
```

流式 epoch 的 packed step 数事前未知；启动器自动计算 `train_iters` 保护上限，cosine 调度也使用该上限。HF 权重初始化只恢复模型权重；流式数据恢复位置需要单独核对。

## 2. RL：LIBERO / RoboTwin

### 2.1 环境和外部依赖

在独立 RL 环境中，先部署兼容的 GPU 模型运行栈，再从仓库根目录执行：

```bash
cd train/rl
python -m pip install -e .
python -m pip install PyYAML timm swanlab
cp examples/taichu/runtime_env_async.example.yaml examples/taichu/runtime_env_async.yaml
```

| 依赖 | 用途与配置 |
| --- | --- |
| CUDA/PyTorch、NCCL、cuDNN、Transformer Engine、FlashAttention/GDN 内核 | Megatron 训练；配置 `CUDA_HOME`，各节点需使用相容的运行栈 |
| NVIDIA Megatron Bridge + Megatron Core | 官方 Megatron Bridge（如 `0.4.0`）即可；ZDTaichu5.1 模型与 bridge 已内置在 `verl.models.mcore.zdtaichu5_1` 中（默认 `MBRIDGE_EXTERNAL_LIB=verl.models.mcore.zdtaichu5_1`），加载时自动注册 |
| 支持 `ZDTaichu5_1_ForConditionalGeneration` 的 vLLM | rollout 推理；需要配套的模型/多模态支持（x86_64 / ARM64 / 海光预构建 `vllm-openai` Docker 镜像见[主仓库 README](../README_CN.md#3-vllm-在线服务部署docker-镜像)） |
| Ray | 提交端、head 和 worker 版本一致；集群预先启动并暴露 Dashboard/Jobs HTTP 地址 |
| CuPy | 默认 NCCL checkpoint/权重同步后端需要；安装匹配 CUDA 的版本，或设置 `CUPY_PACKAGE_ROOT` 指向兼容的已有 CuPy 包目录 |
| PyRUA-Lean、RPent | 工具调用、机器人 episode 与仿真接入；设置 `PYRUA_ROOT`（如 `../../harness/PyRUA-Lean`）、`RPENT_ROOT`，并按各项目说明安装到所需环境 |
| 仿真环境与资源 | LIBERO/LIBERO-PRO 或 RoboTwin 的独立 Python、初始状态、渲染及资产依赖，见下表 |
| Node.js、DSH CLI 与 critic 服务 | 默认开启训练 critic；配置可执行文件、端点和节点可读的凭据文件 |
| SwanLab | 默认日志后端为 `[console,swanlab]`；只需控制台时可设置 `TRAINER_LOGGER='[console]'` |

本仓库未打包外部桥接库、vLLM 的配套模型适配、PyRUA/RPent、仿真资产和服务凭据。仅安装 verl 不能完成这些外部资源的部署。

供环境复现时核对：检查主机的 RL 环境包元数据为 PyTorch `2.11.0`、Transformers `5.18.0`、vLLM `0.26.0`、Ray `2.59.0`、Megatron Core `0.18.0rc0`、NVIDIA Megatron Bridge `0.4.0`、FlashAttention `2.8.3`。这些版本号不包含外部定制补丁信息，也不是本次完整 GPU 训练验收结果。`rl/setup.py` 的通用 `vllm` extra 仍限定 `<=0.12.0`；复用配套模型运行栈时需核对该差异，避免用该 extra 覆盖已配置的 vLLM。

### 2.2 提交训练

以下命令接续 RL 安装步骤，在 `train/rl` 执行。首先按集群资源修改 [LIBERO 提交脚本](rl/examples/taichu/libero_submit_megatron_async.sh) 或 [RoboTwin 提交脚本](rl/examples/taichu/robotwin_submit_megatron_async.sh) 中的节点/GPU/仿真并发配置（按 [`data/README.md`](data/README.md) 下载 `TaichuAI/ZDTaichu5.1-RUA-RL` 并设置 `DATA_ROOT`），再配置公共依赖与 critic：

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

LIBERO：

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

RoboTwin（使用自己的运行名；按实际分配配置对应脚本）：

```bash
export ROBOTWIN_SIM_PYTHON=/path/to/envs/robotwin/bin/python
export ROBOTWIN_ASSETS_PATH=/path/to/assets/robotwin
export RUN_NAME=robotwin-first-run

DRY_RUN_CONFIG=True bash examples/taichu/robotwin_submit_megatron_async.sh
bash examples/taichu/robotwin_submit_megatron_async.sh
```

`DRY_RUN_CONFIG=True` 生成并打印配置，不提交 Ray job；它仍读取 runtime YAML 并执行 Python 配置准备，LIBERO 还要读取资源配置、调用仿真解释器定位 LIBERO-PRO。因此应先准备依赖与资源。可不设置 `RAY_JOB_ADDRESS` 做配置检查。

提交脚本直接调用 `ray job submit`，不启动、停止或重建 Ray 集群。`launch_config.py` 会在运行目录生成 `agent_loop.yaml`、runtime 环境和相关仿真配置。运行环境中引用的 Python、外部库、输出路径和凭据文件需在目标节点可读；认证信息仅放在本地未发布的 runtime YAML 或凭据文件中。

### 2.3 日志、验证与恢复

`RAY_JOB_ID` 可自定义提交 ID；留空由 Ray 生成。任务提交后使用 Ray CLI：

```bash
submission_id=your-submission-id
ray job status --address="$RAY_JOB_ADDRESS" "$submission_id"
ray job logs --address="$RAY_JOB_ADDRESS" --follow "$submission_id"
ray job stop --address="$RAY_JOB_ADDRESS" "$submission_id"
```

训练结果位于各脚本的 `OUTPUT_ROOT/RUN_NAME`，包含配置、episodes、checkpoints 和回放/难度状态。首次使用当前训练策略请设置新运行名；恢复本版本的兼容运行时，保留原 `OUTPUT_ROOT`、`RUN_NAME` 和相关状态：

```bash
RESUME_MODE=auto bash examples/taichu/libero_submit_megatron_async.sh
# RoboTwin 使用对应的 robotwin_submit_megatron_async.sh；也支持 RESUME_STEP/RESUME_FROM_PATH。
```

验证使用固定验证起点，报告原生成功率，不调用 LLM critic。更多说明见 [LIBERO](rl/examples/taichu/libero.md)、[RoboTwin](rl/examples/taichu/robotwin.md)与[现有验证记录](rl/docs/VALIDATION.md)。

## 3. 发布范围

两个子目录保留上游许可证与署名：[SFT LICENSE](sft/LICENSE)、[RL LICENSE](rl/LICENSE)、[RL Notice](rl/Notice.txt)。训练输出、模型权重、数据集、本机环境和凭据未包含在发布副本中；SFT 与 RL 数据集均单独托管于 Hugging Face 与 ModelScope（详见 [`data/README.md`](data/README.md)）。外部模型桥接、仿真资源和服务仍需部署。
