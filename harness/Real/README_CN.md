# 真机部署与任务执行

[English](README.md) | 中文

`Real` 是基于 **PyRUA-Lean** 的真机任务扩展，支持 **AgileX ALOHA（Piper 双臂）**、**Aubo C5** 和 **RealMan RM65-B**。本目录提供机器人驱动、观测适配、标定配置和启动脚本，模型循环、Python工具与任务记录直接复用相邻的 `../PyRUA-Lean`。`PyRUA-Lean` 无需修改，也不需要安装到 Python 环境中。`Real` 使用独立包名 `pyrualean_real`，不会覆盖官方包。

## 支持的机器人

| 机器人平台 | 构型 | 夹爪 | 相机 | ROS 环境 |
| --- | --- | --- | --- | --- |
| AgileX ALOHA（Piper） | 双臂 | 本体夹爪 | 头部、左腕、右腕（RGB-D） | ROS 1 Noetic |
| Aubo C5 | 单臂 | Pika | 腕部（RGB-D） | ROS 2 Humble |
| RealMan RM65-B | 单臂 | Pika | 腕部（RGB-D） | ROS 2 Humble |

https://github.com/user-attachments/assets/57d5e49d-b9d7-41b9-9b04-e4b4a4f3e7fd


## 目录与调用关系

```text
harness/
├── PyRUA-Lean/                         
│   └── src/pyrualean/
│       ├── play.py                     # play_episode 任务循环
│       ├── arms.py                     # ArmToolkit 与代码工具执行
│       └── openai_runtime.py           # 模型与工具调用循环
└── Real/
    ├── launch.py                       # 真机入口，定位并加载官方包
    ├── scripts/
    │   ├── run_agilex_task.sh          # AgileX 启动脚本
    │   ├── run_aubo_task.sh            # Aubo 启动脚本
    │   ├── run_realman_task.sh         # RealMan 启动脚本
    │   └── configs/                    # 各机器人 YAML 配置
    ├── src/pyrualean_real/
    │   ├── bootstrap.py                # 官方包定位与来源检查
    │   ├── play.py                     # 真机 CLI
    │   ├── runtime.py                  # 后端选择、诊断与结果汇总
    │   └── hosts/                      # 各机器人后端、适配器与公共模块
    └── docs/                           # ROS驱动安装说明
```

单次任务的调用链如下：

```text
run_<robot>_task.sh
  → launch.py → pyrualean_real.play
  → pyrualean.play.play_episode
  → ArmToolkit / OpenAI 模型循环
  → Real 中对应机器人的 Backend / Hardware
```

---

## 1. 环境准备

### 1.1 目录与基础 Python

1. 保持 `Real` 与 `PyRUA-Lean` 为同级目录。若官方仓库位于其他位置，设置环境变量指向其仓库根目录（该目录下需包含 `src/pyrualean/`）：

   ```bash
   export PYRUALEAN_OFFICIAL_ROOT=/path/to/PyRUA-Lean
   ```

2. 准备一个 **Python 3.10+** 的基础解释器并安装 `PyYAML`，启动脚本用它读取 YAML 配置。默认使用 `python3`，可通过 `PYRUA_CONFIG_PYTHON` 指定：

   ```bash
   python3 -m pip install PyYAML
   ```

3. 准备运行任务的真机 Python 环境（由 YAML 的 `environment.python` 指定），要求 Python ≥ 3.10，并与 ROS、厂商 SDK 及二进制库的 ABI 兼容。启动脚本无需预先 `pip install` 本项目或官方仓库。

### 1.2 ROS 与机器人驱动

按目标机器人安装并配置对应的 ROS 环境和驱动：

| 机器人 | ROS / 驱动安装文档 | 任务运行所需的主要组件 |
| --- | --- | --- |
| AgileX ALOHA | [AgileX ALOHA ROS1 配置](docs/agilex-ros.md) | ROS Noetic、Piper 控制工作空间、相机工作空间、CAN 接口配置 |
| Aubo C5 | [Pika ROS2 配置](docs/pika-ros.md) | ROS 2 Humble、Pika 工作空间（含 `data_msgs`）、夹爪与相机节点、`pyaubo_sdk`、Pinocchio |
| RealMan RM65-B | [Pika ROS2 配置](docs/pika-ros.md)、[RealMan RM65 ROS2 配置](docs/realman-ros.md) | ROS 2 Humble、Pika 工作空间、`rm_ros_interfaces`、`rm_driver`、RealMan 控制器与 `rm65b_cascade` 运动学库 |

启动任务前，请确认：

- 机械臂、夹爪和 RGB-D 相机节点已启动，状态与图像话题正常发布。
- AgileX 的 CAN 接口已激活；Aubo / RealMan 的机械臂、控制器和相机网络或串口连接正常。
- 厂商 Python SDK 已安装到任务 Python 环境，或在 YAML 的 `environment.sdk_python_dirs` 中配置了可导入该模块的父目录。
- 厂商 SDK 依赖的额外 `.so` 动态库可通过系统库路径或启动前的 `LD_LIBRARY_PATH` 找到。RealMan 的 `rm65b_cascade` 还可通过 `REALMAN_CASCADE_LIB` 或 `RM65B_CASCADE_LIB` 指定库目录。

完整依赖清单见[运行依赖说明](docs/runtime-dependencies.md)。项目不会自动下载或安装厂商依赖。

### 1.3 任务 Python 依赖

在 YAML 中 `environment.python` 指定的任务 Python 环境中安装通用依赖（将下方路径替换为实际解释器路径）：

```bash
/path/to/task-python -m pip install \
  numpy scipy "Pillow>=9.1" PyYAML "opencv-python-headless>=4.8" \
  httpx "mcp>=1.8,<2" uvicorn
```

确保环境中 `mcp`、`pydantic` 版本相互兼容且能正常导入。若现场已安装 OpenCV（如 Pika 环境使用的 `opencv-python`），无需重复安装冲突的 OpenCV 包。

### 1.4 模型与分割服务

- **规划模型**：任务进程通过OpenAI兼容HTTP接口调用VLM模型，可用 `--base-url` 和 `--model` 指定。
- **分割服务**：Aubo 和 RealMan 的抓取/分割工具依赖 SAM3 HTTP 服务，默认地址为 `127.0.0.1:8790`。请按现场服务地址通过 `--sam3-endpoint` 或环境变量 `SAM3_ENDPOINT` 覆盖。
- **接口鉴权**：API Key 请通过环境变量传入，不要写入 YAML。三个机器人统一通过 `--api-key-env NAME` 指定环境变量名，未指定时默认读取 `OPENAI_API_KEY`（`run_aubo_task.sh` 访问本地默认服务时会传入 `--api-key-env AUBO_LOCAL_API_KEY`；`run_realman_task.sh` 访问本地默认服务且设置了 `REALMAN_LOCAL_API_KEY` 时会传入 `--api-key-env REALMAN_LOCAL_API_KEY`）。

---

## 2. 修改配置

配置文件位于 [`scripts/configs/`](scripts/configs/)：

| 机器人 | 默认配置文件 | 指定配置文件的环境变量 | 临时覆盖任务 Python 的环境变量 |
| --- | --- | --- | --- |
| AgileX | `scripts/configs/agilex.yaml` | `AGILEX_CONFIG` | `AGILEX_PYTHON` |
| Aubo | `scripts/configs/aubo.yaml` | `AUBO_CONFIG` | `AUBO_PYTHON` |
| RealMan | `scripts/configs/realman.yaml` | `REALMAN_CONFIG` | `REALMAN_PYTHON` |

也可在运行时通过 `--config FILE` 传入自定义配置。

> **重要**：仓库内 YAML 中的 Python/ROS 路径、相机内外参、坐标变换和工作空间范围是参考部署环境的示例值。部署到自己的真机时，必须逐项核实并按现场情况修改；更换相机、镜头、安装位置或夹爪后应重新标定。

主要配置字段：

| 字段 | 说明 |
| --- | --- |
| `environment.python` | 任务进程使用的 Python 解释器绝对路径 |
| `environment.ros_setup` | ROS 主环境的 `setup.bash` 路径 |
| `environment.workspace_setups` | 按顺序加载的机器人、相机、夹爪等工作空间 `setup.bash` 列表 |
| `environment.sdk_python_dirs` | 厂商 SDK / 运动学包的导入父目录；已安装到任务 Python 环境时设为 `null` |
| `calibration` | 相机内外参、图像尺寸与参考方向；运动参数还可参考 `hosts/agilex_real/config.py` |
| `frames` | Aubo / RealMan 的基座到世界、虚拟 EEF 到真实 TCP 的变换矩阵 |
| `workspace` | 原生基座坐标系下的 TCP 工作空间范围；RealMan 另含台面接触标定记录 |
| `ros`、`motion`、`planner` 等 | 话题名称、关节步长/速度限制、运动到位阈值与控制器规划参数 |

资源与路径注意事项：

- YAML 中的相对资源路径以 **`Real/` 根目录**为基准解析，与终端当前工作目录无关。
- Aubo 配置中的 `urdf_path` 指向标定 URDF（或包含默认模型的目录），`meshes` 指向实际的 mesh 目录。仓库已内置一套默认 URDF 和 mesh：
  - `urdf_path`: `src/pyrualean_real/hosts/aubo_real/description/urdf/aubo_C5_10_calibrated_pika_gripper.urdf`
  - `meshes`: `src/pyrualean_real/hosts/aubo_real/description/meshes`
- 自定义 Aubo `meshes` 时，该目录名必须为 `meshes`（例如 `description/meshes`）。加载器使用其父目录解析 URDF 中的 `package://aubo_description/...` 引用；只提供 URDF 文件而缺少 mesh 资源会导致模型加载失败。

---

## 3. 运行任务

以下命令均在 `harness/Real` 目录下执行（也可从其他目录使用脚本的绝对路径调用）：

```bash
cd /path/to/ZDTaichu5.1-4B/harness/Real
```

推荐顺序：**查看帮助 → 实时预检 → 小幅度单步真机执行**。

### 3.1 查看参数（不连接设备）

```bash
./scripts/run_agilex_task.sh --help
./scripts/run_aubo_task.sh --help
./scripts/run_realman_task.sh --help
```

### 3.2 实时预检（默认模式）

不传 `--execute` 时，任务连接真机并运行，但**不下发运动命令**：

```bash
# AgileX
./scripts/run_agilex_task.sh '左臂保持姿态沿世界 +Y 移动 5 毫米'

# Aubo
./scripts/run_aubo_task.sh '拿起红色圆柱'

# RealMan
export REALMAN_CASCADE_LIB=~/realman_dual_6D/Dual_RM65/rm65b_cascade/lib
./scripts/run_realman_task.sh '抓取黄色圆柱体，放在盘子中'
```

预检说明：

- 预检不是离线模拟：需要真实的关节反馈、相机画面、运动学模型以及可用的模型服务。
- **AgileX**：第一个动作预检通过后即结束，输出状态为 `preview`。
- **Aubo / RealMan**：在预检模式下会继续按任务预算推进模型回合，直到预算耗尽或模型结束任务。

### 3.3 真机执行（`--execute`）

YAML 中不提供自动执行开关，只有显式传入 `--execute` 才会驱动物理机械臂运动。执行前请确认：

1. 运动区域内无障碍物和无关人员，现场硬件急停可用，机械臂控制权归属正确。
2. 相机标定、TCP/EEF 变换和工作空间边界与本机一致。
3. 首次测试使用小幅度动作和较小的 `--max-turns` 预算。

```bash
# AgileX
./scripts/run_agilex_task.sh --execute --max-turns 1 '左臂保持姿态沿世界 +Y 移动 5 毫米'

# Aubo
./scripts/run_aubo_task.sh --execute --max-turns 1 '拿起红色圆柱'

# RealMan
export REALMAN_CASCADE_LIB=~/realman_dual_6D/Dual_RM65/rm65b_cascade/lib
./scripts/run_realman_task.sh --execute --max-turns 1 '抓取黄色圆柱体，放在盘子中'
```

自定义模型服务、预算和输出目录的示例：

```bash
./scripts/run_realman_task.sh \
  --config scripts/configs/realman.yaml \
  --model taichu \
  --base-url http://127.0.0.1:8000/v1 \
  --max-turns 3 \
  --budget-s 600 \
  --openai-timeout-s 120 \
  --out runs/realman-check-001 \
  '观察盘子位置并描述当前夹爪状态'
```

常用命令行选项：

| 选项 | 说明与默认值 |
| --- | --- |
| `--config FILE` | 指定机器人 YAML 配置 |
| `--out DIR` | 输出目录，**必须是尚不存在的新目录**；默认 `runs/<机器人>-时间戳-进程号/` |
| `--model NAME` |  模型名称 |
| `--base-url URL` |模型接口地址 |
| `--sam3-endpoint URL` | SAM3 分割服务地址 |
| `--max-turns N` | 最大工具调用轮数，默认 `60` |
| `--budget-s N` | 任务总时间预算（秒），默认 `3600` |
| `--max-episode-steps N` | 最大环境指令条数，默认 `10000` |
| `--openai-timeout-s N` | 单次模型请求超时时间（秒），AgileX 默认 `900`，Aubo / RealMan 默认 `600` |
| `--execute` | 开启真机运动；不传则为预检模式 |

---

## 4. 输出与停止

默认运行记录保存在 `runs/<机器人>-<时间戳>-<进程号>/` 下，主要文件包括：

- `result.json`：任务结束状态、错误信息、模型配置及代码路径；`host.real_machine` 标识目标机器人。
- `prompt.txt`、`card.json`、`card/`：初始提示词与任务卡。
- `calls.jsonl`、`tool_turns.json`：原子操作记录、代码工具调用与诊断信息。
- `openai_events.jsonl`、`messages.json`、`images/`：模型请求/响应事件、完整消息和图像记录；`openai_stderr.txt` 记录错误输出。
- `workspace/cell_*.py`：模型生成的 Python 代码。
  - AgileX 额外保存 `events.jsonl`、`step-*/rgbd/` 和 `step-*/observation/`。
  - Aubo / RealMan 将过程数据保存在 `steps/`。
- RealMan 额外保存 `intents.jsonl`（运动目标）和 `joint_feedback.jsonl`（关节反馈）；硬件异常导致中断时，结果状态标记为 `motion_aborted`。

**结果判定与安全停止须知：**

- 真机后端不提供自动任务成功判定，`environment_success` 默认保持为 `false`；模型通过 `finish` 工具报告的结果需要人工现场核对。
- 按 `Ctrl+C`、收到终止信号或检测到反馈异常时，程序会停止继续发布任务指令。RealMan 控制器路径在中断时会请求控制器停止并等待回执。
- **停止发布指令不等于机械臂一定立即停止。** 现场必须保留硬件急停装置，并在运行时持续监护运动空间。

---

## 相关文档

- [运行依赖说明](docs/runtime-dependencies.md)
- [AgileX ALOHA ROS1 Setup](docs/agilex-ros.md)
- [Pika ROS2 Software Setup](docs/pika-ros.md)
- [RealMan RM65 ROS2 Setup](docs/realman-ros.md)
- [官方 PyRUA-Lean 文档](../PyRUA-Lean/README.md)
- 许可证与归属：见本目录 [`LICENSE`](LICENSE) 和 [`NOTICE`](NOTICE)
