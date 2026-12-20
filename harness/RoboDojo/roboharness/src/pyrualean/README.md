> 当前 Actor / Debugger 运行入口请先读 [Physical 完整流程](../../docs/physical-system.md)。下文 `robo`、`arms.py`、旧 prompt 与单模型 runtime 的描述用于理解底层和历史版本；当前模型不再使用这些旧公开入口。

> 2026-10-23：本仓库只运行 Physical。旧模式已迁移至 `PyRUA-Lean/roboharness-legacy/`；下文通用底层介绍保留，旧模式启动示例以迁移副本为准。

# Harness 与机器人代码导航

[返回完整代码地图](../../docs/code-map.md) · [回到仓库首页](../../README.md)

底层 RGB 路线是 `robodojo_xpl_rgb` + `cells` + `no-vla`。以下按功能归类，文件保持现有位置。

## 模型如何工作

| 文件 | 职责 | 关键入口 |
| --- | --- | --- |
| [play.py](play.py) | 组织一局：启动机器人、创建执行器、准备提示词、选择 runtime、收尾 | `play_episode()`、`build_prompt()` |
| [openai_runtime.py](openai_runtime.py) | 当前评测使用的逐轮模型／工具循环和对话记录 | `run_openai_agent()`、`_Transcript` |
| [prompt.py](prompt.py) | 生成 API 说明，读取操作知识和任务卡 | `api_reference()`、`knowledge_text()`、`TaskCard` |
| [knowledge/robodojo_xpl_rgb-novla.md](knowledge/robodojo_xpl_rgb-novla.md) | 模型读到的 RGB RoboDojo 操作说明 | 运动、定位、夹爪、预算和恢复 |
| [arms.py](arms.py) | 定义 `python`／`finish` 等工具，提供 `robo`，执行代码并收集反馈 | `ArmToolkit`、`execute_tool()`、`_python()`、`_feedback()` |
| [sandbox.py](sandbox.py) | 对导入、文件操作、Python 内省等施加程序限制 | `make_builtins()`、`blocked_names()` |

## 机器人怎样看和动

| 文件 | 职责 | 关键入口 |
| --- | --- | --- |
| [robodojo.py](robodojo.py) | 模型使用的机器人方法，以及 `Move` 等返回类型 | `RobodojoRobot.move_to()`、`set_gripper()`、`home()`、`show()` |
| [robodojo_xpl_rgb.py](robodojo_xpl_rgb.py) | 当前 RGB 机器人的接口和 adapter 定义 | `RobodojoOfficialColourRobot`、`locate()`、`ADAPTER` |
| [_robot.py](_robot.py) | 通用机器人封装、调用与记录 | `RobotBase` |
| [_backend.py](_backend.py) | 后端接口、返回值解包和调用台账 | `Ledger`、`unwrap()` |
| [hosts/robodojo_native.py](hosts/robodojo_native.py) | 把后端工具接到原生观测／动作接口，记录快照 | `NativeToolkit`、`NativeBackend`、`Steps` |
| [hosts/robodojo_tools.py](hosts/robodojo_tools.py) | 运动、夹爪、回原位、定位的实际实现 | `move_pose()`、`grip()`、`home()`、`locate()`、`_act()` |
| [hosts/robodojo_kinematics.py](hosts/robodojo_kinematics.py) | 机械臂运动学、逆解、路径计算 | `fk()`、`solve()`、`best_solution()`、`line_path()` |
| [hosts/robodojo_sight.py](hosts/robodojo_sight.py) | 从彩色视图估计几何 | 视图、轮廓和多视角计算 |
| [hosts/sam3_local.py](hosts/sam3_local.py) | 本地 SAM3 分割服务 | `shared()` |

## 怎样连接仿真

| 文件 | 职责 |
| --- | --- |
| [robots.py](robots.py) | `get_adapter()` 按机器人名字选择类和 host |
| [hosts/xpolicylab_robodojo_rgb.py](hosts/xpolicylab_robodojo_rgb.py) | RGB host：令底层启动逻辑使用 `depth=False` |
| [hosts/xpolicylab_robodojo.py](hosts/xpolicylab_robodojo.py) | `boot()` 启动客户端、服务端和 bridge；`make_backend()` 包装工具 |
| [hosts/xpolicylab_bridge.py](hosts/xpolicylab_bridge.py) | `BridgeEnv.step()` 递交动作，`PolicyModel.update_obs/get_action` 连接 XPolicyLab，接回原生 verdict |

本目录还保留 LIBERO、RoboCasa、RoboTwin，以及 RPent、Codex、Claude 等入口。它们是可选路线；定位当前评测先顺着 `scripts/lean_remote_worker.py` 的 `play_episode()` 参数看，不把所有后端都串进同一次运行。

建议第一遍读 `play.py` → `openai_runtime.py` → `arms.py` → `robodojo.py` → `hosts/robodojo_tools.py`；逆运动学细节在最后再读。

## Physical 研究模式（纯 coding，无 VLA）

四块代码入口见 [physical/README.md](physical/README.md)，使用方法见
[physical-mode.md](../../docs/physical-mode.md)。code/hybrid 保持独立。
