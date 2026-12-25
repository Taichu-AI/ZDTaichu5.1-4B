# 机器人执行与评测 Harness

[English](README.md) | 中文

本目录包含 **ZDTaichu5.1-4B** 的机器人交互执行框架与开源仿真/真机评测套件。

| 子目录 | 说明 | 覆盖基准 / 平台 |
| --- | --- | --- |
| [`PyRUA-Lean/`](PyRUA-Lean/) | 基于上游 [`DAGroup-PKU/PyRUA-Lean`](https://github.com/DAGroup-PKU/PyRUA-Lean)（base commit `e8a85df`）的内置适配版本 | **LIBERO-PRO**、**RoboCasa365**、**RoboTwin 2.0** |
| [`RoboDojo/`](RoboDojo/) | 独立便携启动器与内置 **PyRUA-RoboDojo** 运行时（`roboharness/`），复用 `PyRUA-Lean` 的 RoboDojo 仿真资产并结合 `Depth-Anything-3 (DA3)` | **RoboDojo (seed 2)** |
| [`Real/`](Real/README_CN.md) | 基于 `PyRUA-Lean` 的真机部署与任务执行扩展（`pyrualean_real`），提供 ROS 1/2 驱动文档、标定配置与预检/真机执行脚本 | **AgileX ALOHA（Piper 双臂）**、**Aubo C5**、**RealMan RM65-B** |

## 相对上游 `PyRUA-Lean`（`e8a85df`）的适配说明

`harness/PyRUA-Lean/` 已直接内置在本仓库中（无需 Git submodule），在上游 base commit `e8a85df` 的基础上新增了以下三项适配：

1. **`no-vla` 直接控制启动与提示词修复**
   - 支持 `--primitives no-vla`，在直接控制模式下跳过 VLA 策略服务启动，同时修复动态 `--guides` 提示词表述。
   - 涉及文件：`src/pyrualean/arms.py`、`src/pyrualean/play.py`、`src/pyrualean/hosts/rpent_libero.py`、`tests/test_primitives.py`、`tests/test_robotwin.py`。
2. **便携多基准评测运行器与 700-episode 评测清单**
   - 新增统一评测入口及固定评测清单，共覆盖 **700 条 episode**（LIBERO-PRO **200** 条、RoboCasa365 **250** 条、RoboTwin 2.0 **250** 条）。
   - 新增文件：`evaluation/run_eval.py`、`evaluation/run_eval.sh`、`evaluation/README.md`、`evaluation/manifests/{all,libero-pro,robocasa,robotwin}.jsonl`、`tests/test_eval_runner.py`。
3. **轻量 `verl` 在线 RL 接入与仿真宿主运行时扩展**
   - 为 `train/rl/` 的全异步机器人强化学习提供 `verl` rollout 接口以及 MuJoCo / RoboTwin 仿真宿主服务与渲染支持。
   - 新增 / 修改文件：`src/pyrualean/integrations/verl/{agent_loop,session,worker}.py`、`src/pyrualean/hosts/{mujoco_env_server,mujoco_rendering,robotwin_env_server,robotwin_startup}.py`、`src/pyrualean/hosts/rpent_{libero,robotwin}.py`。

## 快速入口

- **LIBERO-PRO / RoboCasa365 / RoboTwin 2.0 评测**：见 [`PyRUA-Lean/evaluation/README.md`](PyRUA-Lean/evaluation/README.md)
- **RoboDojo (seed 2) 评测**：见 [`RoboDojo/README.md`](RoboDojo/README.md)
- **真机部署与任务执行**：见 [`Real/README_CN.md`](Real/README_CN.md)
