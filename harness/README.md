# Robot Execution & Evaluation Harness

English | [中文](README_CN.md)

This directory contains the robot execution harness and open-source benchmark evaluation setups for **ZDTaichu5.1-4B**.

| Subdirectory | Scope | Benchmarks / Robots |
| --- | --- | --- |
| [`PyRUA-Lean/`](PyRUA-Lean/) | Bundled adaptation of upstream [`DAGroup-PKU/PyRUA-Lean`](https://github.com/DAGroup-PKU/PyRUA-Lean) (base commit `e8a85df`) | **LIBERO-PRO**, **RoboCasa365**, **RoboTwin 2.0** |
| [`RoboDojo/`](RoboDojo/) | Standalone portable launcher and bundled **PyRUA-RoboDojo** runtime (`roboharness/`), reusing `PyRUA-Lean`'s RoboDojo simulator assets plus `Depth-Anything-3 (DA3)` | **RoboDojo (seed 2)** |
| [`Real/`](Real/README.md) | Real-robot deployment and task execution extension (`pyrualean_real`) with ROS 1/2 driver guides, calibration configs, and live preview/execution scripts | **AgileX ALOHA (Piper)**, **Aubo C5**, **RealMan RM65-B** |

## Adaptations to Upstream `PyRUA-Lean` (`e8a85df`)

`harness/PyRUA-Lean/` is vendored directly in this repository (no Git submodule required) with three focused additions on top of upstream commit `e8a85df`:

1. **`no-vla` direct-control boot & guide prompt fix**
   - Supports `--primitives no-vla` so LIBERO / RoboTwin / RoboCasa episodes can boot without launching VLA policy servers, and fixes dynamic `--guides` prompt wording.
   - Touched files: `src/pyrualean/arms.py`, `src/pyrualean/play.py`, `src/pyrualean/hosts/rpent_libero.py`, `tests/test_primitives.py`, `tests/test_robotwin.py`.
2. **Portable multi-benchmark evaluation runner & 700-episode manifests**
   - Adds a unified portable evaluation runner and fixed manifests covering **700 episodes** (**200** LIBERO-PRO, **250** RoboCasa365, **250** RoboTwin 2.0).
   - Added files: `evaluation/run_eval.py`, `evaluation/run_eval.sh`, `evaluation/README.md`, `evaluation/manifests/{all,libero-pro,robocasa,robotwin}.jsonl`, `tests/test_eval_runner.py`.
3. **Minimal `verl` online RL integration & host runtime hooks**
   - Adds lightweight `verl` rollout hooks and MuJoCo / RoboTwin host environment server utilities used by `train/rl/` for fully asynchronous robot RL.
   - Added / updated files: `src/pyrualean/integrations/verl/{agent_loop,session,worker}.py`, `src/pyrualean/hosts/{mujoco_env_server,mujoco_rendering,robotwin_env_server,robotwin_startup}.py`, `src/pyrualean/hosts/rpent_{libero,robotwin}.py`.

## Quick Links

- **LIBERO-PRO / RoboCasa365 / RoboTwin 2.0 evaluation**: see [`PyRUA-Lean/evaluation/README.md`](PyRUA-Lean/evaluation/README.md)
- **RoboDojo (seed 2) evaluation**: see [`RoboDojo/README.md`](RoboDojo/README.md)
- **Real-robot deployment & task execution**: see [`Real/README.md`](Real/README.md)
