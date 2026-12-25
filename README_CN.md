<div align="center">

<img src="assets/taichu-logo.png" width="76" alt="ZDTaichu Logo" />

# ZDTaichu5.1-4B

**面向物理世界理解与长程具身行动的多模态具身基座模型**

<p>
  <a href="https://taichu-ai.github.io/ZDTaichu5.1-4B/zh.html"><img src="https://img.shields.io/badge/Blog-技术博客-2563EB?style=flat-square" alt="Blog"></a>
  <a href="https://huggingface.co/TaichuAI/ZDTaichu5.1-4B"><img src="https://img.shields.io/badge/HuggingFace-Model-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="HF Model"></a>
  <a href="https://modelscope.cn/models/TaichuAI/ZDTaichu5.1-4B"><img src="https://img.shields.io/badge/ModelScope-Model-624AFF?style=flat-square" alt="MS Model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat-square" alt="License"></a>
</p>
<p>
  <a href="https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT"><img src="https://img.shields.io/badge/HF%20Dataset-RUA--SFT-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="HF SFT Data"></a>
  <a href="https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT"><img src="https://img.shields.io/badge/MS%20Dataset-RUA--SFT-624AFF?style=flat-square" alt="MS SFT Data"></a>
  <a href="https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-RL"><img src="https://img.shields.io/badge/HF%20Dataset-RUA--RL-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="HF RL Data"></a>
  <a href="https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-RL"><img src="https://img.shields.io/badge/MS%20Dataset-RUA--RL-624AFF?style=flat-square" alt="MS RL Data"></a>
</p>

<p>
  <a href="README.md">English</a> &ensp;|&ensp; <b>简体中文</b>
</p>

<p>
  <a href="#模型概览">模型概览</a> &bull;
  <a href="#模型架构与核心技术">架构与技术</a> &bull;
  <a href="#基准评测结果">基准评测</a> &bull;
  <a href="#真机操作演示">真机演示</a> &bull;
  <a href="#开源生态与目录结构">开源生态</a> &bull;
  <a href="#快速开始">快速开始</a> &bull;
  <a href="#引用">引用</a>
</p>

</div>

---

## 最新动态

- **[2026-12-25]** 正式开源真机部署与任务执行框架 [`harness/Real/`](harness/Real/README_CN.md)，支持 **AgileX ALOHA（Piper 双臂）**、**Aubo C5** 与 **RealMan RM65-B**，提供 ROS 1/2 驱动配置文档、标定示例与预检/真机执行脚本。
- **[2026-12]** 正式开源 **ZDTaichu5.1-4B** 全链路具身智能栈：4B 基座模型权重（[Hugging Face](https://huggingface.co/TaichuAI/ZDTaichu5.1-4B) / [ModelScope](https://modelscope.cn/models/TaichuAI/ZDTaichu5.1-4B)）、全参数 SFT 与异步在线 RL 训练代码、四大仿真与真机执行 Harness、部分 **24,607** 条轮次审核 RUA SFT 仿真轨迹、**11,891** 条在线 RL 数据集，以及包含真机演示与评测指标的 [技术博客](https://taichu-ai.github.io/ZDTaichu5.1-4B/zh.html)。

---

## 模型概览

**ZDTaichu5.1-4B** 是一款 4B 参数规模的开源多模态具身基座模型，专为**物理世界理解**与**长程具身行动**打造。模型将 **Qwen3.5-4B** 语言解码器与支持动态分辨率的 **C-RADIOv4-H** 视觉编码器深度融合，支持文本、单图/多视角图像及视频输入，统一输出自然语言推理、结构化任务规划以及可执行 Python 机器人控制代码。

借助统一的 **PyRUA** 执行框架，一套紧凑的 4B 权重既可调用视觉-语言-动作（VLA）工具，也支持**直接末端控制（Direct EEF Control）**——打通 **LIBERO-PRO**、**RoboTwin 2.0**、**RoboCasa365**、**RoboDojo** 四大仿真环境与真机的完整行动闭环。

### 核心能力

- **多视角空间推理**：从多视角图像与视频中估计物体三维位姿，持续跟踪操作过程中的几何与状态变化。
- **长程规划与闭环纠错**：将复杂指令拆解为子目标，记忆已完成进度，依据执行反馈自动校验并触发重规划与失败恢复。
- **跨本体仿真与真机操作**：一套 4B 权重横跨四大仿真基准，并支持配备夹爪或灵巧手的实体双臂协作。
- **高水平通用多模态与 OCR**：在数学推理、图表理解、真实场景视觉问答与 OCR 任务上维持优异通用能力。

### 4B 参数核心评测亮点

| 评测维度 | 核心指标 | 关键结论 |
| :--- | :--- | :--- |
| **LIBERO-PRO 机器人操作** | **85.00%**（含 VLA 工具）/ **83.10%**（直接末端控制） | 4B 紧咬 `GPT-6 Astra`（88.00%）；直接末端控制下反超 `GPT-6 Astra`（82.00%）并在四大基准全面超越 27B `Fast RUA-27B*` |
| **通用视觉与空间推理（14 项）** | **71.06** 均分（空间领先 **+15.63**） | 13/14 项超越同规模 `Qwen3.5-4B`；越级领先 `Gemma-4-31B`（66.13）、`ZDTaichu5.0-9B`（69.36）、`GPT-6-Luna`（69.27）与 `Gemini-4-Hydrogen`（70.02） |
| **具身基座模型横向对比（5 项）** | **64.57** 均分（**排名第 1**） | 领先 `Cosmos3 Nano`（+3.05）及多款 7B–8B 具身专用模型（`ACE-Brain-0.5`、`Embodied-R1.5`、`RoboBrain 2.5`、`MiMo Embodied`） |
| **RoboDojo 专项版** | **38.77** 完成度（**34.17%** 成功率） | 领先 `GPT-6 Astra (direct control)`（+9.80）与 `SenseNova-RoboRSI-27B*`（+4.07），接近 `Opus 5.5`（39.40）；记忆 **71.00** / 长程 **36.13** |

---

## 模型架构与核心技术

<div align="center">
  <img src="assets/architecture-zh.svg" width="900" alt="ZDTaichu5.1-4B 模型架构图" />
</div>

### 模型规格

| 模块 | 配置说明 |
| :--- | :--- |
| **模型类型** | `ZDTaichu5_1_ForConditionalGeneration`（4B 多模态自回归因果语言模型） |
| **视觉编码器** | **C-RADIOv4-H** — 支持动态分辨率 `16 × 16` 图像分块与相邻双帧视频编码 |
| **跨模态对齐** | **Pixel Shuffle** 视觉词元压缩 + **MLP** 投影至语言嵌入空间 |
| **多模态解码器** | **Qwen3.5-4B** 混合注意力解码器，结合 **M-RoPE** 联合建模时空位置、任务指令与工具定义 |
| **上下文长度** | 最高支持 **256K** tokens |
| **机器人执行接口** | **PyRUA Harness** — 通过 VLA 技能或直接末端执行器（EEF）控制执行生成代码，回传视觉观测形成闭环 |

### 四大核心技术支柱

1. **代码策略与闭环重规划（Code Policies & Closed-Loop Replanning）**
   在 *Code as Policy* 框架下，模型将子目标、动作序列与条件分支显式编码为可执行 Python 程序，单次推理即可编排抓取、平移、旋转与放置，显著降低推理轮次与输出开销；关键动作后自动校验观测并触发恢复（如滑落时重新估计位姿并重抓，插装受阻时回撤并微调末端对准）。
2. **经验驱动的自提升（Experience-Driven Self-Improvement）**
   针对强模型成功率低于 10% 的长尾任务，以原子动作为粒度对齐视觉观测、代码与仿真状态，从失败尝试中高效挖掘两类高质量监督信号：
   - *纠偏示范（Recovery）*：保留原目标，从出错状态继续恢复或回滚重规划，仅保留经仿真验证最终成功的轨迹。
   - *子目标示范（Subgoal）*：依据仿真状态重标已完成片段（如抬升目标物体超过 5 cm 即独立作为抓取抬升示范）。
3. **多环境联合训练（Joint Training Across Environments）**
   通过统一的 Robot-Use Agent（RUA）接口将移动、旋转、抓取封装为跨本体共享原子动作，用同一套 4B 权重联合训练 **LIBERO-PRO**（单臂鲁棒）、**RoboTwin 2.0**（双臂协作）、**RoboCasa365**（家居长程）与 **RoboDojo**（泛化/记忆/开放指令），并协同配比空间感知、具身理解与通用多模态数据，做到学好控制同时不损通用能力。
4. **面向长程决策的具身在线强化学习（Online RL for Long-Horizon Decisions）**
   基于 `verl` + NVIDIA Megatron Bridge + vLLM 构建全异步动态课程在线 RL，攻克长程任务奖励稀疏与信用分配难题：融合终局奖励与里程碑过程评估，在同组全失败时回放历史成功轨迹并限制负反馈权重以防训练坍缩，并学会自适应控制切换（例如夹爪闭合后物体未随动时，自主从 `LingBot-VLA` 抓取切换至直接 EEF 位姿微调重试）。

---

## 基准评测结果

更多评测指标与图表请访问 **[ZDTaichu5.1-4B 技术博客](https://taichu-ai.github.io/ZDTaichu5.1-4B/zh.html#benchmarks)**。

### 1. 具身操作能力评测

<div align="center">
  <img src="assets/manipulation-zh.svg" width="900" alt="具身操作基准评测对比" />
</div>

#### 1.1 含 VLA 工具（对齐 PyRUA）

| 模型 | 类型 | LIBERO-PRO (%) | RoboTwin 2.0 (%) | RoboCasa365 (%) |
| :--- | :--- | ---: | ---: | ---: |
| GPT-6 Astra | 闭源大模型 | 88.00 | 66.80 | 56.40 |
| PyRUA-Lean Coder v0.1-4B | 专用基线（4B） | 37.40 | 52.40 | 40.00 |
| Qwen3.5-4B | 开源模型（4B） | 13.50 | 14.00 | 26.80 |
| Qwen3.5-27B | 开源模型（27B） | 38.10 | 20.80 | 32.00 |
| Qwen3.8-Flash-Next | 开源模型 | 75.00 | 62.00 | 37.20 |
| DeepSeek-V4.1-Flash-1017 | 开源模型 | 70.50 | 57.60 | **47.10** |
| **ZDTaichu5.1-4B** | **开源模型（4B）** | **85.00** | **64.00** | 46.80 |

#### 1.2 直接末端控制（Direct EEF Control）

| 模型 | 参数规模 | LIBERO-PRO (%) | RoboTwin 2.0 (%) | RoboCasa365 (%) | RoboDojo（完成度 / 成功率） |
| :--- | :--- | ---: | ---: | ---: | ---: |
| GPT-6 Astra | API | 82.00 | 66.40 | 36.40 | 58.20 / 51.62% |
| TinyAstral-4B | 4B | 78.30 | **62.80** | — | 2.60 / 1.67% |
| CaPtain-4B | 4B | 68.60 | 22.60 | — | 1.70 / 0.80% |
| PEAR-27B* | 27B | 65.00 | 5.60 | 1.18 | 5.50 / — |
| Fast RUA-27B* | 27B | 83.00 | 41.20 | 11.47 | 22.03 / 17.33% |
| **ZDTaichu5.1-4B** | **4B** | **83.10** | 41.60 | **14.80** | **25.28 / 17.62%** |

> 在不调用 VLA 工具、采用直接末端控制设定下，4B 参数的 **ZDTaichu5.1-4B** 在四项仿真基准上**全面超越 27B 参数的 Fast RUA-27B\***，并在 LIBERO-PRO 上反超 **GPT-6 Astra**（**83.10%** vs. 82.00%）。

#### 1.3 RoboDojo 专项版

<div align="center">
  <img src="assets/robodojo-score-zh.svg" width="840" alt="RoboDojo 专项版评测对比" />
</div>

<details>
<summary><b>点击展开 RoboDojo 专项版完整对比表（7 个模型）</b></summary>

| 模型 | 参数规模 | 完成度（Score） | 成功率（SR） |
| :--- | :--- | ---: | ---: |
| Fable 5.2 | API | 64.90 | — |
| Opus 5.5 | API | 39.40 | — |
| **ZDTaichu5.1-4B 专项版** | **4B** | **38.77** | **34.17%** |
| SenseNova-RoboRSI-27B* | 27B | 34.70 | — |
| GPT-6 Astra (direct control) | API | 28.97 | 22.48% |
| Fast RUA-27B | 27B | 6.39 | 4.00% |
| PEAR-27B | 27B | 5.50 | — |

> 在 RoboDojo 评测中，4B 专项版在记忆类与长程类子项分别取得 **71.00** 和 **36.13**（领先 `GPT-6 Astra` 直接控制模式 +27.96 与 +14.68）。注：RoboDojo 专项版模型权重暂不开源，配套 RoboDojo 仿真轨迹数据（`ZDTaichu5.1-RUA-SFT`）与评测框架（`harness/RoboDojo/`）均已开源。

</details>

---

### 2. 具身基座模型横向对比（5 项空间与具身基准）

<div align="center">
  <img src="assets/embodied-zh.svg" width="840" alt="具身基座模型 5 项基准横向对比" />
</div>

| 模型 | 参数规模 | RoboSpatial-Home | VSI-Bench | ViewSpatial | ERQA | CV-Bench | **均分** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ZDTaichu5.1-4B** | **4B** | 62.57 | 57.24 | **62.27** | **51.50** | 89.28 | **64.57** |
| Cosmos3 Nano | Nano | 66.40 | 50.40 | 55.00 | 47.50 | 88.30 | 61.52 |
| ACE-Brain-0.5 | 8B | 65.90 | **57.90** | 48.30 | 45.30 | 85.00 | 60.48 |
| Embodied-R1.5 | 8B | **72.00** | 56.30 | 43.90 | 42.30 | 86.90 | 60.28 |
| RoboBrain 2.5 | 8B | 67.30 | 43.90 | 39.30 | 44.30 | 88.00 | 56.56 |
| MiMo Embodied | 7B | 60.10 | 45.00 | 39.70 | 44.80 | **89.40** | 55.80 |

---

### 3. 通用视觉与空间推理（14 项基准）

| 类别 | 评测集 | **ZDTaichu5.1-4B** (4B) | Qwen3.5-4B (4B) | ZDTaichu5.0-9B (9B) | Gemma-4-31B (31B) | DeepSeek-V4.1-Flash | Kimi-K3 | GPT-6-Luna (API) | Gemini-4-Hydrogen (API) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 通用视觉 | MMStar | **79.80** | 76.93 | 76.80 | 77.30 | 80.80 | 81.53 | 79.47 | 80.80 |
| 通用视觉 | AI2D | **92.75** | 88.05 | 91.48 | 89.00 | 92.58 | 93.46 | 91.71 | 93.62 |
| 通用视觉 | RealWorldQA | **81.05** | 78.69 | 76.99 | 72.30 | 80.65 | 83.79 | 81.31 | 86.62 |
| 通用视觉 | OCRBench | **86.90** | 84.90 | 85.50 | 86.10 | 84.90 | 89.60 | 79.60 | 88.10 |
| 多模态推理 | MathVista Mini | **86.40** | 84.40 | 84.50 | 79.30 | 85.40 | 89.70 | 82.80 | 85.80 |
| 多模态推理 | WeMath | 77.81 | **78.00** | 75.90 | 83.43 | 87.24 | 86.19 | 81.24 | 81.62 |
| 多模态推理 | MathVerse Mini (Vision Only) | **82.61** | 80.84 | 76.40 | 77.54 | 84.90 | 84.26 | 83.88 | 84.14 |
| 基础空间感知 | SparBench | **58.98** | 40.37 | 51.82 | 46.60 | 55.77 | 66.23 | 53.14 | 51.26 |
| 复杂空间推理 | VSI-Bench | **57.24** | 34.91 | 59.69 | 48.10 | 53.48 | 63.10 | 53.56 | 45.44 |
| 复杂空间推理 | MMSI-Bench | **40.60** | 31.30 | 47.20 | 37.00 | 49.40 | 53.50 | 45.40 | 48.70 |
| 复杂空间推理 | MindCube-tiny | **74.33** | 50.77 | 78.27 | 63.30 | 73.56 | 88.94 | 71.44 | 69.62 |
| 复杂空间推理 | ViewSpatial | **62.27** | 45.54 | 62.50 | 45.30 | 62.66 | 57.49 | 48.23 | 60.75 |
| 具身场景理解 | ERQA | **51.50** | 41.75 | 48.00 | 57.50 | 60.50 | 64.75 | 62.25 | 57.25 |
| 具身场景理解 | RoboSpatial-Home | **62.57** | 53.43 | 56.00 | 63.00 | 60.86 | 61.71 | 55.71 | 46.57 |
| **汇总** | **通用视觉与推理平均 (7 项)** | **83.90** | 81.69 | 81.08 | 80.71 | 85.21 | 86.93 | 82.86 | 85.81 |
| **汇总** | **空间与具身理解平均 (7 项)** | **58.21** | 42.58 | 57.64 | 51.54 | 59.46 | 65.10 | 55.68 | 54.23 |
| **汇总** | **全部 14 项总均分** | **71.06** | 62.13 | 69.36 | 66.13 | 72.34 | 76.02 | 69.27 | 70.02 |

<sub>加粗表示 4B 同规模对比（`ZDTaichu5.1-4B` vs. `Qwen3.5-4B`）中的更优值。</sub>

---

## 真机操作演示

借助统一执行框架，**ZDTaichu5.1-4B** 可直接驱动配备双臂夹爪或灵巧手的实体机器人完成多步骤精细操作。完整实拍视频与同步 Harness 回放请前往 **[技术博客 → 真机操作演示](https://taichu-ai.github.io/ZDTaichu5.1-4B/zh.html#real-world)** 观看：

| 真机演示任务 | 机器人末端 | 任务亮点 |
| :--- | :--- | :--- |
| **01. 离心管放置与双臂协同移液** | 双臂平行夹爪 | 单组双臂夹爪连续完成扶正插管、一臂稳持滴管另一臂按压吸排液、以及依次旋盖的完整长程序列。 |
| **02. 灵巧手协同移液** | 双臂灵巧手 | 右手全程稳定持握移液器连续转移三支试管，左手独立完成开盖与回盖，展示高精度双手灵巧分工。 |
| **03. 七巧板小猫长程拼接** | 双臂操作 | 连续完成 7 块不同几何拼片的位姿估计、旋转对齐与无碰撞摆放，验证长程空间记忆与几何精度。 |

---

## 开源生态与目录结构

### 开源资源汇总

| 资源 | 链接 | 说明 |
| :--- | :--- | :--- |
| **代码与 Harness** | [GitHub](https://github.com/Taichu-AI/ZDTaichu5.1-4B) | MS-SWIFT SFT 全参数训练适配、异步 `verl` + Megatron Bridge RL 管线、四大仿真评测框架以及真机部署执行框架（[`harness/Real/`](harness/Real/README_CN.md)） |
| **模型权重** | [Hugging Face](https://huggingface.co/TaichuAI/ZDTaichu5.1-4B) / [ModelScope](https://modelscope.cn/models/TaichuAI/ZDTaichu5.1-4B) | 4B 基座权重、tokenizer、动态分辨率图像/视频 processor 及 `transformers` 自定义建模文件 |
| **RUA-SFT 数据集** | [Hugging Face](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT) / [ModelScope](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT) | 部分开源 **24,607** 条仿真轨迹（**612,671** 有效监督轮次、**593,858** 帧 RGB 图像），覆盖 LIBERO / RoboCasa / RoboTwin / RoboDojo 并带轮次级 `train` 标签 |
| **RUA-RL 数据集** | [Hugging Face](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-RL) / [ModelScope](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-RL) | **11,891** 条 LIBERO 与 RoboTwin 在线强化学习训练/验证数据集 |
| **技术博客** | [taichu-ai.github.io/ZDTaichu5.1-4B/zh.html](https://taichu-ai.github.io/ZDTaichu5.1-4B/zh.html) | 真机操作演示视频、完整评测指标与技术详解 |

### 仓库目录结构

```text
ZDTaichu5.1-4B/
├── assets/                     # 模型架构图与基准评测图表
├── harness/                    # 机器人执行框架与仿真评测套件
│   ├── PyRUA-Lean/             # 内置 PyRUA-Lean（基于 e8a85df 适配）：LIBERO-PRO、RoboCasa365、RoboTwin 2.0
│   │   └── evaluation/         # 统一便携评测启动器与 700 条固定评测清单
│   ├── RoboDojo/               # 独立 RoboDojo 启动器与内置 RoboHarness 运行时
│   └── Real/                   # 真机部署与任务执行框架（支持 AgileX ALOHA、Aubo C5、RealMan RM65-B）
├── train/                      # 后训练代码
│   ├── sft/                    # MS-SWIFT + mcore-bridge 全参数多模态与工具调用 SFT
│   ├── rl/                     # verl + NVIDIA Megatron Bridge + vLLM 全异步在线机器人 RL
│   └── data/                   # 数据集下载说明与本地数据暂存目录
├── LICENSE                     # Apache-2.0
├── README.md                   # 英文文档
└── README_CN.md                # 中文文档
```

---

## 快速开始

### 1. 克隆仓库并下载权重

```bash
git clone https://github.com/Taichu-AI/ZDTaichu5.1-4B.git
cd ZDTaichu5.1-4B

# 通过 ModelScope 下载（国内推荐）
pip install -U modelscope
modelscope download --model TaichuAI/ZDTaichu5.1-4B --local_dir ./ZDTaichu5.1-4B-Model

# 或通过 Hugging Face 下载
pip install -U huggingface_hub
hf download TaichuAI/ZDTaichu5.1-4B --local-dir ./ZDTaichu5.1-4B-Model
```

### 2. 多模态问答推理

```bash
pip install "transformers>=5.17,<5.20" torch torchvision accelerate timm decord pillow
```

```python
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

model_id = "TaichuAI/ZDTaichu5.1-4B"  # 或本地路径 ./ZDTaichu5.1-4B-Model
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa",
).eval()

image = Image.open("scene.png").convert("RGB")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Which object is closest to the left side of the table?"},
        ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

with torch.inference_mode():
    output_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False)

generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
print(processor.batch_decode(generated_ids, skip_special_tokens=True)[0])
```

### 3. vLLM 在线服务部署（Docker 镜像）

我们提供了内置 `ZDTaichu5_1_ForConditionalGeneration` 支持的预构建 `vllm-openai` Docker 镜像，覆盖 x86_64、ARM64 与海光 DCU（HCU）平台：

| 平台 | Docker 镜像地址 |
| --- | --- |
| **x86_64（NVIDIA GPU）** | `registry-dx.wair.ac.cn/taichu-public/vllm-openai:v0.26.0.zdtaichu_5_1-x86` |
| **ARM64（NVIDIA GPU）** | `registry-dx.wair.ac.cn/taichu-public/vllm-openai:v0.26.0.zdtaichu_5_1-arm64` |
| **海光 DCU（HCU）** | `registry-dx.wair.ac.cn/taichu-public/vllm-openai:v0.21.0.zdtaichu_5_1-hcu` |

启动 OpenAI 兼容推理服务（以 x86_64 NVIDIA GPU 为例，将本地模型目录挂载至容器内 `/models/ZDTaichu5.1-4B`）：

```bash
docker run -d --name taichu51 --gpus all --network host --ipc host \
  -v /path/to/ZDTaichu5.1-4B-Model:/models/ZDTaichu5.1-4B:ro \
  --entrypoint /bin/bash \
  registry-dx.wair.ac.cn/taichu-public/vllm-openai:v0.26.0.zdtaichu_5_1-x86 -c \
  'vllm serve /models/ZDTaichu5.1-4B \
    --served-model-name taichu \
    --port 8000 \
    --trust-remote-code \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder'
```

> **提示**：ARM64 平台请将镜像标签替换为 `v0.26.0.zdtaichu_5_1-arm64`；海光平台请使用 `v0.21.0.zdtaichu_5_1-hcu`，并将 `--gpus all` 替换为对应的海光 DCU 设备挂载参数（如 `--device=/dev/kfd --device=/dev/dri`）。服务就绪后即可通过 `http://127.0.0.1:8000/v1` 调用（模型名 `taichu`）。

### 4. 具身能力仿真环境评测

按步骤 3 将 **ZDTaichu5.1-4B** 部署为 OpenAI 兼容接口（例如 `http://127.0.0.1:8000/v1`）后，即可直接运行评测框架：

- **LIBERO-PRO（200 条）/ RoboCasa365（250 条）/ RoboTwin 2.0（250 条）** — 详见 [`harness/PyRUA-Lean/evaluation/README.md`](harness/PyRUA-Lean/evaluation/README.md)：

```bash
cd harness/PyRUA-Lean

# 先检查评测计划（dry-run，不启动仿真器）
python3 evaluation/run_eval.py \
  --benchmark libero-pro \
  --model taichu \
  --base-url http://127.0.0.1:8000/v1 \
  --primitives full \
  --plan

# 4 条用例冒烟测试（支持 --primitives full 或 --primitives no-vla）
python3 evaluation/run_eval.py \
  --benchmark libero-pro \
  --model taichu \
  --base-url http://127.0.0.1:8000/v1 \
  --primitives no-vla \
  --python /path/to/pyrualean-libero/bin/python \
  --smoke
```

- **RoboDojo** — 详见 [`harness/RoboDojo/README.md`](harness/RoboDojo/README.md)：

```bash
cd harness/RoboDojo
bash run_robodojo.sh plan ./runs/demo-plan
bash run_robodojo.sh check ./runs/demo-check
bash run_robodojo.sh launch ./runs/full-seed2 --gpus 0,1,2,3 --workers-per-gpu 4
```

更多关于上游 `PyRUA-Lean` 适配细节的说明见 [`harness/README_CN.md`](harness/README_CN.md)。

### 5. 监督微调

从 [ModelScope](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT) 或 [Hugging Face](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT) 下载 `TaichuAI/ZDTaichu5.1-RUA-SFT` 数据，使用配套脚本转换为 MS-SWIFT 标准 JSONL 与 `manifest.json`（自动将轮次级 `train=1`/`train=0` 映射为 `"loss": true`/`false`），然后启动全参数训练：

```bash
cd train/sft
python -m pip install -e '.[megatron]'
python -m pip install 'transformers>=5.17,<5.20' timm decord

# 先执行 dry-run 校验配置，再正式启动
NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 \
  bash examples/models/zdtaichu5_1/run_train.sh --dry-run
```

详细数据转换、packing 与多机配置说明见 [`train/README_CN.md`](train/README_CN.md#1-sft) 与 [`train/data/README.md`](train/data/README.md)。

### 6. 全异步在线机器人强化学习

训练脚本读取 `TaichuAI/ZDTaichu5.1-RUA-RL` 数据（[ModelScope](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-RL) / [Hugging Face](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-RL)，下载后将 `DATA_ROOT` 指向对应 `data/libero` 或 `data/robotwin` 目录）：

```bash
cd train/rl
python -m pip install -e .
python -m pip install PyYAML timm swanlab
cp examples/taichu/runtime_env_async.example.yaml examples/taichu/runtime_env_async.yaml

# 向已启动的 Ray 集群提交异步 RL 训练任务
export RAY_JOB_ADDRESS=http://<head>:<dashboard-port>
bash examples/taichu/libero_submit_megatron_async.sh
# 或：bash examples/taichu/robotwin_submit_megatron_async.sh
```

集群配置、仿真资源与算法超参说明见 [`train/README_CN.md`](train/README_CN.md#2-rl) 与 [`train/rl/README.md`](train/rl/README.md)。

---

## 许可协议与致谢

- **仓库代码**：基于 [Apache 2.0 协议](LICENSE)开源。内置上游组件保留其原始协议与声明：[MS-SWIFT](train/sft/LICENSE)、[verl](train/rl/LICENSE)（[Notice](train/rl/Notice.txt)）及 [PyRUA-Lean](harness/PyRUA-Lean/LICENSE)。
- **模型权重**：基于 **Qwen3.5** 语言架构（Apache-2.0）与 **NVIDIA C-RADIOv4-H** 视觉编码器（NVIDIA Open Model License Agreement）构建，使用模型权重需同时遵守模型卡片中所列的上游许可协议与声明。
- **RUA 数据集**：`TaichuAI/ZDTaichu5.1-RUA-SFT` 与 `TaichuAI/ZDTaichu5.1-RUA-RL` 采用 **CC-BY-NC-4.0** 协议发布，仅限研究与教育用途，并受底层仿真基准（LIBERO、RoboCasa、RoboTwin 2.0、RoboDojo）及生成模型使用条款约束。

---

## 引用

如果 **ZDTaichu5.1-4B**、评测 Harness 或 RUA 数据集对你的研究有所帮助，欢迎引用：

```bibtex
@misc{zdtaichu51_4b,
  title  = {{ZDTaichu5.1-4B}: A Multimodal Foundation Model for Physical World Understanding and Long-Horizon Embodied Action},
  author = {{ZDTaichu Team}},
  year   = {2026},
  url    = {https://taichu-ai.github.io/ZDTaichu5.1-4B},
  note   = {ZDTaichu Blog}
}
```
