<div align="center">

<img src="assets/taichu-logo.png" width="76" alt="ZDTaichu Logo" />

# ZDTaichu5.1-4B

**A Multimodal Foundation Model for Physical World Understanding and Long-Horizon Embodied Action**

<p>
  <a href="https://taichu-ai.github.io/ZDTaichu5.1-4B"><img src="https://img.shields.io/badge/Blog-Project%20Page-2563EB?style=flat-square" alt="Blog"></a>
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
  <b>English</b> &ensp;|&ensp; <a href="README_CN.md">简体中文</a>
</p>

<p>
  <a href="#overview">Overview</a> &bull;
  <a href="#architecture--core-technologies">Architecture &amp; Tech</a> &bull;
  <a href="#benchmark-results">Benchmarks</a> &bull;
  <a href="#real-world-deployment">Real-World Demos</a> &bull;
  <a href="#open-source-ecosystem">Ecosystem</a> &bull;
  <a href="#quick-start">Quick Start</a> &bull;
  <a href="#citation">Citation</a>
</p>

</div>

---

## News

- **[2026-12-25]** Open-sourced the real-robot deployment & task-execution harness under [`harness/Real/`](harness/Real/README.md), supporting **AgileX ALOHA (Piper dual-arm)**, **Aubo C5**, and **RealMan RM65-B** with ROS 1/2 driver guides, calibration configs, and live preview/execution scripts.
- **[2026-12]** We open-source **ZDTaichu5.1-4B** along with its complete end-to-end embodied AI stack: 4B model weights ([Hugging Face](https://huggingface.co/TaichuAI/ZDTaichu5.1-4B) / [ModelScope](https://modelscope.cn/models/TaichuAI/ZDTaichu5.1-4B)), full-parameter SFT & asynchronous online RL training pipelines, 4-suite simulation & real-robot execution harnesses, selected **24,607** turn-reviewed RUA SFT trajectories, **11,891** online RL dataset entries, and benchmark results & real-robot demos on the [Project Blog](https://taichu-ai.github.io/ZDTaichu5.1-4B).

---

## Overview

**ZDTaichu5.1-4B** is an open-source 4-billion-parameter multimodal foundation model engineered for **physical world understanding** and **long-horizon embodied action**. Pairing a **Qwen3.5-4B** language decoder with a dynamic-resolution **C-RADIOv4-H** vision encoder, a single compact 4B model accepts text, single/multi-view images, and video to generate natural-language reasoning, structured action plans, and executable Python robot-control programs.

Through the unified **PyRUA** execution harness, one 4B weight set seamlessly invokes vision-language-action (VLA) tools or performs **Direct EEF Control**—bridging four major simulation suites (**LIBERO-PRO**, **RoboTwin 2.0**, **RoboCasa365**, **RoboDojo**) and real-world robots.

### Core Capabilities

- **Multi-View Spatial Reasoning**: Estimates 3D object poses across viewpoints and tracks geometric state transitions over video.
- **Long-Horizon Planning & Closed-Loop Recovery**: Decomposes complex instructions into subgoals, tracks progress, verifies outcomes after each step, and replans upon execution errors.
- **Sim-to-Real Dual-Arm Control**: One 4B model spans four distinct simulation suites and physical dual-arm robots with parallel grippers or dexterous hands.
- **Preserved General Multimodal & OCR Intelligence**: Maintains strong visual math, diagram comprehension, real-world VQA, and OCR capabilities alongside embodied control.

### Headline Results at 4B Scale

| Dimension | Headline Score | Key Takeaway |
| :--- | :--- | :--- |
| **LIBERO-PRO Manipulation** | **85.00%** (With VLA) / **83.10%** (Direct EEF Control) | 4B approaches `GPT-6 Astra` (88.00%); under Direct EEF Control surpasses `GPT-6 Astra` (82.00%) and 27B `Fast RUA-27B*` across all 4 suites |
| **General & Spatial Vision (14 Benchmarks)** | **71.06** overall mean (**+15.63** spatial lead) | Outscores `Qwen3.5-4B` on **13/14** tasks; surpasses `Gemma-4-31B` (66.13), `ZDTaichu5.0-9B` (69.36), `GPT-6-Luna` (69.27), and `Gemini-4-Hydrogen` (70.02) |
| **Embodied Model Comparison (5 Benchmarks)** | **64.57** mean (**Rank #1**) | Leads `Cosmos3 Nano` (+3.05) and 7B–8B embodied foundation models (`ACE-Brain-0.5`, `Embodied-R1.5`, `RoboBrain 2.5`, `MiMo Embodied`) |
| **RoboDojo Specialist** | **38.77** score (**34.17%** SR) | Leads `GPT-6 Astra (direct control)` (+9.80) and `SenseNova-RoboRSI-27B*` (+4.07), approaching `Opus 5.5` (39.40); **71.00** memory / **36.13** long-horizon |

---

## Architecture & Core Technologies

<div align="center">
  <img src="assets/architecture-en.svg" width="900" alt="ZDTaichu5.1-4B Model Architecture" />
</div>

### Model Specification

| Component | Specification |
| :--- | :--- |
| **Model Class** | `ZDTaichu5_1_ForConditionalGeneration` (4B multimodal causal LM) |
| **Vision Encoder** | **C-RADIOv4-H** — dynamic-resolution `16 × 16` image patches and 2-frame video encoding |
| **Cross-Modal Projector** | **Pixel Shuffle** visual token compression + **MLP** projection into language embedding space |
| **Multimodal Decoder** | **Qwen3.5-4B** hybrid-attention decoder with **M-RoPE** jointly modeling spatiotemporal positions, instructions, and tools |
| **Context Window** | Up to **256K** tokens |
| **Execution Interface** | **PyRUA Harness** — executes generated Python code via VLA skills or direct EEF control with closed-loop visual feedback |

### Four Technical Pillars

1. **Code Policies & Closed-Loop Replanning**
   Under *Code as Policy*, subgoals, action sequences, and conditional branches are expressed as executable Python programs—composing grasp, translate, rotate, and place within a single turn to slash inference calls and output tokens. After critical actions, the policy checks visual feedback and recovers automatically (e.g., re-estimating pose and re-grasping on slip, or retracting and realigning EEF when insertion is blocked).
2. **Experience-Driven Self-Improvement**
   On long-tail tasks where strong frontier models succeed under 10% of the time, observations, code, and simulator states are aligned at atomic-action granularity to mine two forms of high-value supervision from failed attempts:
   - *Recovery demonstrations*: resume from an error state or roll back to replan, retaining only simulator-verified completions.
   - *Subgoal demonstrations*: extract completed trajectory segments and relabel goals directly from simulator state transitions (e.g., lifting an object > 5 cm).
3. **Joint Training Across Environments**
   A unified Robot-Use Agent (RUA) interface abstracts translation, rotation, and grasping across distinct embodiments, allowing one 4B model to co-train across **LIBERO-PRO** (single-arm robustness), **RoboTwin 2.0** (bimanual coordination), **RoboCasa365** (household long-horizon), and **RoboDojo** (generalization, memory, open instructions) while balancing spatial perception, embodied QA, and general VQA data mixes.
4. **Online RL for Long-Horizon Decisions**
   Dynamic-curriculum asynchronous online RL (`verl` + NVIDIA Megatron Bridge + vLLM rollout) addresses sparse rewards and long-horizon credit assignment via terminal + milestone process rewards, verified success replay with capped negative feedback weights on all-fail groups, and adaptive control switching (e.g., falling back from `LingBot-VLA` grasping to direct EEF pose refinement when a closed gripper fails to move the target object).

---

## Benchmark Results

Detailed benchmark results and charts are available on the **[ZDTaichu5.1-4B Project Blog](https://taichu-ai.github.io/ZDTaichu5.1-4B#benchmarks)**.

### 1. Embodied Manipulation

<div align="center">
  <img src="assets/manipulation-en.svg" width="900" alt="Embodied Manipulation Benchmark Comparison" />
</div>

#### 1.1 With VLA (Aligned with PyRUA)

| Model | Type | LIBERO-PRO (%) | RoboTwin 2.0 (%) | RoboCasa365 (%) |
| :--- | :--- | ---: | ---: | ---: |
| GPT-6 Astra | Proprietary | 88.00 | 66.80 | 56.40 |
| PyRUA-Lean Coder v0.1-4B | PyRUA baseline (4B) | 37.40 | 52.40 | 40.00 |
| Qwen3.5-4B | Open-source (4B) | 13.50 | 14.00 | 26.80 |
| Qwen3.5-27B | Open-source (27B) | 38.10 | 20.80 | 32.00 |
| Qwen3.8-Flash-Next | Open-source | 75.00 | 62.00 | 37.20 |
| DeepSeek-V4.1-Flash-1017 | Open-source | 70.50 | 57.60 | **47.10** |
| **ZDTaichu5.1-4B** | **Open-source (4B)** | **85.00** | **64.00** | 46.80 |

#### 1.2 Direct EEF Control

| Model | Scale | LIBERO-PRO (%) | RoboTwin 2.0 (%) | RoboCasa365 (%) | RoboDojo (Score / SR) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| GPT-6 Astra | API | 82.00 | 66.40 | 36.40 | 58.20 / 51.62% |
| TinyAstral-4B | 4B | 78.30 | **62.80** | — | 2.60 / 1.67% |
| CaPtain-4B | 4B | 68.60 | 22.60 | — | 1.70 / 0.80% |
| PEAR-27B* | 27B | 65.00 | 5.60 | 1.18 | 5.50 / — |
| Fast RUA-27B* | 27B | 83.00 | 41.20 | 11.47 | 22.03 / 17.33% |
| **ZDTaichu5.1-4B** | **4B** | **83.10** | 41.60 | **14.80** | **25.28 / 17.62%** |

> Under Direct EEF Control without VLA tools, the 4B **ZDTaichu5.1-4B** outperforms the 27B **Fast RUA-27B\*** across all four benchmarks and surpasses **GPT-6 Astra** on LIBERO-PRO (**83.10%** vs. 82.00%).

#### 1.3 RoboDojo Specialist

<div align="center">
  <img src="assets/robodojo-score-en.svg" width="840" alt="RoboDojo Specialist Benchmark Comparison" />
</div>

<details>
<summary><b>Click to expand full RoboDojo Specialist table (7 models)</b></summary>

| Model | Scale | Completion Score | Success Rate (SR) |
| :--- | :--- | ---: | ---: |
| Fable 5.2 | API | 64.90 | — |
| Opus 5.5 | API | 39.40 | — |
| **ZDTaichu5.1-4B (specialist)** | **4B** | **38.77** | **34.17%** |
| SenseNova-RoboRSI-27B* | 27B | 34.70 | — |
| GPT-6 Astra (direct control) | API | 28.97 | 22.48% |
| Fast RUA-27B | 27B | 6.39 | 4.00% |
| PEAR-27B | 27B | 5.50 | — |

> On RoboDojo, the 4B specialist reaches **71.00** on memory tasks and **36.13** on long-horizon tasks (+27.96 and +14.68 over `GPT-6 Astra` direct control). Note: the RoboDojo specialist weights are not open-sourced; the RoboDojo SFT trajectories (`ZDTaichu5.1-RUA-SFT`) and evaluation harness (`harness/RoboDojo/`) remain open-source.

</details>

---

### 2. Embodied Model Comparison (5 Spatial Benchmarks)

<div align="center">
  <img src="assets/embodied-en.svg" width="840" alt="Embodied Spatial Model Comparison" />
</div>

| Model | Scale | RoboSpatial-Home | VSI-Bench | ViewSpatial | ERQA | CV-Bench | **Mean** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ZDTaichu5.1-4B** | **4B** | 62.57 | 57.24 | **62.27** | **51.50** | 89.28 | **64.57** |
| Cosmos3 Nano | Nano | 66.40 | 50.40 | 55.00 | 47.50 | 88.30 | 61.52 |
| ACE-Brain-0.5 | 8B | 65.90 | **57.90** | 48.30 | 45.30 | 85.00 | 60.48 |
| Embodied-R1.5 | 8B | **72.00** | 56.30 | 43.90 | 42.30 | 86.90 | 60.28 |
| RoboBrain 2.5 | 8B | 67.30 | 43.90 | 39.30 | 44.30 | 88.00 | 56.56 |
| MiMo Embodied | 7B | 60.10 | 45.00 | 39.70 | 44.80 | **89.40** | 55.80 |

---

### 3. General Vision & Spatial Reasoning (14 Benchmarks)

| Category | Benchmark | **ZDTaichu5.1-4B** (4B) | Qwen3.5-4B (4B) | ZDTaichu5.0-9B (9B) | Gemma-4-31B (31B) | DeepSeek-V4.1-Flash | Kimi-K3 | GPT-6-Luna (API) | Gemini-4-Hydrogen (API) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| General Vision | MMStar | **79.80** | 76.93 | 76.80 | 77.30 | 80.80 | 81.53 | 79.47 | 80.80 |
| General Vision | AI2D | **92.75** | 88.05 | 91.48 | 89.00 | 92.58 | 93.46 | 91.71 | 93.62 |
| General Vision | RealWorldQA | **81.05** | 78.69 | 76.99 | 72.30 | 80.65 | 83.79 | 81.31 | 86.62 |
| General Vision | OCRBench | **86.90** | 84.90 | 85.50 | 86.10 | 84.90 | 89.60 | 79.60 | 88.10 |
| Multimodal Reasoning | MathVista Mini | **86.40** | 84.40 | 84.50 | 79.30 | 85.40 | 89.70 | 82.80 | 85.80 |
| Multimodal Reasoning | WeMath | 77.81 | **78.00** | 75.90 | 83.43 | 87.24 | 86.19 | 81.24 | 81.62 |
| Multimodal Reasoning | MathVerse Mini (Vision Only) | **82.61** | 80.84 | 76.40 | 77.54 | 84.90 | 84.26 | 83.88 | 84.14 |
| Basic Spatial Perception | SparBench | **58.98** | 40.37 | 51.82 | 46.60 | 55.77 | 66.23 | 53.14 | 51.26 |
| Complex Spatial Reasoning | VSI-Bench | **57.24** | 34.91 | 59.69 | 48.10 | 53.48 | 63.10 | 53.56 | 45.44 |
| Complex Spatial Reasoning | MMSI-Bench | **40.60** | 31.30 | 47.20 | 37.00 | 49.40 | 53.50 | 45.40 | 48.70 |
| Complex Spatial Reasoning | MindCube-tiny | **74.33** | 50.77 | 78.27 | 63.30 | 73.56 | 88.94 | 71.44 | 69.62 |
| Complex Spatial Reasoning | ViewSpatial | **62.27** | 45.54 | 62.50 | 45.30 | 62.66 | 57.49 | 48.23 | 60.75 |
| Embodied Scene Understanding | ERQA | **51.50** | 41.75 | 48.00 | 57.50 | 60.50 | 64.75 | 62.25 | 57.25 |
| Embodied Scene Understanding | RoboSpatial-Home | **62.57** | 53.43 | 56.00 | 63.00 | 60.86 | 61.71 | 55.71 | 46.57 |
| **Summary** | **General Vision & Reasoning Mean (7)** | **83.90** | 81.69 | 81.08 | 80.71 | 85.21 | 86.93 | 82.86 | 85.81 |
| **Summary** | **Spatial & Embodied Mean (7)** | **58.21** | 42.58 | 57.64 | 51.54 | 59.46 | 65.10 | 55.68 | 54.23 |
| **Summary** | **Overall Mean (14)** | **71.06** | 62.13 | 69.36 | 66.13 | 72.34 | 76.02 | 69.27 | 70.02 |

<sub>Bold highlights the higher score between 4B peers (`ZDTaichu5.1-4B` vs. `Qwen3.5-4B`).</sub>

---

## Real-World Deployment

Through the unified execution harness, **ZDTaichu5.1-4B** drives physical dual-arm robots with parallel grippers or dexterous hands on multi-stage real-world manipulation tasks. Watch the full uncut videos and synchronized harness replays on the **[Project Blog → Real-World Manipulation](https://taichu-ai.github.io/ZDTaichu5.1-4B#real-world)**:

| Real-World Demo | Embodiment | Task Overview |
| :--- | :--- | :--- |
| **01. Tube Placement & Coordinated Pipetting** | Dual Parallel Grippers | Uprights centrifuge tubes into a rack, coordinates dropper holding and bulb squeezing across two tubes, and caps both tubes in sequence. |
| **02. Pipetting with Dexterous Hands** | Dual Dexterous Hands | Right hand maintains a continuous pipette grip across three tubes while the left hand independently removes and replaces the bottle cap. |
| **03. Tangram Cat Assembly** | Dual-Arm Manipulation | Sequential 7-step pose estimation, rotation alignment, and collision-free placement of all 7 geometric tangram pieces. |

---

## Open-Source Ecosystem

### Released Assets

| Asset | Links | Details |
| :--- | :--- | :--- |
| **Code & Harness** | [GitHub](https://github.com/Taichu-AI/ZDTaichu5.1-4B) | Full MS-SWIFT SFT adaptation, asynchronous `verl` + Megatron Bridge RL pipeline, 4-suite simulation evaluation harnesses, and real-robot deployment harness ([`harness/Real/`](harness/Real/README.md)) |
| **Model Weights** | [Hugging Face](https://huggingface.co/TaichuAI/ZDTaichu5.1-4B) / [ModelScope](https://modelscope.cn/models/TaichuAI/ZDTaichu5.1-4B) | 4B weights, tokenizer, dynamic-resolution image/video processor, and custom `transformers` modeling files |
| **RUA-SFT Dataset** | [Hugging Face](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT) / [ModelScope](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT) | Selected **24,607** simulated trajectories (**612,671** supervised turns, **593,858** RGB frames) across LIBERO, RoboCasa, RoboTwin & RoboDojo with turn-level `train` labels |
| **RUA-RL Dataset** | [Hugging Face](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-RL) / [ModelScope](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-RL) | **11,891** LIBERO and RoboTwin online RL training & validation dataset entries |
| **Project Blog** | [taichu-ai.github.io/ZDTaichu5.1-4B](https://taichu-ai.github.io/ZDTaichu5.1-4B) | Real-robot videos, full benchmark results, and technical deep-dive |

### Repository Structure

```text
ZDTaichu5.1-4B/
├── assets/                     # Architecture diagrams and benchmark charts
├── harness/                    # Robot execution harness & simulation evaluation suites
│   ├── PyRUA-Lean/             # Bundled PyRUA-Lean (adapted from e8a85df): LIBERO-PRO, RoboCasa365, RoboTwin 2.0
│   │   └── evaluation/         # Portable multi-benchmark runner & fixed 700-episode manifests
│   ├── RoboDojo/               # Standalone RoboDojo launcher & bundled RoboHarness runtime
│   └── Real/                   # Real-robot deployment & execution harness (AgileX ALOHA, Aubo C5, RealMan RM65-B)
├── train/                      # Post-training pipelines
│   ├── sft/                    # MS-SWIFT + mcore-bridge full-parameter multimodal & tool-call SFT
│   ├── rl/                     # verl + NVIDIA Megatron Bridge + vLLM asynchronous online robot RL
│   └── data/                   # Dataset download guide & local staging directory
├── LICENSE                     # Apache-2.0
├── README.md                   # English documentation
└── README_CN.md                # Chinese documentation
```

---

## Quick Start

### 1. Clone & Download Weights

```bash
git clone https://github.com/Taichu-AI/ZDTaichu5.1-4B.git
cd ZDTaichu5.1-4B

# Download model weights via Hugging Face
pip install -U huggingface_hub
hf download TaichuAI/ZDTaichu5.1-4B --local-dir ./ZDTaichu5.1-4B-Model

# Or download via ModelScope (recommended in mainland China)
pip install -U modelscope
modelscope download --model TaichuAI/ZDTaichu5.1-4B --local_dir ./ZDTaichu5.1-4B-Model
```

### 2. Multimodal VQA Inference

```bash
pip install "transformers>=5.17,<5.20" torch torchvision accelerate timm decord pillow
```

```python
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

model_id = "TaichuAI/ZDTaichu5.1-4B"  # or local path ./ZDTaichu5.1-4B-Model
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

### 3. Online Serving with vLLM (Docker)

We provide prebuilt `vllm-openai` Docker images with native `ZDTaichu5_1_ForConditionalGeneration` support across x86_64, ARM64, and Hygon DCU (HCU):

| Platform | Docker Image |
| --- | --- |
| **x86_64 (NVIDIA GPU)** | `registry-dx.wair.ac.cn/taichu-public/vllm-openai:v0.26.0.zdtaichu_5_1-x86` |
| **ARM64 (NVIDIA GPU)** | `registry-dx.wair.ac.cn/taichu-public/vllm-openai:v0.26.0.zdtaichu_5_1-arm64` |
| **Hygon DCU (HCU)** | `registry-dx.wair.ac.cn/taichu-public/vllm-openai:v0.21.0.zdtaichu_5_1-hcu` |

Launch an OpenAI-compatible serving endpoint (example on x86_64 NVIDIA GPU; mount your local model directory to `/models/ZDTaichu5.1-4B`):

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

> **Note:** On ARM64, replace the image tag with `v0.26.0.zdtaichu_5_1-arm64`. On Hygon DCU (HCU), use `v0.21.0.zdtaichu_5_1-hcu` and replace `--gpus all` with your Hygon DCU device mapping flags (e.g., `--device=/dev/kfd --device=/dev/dri`). Once running, the endpoint is available at `http://127.0.0.1:8000/v1` with model name `taichu`.

### 4. Embodied Simulation Evaluation

With **ZDTaichu5.1-4B** served behind an OpenAI-compatible endpoint (e.g., `http://127.0.0.1:8000/v1` from Step 3), run the portable evaluation harnesses:

- **LIBERO-PRO (200 eps) / RoboCasa365 (250 eps) / RoboTwin 2.0 (250 eps)** — see [`harness/PyRUA-Lean/evaluation/README.md`](harness/PyRUA-Lean/evaluation/README.md):

```bash
cd harness/PyRUA-Lean

# Dry-run plan inspection (no simulator required)
python3 evaluation/run_eval.py \
  --benchmark libero-pro \
  --model taichu \
  --base-url http://127.0.0.1:8000/v1 \
  --primitives full \
  --plan

# 4-episode smoke test (supports --primitives full or --primitives no-vla)
python3 evaluation/run_eval.py \
  --benchmark libero-pro \
  --model taichu \
  --base-url http://127.0.0.1:8000/v1 \
  --primitives no-vla \
  --python /path/to/pyrualean-libero/bin/python \
  --smoke
```

- **RoboDojo** — see [`harness/RoboDojo/README.md`](harness/RoboDojo/README.md):

```bash
cd harness/RoboDojo
bash run_robodojo.sh plan ./runs/demo-plan
bash run_robodojo.sh check ./runs/demo-check
bash run_robodojo.sh launch ./runs/full-seed2 --gpus 0,1,2,3 --workers-per-gpu 4
```

See [`harness/README.md`](harness/README.md) for a full overview of our adaptations to upstream `PyRUA-Lean`.

### 5. Supervised Fine-Tuning

Download the `TaichuAI/ZDTaichu5.1-RUA-SFT` dataset ([Hugging Face](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT) / [ModelScope](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT)), convert TAR shards into MS-SWIFT JSONL + `manifest.json` (which maps turn-level `train=1`/`train=0` to `"loss": true`/`false`), and run full-parameter SFT:

```bash
cd train/sft
python -m pip install -e '.[megatron]'
python -m pip install 'transformers>=5.17,<5.20' timm decord

# Dry-run configuration verification, then launch
NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 \
  bash examples/models/zdtaichu5_1/run_train.sh --dry-run
```

See [`train/README.md`](train/README.md#1-sft) and [`train/data/README.md`](train/data/README.md) for full data conversion, packing, and multi-node training instructions.

### 6. Asynchronous Online Robot RL

Training reads the `TaichuAI/ZDTaichu5.1-RUA-RL` dataset ([Hugging Face](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-RL) / [ModelScope](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-RL); set `DATA_ROOT` to the downloaded `data/libero` or `data/robotwin` directory):

```bash
cd train/rl
python -m pip install -e .
python -m pip install PyYAML timm swanlab
cp examples/taichu/runtime_env_async.example.yaml examples/taichu/runtime_env_async.yaml

# Submit async RL job to an existing Ray cluster
export RAY_JOB_ADDRESS=http://<head>:<dashboard-port>
bash examples/taichu/libero_submit_megatron_async.sh
# or: bash examples/taichu/robotwin_submit_megatron_async.sh
```

See [`train/README.md`](train/README.md#2-rl) and [`train/rl/README.md`](train/rl/README.md) for cluster, simulator, and algorithm configuration details.

---

## License & Acknowledgements

- **Repository Code**: Released under the [Apache 2.0 License](LICENSE). Bundled upstream components retain their original licenses and notices: [MS-SWIFT](train/sft/LICENSE), [verl](train/rl/LICENSE) ([Notice](train/rl/Notice.txt)), and [PyRUA-Lean](harness/PyRUA-Lean/LICENSE).
- **Model Weights**: Built upon the **Qwen3.5** language architecture (Apache-2.0) and **NVIDIA C-RADIOv4-H** vision encoder family (NVIDIA Open Model License Agreement). Use of the weights is subject to the upstream licenses and notices documented in the model card.
- **RUA Datasets**: `TaichuAI/ZDTaichu5.1-RUA-SFT` and `TaichuAI/ZDTaichu5.1-RUA-RL` are released under **CC-BY-NC-4.0** for research and educational use only, subject to the licenses and terms of the underlying benchmarks (LIBERO, RoboCasa, RoboTwin 2.0, RoboDojo) and generating models.

---

## Citation

If you find **ZDTaichu5.1-4B**, our harnesses, or the RUA datasets useful in your research, please cite:

```bibtex
@misc{zdtaichu51_4b,
  title  = {{ZDTaichu5.1-4B}: A Multimodal Foundation Model for Physical World Understanding and Long-Horizon Embodied Action},
  author = {{ZDTaichu Team}},
  year   = {2026},
  url    = {https://taichu-ai.github.io/ZDTaichu5.1-4B},
  note   = {ZDTaichu Blog}
}
```
