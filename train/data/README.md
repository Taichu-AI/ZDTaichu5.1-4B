# Training Datasets

Training datasets for **ZDTaichu5.1-4B** are hosted separately on Hugging Face and ModelScope to keep this code repository lightweight:

| Dataset | Purpose | Hugging Face | ModelScope |
| --- | --- | --- | --- |
| **ZDTaichu5.1-RUA-SFT** | Simulated RUA SFT trajectories across LIBERO, RoboCasa, RoboTwin, and RoboDojo | [TaichuAI/ZDTaichu5.1-RUA-SFT](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT) | [TaichuAI/ZDTaichu5.1-RUA-SFT](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT) |
| **ZDTaichu5.1-RUA-RL** | Online RL rollout start manifests for LIBERO and RoboTwin | [TaichuAI/ZDTaichu5.1-RUA-RL](https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-RL) | [TaichuAI/ZDTaichu5.1-RUA-RL](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-RL) |

## Download Example

### Hugging Face

```bash
# Install Hugging Face CLI if needed
pip install -U huggingface_hub

# Download RUA SFT dataset
hf download TaichuAI/ZDTaichu5.1-RUA-SFT --repo-type dataset --local-dir ./ZDTaichu5.1-RUA-SFT

# Download RUA RL start manifests
hf download TaichuAI/ZDTaichu5.1-RUA-RL --repo-type dataset --local-dir ./ZDTaichu5.1-RUA-RL
```

### ModelScope

```bash
# Install ModelScope CLI if needed
pip install -U modelscope

# Download RUA SFT dataset
modelscope download --dataset TaichuAI/ZDTaichu5.1-RUA-SFT --local_dir ./ZDTaichu5.1-RUA-SFT

# Download RUA RL start manifests
modelscope download --dataset TaichuAI/ZDTaichu5.1-RUA-RL --local_dir ./ZDTaichu5.1-RUA-RL
```

For SFT training setup and launch instructions, see [`../README.md`](../README.md#1-sft) (or [`../README_CN.md`](../README_CN.md#1-sft)).
