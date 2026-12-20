# ZDTaichu5.1 Supervised Fine-Tuning

English | [中文](README_CN.md)

This directory contains the local [MS-SWIFT](https://github.com/modelscope/ms-swift) source with ZDTaichu5.1 model, multimodal template, and Megatron SFT adaptations. Run commands from `train/sft`.

```bash
python -m pip install -e '.[megatron]'
python -m pip install 'transformers>=5.17,<5.20' timm decord
MODEL=/path/to/models/taichu5_1_sft DATA_MANIFEST=/path/to/swift_data/manifest.json \
  bash examples/models/zdtaichu5_1/run_train.sh --dry-run
```

Configure model/data paths and parallelism in [`train_config.sh`](examples/models/zdtaichu5_1/train_config.sh). For distributed training, launch `run_train.sh` on each node with matching `NNODES` / `MASTER_ADDR` and a distinct `NODE_RANK`. The optional SSH controller requires deployment-specific nodes, account, and environment settings; its defaults are placeholders.

See the [model guide](docs/source_en/Megatron-SWIFT/ZDTaichu5_1.md), [publication inventory](PUBLIC_RELEASE.md), and the parent [training README](../README.md) for full details.

## Upstream Attribution & License

The underlying training framework is [modelscope/ms-swift](https://github.com/modelscope/ms-swift) (Apache-2.0). Original copyright and license notices in upstream files are preserved; see [LICENSE](LICENSE).
