# ZDTaichu5.1 监督微调

[English](README.md) | 中文

本目录包含 [MS-SWIFT](https://github.com/modelscope/ms-swift) 源码，以及本地 ZDTaichu5.1 模型、多模态模板和 Megatron SFT 适配。从 `train/sft` 目录执行：

```bash
python -m pip install -e '.[megatron]'
python -m pip install 'transformers>=5.17,<5.20' timm decord
MODEL=/path/to/models/taichu5_1_sft DATA_MANIFEST=/path/to/swift_data/manifest.json \
  bash examples/models/zdtaichu5_1/run_train.sh --dry-run
```

修改 [`train_config.sh`](examples/models/zdtaichu5_1/train_config.sh) 中的模型、数据和并行配置。多机训练在各节点分别执行 `run_train.sh`，设置相同 `NNODES` / `MASTER_ADDR` 和不同 `NODE_RANK`。可选 SSH 控制器中的节点、账户、环境和网卡均为示例值，使用前需按部署配置。

详见[模型接入文档](docs/source/Megatron-SWIFT/ZDTaichu5_1.md)、[发布清单](PUBLIC_RELEASE.md)以及上级[训练总览文档](../README_CN.md)。

## 上游致谢与许可

底层训练框架基于 [modelscope/ms-swift](https://github.com/modelscope/ms-swift)（Apache-2.0）。上游源码的原始版权与许可声明均已保留，详见 [LICENSE](LICENSE)。
