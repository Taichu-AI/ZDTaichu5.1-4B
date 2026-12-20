# LIBERO-PRO 官方替换资产

这里保存四个任务的 BDDL 和初始状态，来源是 LIBERO-PRO 作者 zhouxueyang 发布的
固定版本 `c86fc3b8293185a6f373677018ff3e37f8391602`，文件内容与官方快照一致。
许可为 CC BY 4.0。 [官方数据快照](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/tree/c86fc3b8293185a6f373677018ff3e37f8391602) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Suite | Task ID | 官方初始状态数 |
| --- | ---: | ---: |
| `libero_10_object` | 4 | 50 |
| `libero_10_task` | 2 | 50 |
| `libero_spatial_task` | 3 | 50 |
| `libero_spatial_task` | 7 | 50 |

独立入口经 `LIBERO_CONFIG_PATH` 载入这些文件。其他 156 个任务及仿真模型复用现有 Conda 安装，
适用范围为 LIBERO-PRO 800 评测入口。
