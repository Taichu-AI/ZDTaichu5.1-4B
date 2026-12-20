# ZDTaichu5.1 Megatron 训练

ZDTaichu5.1 使用 Qwen3.5 混合注意力 decoder、C-RADIO 动态分辨率视觉塔及独立的视频 patch embedder。
使用 `megatron sft --model_type zdtaichu5_1 --template zdtaichu5_1`，后端为 `mcore-bridge`。
这与 NVIDIA `megatron-bridge` 的模型注册和训练 checkpoint 格式不同。

## 环境和初始化

在专用环境中从本 checkout 安装 `pip install -e '.[megatron]'`，另安装 `timm`、`decord`。
需要 Transformers `>=5.17,<5.20`、`mcore-bridge>=1.6.5`，以及支持 GDN CP/THD 的 Megatron Core。
`megatron-core>=0.16` 的版本号本身不保证包含所需 CP 实现；应核对实际源码并做数值验证。
必须设置 `USE_MCORE_GDN=1`，当前适配要求 MTP=0、`video_pruning_rate=0`。
适配器保留 HF `layer_types` 的逐层顺序，并生成不含空格的注意力模式字符串，以兼容 MCore 的模式解析器。

`--model` 指向完整的 ZDTaichu5.1 HF 导出，包括权重、tokenizer、处理器、自定义 Python 文件。
发布配置的 `MODEL` 为占位路径；请指定包含完整权重和处理器的兼容 HF 导出。
HF 初始化只加载权重，不恢复原 Bridge 的 optimizer、scheduler 或 Energon 数据游标。
后续 SWIFT checkpoint 用 `MCORE_MODEL=... FINETUNE=false` 恢复；继续使用相同数据、分片和并行配置，
并单独验证流式数据恢复位置。

## 数据格式与转换

thinking 回复保存为完整的 `<think>\n思考过程\n</think>\n\n答案`，非 thinking 回复直接保存答案。
图片和视频使用 `<image>` / `<video>` 占位符及顶层 `images` / `videos` 绝对路径列表。
支持 system、多轮对话、`tools` 和 assistant 的 `loss` / `loss_scale` 字段。

```json
{"messages":[{"role":"user","content":"<image>描述图片"},{"role":"assistant","content":"直接回答"}],"images":["/absolute/path/image.jpg"]}
```

转换现有 Energon reference-path 数据，或原始 JSONL：

```bash
python examples/models/zdtaichu5_1/prepare_data.py \
  --mixture /path/to/MetadatasetV2.yaml --output /path/to/swift_data
# 或 --jsonl /path/to/images.jsonl /path/to/videos.jsonl
```

转换器只读取 train split，恢复 Bridge 数据中省略的 `<think>` 开头，并将 `train` 映射为 `loss`。
各来源独立保存，manifest 中的概率为 YAML blend 权重归一化结果。
媒体保持路径引用，不嵌入、复制或重新编码。只转换引用路径的 JSON parts，不执行源数据的 Python loader。
无法转换的样本保存在独立的 `rejected/`，不会悄悄丢弃；`--check-media` 将缺失路径记录为 `media_issues`，
仍保留对应源行。转换不是视频解码或训练可用性验证。
含有 `<|image_pad|>` / `<|video_pad|>` 却没有对应媒体的样本也进入 `rejected/`，保留源 key、原行及原因。
训练模板在 packing 前再次校验，覆盖直接加载 JSONL 的情况；`strict=false` 跳过异常样本，`strict=true` 报错。
转换格式版本已更新为 3；之前使用版本 2 转换的数据需要使用新的输出目录重新转换。
音频、未闭合的思考块及带 `<|FINISH_REASON_LENGTH|>` 的截断回复目前进入 rejected，保留原行和原因；
后者需要额外对齐截断回复的 EOS mask，不能直接当完整答案训练。
每个输入 shard 原子完成并记录文件大小、mtime 和参数，重复运行跳过已完成 shard。
同一输出目录内不允许更换输入或 pilot 参数。
先用 `--max-shards-per-source 1 --limit-per-shard 4` 做 pilot，并使用独立输出目录。
相对媒体路径按输入 JSONL/shard 所在目录解析；外部来源使用不同路径约定时需先规范化。

### RoboCasa 多轮工具调用数据

`robocasa365_pyrualean_mobile_v3/messages.jsonl` 使用 `image_ref` 内容块、`content=null` 的工具调用和
独立 `reasoning_content`，请使用专用转换器：

```bash
python examples/models/zdtaichu5_1/prepare_robocasa.py \
  --input /path/to/robocasa/messages.jsonl \
  --output examples/models/zdtaichu5_1/data/robocasa365_pyrualean_mobile_v3 \
  --manifest examples/models/zdtaichu5_1/data/manifest.json
```

将 `DATA_MANIFEST` 设置为生成的 `data/manifest.json`；数据集单独分发。`datasets` 只包含原始 `split=train`，
`validation_datasets` 单独记录原始 `split=val`，当前启动脚本不会自动启用验证集评估。
每个 episode 保持独立一行，不跨 episode 拼接；图片改为 `<image>` 和有序绝对路径列表，媒体不复制或重编码。
reasoning 写为受监督的 `<think>...</think>`；工具调用改为字符串内容的 `tool_call`，保留函数名和原始参数。
工具返回后的 user 图像观察并入对应 `tool_response`，避免 SWIFT query/response 角色错位。
源 metadata、工具调用 ID 和消息索引映射序列化为 JSON 字符串，避免 Arrow 混合类型；源文件、行号和字节偏移保留。
缺少 reasoning 的轮次保留调用并单独计数，不生成补充文本。

每个源分块原子提交并可断点续转；同一输出目录不能更换输入或转换参数。
异常原行保存在 `rejected/`。可选 `--check-media` 记录缺失图片路径，仍保留源行；默认不逐张检查所有图片。
`--limit 4` 用于独立目录的 pilot。转换保留完整长 episode，不切断图像或工具调用；超出 `SEQ_LENGTH` 的视觉样本仍会被训练模板拒绝。
manifest 的 `eligibility` 区分媒体路径与 token 长度是否经过检查；转换完成本身不代表全量训练可用性验证。

转换命令加 `--model /path/to/hf_checkpoint` 可在转换完成后统计 token；已有数据无需重新转换：

```bash
python examples/models/zdtaichu5_1/prepare_robocasa.py --stats-only \
  --output examples/models/zdtaichu5_1/data/robocasa365_pyrualean_mobile_v3 \
  --model /path/to/hf_checkpoint --max-length 76800 --workers 4
```

可加 `--data-dir /path/to/train/data` 只统计指定目录。`token_stats/summary.json` 按 train/val 及 shard
报告总 token、文本 token、视觉 token、参与 loss 的 token、长度分位数，以及超长/可训练 episode；
`token_stats/*.jsonl` 保留逐 episode 计数和错误。文本计数包含 system/tools、角色和视觉边界、thinking 前缀及 EOS。
统计使用实际 SWIFT 训练模板（`preserve_thinking=true` 和示例 loss mask）、图片头部尺寸和 checkpoint 的 grid 算法，
默认 patch 范围为 4–13312，可用 `--min-num-patches`/`--max-num-patches` 覆盖，需与训练一致。
不解码像素、不运行模型、不计 packing/padding；token 长度可用性不等于图片完整可解码。
统计独立保存，不改训练 JSONL、转换状态或 manifest；完整统计结果以 `summary.json` 为准。
统计任务每 1000 行分块，可在大 shard 内并行并断点续跑；校验数据、模型与模板身份。
替换图片后使用 `--force-stats` 重新检查媒体。

示例按流式 epoch 训练：在 `train_config.sh` 设置 `NUM_TRAIN_EPOCHS=1`（正整数），或启动前用环境变量覆盖。
控制器会将该值固化并传给所有节点。启动命令使用 `--num_train_epochs`、`--streaming true`、`--packing true`，
编码和 packing 在取样时进行，不会先对全量图片执行视觉预处理。
后端仍要求 `train_iters`，启动器根据 manifest 的训练 episode 数自动生成保护上限，无需手工配置迭代次数。
单数据集时，每条完整 episode 至多对应一个 pack；上限按 `ceil(episode数 * epoch数 / global_batch) + epoch数 + 1`
计算，并至少取 301，以容纳现有 300 步 warmup。无行数元数据时只扫描 JSONL 行数，不编码媒体。
多数据集 `all_exhausted` 混合会重复小数据集，启动器采用按权重估计抽样量的十倍作为保护值，不能视为严格轮长。
实际按数据迭代器耗尽轮数停止；当前框架会从下一轮补齐额外一个 step，DP 分发还会丢弃不完整尾部。
流式每轮 pack 数事先未知，cosine 调度仍基于自动生成的保护上限，并非精确按 epoch 衰减。
超长/编码失败的 episode 不进入 pack；global batch 计数单位是 pack。
`SAVE_STEPS` 仍控制每隔多少优化步保存，与 epoch 停止条件独立。

## 前缀和 loss

专用模板始终屏蔽开头 `<think>\n` 以及非 thinking 的空思考块。
思考正文、非空块的 `</think>`、答案和 EOS 保留监督；不会重复添加已有开头。
推理时 `--enable_thinking true` 提供打开的思考前缀，`false` 提供闭合的空块并直接生成答案。
训练模板和导出 `chat_template.jinja` 的模式前缀必须一致。

示例使用 `--sft_loss_normalization sample --calculate_per_token_loss false`，与原 Bridge 配置一致：
先按原始样本的有效 token 求平均，再在每个 pack 内平均，最后按 DP/microbatch 平均。
若显式设置 `calculate_per_token_loss=true`，则改为全局原始样本平均；各 pack 样本数不同时两者不同。
CP 使用跨分片的样本 token 数；全局样本平均模式仅在一个 CP rank 计数样本，避免重复归一化。
`--loss_scale default+ignore_empty_think+ignore_think_prefix` 控制 token mask，独立于样本归一化。

## 启动与长序列

```bash
DATA_MANIFEST=/path/to/swift_data/manifest.json \
  bash examples/models/zdtaichu5_1/train_control.sh start --dry-run
# 与 Bridge 控制脚本一样，以下 start/stop/status 使用 root 执行：
bash examples/models/zdtaichu5_1/train_control.sh start
bash examples/models/zdtaichu5_1/train_control.sh status
bash examples/models/zdtaichu5_1/train_control.sh stop
```

`train_config.sh` 允许用环境变量覆盖模型、数据、输出目录、batch 及 TP/PP/CP。
请先配置 `DATA_MANIFEST`、`MODEL`、`NODES` 和各节点已安装 SWIFT/MCore 依赖的 Python 环境。
默认节点与 Bridge 一致：`node-a node-b`，按顺序分配 node rank。
`MASTER_ADDR` 留空时取第一个节点；`NPROC_PER_NODE` 对应 Bridge 的 `GPUS_PER_NODE`。
控制器 SSH 登录 `root@node` 后切换到 `SSH_USER`（默认 `trainer`），优先激活 `VENV_PATH`，
否则使用 `CONDA_SH` / `CONDA_ENV`。显式设置空 `CONDA_ENV` 可以沿用远端登录环境；脚本不安装依赖。
各节点需要共享且可读取相同绝对路径的仓库、模型、manifest、数据和输出目录。

所有节点预检通过后才派发后台训练。每次启动先在 `$OUTPUT_DIR/config_backups/` 保存原始配置和包含环境覆盖值的
解析后配置；各节点使用同一份解析后配置。日志默认为 `$OUTPUT_DIR/run_logs/ssh*_rank*.log`，可通过 `LOG_DIR` 覆盖。
`status/stop` 核对 `$OUTPUT_DIR/.train_control/` 中的 PID、进程启动时间及任务标记，不按公共 `sft.py` 名称杀进程。
管理任务时保持相同的 `NODES` 和 `OUTPUT_DIR`；停止先发 TERM，等待 `STOP_TIMEOUT` 秒后再发 KILL。
`start --dry-run` 只在本地验证配置并打印派发命令，不执行 SSH 或启动训练。
控制端预检（包括 dry-run）先在子 shell 内激活所配置的 Python 环境，root 初始 PATH 无需包含 `python`。
远端预检与 worker 仍在 `SSH_USER` 下各自激活环境。
本地和各节点预检还会检查 `mcore-bridge>=1.6.5` 已安装且模块可被发现；缺失时先激活配置中的环境，
执行 `python -m pip install 'mcore-bridge>=1.6.5'`。NVIDIA `megatron-bridge` 是独立的包，不提供 `mcore_bridge`。
“派发完成”表示 SSH 命令成功返回；分布式初始化和模型加载结果需查看各 rank 日志。

也可以继续直接运行 `run_train.sh`，在各节点设置相同 `NNODES` / `MASTER_ADDR` 和不同 `NODE_RANK`；
该入口使用当前环境，留空的 `MASTER_ADDR` 回退到 `127.0.0.1`，不自动 SSH 或激活环境。
发布配置默认长度 131072、TP=2、全参数训练、micro/global batch 1/16、LR 2e-5、min LR 5e-6、warmup 300、
Adam epsilon 1e-5、weight decay 0.033，使用在线流式 packing，默认训练 2 epoch。
`GLOBAL_BATCH_SIZE` 计数的是 packed 序列，不是原始对话数。
示例显式设置 `cross_entropy_loss_fusion=true`、`cross_entropy_fusion_impl=te`，与 Bridge 一致。
SWIFT 默认的 `native` 实现会把整块词表 logits 转成 FP32；在 TP=1、长序列和大词表下可能额外申请数十 GiB。

128K 对应 `SEQ_LENGTH=131072`，256K 对应 `SEQ_LENGTH=262144`，长度包含文本、视觉 token 与模板开销。
TP/CP 增大后 DP 减小，脚本校验 global batch 的整除关系。
MCore 在注入完整视觉特征后切分 CP 序列；GDN 和 full attention 都必须正确隔离 packed 样本。
视觉塔与 projector 在参与 embedding 的 rank 上复制，CP 不会自动将视觉塔的计算和显存等比例切开。
图片预算为 `ZDTAICHU_MIN_NUM_PATCHES=4` / `ZDTAICHU_MAX_NUM_PATCHES=13312`；视频默认为
2 FPS、最多 256 帧、每帧目标 1024 raw patches，可用 `ZDTAICHU_VIDEO_*` 覆盖。
Loader 在未指定这些环境变量时遵循导出的 processor 配置；训练脚本显式设置上述基线值。
超长多模态样本明确拒绝，避免 token 截断后 grid/像素错配；须统计拒绝率后调整数据长度或视觉预算。

接入的验收顺序：CPU 模板/processor → 短序列 GPU forward/backward 和 HF↔MCore 精度 →
packing 无串样本 → TP/CP 梯度一致性 → checkpoint 保存恢复 → 128K/256K 显存、吞吐与长上下文效果。
配置字段 `max_position_embeddings=262144` 不构成已经通过这些验证的证据。

CPU 集成测试可用本地 checkpoint：

```bash
ZDTAICHU51_TEST_MODEL=/path/to/zdtaichu5_1_hf \
  pytest tests/general/test_zdtaichu5_1.py tests/loss_scale/test_ignore_think_prefix.py -q
```

设置与训练相同的 `ZDTAICHU_*` 环境变量，再用
`validate_data.py --manifest ... --model ... --cp-size 4 --output report.json` 验证各来源前 4 条数据的
实际媒体解码、编码和 CP 对齐 padding。它不运行模型，也不替代 GPU 的 GDN/attention 并行验证。
