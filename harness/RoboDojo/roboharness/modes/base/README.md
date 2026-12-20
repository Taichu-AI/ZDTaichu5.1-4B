# Base：训练后小模型评测

这一模式只执行 Recovery 框架的原始 Actor，换成待评测的小模型。
沿用同一套 Physical 工具、持久 Python 工作区和
`Observation / Reasoning / python(code)` 输出要求；一次代码调用可以定义多个函数、测量并执行动作。
不调用 Judge、Debugger，也不读取或更新跨任务经验，不导入旧失败轨迹。
因此 base 成功就是模型在基础 harness 上直接完成任务。

## 单条运行

先把模型部署为支持图片和函数调用的 OpenAI-compatible Chat Completions 服务。
`--model` 是服务实际公开的模型名称，不是本地权重目录。
模型必须返回公开的 Observation、Reasoning，以及一个 `python(code)` 或 `complete(summary)` 工具调用。
服务端需要相应的 tool parser / chat template；仅能返回普通文本的服务不满足协议。

从仓库根目录运行（路径均替换为本机配置）：

```bash
python modes/base/run.py \
  --runtime /path/to/frozen-runtime \
  --machine-config /path/to/machine.json \
  --model-config /path/to/model.local.json \
  --model my-trained-model \
  --task align_blocks --eval-seed 0 --layout 0 --gpu 0 \
  --actor-calls 100 --phase-seconds 0 \
  --out /path/to/new-base-run/align_blocks-seed0-layout0
```

使用已有 RoboDojo Python 环境。`runtime` 和 `machine-config` 可复用已验收的
Recovery 配置及只读资产，启动会校验运行时哈希和文件配置；不需要复制权重或环境。
默认 Chat Completions；使用 Responses 服务时显式传 `--api-protocol responses`。
两种协议均使用服务公开的 `--model` 名称，不限制为 GPT。Responses 默认传 reasoning effort；
不支持 reasoning 字段的服务在配置里设置 `"responses_reasoning": false`。
认证默认使用 Bearer；要求 `api-key` 请求头的 Responses 服务设置 `"api_key_header": "api-key"`。
服务配置示例见 [model.example.json](model.example.json)，真实密钥通过服务配置指定的环境变量提供。
无认证的本地服务请在自己的配置中删除 `api_key_env`，不要配置空环境变量。

默认 `--harness-root ../repair_rollout` 相对于本入口所在目录解析，确保提示词与生成训练数据的
Actor 相同。正式对比请用 `--harness-root /path/to/frozen-harness` 指定同一版源码；
每条记录 Actor 提示词、工具运行时和 harness 源码哈希。源码相同仍需对齐任务、seed/layout、
模型预算及原生动作预算，不能把不同经验配置或不同版本混成同一成绩。

## Claude 专用公开回复模板（可选）

单条入口 `run.py` 支持显式添加 `--actor-template claude-public-v1`。
模板原文见 [claude-public-v1.txt](templates/claude-public-v1.txt)，明确标注为
Claude 专用。在现有单条命令中保留 runtime、machine-config、model-config 等参数，
并设置 `--model Claude-fable-5.2 --actor-template claude-public-v1`，使用新输出目录。
批量入口目前不提供此模板参数。

该模板针对 Claude 在多轮工具调用中可能返回空公开正文的现象，要求在同一回复中
先给出两句简短的公开说明，再调用一个工具，例如：

```text
Observation: The current image does not clearly show the bottle's position.
Reasoning: I will inspect the wrist camera to get a clearer view before moving.
```

然后调用 `python(code="tools.show('cam_left_wrist')")`。`Reasoning` 只表示简短的
动作依据，不要求披露内部 thinking。缺少正文的工具调用仍会被拒绝，不会自动补写
模型说明或从 thinking 中提取正文。此项是提示词模板，不是 Anthropic Messages
传输适配器；现有 Chat Completions / Responses 选择不变。

默认 `original` 沿用原 Actor 提示词。选择 Claude 模板后，manifest 记录
`actor_template`、`evaluation_condition=base-claude-public-v1` 和完整实际提示词 SHA；
`actor-system-prompt.txt` 保存实际系统提示词。工具、预算、原生判定均不改变，
但提示词属于不同实验条件，成绩不能混入原始 base。当前只完成 CPU 测试，
尚未验证该模板能消除 Claude 的空正文问题，也未用它启动新的仿真。

## 结果与边界

- `manifest.json`：模型、协议、样本、预算、源码及提示词哈希。
- `actor/trajectory.json`：每轮公开说明、Python、回执、图像和原生结果。
- `model/`：请求记录和调用量；不记录密钥。
- `result.json`：`score_eligible=true` 才纳入成绩，成功取原生 `native_success`。
  模型普通失败计入分母，部署/服务/清理异常单独统计，不当成能力失败。

入口不会自动启动模型服务或批量抢占 GPU，也不会改动正在运行的 Recovery rollout。
每次输出使用新目录；也可以使用下方批量入口调度。
此处不追加修复数据，不覆盖历史结果。当前支持 RoboDojo；不代表其他 benchmark 已接入。

## 批量运行

在已确认可用的 GPU 上，默认每张卡同时运行一条 episode。例如两个任务各测
3 个 seed × 3 个 layout，共 18 条：

```bash
python modes/base/batch.py \
  --runtime /path/to/frozen-runtime \
  --harness-root /path/to/frozen-harness \
  --machine-config /path/to/machine.json \
  --model-config /path/to/model.local.json \
  --model my-trained-model \
  --tasks align_blocks fold_clothes \
  --seeds 0,1,2 --layouts 0,1,2 --gpus 0,7 \
  --out /path/to/new-base-batch
```

也可用 `--cases cases.json` 替代 `--tasks`，文件是包含
`task`、`eval_seed`、`layout` 的对象列表。调度只使用显式指定的 GPU，
不会停止其他训练；请先核实资源。`status.json` 分开统计成功、普通失败和基础设施异常，
普通失败不会自动重跑；基础设施异常会暂停对应 GPU 队列，保留证据供排查。
批量入口是单机调度，远程机器需要分别启动、使用互不重叠的样本清单和输出目录。

同一节点需要每卡四路时，使用 `--workers-per-gpu 4 --allocation-dir /path/to/host-allocations`。
分配目录必须为每张卡提供 `gpuN.json`，绑定主机名、物理 GPU UUID 和已验收的共享容量；
worker 将其传给原生 GPU permit 和 DA3 串行推理 gate。先完成单局及四路真实组件预检。
同卡任一 worker 发生基础设施异常后，该卡所有队列停止领取新样本，已在运行的局正常收尾。
不同模型的对比可以分别在不同节点运行相同样本清单，输出目录必须独立。

排查共享 Kit 可写状态时，可在新冻结 runtime 中显式设置
`ROBOHARNESS_NATIVE_KIT_ROOT=/tmp/roboharness-kit-diagnostic`。
Physical 原生启动器为每个主机、PID 和进程启动时间创建独立的 Kit portable 目录，
记录在 `native-thread-config.json` 的 `kit_portable_root` 中；不删除旧缓存、不改驱动或物理参数。
该选项默认关闭，是诊断开关，不是已验证的 `ERROR_DEVICE_LOST` 修复。
它会重新生成缓存并增加冷启动成本；必须先完成单实例及同卡四实例真实预检，
不能将 CPU 测试通过视为 GPU 稳定性验收。

当前完成入口、协议和调度的自动测试；尚未用新训练的小模型完成真实仿真验收。

base 会关闭新版 Recovery 的私有恢复快照采集；保留 Actor 正常观测与轨迹记录。
验证范围与复现命令见 [VALIDATION.md](VALIDATION.md)。

The default `--phase-seconds 0` disables the wall-clock phase timeout, matching Recovery. Native task action limits and the default 100 Actor/model calls remain in force. A positive value opts into an explicit wall-clock limit; negative values are rejected.
