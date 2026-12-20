# Base 模式验证（2026-11-04）

该入口复用 Recovery 原始 Actor 的提示词、Physical 工具和持久 Python 执行，
只运行 Actor。模型输出协议为公开 Observation / Reasoning 加 python(code) 或 complete(summary)。
未进入 Judge / Debugger，没有跨任务经验读写。正常原生失败计分，基础设施异常不计分。
默认预算保持 100 次模型调用、1200 秒阶段预算与任务原生动作上限。

## 已验证

在仓库上一级目录执行：

```bash
PYTHONPATH=RoboHarness/modes/repair_rollout:RoboHarness/src \
  python -m pytest RoboHarness/modes/base/tests -q
```

结果：15 passed（3.19 秒）。覆盖：

- 直接 Actor 成功和失败均按原生结果计分；不调用修复编排或 Judge。
- 启动故障不记成模型失败；每条会话清理。
- Chat Completions 自定义模型名、显式采样配置、工具参数、图像字节归档及 50 图上限。
- Responses 自定义模型名、环境变量认证、可选 api-key 请求头、原生 reasoning / function-call 回放。
- HTTP 错误和超时处理、凭据脱敏、错误响应校验。
- 实际本机 HTTP 请求往返（测试服务，非真实模型）与工具调用响应。
- 批量样本去重、单 GPU 单 episode 调度、不重跑普通失败、基础设施故障暂停该 lane。
- 按 PID 与 start_ticks 核验后终止所属 worker，避免误停其他进程。

审查补充：旧共享 Responses transport 限定 GPT 型号并要求明文 api_key；base 已用独立适配支持
自定义模型和环境变量密钥，未修改共享运行时。base 通过 Session 签名兼容检测，
显式关闭新版 Recovery 私有恢复快照采集，不改变普通观测、动作协议与原生判定。

## 尚未验证

以上为 CPU / HTTP 协议与调度测试，未启动 GPU、仿真或真实小模型服务。
因此不能据此声称任意新 checkpoint 已完成真实仿真验收。正式运行前仍需使用已冻结 runtime / harness、
确认可用 GPU、模型图片与工具解析模板，并用新输出目录完成真实单局检查。
Responses reasoning 字段是否被模型服务接受需要按部署配置核实；不支持时显式关闭。

## 已提交依赖兼容检查

为排除工作目录其他未提交改动的影响，将 Git `e7d5681ea9e9f1c4f416dca5755a798847c56ea0`
的 `src/`、`scripts/`、`tests/` 用 `git archive` 提取到独立临时目录，测试进程的
`PYTHONPATH` 仅指向该临时副本。没有修改、暂存或回滚原工作目录中的其他文件。

- 覆盖本次 base 与 repair_rollout 模块后：联合测试 **121 passed（4.82 秒）**。
- 再将 repair_rollout 恢复为该 Git HEAD 的已提交版本：base 测试 **15 passed（1.58 秒）**。

因此上述 CPU / 协议测试不依赖工作目录中未提交的 Physical 源码增强，base 对旧版 Actor
接口也兼容。该结论仍不替代真实 GPU 仿真与具体模型服务验收。
