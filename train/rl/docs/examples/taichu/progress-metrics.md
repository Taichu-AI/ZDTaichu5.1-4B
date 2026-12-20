# Robot 训练进展指标（SwanLab）

这些数值沿用现有 Tracker → SwanLab 日志链路，不需要新增开关。
修改会在使用新代码启动/恢复训练后生效，已运行的 Ray worker 不会热加载；不会自动补写历史曲线。
不改变奖励、采样配额、训练掩码或验证频率。

## 指标命名与去重

rollout 与 Trainer 的业务指标统一使用同一组顶层目录：

| 原名称 | 保留的名称 |
|---|---|
| `fully_async/progress/*` | `progress/*` |
| `fully_async/difficulty/*` | `difficulty/*` |
| `fully_async/processing_time/avg` | `timing_s/agent_loop/generate_sequences/mean` |
| `fully_async/processing_time/min`、`max`、`tp50`、`tp95`、`tp99` | 同一耗时目录下的 `min`、`max`、`p50`、`p95`、`p99` |
| `robot/native_success_rate`、`reward/outcome/success_rate` | `reward/success_rate` |
| `robot/return_mean` | `reward/terminal/mean` |
| `robot/value_queue_s`、`robot/value_review_s` | 对应的 `/mean` 指标 |
| `reward/false_success_rate`、`reward/budget_failure_rate` | `reward/outcome/false_success_rate`、`reward/outcome/budget_failure_rate` |

相同名称同时出现时保留顶层规范名称的值，不再重复上报别名。
`progress/recent/*` 是 rollout 最近窗口，`progress/batch/*` 是 Trainer 当前消费批次；
`difficulty/pool/*`、`dispatched/*`、`completed/*` 和 `difficulty/training/*`
也对应不同统计范围，均保留。
`fully_async/monitor/*`、`count/*`、`static/*`、`partial/*` 等队列与版本运行指标继续保留。
调整只发生在 robot 训练日志输出处，不改变内部指标收集、训练或难度采样状态。

## 推荐关注的曲线

| SwanLab 指标 | 含义 |
|---|---|
| `progress/tasks/never_succeeded` | 整个训练任务池中从未成功的任务数，包含未尝试任务 |
| `progress/tasks/tried_never_succeeded` | 已尝试、从未成功的任务数 |
| `progress/tasks/ever_succeeded` | 累计至少成功一次的任务数 |
| `progress/tasks/untried` | 尚未观察到结果的任务数 |
| `progress/starts/never_succeeded` | 从未成功的任务＋seed组合数，包含未尝试状态 |
| `progress/starts/untried` | 未尝试的任务＋seed组合数 |
| `progress/recent/task_macro_success_rate` | 最近4096条已观察新轨迹中，先逐任务求成功率，再对有观测任务等权平均 |
| `progress/recent/tasks_observed` | 上述窗口实际覆盖多少任务；缺失任务不按失败填零 |
| `progress/recent/tasks_succeeded` | 上述窗口至少成功一次的任务数，用于观察近期覆盖 |
| `progress/recent/success_rate` | 上述窗口按轨迹加权的原生成功率 |
| `progress/success/requests/median`、`p90` | 当前batch新生成成功轨迹的模型请求数中位数/P90 |
| `progress/success/env_steps/median`、`p90` | 成功轨迹物理步数 |
| `progress/success/wall_s/median`、`p90` | 成功轨迹原生episode耗时，不含之后的critic排队和Trainer等待 |
| `progress/success/tool_error_rate` | 成功轨迹中，出现exception/error的工具调用数÷工具调用总数 |
| `progress/success/episodes_with_tool_error_rate` | 成功轨迹中至少发生一次工具异常的比例 |
| `progress/failure/zero_env_steps_rate` | 新生成失败轨迹中物理步数为0的比例 |
| `progress/budget_failure/zero_env_steps_rate` | 预算失败轨迹中物理步数为0的比例 |
| `progress/budget_failure/tail10_zero_env_steps_rate` | 预算失败轨迹最后至多10次工具调用无新增物理步的比例 |
| `training/task_credit_fraction` | 保留有效任务信用token÷所有选中输出token（已有） |
| `replay/task_credit_share` | 回放有效任务信用token÷全部有效任务信用token |
| `training/fresh_task_credit_fraction` | 新轨迹有效任务信用token÷所有选中输出token |
| `training/fresh_credit_retention_fraction` | 新轨迹有效任务信用token÷新轨迹选中输出token |
| `training/task_credit_available` | 是否至少有1个有效任务信用token；为0时回放share的0没有占比含义 |

Trainer的`progress/failure/requests/*`、`env_steps/*`、`wall_s/*`也会上报失败轨迹统计。
成功/失败的空样本batch不会上报该组分位数；`progress/success/episodes`和`progress/failure/episodes`显示样本数。
尾部/零步数指标的`*_observations`显示有效分母；缺失收据不会被当作零物理步。
最后10次工具调用少于10次时使用全部调用；各调用receipt的env_steps是该调用新增步数，直接求和。

不再上报按 robot＋suite＋task 展开的具体任务曲线，包括累计覆盖、最近窗口、
Trainer batch 和验证的逐任务指标。整体成功率、任务宏平均和覆盖数量继续保留。
内部仍按任务记录难度采样与恢复状态，状态身份额外包含 seed。

## 统计来源、回放和恢复

rollout覆盖指标由DifficultyStarts接收的新生成、宿主原生确认结果更新，episode去重，成功回放不更新。
覆盖与窗口可能领先于Trainer当前消费进度，不能直接当作某个checkpoint固定验证结果。
4096是轨迹数，4条一组时约1024组，按观察顺序而非策略版本划窗。
任务覆盖包含配置允许的历史bootstrap；从旧checkpoint恢复时沿用已有累计ever/count，旧checkpoint没有最近窗口则从空窗口开始。
新checkpoint保存窗口，恢复后可连续统计。难度采样未启用时不产生rollout任务池指标，Trainer batch诊断仍可用。

agent生成轻量`robot_progress`摘要；回放替换前保存独立`robot_fresh_progress`。
因此失败轨迹被成功回放替换后，成功效率和失败行为仍按原先新生成轨迹统计。
旧队列若缺少摘要且包含回放，不伪造新轨迹行为统计；无回放时可从原始请求与episode补算部分诊断。
工具异常包含物理执行异常，不等于奖励里的可归责代码错误；这些指标不会改变扣费。
零步数只是停滞风险代理，正常观察也可能无步数，不能直接作为reward hacking发生率。

## 固定验证

验证执行时新增：

- `validation/native/success_rate`：原生成功率。
- `validation/native/task_macro_success_rate`：对本次验证有观测的任务等权平均。
- `validation/native/tasks_observed`、`tasks_succeeded`、`tasks_without_success`：本轮验证任务覆盖；`episodes`显示轨迹数。

原有`val-core/*`、`val-aux/*`继续保留。原生任务标识仅用于分组，不作为数值奖励参与聚合。
只有实际执行验证才有这些曲线。LIBERO 独立提交入口默认每 10 轮验证一次，RoboTwin 默认关闭；由 TEST_FREQ 和 VAL_BEFORE_TRAIN 控制。
比较checkpoint必须固定验证数据、预算和采样参数。在线成功率还受到任务/seed动态采样与异步版本影响。

## 验证

`tests/taichu/test_robot_progress_on_cpu.py` 覆盖任务与 seed 口径、4096 窗口、恢复、回放隔离及信用分母。
测试结果以本次精简后的实际回归记录为准。
