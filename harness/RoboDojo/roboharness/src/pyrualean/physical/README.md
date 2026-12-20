# Physical 代码入口

当前公开执行体系在 **system/**：独立 Actor / Debugger、感知与动作代码分离、物理证据工作区、函数修复与复用。

- `system/runtime.py`：两个角色的独立上下文和调度。
- `system/toolkit.py`：inspect / act / judge / handoff，动作前后采集，分段细致执行。
- `system/workspace.py`：带来源和时效的状态、不可覆盖的函数版本。
- `system/prompts.py`：角色与接口说明。
- `perception.py`、`tracking.py`、`geometry.py`、`regions.py`：物理工具包。

`runtime.py`、`workspace.py`、`state_api.py` 等是早期版本及底层回执的兼容实现；模型不再获得 `robo` / `robo.execution` 入口。

完整流程与限制：[physical-system.md](../../../docs/physical-system.md)。
