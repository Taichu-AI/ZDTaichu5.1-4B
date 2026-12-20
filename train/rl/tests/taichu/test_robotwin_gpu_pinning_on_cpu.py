"""Worker-local GPU pinning without Ray, model imports or GPU initialization."""

import ast
import asyncio
import sys
from collections import Counter
from itertools import count
from pathlib import Path
from types import ModuleType

import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("first_gpu", [0, 1])
def test_manager_restarts_gpu_assignment_on_each_node_and_agent_keeps_pin(
    tmp_path, monkeypatch, first_gpu
):
    gpus = list(range(first_gpu, 8))
    agent_path = ROOT / "examples/taichu/robotwin/robot_agent.py"
    tree = ast.parse(agent_path.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]

    class Base:
        def __init__(self, config, **kwargs):
            self.config = config
            self.sim_pool_reuse = True
            self.episode_config = dict(cell={}, environment={})

        async def run(self, params, **kwargs):
            return self.episode_config

    ns = dict(OmegaConf=OmegaConf, count=count, RobotLiberoAgentLoop=Base)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(agent_path), "exec"), ns)
    fake = ModuleType("examples.taichu.robotwin.robot_agent")
    fake._parse_sim_gpus = ns["_parse_sim_gpus"]
    monkeypatch.setitem(sys.modules, fake.__name__, fake)

    manager_path = ROOT / "examples/taichu/robotwin/async_rollout.py"
    manager = next(
        n
        for n in ast.parse(manager_path.read_text()).body
        if isinstance(n, ast.ClassDef)
    )
    scope = dict(
        OmegaConf=OmegaConf,
        RobotWorkerPlacement=type("Placement", (), {}),
        RobotAsyncAgentLoopManager=type("Async", (), {}),
        __package__="examples.taichu.robotwin",
    )
    exec(
        compile(ast.Module(body=[manager], type_ignores=[]), str(manager_path), "exec"),
        scope,
    )
    config_path = tmp_path / "agents.yaml"
    OmegaConf.save(
        OmegaConf.create([dict(name="robotwin", sim_gpus=gpus)]), config_path
    )
    original = OmegaConf.create(
        dict(
            actor_rollout_ref=dict(
                rollout=dict(agent=dict(agent_loop_config_path=str(config_path)))
            )
        )
    )
    cls = scope["RobotwinAsyncAgentLoopManager"]
    instance = cls.__new__(cls)
    instance.config = original
    configs = [
        instance._config_for_sim_worker(local)
        for node in range(3)
        for local in range(len(gpus))
    ]
    assert Counter(
        c.actor_rollout_ref.rollout.agent.robotwin_sim_gpu_id for c in configs
    ) == {gpu: 3 for gpu in gpus}
    assert "robotwin_sim_gpu_id" not in original.actor_rollout_ref.rollout.agent
    for config in configs:
        # The worker instantiates this structured config before constructing an agent.
        # Exercise the real Hydra boundary, not only the placement helper.
        agent_config = config.actor_rollout_ref.rollout.agent
        structured = instantiate(
            OmegaConf.merge(
                dict(_target_="verl.workers.config.rollout.AgentLoopConfig"),
                agent_config,
            )
        )
        assert structured.robotwin_sim_gpu_id == agent_config.robotwin_sim_gpu_id
        agent = ns["RobotRobotwinAgentLoop"](
            config, sim_gpus=gpus, sim_pool_max_idle=10
        )
        expected = config.actor_rollout_ref.rollout.agent.robotwin_sim_gpu_id
        for _ in range(12):
            result = asyncio.run(agent.run({}))
            assert result["cell"]["cuda_device"] == expected
            assert result["environment"]["CUDA_VISIBLE_DEVICES"] == str(expected)
