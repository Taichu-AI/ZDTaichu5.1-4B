"""GPU-node placement and complete-group retry for RoboTwin."""

from omegaconf import OmegaConf

from examples.taichu.libero.async_rollout import RobotAsyncAgentLoopManager
from examples.taichu.libero.manager import RobotWorkerPlacement


class RobotwinAsyncAgentLoopManager(RobotWorkerPlacement, RobotAsyncAgentLoopManager):
    resource_prefix = "ROBOTWIN"
    robot_name = "RoboTwin"

    def _config_for_sim_worker(self, local_index):
        agents = OmegaConf.load(
            self.config.actor_rollout_ref.rollout.agent.agent_loop_config_path
        )
        entry = next(a for a in agents if a.get("name") == "robotwin")
        from .robot_agent import _parse_sim_gpus

        gpus = _parse_sim_gpus(entry.get("sim_gpus"))
        if not gpus:
            return self.config
        config = OmegaConf.create(OmegaConf.to_container(self.config, resolve=False))
        OmegaConf.update(
            config,
            "actor_rollout_ref.rollout.agent.robotwin_sim_gpu_id",
            gpus[local_index % len(gpus)],
            force_add=True,
        )
        return config

    async def _get_simulator_nodes(self):
        nodes = await super()._get_simulator_nodes()
        if any(node["Resources"].get("GPU", 0) < 1 for node in nodes):
            raise ValueError(
                "ROBOTWIN_SIM_NODES must select GPU nodes for SAPIEN/cuRobo"
            )
        return nodes
