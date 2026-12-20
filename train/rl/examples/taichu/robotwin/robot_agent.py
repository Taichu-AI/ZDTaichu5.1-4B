"""RoboTwin training on top of PyRUA's native episode worker."""

from itertools import count

from omegaconf import OmegaConf

from examples.taichu.libero.robot_agent import RobotLiberoAgentLoop


def _parse_sim_gpus(sim_gpus) -> tuple[int, ...]:
    if sim_gpus is None:
        return ()
    if OmegaConf.is_config(sim_gpus):
        sim_gpus = OmegaConf.to_container(sim_gpus, resolve=True)
    if isinstance(sim_gpus, str):
        items = [part.strip() for part in sim_gpus.split(",") if part.strip()]
    else:
        items = list(sim_gpus)
    parsed = tuple(int(item) for item in items)
    if any(gpu < 0 for gpu in parsed):
        raise ValueError(f"sim_gpus entries must be nonnegative integers: {parsed}")
    return parsed


class RobotRobotwinAgentLoop(RobotLiberoAgentLoop):
    robot_name = "RoboTwin"
    sim_pool_worker_module = "examples.taichu.robotwin.simulator"
    _gpu_cursor = count()

    def __init__(self, *args, sim_gpus=None, sim_pool_max_idle=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.sim_gpus = _parse_sim_gpus(sim_gpus)
        pinned = self.config.actor_rollout_ref.rollout.agent.get("robotwin_sim_gpu_id")
        if pinned is not None:
            if int(pinned) not in self.sim_gpus:
                raise ValueError("Pinned simulator GPU is outside sim_gpus")
            self.sim_gpus = (int(pinned),)
        if int(sim_pool_max_idle) < 1:
            raise ValueError("sim_pool_max_idle must be positive")
        if self.sim_pool_reuse:
            self.episode_config["sim_pool_max_idle"] = int(sim_pool_max_idle)

    async def run(self, sampling_params, **kwargs):
        episode_config = self.episode_config
        rollout_config = dict(episode_config)
        if self.sim_gpus:
            gpu_id = self.sim_gpus[next(self._gpu_cursor) % len(self.sim_gpus)]
            rollout_config["cell"] = {
                **episode_config.get("cell", {}),
                "cuda_device": gpu_id,
            }
            rollout_config["environment"] = {
                **episode_config.get("environment", {}),
                "CUDA_VISIBLE_DEVICES": str(gpu_id),
            }
        self.episode_config = rollout_config
        try:
            output = await super().run(sampling_params, **kwargs)
        finally:
            self.episode_config = episode_config
        return output
