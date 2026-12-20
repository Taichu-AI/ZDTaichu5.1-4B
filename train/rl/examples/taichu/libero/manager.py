"""Place robot workers with per-node CPU and memory requests."""

import os
from collections import Counter
from urllib.parse import urlsplit
from uuid import uuid4

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from verl.experimental.agent_loop.agent_loop import AgentLoopWorker


class RobotAgentLoopWorker(AgentLoopWorker):
    async def set_validation_priority(self, enabled, expected_initial=None):
        from .simulator_admission import set_validation_priority

        await set_validation_priority(enabled, expected_initial)

    async def generate_sequences(self, batch):
        from .simulator_admission import initial_validation_attempt

        initial = batch.meta_info.get("validate", False) and not batch.meta_info.get(
            "__validation_warm_retry__", False
        )
        async with initial_validation_attempt(initial):
            return await super().generate_sequences(batch)


class RobotWorkerPlacement:
    def _config_for_sim_worker(self, local_index):
        return self.config

    async def _get_simulator_nodes(self):
        node_option = f"{self.resource_prefix}_SIM_NODES"
        nodes = [
            node
            for node in ray.nodes()
            if node["Alive"] and node["Resources"].get("CPU", 0) > 0
        ]
        if not nodes:
            raise ValueError(f"{self.robot_name} requires a live Ray node with CPUs")

        requested = [
            name.strip()
            for name in os.environ.get(node_option, "").split(",")
            if name.strip()
        ]
        if not requested:
            if len(nodes) == 1:
                return nodes
            if self.config.get("async_training") is None:
                raise ValueError(f"Select simulator nodes with {node_option}")
            replicas = await self.llm_client.get_server_addresses()
            requested = sorted(
                {urlsplit(f"//{replica}").hostname for replica in replicas}
            )

        selected = []
        seen = set()
        for name in requested:
            matches = [
                node
                for node in nodes
                if name in (node["NodeManagerAddress"], node.get("NodeManagerHostname"))
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"{self.robot_name} simulator node {name!r} must match one live Ray node with CPUs"
                )
            node = matches[0]
            if node["NodeID"] in seen:
                raise ValueError(
                    f"{self.robot_name} simulator node {name!r} appears more than once"
                )
            seen.add(node["NodeID"])
            selected.append(node)
        if not selected:
            raise ValueError(
                f"{self.robot_name} could not find rollout nodes. Set {node_option} for simulator placement."
            )
        return selected

    async def _init_agent_loop_workers(self):
        nodes = await self._get_simulator_nodes()
        count = self.rollout_config.agent.num_workers
        cpus = int(os.environ[f"{self.resource_prefix}_SIM_CPUS_PER_WORKER"])
        memory = (
            int(os.environ[f"{self.resource_prefix}_SIM_MEMORY_GIB_PER_WORKER"])
            * 1024**3
        )
        placement = [nodes[index % len(nodes)]["NodeID"] for index in range(count)]
        workers_per_node = Counter(placement)
        worker_counts = {}
        for node in nodes:
            workers = workers_per_node[node["NodeID"]]
            if workers == 0:
                continue
            address = node["NodeManagerAddress"]
            resources = node["Resources"]
            if workers * cpus >= resources["CPU"] or workers * memory >= resources.get(
                "memory", 0
            ):
                raise ValueError(
                    f"{self.robot_name} worker requests leave insufficient Ray CPU or memory on {address}: "
                    f"{workers} workers x ({cpus} CPUs, {memory / 1024**3:g} GiB) "
                    f"request {workers * cpus} CPUs and {workers * memory / 1024**3:g} GiB; "
                    f"node total is {resources['CPU']:g} CPUs and {resources.get('memory', 0) / 1024**3:.1f} GiB. "
                    f"Reduce {self.resource_prefix}_SIM_CPUS_PER_WORKER/"
                    f"{self.resource_prefix}_SIM_MEMORY_GIB_PER_WORKER, or change "
                    f"{self.resource_prefix}_SIM_NODES and AGENT_WORKERS."
                )
            worker_counts[address] = workers
        print(f"{self.robot_name} AgentLoop workers per Ray node: {worker_counts}")
        self.agent_loop_workers = []
        local_indices = Counter()
        for node_id in placement:
            worker_config = self._config_for_sim_worker(local_indices[node_id])
            local_indices[node_id] += 1
            worker = self.agent_loop_workers_class.options(
                name=f"{self.resource_prefix.lower()}_agent_loop_{uuid4().hex[:8]}",
                num_cpus=cpus,
                memory=memory,
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=node_id, soft=False
                ),
            ).remote(
                worker_config,
                self.llm_client,
                self.teacher_client,
                self.reward_loop_worker_handles,
            )
            self.agent_loop_workers.append(worker)


class LiberoWorkerPlacement(RobotWorkerPlacement):
    resource_prefix = "LIBERO"
    robot_name = "LIBERO"
