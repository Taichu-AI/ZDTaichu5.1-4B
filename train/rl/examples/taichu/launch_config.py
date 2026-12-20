"""Prepare simulator and Ray runtime configuration for robot submission scripts."""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit


def _critic_config(env):
    if env["DSH_CRITIC_ENABLE"] != "True":
        return None
    return dict(
        endpoint=env["DSH_ENDPOINT"],
        dsh_bin=env["DSH_BIN"],
        node_bin_dir=env["DSH_NODE_BIN_DIR"],
        timeout=float(env["DSH_TIMEOUT"]),
        request_timeout=float(env["DSH_REQUEST_TIMEOUT"]),
        max_concurrent=int(env["DSH_MAX_CONCURRENT"]),
        pool_max_concurrent=int(env["DSH_ASYNC_POOL_CONCURRENCY"]),
        max_reads=int(env["DSH_MAX_READS"]),
        reasoning_effort=env["DSH_REASONING_EFFORT"],
        credential_file=env["DSH_CREDENTIAL_FILE"],
    )


def _libero_config(env, script_dir):
    import yaml

    sim_pool_reuse = env.get("SIM_POOL_REUSE", "True").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    sim_pool_max_episodes = int(env["SIM_POOL_MAX_EPISODES"])
    dsh_judge = _critic_config(env)
    sam3_endpoint = env["LIBERO_SAM3_ENDPOINT"]
    vla_enabled = env["LIBERO_VLA_ENABLE"].strip().lower() in ("true", "1", "yes", "on")
    vla_endpoint = env["LIBERO_VLA_ENDPOINT"].strip().rstrip("/")
    sim_env = {
        key: str(Path(env[key]).resolve())
        for key in ("LIBERO_SIM_PYTHON", "LIBERO_START_POOL")
    }
    path = Path(env["AGENT_CONFIG"])
    libero_config = path.parent / "libero-config"
    libero_config.mkdir(exist_ok=True)
    copyfile(
        Path(env["LIBERO_CONFIG_PATH"]) / "config.yaml", libero_config / "config.yaml"
    )
    pro_root = Path(
        subprocess.check_output(
            [
                env["LIBERO_SIM_PYTHON"],
                str(script_dir / "launch_config.py"),
                "libero-pro-root",
            ],
            text=True,
        ).strip()
    )
    pro_config = path.parent / "libero-pro-config"
    pro_config.mkdir(exist_ok=True)
    pro_paths = dict(
        benchmark_root=str(pro_root), datasets=str(pro_root.parent / "datasets")
    )
    for key, folder in (
        ("assets", "assets"),
        ("bddl_files", "bddl_files"),
        ("init_states", "init_files"),
    ):
        directory = pro_root / folder
        pro_paths[key] = str(directory)
    (pro_config / "config.yaml").write_text(yaml.safe_dump(pro_paths))
    sim_env.update(
        LIBERO_CONFIG_PATH=str(libero_config.resolve()),
        LIBERO_PRO_CONFIG_PATH=str(pro_config.resolve()),
        PYRUA_CAPTAIN_SRC=str(Path(env["CAPTAIN_ROOT"]).resolve() / "harness/src"),
        LP_NUM_THREADS=env["SIM_CPU_THREADS"],
        MKL_NUM_THREADS=env["SIM_CPU_THREADS"],
        LD_PRELOAD="",
        LD_LIBRARY_PATH="",
        LIBERO_SIM_GPU_IDS=env["LIBERO_SIM_GPU_IDS"],
    )
    config = [
        {
            "name": "libero_pool",
            "_target_": "examples.taichu.libero.robot_agent.RobotLiberoAgentLoop",
            "output_root": str(Path(env["EPISODE_OUTPUT"]).resolve()),
            "max_active_episodes": int(env["SIM_ENVS"]) // int(env["AGENT_WORKERS"]),
            "sim_rpc_retries": int(env["SIM_RPC_RETRIES"]),
            "compact_artifacts": env["LIBERO_COMPACT_ARTIFACTS"].strip().lower()
            in ("1", "true", "yes", "on"),
            "sim_pool_reuse": sim_pool_reuse,
            "sim_pool_max_episodes": sim_pool_max_episodes,
            "value_critic": dsh_judge,
            "episode_config": {
                "python": str(script_dir / "libero_sim_python.sh"),
                "python_memory_limit_gib": float(env["PYTHON_MEMORY_LIMIT_GIB"]),
                "robot": "libero",
                "rpent_root": str(Path(env["RPENT_ROOT"]).resolve()),
                "cell": {
                    "libero_type": "standard",
                    "max_episode_steps": int(env["MAX_ENV_STEPS"]),
                },
                "boot_options": {
                    "render_mode": env["LIBERO_RENDER_MODE"],
                    "env_only": not (sam3_endpoint or vla_enabled),
                    "no_vla": not vla_enabled,
                    "vla_endpoint": vla_endpoint if vla_enabled else None,
                    "sam3_endpoint": sam3_endpoint or None,
                },
                "primitives": "full" if vla_enabled else "no-vla",
                "images": env["LIBERO_IMAGES"],
                "guides": env["LIBERO_GUIDES"],
                "feedback": "rich",
                "max_turns": int(env["MAX_TURNS"]),
                "max_policy_requests": int(env["MAX_TURNS"]),
                "concise_reasoning": True,
                "budget_s": int(env["EPISODE_BUDGET_S"]),
                "startup_timeout_s": int(env["SIM_STARTUP_TIMEOUT_S"]),
                "call_timeout_s": int(env["SIM_CALL_TIMEOUT_S"]),
                "cpu_threads": int(env["SIM_CPU_THREADS"]),
                "environment": sim_env,
            },
        }
    ]
    return config


def _robotwin_config(env):
    sim_gpus = [
        int(part.strip())
        for part in env["ROBOTWIN_SIM_GPUS"].split(",")
        if part.strip()
    ]
    reset_timeout_s = float(env["ROBOTWIN_RESET_TIMEOUT_S"])
    primitives = env["ROBOTWIN_PRIMITIVES"]
    assets_path = str(Path(env["ROBOTWIN_ASSETS_PATH"]).resolve())
    boot_options = {"env_only": True, "robotwin_assets_path": assets_path}
    sim_env = {
        "LP_NUM_THREADS": env["SIM_CPU_THREADS"],
        "PYTHONHASHSEED": "0",
        "ROBOTWIN_ASSETS_PATH": assets_path,
        "ROBOTWIN_ASSETS_ROOT": assets_path,
        "ROBOTWIN_INIT_PER_GPU": env["ROBOTWIN_INIT_PER_GPU"],
        "ROBOTWIN_RESET_TIMEOUT_S": str(int(reset_timeout_s)),
        "ROBOTWIN_RECORD_ACTION_VIDEO": env["ROBOTWIN_RECORD_ACTION_VIDEO"],
        "ROBOTWIN_PLANNER_CACHE": env["ROBOTWIN_PLANNER_CACHE"],
        "ROBOTWIN_RT_SPP": env["ROBOTWIN_RT_SPP"],
        "ROBOTWIN_RT_DEPTH": env["ROBOTWIN_RT_DEPTH"],
        "LD_PRELOAD": "",
        "LD_LIBRARY_PATH": "",
    }
    sim_pool_reuse = env.get("SIM_POOL_REUSE", "True").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    sim_pool_max_episodes = int(env["SIM_POOL_MAX_EPISODES"])
    sim_pool_max_idle = int(env["SIM_POOL_MAX_IDLE"])
    dsh_judge = _critic_config(env)
    config = [
        {
            "name": "robotwin",
            "_target_": "examples.taichu.robotwin.robot_agent.RobotRobotwinAgentLoop",
            "sim_gpus": sim_gpus,
            "output_root": str(Path(env["EPISODE_OUTPUT"]).resolve()),
            "max_active_episodes": int(env["SIM_ENVS"]) // int(env["AGENT_WORKERS"]),
            "sim_rpc_retries": int(env["SIM_RPC_RETRIES"]),
            "sim_pool_reuse": sim_pool_reuse,
            "sim_pool_max_episodes": sim_pool_max_episodes,
            "sim_pool_max_idle": sim_pool_max_idle,
            "value_critic": dsh_judge,
            "episode_config": {
                "python": str(Path(env["ROBOTWIN_SIM_PYTHON"]).resolve()),
                "robot": "robotwin",
                "python_memory_limit_gib": float(env["PYTHON_MEMORY_LIMIT_GIB"]),
                "rpent_root": str(Path(env["RPENT_ROOT"]).resolve()),
                "cell": {"max_episode_steps": int(env["MAX_ENV_STEPS"])},
                "boot_options": boot_options,
                "primitives": primitives,
                "images": env["ROBOTWIN_IMAGES"],
                "feedback": env["ROBOTWIN_FEEDBACK"],
                "max_turns": int(env["MAX_TURNS"]),
                "max_policy_requests": int(env["MAX_TURNS"]),
                "concise_reasoning": True,
                "budget_s": int(env["EPISODE_BUDGET_S"]),
                "startup_timeout_s": int(env["SIM_STARTUP_TIMEOUT_S"]),
                "call_timeout_s": int(env["SIM_CALL_TIMEOUT_S"]),
                "cpu_threads": int(env["SIM_CPU_THREADS"]),
                "environment": sim_env,
            },
        }
    ]
    return config


def _write_agent_config(path, config):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temp:
        json.dump(config, temp, indent=2)
        temp.write("\n")
    Path(temp.name).replace(path)


def _write_runtime_config(template, output, robot, env):
    import yaml

    config = yaml.safe_load(Path(template).read_text())
    runtime_vars = config.setdefault("env_vars", {})
    # Workers must use the submission environment even if Ray started elsewhere.
    config["py_executable"] = sys.executable
    names = (
        "CONDA_PREFIX",
        "CUDA_HOME",
        "PATH",
        "NCCL_LIB",
        "CUDNN_LIB",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "CUDA_PATH",
        "FLA_TILELANG",
    )
    if robot == "robotwin":
        names += ("FLASHINFER_WORKSPACE_BASE",)
    for name in names:
        if name in env:
            runtime_vars[name] = env[name]
    excludes = config.setdefault("excludes", [])
    if "/examples/taichu/data/" not in excludes:
        excludes.append("/examples/taichu/data/")
    Path(output).write_text(yaml.safe_dump(config, sort_keys=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("has-cupy")
    commands.add_parser("libero-pro-root")
    host = commands.add_parser("ray-host")
    host.add_argument("address")
    for robot in ("libero", "robotwin"):
        prepare = commands.add_parser(robot)
        prepare.add_argument("runtime_template")
        prepare.add_argument("runtime_output")
    args = parser.parse_args()
    if args.command == "has-cupy":
        return 0 if importlib.util.find_spec("cupy") else 1
    if args.command == "ray-host":
        print(urlsplit(args.address).hostname or "")
        return 0
    if args.command == "libero-pro-root":
        # Executed using the simulator interpreter, so its own installation wins.
        spec = importlib.util.find_spec("liberopro")
        print(Path(next(iter(spec.submodule_search_locations))) / "liberopro")
        return 0
    env = os.environ
    script_dir = Path(__file__).resolve().parent
    config = (
        _libero_config(env, script_dir)
        if args.command == "libero"
        else _robotwin_config(env)
    )
    _write_agent_config(Path(env["AGENT_CONFIG"]), config)
    _write_runtime_config(args.runtime_template, args.runtime_output, args.command, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
