"""Opt-in RoboTwin reset deadlines; leave installed RPent/native files unchanged."""

from __future__ import annotations

import contextlib
import os
import sys
import time
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path


def reset_vector_env(self, env_idx=None, env_seeds=None):
    """Preserve native seed/reset behavior, with a bounded configurable future wait."""
    if not self.envs:
        self._init_envs()
    if env_idx is None:
        env_idx = list(range(self.n_envs))
    elif isinstance(env_idx, list | tuple):
        env_idx = list(env_idx)
    else:
        import torch

        env_idx = env_idx.tolist() if isinstance(env_idx, torch.Tensor) else [env_idx]
    timeout = float(os.environ["ROBOTWIN_RESET_TIMEOUT_S"])
    started = time.monotonic()
    print(
        f"[startup] resetting envs={env_idx}, seeds={env_seeds}, deadline={timeout:g}s",
        flush=True,
    )
    deadline = time.monotonic() + timeout
    futures = {}
    for idx in env_idx:
        if 0 <= idx < self.n_envs:
            seed = None
            if env_seeds is not None and len(env_seeds) == len(env_idx):
                seed = env_seeds[env_idx.index(idx)]
            futures[idx] = self.env_thread_pool.submit(self.envs[idx].reset, env_seed=seed)
    for idx, future in futures.items():
        try:
            future.result(timeout=max(0, deadline - time.monotonic()))
        except FutureTimeoutError as exc:
            raise RuntimeError(f"SubEnv {idx} reset exceeded {timeout:g}s") from exc
        except Exception as exc:
            raise RuntimeError(f"SubEnv {idx} reset error: {type(exc).__name__}: {exc}") from exc
    print(f"[startup] reset completed in {time.monotonic() - started:.3f}s", flush=True)


@contextlib.contextmanager
def reset_runtime(spec):
    """Temporarily select our env entry point and the corresponding client deadline."""
    value = os.environ.get("ROBOTWIN_RESET_TIMEOUT_S")
    if not value:
        yield
        return
    timeout = float(value)
    if not 120 <= timeout <= 1800:
        raise ValueError("ROBOTWIN_RESET_TIMEOUT_S must be between 120 and 1800 seconds")
    from robots.robotwin.env_client import RoboTwinEnvClient

    original_spawn = spec._spawn_env_server
    original_timeouts = RoboTwinEnvClient._TIMEOUT_S

    def spawn(args, output_dir):
        if args.env_endpoint is not None:
            return original_spawn(args, output_dir)
        from rpent.utils.daemon import ProcessDaemon, pick_free_port
        from rpent.utils.rpc.http_rpc import HttpRpcClient

        assets = spec._resolve_env_runtime_path(args)
        if assets is None:
            raise ValueError("robotwin-assets-path is required to launch the env server")
        device, _ = spec._resolve_cuda_devices(args)
        port = pick_free_port()
        native = spec.get_repo_root() / "robots/robotwin/env_server.py"
        command = [
            sys.executable,
            str(Path(__file__).with_name("robotwin_env_server.py")),
            "--task-name",
            args.task_name,
            "--task-config",
            args.task_config,
            "--seed",
            str(args.seed),
            "--max-episode-steps",
            str(args.max_episode_steps),
            "--assets-path",
            str(assets),
            "--transport",
            "http",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--parent-watch",
        ]
        overrides = {
            "ROBOTWIN_ASSETS_PATH": str(assets),
            "PYRUALEAN_ROBOTWIN_NATIVE_SERVER": str(native),
            "ROBOTWIN_RESET_TIMEOUT_S": str(timeout),
        }
        if device is not None:
            overrides["CUDA_VISIBLE_DEVICES"] = device
        daemon = ProcessDaemon(
            "robotwin_env_server",
            command,
            env_overrides=overrides,
            log_path=str(output_dir / "robotwin_env_server.log"),
        )
        client = HttpRpcClient(f"http://127.0.0.1:{port}")
        daemon.start()
        return daemon, client

    try:
        # Allow the server to report its inner timeout before the HTTP client expires.
        RoboTwinEnvClient._TIMEOUT_S = {**original_timeouts, "env.reset": timeout + 60}
        spec._spawn_env_server = spawn
        yield
    finally:
        spec._spawn_env_server = original_spawn
        RoboTwinEnvClient._TIMEOUT_S = original_timeouts
