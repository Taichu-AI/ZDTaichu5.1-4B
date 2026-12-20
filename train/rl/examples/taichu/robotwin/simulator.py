"""Persistent pooled RoboTwin simulator worker and env_server.

Reuses a long-lived RoboTwin worker + env_server process pinned to one GPU across
episodes so Python/torch/SAPIEN/cuRobo imports are paid once per worker lifetime
instead of every episode, while bounding concurrent GPU initializations via an
inter-process file lock.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import signal
import socket
import sys
import time
import traceback
from pathlib import Path

from examples.taichu.libero.sim_health import SimulatorHealth


def _configure_action_recording(episode, config: dict) -> bool:
    """Disable RPent's per-action frame capture before the first policy action."""
    value = (
        str(
            (config.get("environment") or {}).get(
                "ROBOTWIN_RECORD_ACTION_VIDEO",
                os.environ.get("ROBOTWIN_RECORD_ACTION_VIDEO", "False"),
            )
        )
        .strip()
        .lower()
    )
    if value not in ("true", "false", "1", "0", "yes", "no", "on", "off"):
        raise ValueError("ROBOTWIN_RECORD_ACTION_VIDEO must be a boolean")
    enabled = value in ("true", "1", "yes", "on")
    if not enabled:
        # RPent starts recording during Toolkit construction. Stopping it now
        # makes lingbot_act request return_all_frames=False, while preserving
        # chunk-boundary observations and normal image/depth tools.
        episode.toolkit._primitives.stop_recording()
    return enabled


@contextlib.contextmanager
def _gpu_init_lock(gpu_id: str | None, slots: int):
    """Bound concurrent RoboTwin SAPIEN/cuRobo initializations per GPU on the host."""
    if slots <= 0:
        yield
        return
    gpu_tag = str(gpu_id) if gpu_id not in (None, "") else "default"
    lock_dir = Path("/tmp") / f"pyrualean-robotwin-verl-init-{os.getuid()}"
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    handle = None
    while handle is None:
        for index in range(slots):
            candidate = (lock_dir / f"gpu{gpu_tag}-{index}.lock").open("a")
            try:
                fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                candidate.close()
            else:
                handle = candidate
                break
        if handle is None:
            time.sleep(0.2)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(handle, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            handle.close()


def _serve_pooled_env_server() -> None:
    if os.environ.get("ROBOTWIN_RESET_TIMEOUT_S"):
        from pyrualean.hosts.robotwin_startup import reset_vector_env

        from robotwin.envs.vector_env import VectorEnv

        VectorEnv.reset = reset_vector_env

    # Reuse cuRobo planner graphs and relax ray-tracing quality inside this
    # long-lived simulator process. Both are per-process and must be installed
    # before the first episode builds a scene.
    from examples.taichu.robotwin import sim_optimize

    sim_optimize.install()

    from robots.robotwin import env_server
    from robots.robotwin.robot_spec import env_runtime_contract

    class PersistentRoboTwinEnvFacade(env_server.RoboTwinEnvFacade):
        def _register_rpc(self) -> None:
            super()._register_rpc()
            self._rpc["env.reconfigure"] = self.reconfigure

        def reconfigure(
            self,
            *,
            task_name: str,
            task_config: str,
            seed: int,
            max_episode_steps: int,
            assets_path: str,
        ) -> dict:
            with contextlib.suppress(Exception):
                env_server._teardown_env(self._env)
            self._env = env_server.make_env(
                str(task_name),
                str(task_config),
                int(seed),
                str(assets_path),
                int(max_episode_steps),
            )
            self._metadata = env_runtime_contract(
                task_name=str(task_name),
                task_config=str(task_config),
                seed=int(seed),
                max_episode_steps=int(max_episode_steps),
            )
            return dict(self._metadata)

    env_server.RoboTwinEnvFacade = PersistentRoboTwinEnvFacade
    env_server.main()


class RoboTwinPooledWorkerHost(SimulatorHealth):
    """Persistent PyRUA RoboTwin worker host keeping one pooled env_server alive across episodes."""

    _robot = "RoboTwin"

    def __init__(self):
        self.env_daemon = None
        self.env_endpoint: str | None = None
        self.current_episode = None
        self._installed = False
        self._orig_boot = None

    def _ensure_installed(self):
        if self._installed:
            return
        from pyrualean.hosts import rpent_robotwin
        from pyrualean.integrations.verl import worker

        self._rpent_robotwin = rpent_robotwin
        self._orig_boot = rpent_robotwin.boot
        rpent_robotwin.boot = self._boot_or_reconfigure_and_attach
        self._worker_mod = worker
        self._installed = True

    def _boot_or_reconfigure_and_attach(
        self,
        cell,
        out_dir: Path,
        *,
        rpent_root: str | None = None,
        env_only: bool = False,
        vla_endpoint: str | None = None,
        env_endpoint: str | None = None,
        vla_model_path: str | None = None,
        robotwin_assets_path: str | None = None,
        lingbot_robot_config: str | None = None,
    ):
        from pyrualean.hosts.common import resolve_rpent_root

        resolved_rpent = resolve_rpent_root(rpent_root)
        from rpent.utils.daemon import ProcessDaemon, pick_free_port
        from rpent.utils.rpc.client_utils import wait_for_ready
        from rpent.utils.rpc.http_rpc import HttpRpcClient

        assets = robotwin_assets_path or os.environ.get("ROBOTWIN_ASSETS_PATH")
        if not assets:
            raise ValueError(
                "ROBOTWIN_ASSETS_PATH or boot_options.robotwin_assets_path is required"
            )
        assets = str(Path(assets).expanduser().resolve())
        cuda_device = (
            str(cell.cuda_device)
            if getattr(cell, "cuda_device", None) is not None
            else os.environ.get("CUDA_VISIBLE_DEVICES")
        )
        reset_timeout_s = os.environ.get("ROBOTWIN_RESET_TIMEOUT_S", "600")
        reconfigure_timeout_s = (
            max(180.0, float(reset_timeout_s) + 60.0) if reset_timeout_s else 660.0
        )

        if env_endpoint is None:
            if self.env_daemon is None:
                host, port = "127.0.0.1", pick_free_port()
                pool_log_dir = Path(out_dir).parent / "_sim_pool_logs"
                pool_log_dir.mkdir(parents=True, exist_ok=True)
                env_overrides = {
                    "ROBOTWIN_ASSETS_PATH": assets,
                    "ROBOTWIN_ASSETS_ROOT": assets,
                    "PYTHONHASHSEED": "0",
                }
                if cuda_device is not None and cuda_device != "":
                    env_overrides["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
                if reset_timeout_s:
                    env_overrides["ROBOTWIN_RESET_TIMEOUT_S"] = str(reset_timeout_s)
                daemon = ProcessDaemon(
                    name="robotwin_env_server",
                    cmd=[
                        sys.executable,
                        "-u",
                        "-m",
                        "examples.taichu.robotwin.simulator",
                        "pooled-server",
                        "--rpent-root",
                        str(resolved_rpent),
                        "--",
                        "--task-name",
                        str(cell.task),
                        "--task-config",
                        str(cell.suite),
                        "--seed",
                        str(int(cell.seed)),
                        "--max-episode-steps",
                        str(int(cell.max_episode_steps)),
                        "--assets-path",
                        assets,
                        "--transport",
                        "http",
                        "--host",
                        host,
                        "--port",
                        str(port),
                        "--parent-watch",
                    ],
                    env_overrides=env_overrides,
                    log_path=str(
                        pool_log_dir / f"robotwin-env-server-{os.getpid()}.log"
                    ),
                )
                endpoint = f"http://{host}:{port}"
                try:
                    daemon.start()
                    wait_for_ready(
                        HttpRpcClient(endpoint, enable_sessions=False),
                        daemon=daemon,
                        timeout_s=reconfigure_timeout_s,
                    )
                except BaseException:
                    daemon.stop()
                    raise
                self.env_daemon = daemon
                self.env_endpoint = endpoint
            else:
                proc = getattr(self.env_daemon, "_proc", None)
                if proc is None or proc.poll() is not None:
                    raise RuntimeError(
                        "Persistent RoboTwin env_server daemon died unexpectedly"
                    )
                client = HttpRpcClient(self.env_endpoint, enable_sessions=False)
                client.call(
                    "env.reconfigure",
                    kwargs={
                        "task_name": str(cell.task),
                        "task_config": str(cell.suite),
                        "seed": int(cell.seed),
                        "max_episode_steps": int(cell.max_episode_steps),
                        "assets_path": assets,
                    },
                    timeout_s=reconfigure_timeout_s,
                )
            env_endpoint = self.env_endpoint

        return self._orig_boot(
            cell,
            out_dir,
            rpent_root=rpent_root,
            env_only=env_only,
            vla_endpoint=vla_endpoint,
            env_endpoint=env_endpoint,
            vla_model_path=vla_model_path,
            robotwin_assets_path=assets,
            lingbot_robot_config=lingbot_robot_config,
        )

    def start_episode(self, config: dict, output_dir: Path) -> dict:
        self._ensure_installed()
        if self.current_episode is not None:
            self.end_episode(reason="preempted")
        cell_cfg = config.get("cell") or {}
        gpu_id = cell_cfg.get("cuda_device")
        if gpu_id is None:
            gpu_id = (config.get("environment") or {}).get(
                "CUDA_VISIBLE_DEVICES"
            ) or os.environ.get("CUDA_VISIBLE_DEVICES")
        init_slots = int(
            (config.get("environment") or {}).get(
                "ROBOTWIN_INIT_PER_GPU", os.environ.get("ROBOTWIN_INIT_PER_GPU", "1")
            )
        )
        episode = self._worker_mod.RobotEpisode(config, Path(output_dir))
        self.current_episode = episode
        with _gpu_init_lock(str(gpu_id) if gpu_id is not None else None, init_slots):
            ready = episode.start()
            recording = _configure_action_recording(episode, config)
        self._start_health_checks(output_dir, "head_rgb.png")
        ready["action_video_recording"] = recording
        (Path(output_dir) / "recording.json").write_text(
            json.dumps(dict(action_video_recording=recording)) + "\n", encoding="utf-8"
        )
        if (
            self.env_daemon is not None
            and getattr(self.env_daemon, "_proc", None) is not None
        ):
            ready["env_pids"] = [self.env_daemon._proc.pid]
        return ready

    def execute(self, name: str, arguments: dict) -> dict:
        if self.current_episode is None:
            raise ValueError("No active episode")
        reply = self.current_episode.execute(name, arguments)
        self._check_health(reply)
        return reply

    def status(self) -> dict:
        ep = self.current_episode
        if ep is None:
            raise ValueError("No active episode")
        return ep.final_result or dict(
            environment_success=bool(ep.backend.solved()),
            terminal=False,
            env_steps=ep.backend.env_steps(),
        )

    def result(self, reason: str = "result") -> dict:
        if self.current_episode is None:
            raise ValueError("No active episode")
        return self.current_episode.finalize(reason)

    def end_episode(self, reason: str = "close") -> dict:
        ep = self.current_episode
        self.current_episode = None
        if ep is None:
            return {"closed": True}
        try:
            res = ep.finalize(reason)
        finally:
            try:
                ep.close()
            finally:
                with contextlib.suppress(OSError):
                    os.chdir("/")
        return res

    def shutdown(self) -> None:
        with contextlib.suppress(Exception):
            self.end_episode(reason="shutdown")
        if self.env_daemon is not None:
            with contextlib.suppress(Exception):
                self.env_daemon.stop()
            self.env_daemon = None
            self.env_endpoint = None


def _run_pooled_worker() -> None:
    parser = argparse.ArgumentParser(
        description="Persistent RoboTwin pooled episode worker"
    )
    parser.add_argument("--connect", required=True)
    args = parser.parse_args()
    host = RoboTwinPooledWorkerHost()
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(SystemExit(143)))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(args.connect)
        with connection.makefile("rwb", buffering=0) as stream:

            def send(data):
                stream.write(json.dumps(data, default=str).encode() + b"\n")

            try:
                send(dict(ok=True, data=dict(ready=True, pid=os.getpid())))
                for raw in stream:
                    request = json.loads(raw)
                    op = request["op"]
                    try:
                        if op == "start_episode":
                            data = host.start_episode(
                                request["config"], Path(request["output"])
                            )
                        elif op == "execute":
                            data = host.execute(request["name"], request["arguments"])
                        elif op == "status":
                            data = host.status()
                        elif op == "result":
                            data = host.result(request.get("reason", "result"))
                        elif op == "end_episode":
                            data = host.end_episode(request.get("reason", "close"))
                        elif op == "shutdown":
                            host.shutdown()
                            send(dict(ok=True, data=dict(shutdown=True)))
                            break
                        else:
                            raise ValueError(f"Unknown pooled worker operation: {op!r}")
                        send(dict(ok=True, data=data))
                    except Exception as error:
                        traceback.print_exc()
                        send(dict(ok=False, error=f"{type(error).__name__}: {error}"))
                        break
            finally:
                host.shutdown()


def main() -> None:
    mode = sys.argv.pop(1)
    if mode == "pooled-worker":
        _run_pooled_worker()
    elif mode == "pooled-server":
        parser = argparse.ArgumentParser(
            description="Persistent RoboTwin GPU env_server"
        )
        parser.add_argument("--rpent-root", required=True)
        known, rest = parser.parse_known_args(sys.argv[1:])
        if rest and rest[0] == "--":
            rest = rest[1:]
        from pyrualean.hosts.common import resolve_rpent_root

        resolve_rpent_root(known.rpent_root)
        sys.argv = [sys.argv[0], *rest]
        _serve_pooled_env_server()
    else:
        raise ValueError(f"Unknown RoboTwin simulator mode {mode!r}")


if __name__ == "__main__":
    main()
