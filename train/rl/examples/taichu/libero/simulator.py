"""Run the PyRUA episode worker with Robot starts in its private RPent LIBERO server."""

import argparse
import contextlib
import functools
import json
import os
import queue
import signal
import socket
import sys
import threading
import traceback
from argparse import Namespace
from pathlib import Path

from examples.taichu.libero.budget import (
    LiberoBudgetEpisodeMixin,
    PolicyStepBudgetEnvMixin,
    configure_policy_step_budget,
)
from examples.taichu.libero.sim_health import SimulatorHealth

_POOL_MANIFEST_CACHE: dict[str, dict] = {}
_BENCHMARK_CACHE: dict[str, object] = {}
_FRESH_STATES_CACHE: dict[tuple[str, int], object] = {}


def _load_pool_manifest() -> dict:
    pool_path = os.environ["LIBERO_START_POOL"]
    manifest = _POOL_MANIFEST_CACHE.get(pool_path)
    if manifest is None:
        manifest = json.loads(Path(pool_path).read_text(encoding="utf-8"))
        _POOL_MANIFEST_CACHE[pool_path] = manifest
    return manifest


def _resolve_bank_start(task_id: int, seed: int, suite_name: str):
    if os.environ.get("LIBERO_TYPE", "standard") == "pro":
        from rlinf.envs.libero.utils import get_benchmark_overridden

        suite = _BENCHMARK_CACHE.get(suite_name)
        if suite is None:
            suite = get_benchmark_overridden(suite_name)()
            _BENCHMARK_CACHE[suite_name] = suite
        # Match RPent make_env's original test reset mapping exactly.
        states = suite.get_task_init_states(task_id)
        index = seed % len(states)
        first_id = sum(len(suite.get_task_init_states(i)) for i in range(task_id))
        record = dict(
            suite=suite_name,
            task=task_id,
            task_name=suite.get_task(task_id).name,
            seed=seed,
            index=index,
            reset_seed=seed,
            source="pyrua_pro_test",
            visual=False,
            sha256=None,
        )
        return suite, first_id, index, seed, states[index], None, record

    from captain_harness.adapters.libero.fresh_init import (
        FRESH_SEED_BASE,
        load_fresh_init_states,
        select_fresh_state,
    )
    from rlinf.envs.libero.utils import get_benchmark_overridden

    pool = _load_pool_manifest()
    info = pool["files"][f"{suite_name}:{task_id}"]
    suite = _BENCHMARK_CACHE.get(suite_name)
    if suite is None:
        suite = get_benchmark_overridden(suite_name)()
        _BENCHMARK_CACHE[suite_name] = suite
    task = suite.get_task(task_id)
    path = Path(info["path"])
    if path.stem != task.name or path.parent.name != task.problem_folder:
        raise ValueError(
            f"Robot task mapping differs from installed LIBERO: {path} vs {task.name}"
        )

    official_states = suite.get_task_init_states(task_id)
    first_id = sum(len(suite.get_task_init_states(i)) for i in range(task_id))
    if seed >= FRESH_SEED_BASE:
        cache_key = (str(path), len(official_states[0]))
        fresh = _FRESH_STATES_CACHE.get(cache_key)
        if fresh is None:
            fresh = load_fresh_init_states(path, expected_dim=len(official_states[0]))
            if fresh.sha256 != info["sha256"] or len(fresh) != info["n"]:
                raise ValueError(f"Start file does not match pool manifest: {path}")
            _FRESH_STATES_CACHE[cache_key] = fresh
        index, reset_seed, state = select_fresh_state(fresh, seed)
        visual = fresh.visual[index] if fresh.visual else None
        source = "start_bank"
        official_index = 0
    else:
        if not 11 <= seed <= 16:
            raise ValueError(
                f"Expected a bank seed >= {FRESH_SEED_BASE} or held-out seed 11..16: {seed}"
            )
        index = reset_seed = official_index = seed
        state = official_states[index]
        visual = None
        source = "official_validation"

    record = dict(
        suite=suite_name,
        task=task_id,
        task_name=task.name,
        seed=seed,
        index=index,
        reset_seed=reset_seed,
        source=source,
        visual=bool(visual),
        sha256=info["sha256"] if source == "start_bank" else None,
    )
    return suite, first_id, official_index, reset_seed, state, visual, record


class DirectSingleEnv:
    """Single-env adapter keeping MuJoCo/EGL pinned to one dedicated OS thread.

    Eliminates the redundant ReconfigureSubprocEnv child Python process inside
    env_server while matching every method LiberoEnv invokes on ``self.env``.
    """

    def __init__(self, env_fn_param: dict, *, visual=None):
        self.workers = [self]
        self._visual = visual
        self._env = None
        self._queue: queue.Queue = queue.Queue()
        self._closed = False
        self._thread = threading.Thread(
            target=self._loop, name="libero-mujoco-egl", daemon=True
        )
        self._thread.start()
        try:
            self._run(lambda: self._create_env(env_fn_param))
        except BaseException:
            self.close()
            raise

    def _loop(self):
        while True:
            item = self._queue.get()
            if item is None:
                break
            fn, done_ev, box = item
            try:
                box["result"] = fn()
            except BaseException as exc:
                box["error"] = exc
            finally:
                done_ev.set()

    def _run(self, fn):
        if self._closed:
            raise RuntimeError("DirectSingleEnv is already closed")
        done_ev = threading.Event()
        box = {}
        self._queue.put((fn, done_ev, box))
        done_ev.wait()
        if "error" in box:
            raise box["error"]
        return box.get("result")

    def _create_env(self, env_fn_param: dict):
        if os.environ.get("LIBERO_TYPE", "standard") == "pro":
            from liberopro.liberopro.envs import OffScreenRenderEnv
        else:
            from libero.libero.envs import OffScreenRenderEnv

        if self._env is not None:
            with contextlib.suppress(Exception):
                self._env.close()
            self._env = None
        param = dict(env_fn_param)
        seed = param.pop("seed")
        env = OffScreenRenderEnv(**param)
        env.seed(seed)
        self._env = env

    def set_visual(self, visual) -> None:
        self._visual = visual

    def reconfigure_env_fns(self, env_fn_params, id=None):
        param = env_fn_params[0]
        self._run(lambda: self._create_env(param))

    def seed(self, seeds):
        import numpy as np

        seed_val = (
            int(seeds[0])
            if isinstance(seeds, (list, tuple, np.ndarray))
            else int(seeds)
        )
        self._run(lambda: self._env.seed(seed_val))

    def reset(self, id=None):
        import numpy as np
        from captain_harness.adapters.libero.fresh_init import apply_visual_variation

        def _do_reset():
            obs = self._env.reset()
            if self._visual:
                apply_visual_variation(self._env, self._visual)
            return obs

        obs = self._run(_do_reset)
        arr = np.empty(1, dtype=object)
        arr[0] = obs
        return arr

    def set_init_state(self, init_state, id=None):
        import numpy as np

        state = init_state[0]
        obs = self._run(lambda: self._env.set_init_state(state))
        arr = np.empty(1, dtype=object)
        arr[0] = obs
        return arr

    def step(self, actions, id=None):
        import numpy as np

        action = actions[0]
        obs, rew, done, info = self._run(lambda: self._env.step(action))
        return [obs], np.array([rew]), np.array([done]), [info]

    def _robosuite_sim(self):
        rob = getattr(self._env, "env", self._env)
        while hasattr(rob, "env"):
            rob = rob.env
        return rob.sim

    def render_camera(
        self,
        camera_name: str = "agentview",
        height: int = 1024,
        width: int = 1024,
        depth: bool = False,
    ):
        def _do_render():
            sim = self._robosuite_sim()
            return sim.render(
                width=int(width),
                height=int(height),
                camera_name=camera_name,
                depth=bool(depth),
            )

        return self._run(_do_render)

    def get_camera_meta(
        self, camera_name: str = "agentview", height: int = 256, width: int = 256
    ) -> dict:
        def _do_meta():
            from robosuite.utils import camera_utils as _cu

            sim = self._robosuite_sim()
            K = _cu.get_camera_intrinsic_matrix(
                sim, camera_name, int(height), int(width)
            )
            E = _cu.get_camera_extrinsic_matrix(sim, camera_name)
            extent = float(sim.model.stat.extent)
            near = float(sim.model.vis.map.znear) * extent
            far = float(sim.model.vis.map.zfar) * extent
            return {
                "camera_name": camera_name,
                "height": int(height),
                "width": int(width),
                "intrinsic_K": K.tolist(),
                "extrinsic_cam2world": E.tolist(),
                "depth_near": near,
                "depth_far": far,
            }

        return self._run(_do_meta)

    def close(self):
        if self._closed:
            return

        def _do_close():
            if self._env is not None:
                with contextlib.suppress(Exception):
                    self._env.close()
                self._env = None

        with contextlib.suppress(Exception):
            self._run(_do_close)
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=5.0)


def _render_server_environment(
    render_mode: str, prefix: str = "LIBERO"
) -> dict[str, str]:
    if render_mode not in ("cpu", "gpu"):
        raise ValueError(f"{prefix} render mode must be cpu or gpu")
    result = {f"{prefix}_SIM_RENDER_MODE": render_mode, "CUDA_VISIBLE_DEVICES": ""}
    if render_mode == "gpu":
        ids = [int(x) for x in os.environ.get(f"{prefix}_SIM_GPU_IDS", "0").split(",")]
        device = int(
            os.environ.get(f"{prefix}_SIM_GPU_DEVICE", ids[os.getpid() % len(ids)])
        )
        if device not in ids or device < 0:
            raise ValueError(
                f"{prefix} renderer GPU must belong to {prefix}_SIM_GPU_IDS"
            )
        result[f"{prefix}_SIM_GPU_DEVICE"] = str(device)
    return result


def _prepare_render_environment(prefix: str = "LIBERO") -> dict:
    """Configure GL before RPent/robosuite imports, without selecting a torch GPU."""
    if os.environ.get(f"{prefix}_SIM_RENDER_MODE", "cpu") == "cpu":
        from pyrualean.hosts.mujoco_rendering import cpu_render_environment

        overrides, report = cpu_render_environment()
        os.environ.update(overrides)
        return report
    for key in (
        "LIBGL_ALWAYS_SOFTWARE",
        "MESA_LOADER_DRIVER_OVERRIDE",
        "MUJOCO_EGL_DEVICE_ID",
    ):
        os.environ.pop(key, None)
    # Remove Ray's CUDA mask: an empty mask makes the driver's CUDA/EGL mapping
    # unavailable, and a nonempty mask triggers robosuite's incorrect ordinal check.
    # Only EGL is pinned; do not call torch.cuda.set_device in simulator processes.
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    vendor = Path(
        os.environ.get(
            "NVIDIA_EGL_VENDOR_FILE", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
        )
    )
    if not vendor.is_file():
        raise FileNotFoundError(f"NVIDIA EGL vendor file missing: {vendor}")
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(vendor)
    return {"mode": "gpu", "cuda_device": int(os.environ[f"{prefix}_SIM_GPU_DEVICE"])}


def _configure_gpu_render_device(report: dict) -> None:
    """Call after importing RPent env_server, whose import checks MuJoCo isolation."""
    if report["mode"] != "gpu":
        return
    from rpent.utils.egl import cuda_to_egl_map

    mapping = cuda_to_egl_map()
    device = report["cuda_device"]
    if device not in mapping:
        raise RuntimeError(
            f"No NVIDIA EGL device for physical CUDA GPU {device}; mapping={mapping}"
        )
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(mapping[device])
    report["device"] = mapping[device]
    report["egl_cuda_mapping"] = mapping
    # Verify the actual renderer rather than silently accepting software EGL.
    import ctypes

    from mujoco.egl import GLContext
    from mujoco.egl import egl_ext as egl

    context = GLContext(max_width=16, max_height=16)
    try:
        context.make_current()
        address = egl.eglGetProcAddress(b"glGetString")
        if not address:
            raise RuntimeError("GPU EGL context has no glGetString")
        get_string = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_uint)(address)
        report["opengl"] = {
            name: (get_string(value) or b"").decode(errors="replace")
            for name, value in (
                ("GL_VENDOR", 0x1F00),
                ("GL_RENDERER", 0x1F01),
                ("GL_VERSION", 0x1F02),
            )
        }
        if "nvidia" not in report["opengl"]["GL_VENDOR"].lower():
            raise RuntimeError(f"Expected NVIDIA GPU rendering, got {report['opengl']}")
    finally:
        context.free()


def boot_pool_server(
    spec, args, out_dir, events, components, *, robot, render_mode, rpent_root
):
    """Attach RPent to a bank-aware private CPU/GPU rendering server."""
    from rpent.utils.daemon import ProcessDaemon, pick_free_port
    from rpent.utils.rpc.client_utils import wait_for_ready
    from rpent.utils.rpc.http_rpc import HttpRpcClient

    if robot != "libero" or args.libero_type not in ("standard", "pro"):
        raise ValueError("Expected standard LIBERO training or PRO validation")
    host, port = "127.0.0.1", pick_free_port()
    daemon = ProcessDaemon(
        name="env_server",
        cmd=[
            sys.executable,
            "-u",
            "-m",
            "examples.taichu.libero.simulator",
            "server",
            "--suite",
            args.suite,
            "--task",
            str(args.task),
            "--seed",
            str(args.seed),
            "--max-episode-steps",
            str(args.max_episode_steps),
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
        ],
        env_overrides={
            "LIBERO_TYPE": args.libero_type,
            "LIBERO_START_RECORD": str(out_dir / "start-state.json"),
            "LIBERO_RENDER_RECORD": str(out_dir / "render.json"),
            **_render_server_environment(render_mode),
        },
        log_path=str(out_dir / "env_server.log"),
    )
    attached = Namespace(**vars(args))
    attached.env_endpoint = f"http://{host}:{port}"
    try:
        daemon.start()
        wait_for_ready(
            HttpRpcClient(attached.env_endpoint, enable_sessions=False), daemon=daemon
        )
        daemons, runtime = spec.init_runtime(attached, out_dir, events, components)
    except BaseException:
        daemon.stop()
        raise
    return [daemon, *daemons], runtime


def make_bank_env(
    task_id,
    seed,
    suite_name="libero_spatial",
    max_episode_steps=10000,
    *,
    use_direct=False,
):
    from rlinf.envs.libero.libero_env import LiberoEnv
    from robots.libero.env_server import build_env_cfg

    _suite, first_id, official_index, reset_seed, state, visual, record = (
        _resolve_bank_start(task_id, seed, suite_name)
    )

    if use_direct:

        class DirectBankEnv(PolicyStepBudgetEnvMixin, LiberoEnv):
            def __init__(
                self,
                cfg,
                *,
                bank_state,
                bank_visual,
                suite_name,
                task_id,
                max_episode_steps,
            ):
                self._bank_state = bank_state
                self._bank_visual = bank_visual
                self._loaded_key = (
                    str(suite_name),
                    int(task_id),
                    int(max_episode_steps),
                )
                super().__init__(
                    cfg=cfg,
                    num_envs=1,
                    seed_offset=0,
                    total_num_processes=1,
                    worker_info=None,
                )

            def _init_env(self):
                env_fn_params = self.get_env_fn_params()
                self.env = DirectSingleEnv(env_fn_params[0], visual=self._bank_visual)

            def _get_reset_states(self, env_idx):
                return [self._bank_state]

            def reconfigure_bank(
                self,
                *,
                task_id: int,
                seed: int,
                suite_name: str,
                max_episode_steps: int,
            ) -> dict:
                import numpy as np

                suite, f_id, off_idx, r_seed, st, vis, rec = _resolve_bank_start(
                    task_id, seed, suite_name
                )
                new_key = (str(suite_name), int(task_id), int(max_episode_steps))
                cfg = build_env_cfg(
                    task_suite_name=suite_name,
                    specific_reset_id=f_id + off_idx,
                    seed=r_seed,
                    max_episode_steps=max_episode_steps,
                )
                cfg.video_cfg.save_video = False
                configure_policy_step_budget(cfg)
                self.cfg = cfg
                self.seed = r_seed + self.seed_offset
                self.specific_reset_id = cfg.specific_reset_id
                self._generator = np.random.default_rng(seed=self.seed)
                self._generator_ordered = np.random.default_rng(seed=0)
                self.start_idx = 0
                self.task_suite = suite
                self._bank_state = st
                self._bank_visual = vis
                self.env.set_visual(vis)
                self._compute_total_num_group_envs()
                self.reset_state_ids_all = self.get_reset_state_ids_all()
                self.update_reset_state_ids()
                self._init_task_and_trial_ids()
                env_fn_params = self.get_env_fn_params([0])
                # Skip destroying & recreating OffScreenRenderEnv when (suite, task, max_steps) is unchanged;
                # robosuite's env.reset() cleanly reloads the MuJoCo XML model before apply_visual_variation.
                if new_key != self._loaded_key:
                    self.env.reconfigure_env_fns(env_fn_params, [0])
                    self._loaded_key = new_key
                self.is_start = True
                self.current_raw_obs = None
                self._elapsed_steps[:] = 0
                self._reset_metrics()
                return rec

        cfg = build_env_cfg(
            task_suite_name=suite_name,
            specific_reset_id=first_id + official_index,
            seed=reset_seed,
            max_episode_steps=max_episode_steps,
        )
        cfg.video_cfg.save_video = False
        configure_policy_step_budget(cfg)
        env = DirectBankEnv(
            cfg=cfg,
            bank_state=state,
            bank_visual=visual,
            suite_name=suite_name,
            task_id=task_id,
            max_episode_steps=max_episode_steps,
        )
        Path(os.environ["LIBERO_START_RECORD"]).write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        return env

    from captain_harness.adapters.libero.fresh_init import apply_visual_variation

    class BankEnv(PolicyStepBudgetEnvMixin, LiberoEnv):
        def _get_reset_states(self, env_idx):
            return [state]

        def get_env_fns(self):
            def factory(create):
                env = create()
                if visual:
                    reset = env.reset

                    @functools.wraps(reset)
                    def reset_with_visual(*args, **kwargs):
                        output = reset(*args, **kwargs)
                        apply_visual_variation(env, visual)
                        return output

                    env.reset = reset_with_visual
                return env

            return [
                functools.partial(factory, create) for create in super().get_env_fns()
            ]

    cfg = build_env_cfg(
        task_suite_name=suite_name,
        specific_reset_id=first_id + official_index,
        seed=reset_seed,
        max_episode_steps=max_episode_steps,
    )
    cfg.video_cfg.save_video = False
    configure_policy_step_budget(cfg)
    env = BankEnv(
        cfg=cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None
    )
    Path(os.environ["LIBERO_START_RECORD"]).write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return env


def _serve_pooled_env_server(render_report: dict):
    from robots.libero import env_server

    _configure_gpu_render_device(render_report)
    Path(os.environ["LIBERO_RENDER_RECORD"]).write_text(
        json.dumps(render_report, indent=2) + "\n", encoding="utf-8"
    )

    class PersistentLiberoEnvFacade(env_server.LiberoEnvFacade):
        def __init__(self, env, *, meta: dict):
            self._render_report = dict(render_report)
            super().__init__(env, meta=meta)

        def _register_rpc(self) -> None:
            super()._register_rpc()
            self._rpc["env.reconfigure"] = self.reconfigure

        def reconfigure(
            self,
            *,
            suite: str,
            task: int,
            seed: int,
            max_episode_steps: int,
            start_record: str,
            render_record: str | None = None,
        ) -> dict:
            record = self._env.reconfigure_bank(
                task_id=int(task),
                seed=int(seed),
                suite_name=str(suite),
                max_episode_steps=int(max_episode_steps),
            )
            Path(start_record).write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8"
            )
            if render_record:
                Path(render_record).write_text(
                    json.dumps(self._render_report, indent=2) + "\n", encoding="utf-8"
                )
            self._meta = {
                "suite": str(suite),
                "task": int(task),
                "seed": int(seed),
                "max_episode_steps": int(max_episode_steps),
            }
            return dict(self._meta)

    env_server.make_env = functools.partial(make_bank_env, use_direct=True)
    env_server.LiberoEnvFacade = PersistentLiberoEnvFacade
    env_server.main()


class PooledWorkerHost(SimulatorHealth):
    """Persistent PyRUA worker host keeping a single pooled-server alive across episodes."""

    _robot = "LIBERO"

    def __init__(self):
        self.env_daemon = None
        self.env_endpoint: str | None = None
        self.current_episode = None
        self._pool_log_dir: Path | None = None
        self._installed = False

    def _ensure_installed(self):
        if self._installed:
            return
        from pyrualean.hosts import rpent_libero
        from pyrualean.integrations.verl import worker

        install_episode_guides(worker)
        rpent_libero.init_mujoco_runtime = self._boot_or_reconfigure_server
        self._worker_mod = worker
        self._installed = True

    def _boot_or_reconfigure_server(
        self, spec, args, out_dir, events, components, *, robot, render_mode, rpent_root
    ):
        from rpent.utils.daemon import ProcessDaemon, pick_free_port
        from rpent.utils.rpc.client_utils import wait_for_ready
        from rpent.utils.rpc.http_rpc import HttpRpcClient

        if robot != "libero" or args.libero_type not in ("standard", "pro"):
            raise ValueError("Expected standard LIBERO training or PRO validation")

        if self.env_daemon is None:
            host, port = "127.0.0.1", pick_free_port()
            pool_log_dir = self._pool_log_dir or out_dir.parent / "_sim_pool_logs"
            pool_log_dir.mkdir(parents=True, exist_ok=True)
            daemon = ProcessDaemon(
                name="env_server",
                cmd=[
                    sys.executable,
                    "-u",
                    "-m",
                    "examples.taichu.libero.simulator",
                    "pooled-server",
                    "--suite",
                    args.suite,
                    "--task",
                    str(args.task),
                    "--seed",
                    str(args.seed),
                    "--max-episode-steps",
                    str(args.max_episode_steps),
                    "--host",
                    host,
                    "--port",
                    str(port),
                    "--parent-watch",
                ],
                env_overrides={
                    "LIBERO_TYPE": args.libero_type,
                    "LIBERO_START_RECORD": str(out_dir / "start-state.json"),
                    "LIBERO_RENDER_RECORD": str(out_dir / "render.json"),
                    **_render_server_environment(render_mode),
                },
                log_path=str(pool_log_dir / f"env-server-{os.getpid()}.log"),
            )
            endpoint = f"http://{host}:{port}"
            try:
                daemon.start()
                wait_for_ready(
                    HttpRpcClient(endpoint, enable_sessions=False), daemon=daemon
                )
            except BaseException:
                daemon.stop()
                raise
            self.env_daemon = daemon
            self.env_endpoint = endpoint
        else:
            proc = getattr(self.env_daemon, "_proc", None)
            if proc is None or proc.poll() is not None:
                raise RuntimeError("Persistent env_server daemon died unexpectedly")
            client = HttpRpcClient(self.env_endpoint, enable_sessions=False)
            client.call(
                "env.reconfigure",
                kwargs={
                    "suite": args.suite,
                    "task": int(args.task),
                    "seed": int(args.seed),
                    "max_episode_steps": int(args.max_episode_steps),
                    "start_record": str(out_dir / "start-state.json"),
                    "render_record": str(out_dir / "render.json"),
                },
                timeout_s=120.0,
            )

        attached = Namespace(**vars(args))
        attached.env_endpoint = self.env_endpoint
        daemons, runtime = spec.init_runtime(attached, out_dir, events, components)
        return daemons, runtime

    def start_episode(self, config: dict, output_dir: Path) -> dict:
        self._ensure_installed()
        if self.current_episode is not None:
            self.end_episode(reason="preempted")
        self._pool_log_dir = (
            Path(config["pool_log_dir"]) if config.get("pool_log_dir") else None
        )
        episode = self._worker_mod.RobotEpisode(config, Path(output_dir))
        self.current_episode = episode
        ready = episode.start()
        self._start_health_checks(output_dir, "agentview.png")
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
            ep.close()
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


def _run_pooled_worker():
    parser = argparse.ArgumentParser(
        description="Persistent LIBERO pooled episode worker"
    )
    parser.add_argument("--connect", required=True)
    args = parser.parse_args()
    host = PooledWorkerHost()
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
                        # Any episode error leaves the worker in an uncertain state; exit so pool respawns.
                        break
            finally:
                host.shutdown()


MEMORY_SAFE_COMPUTE_PROMPT = """
## Memory-safe numerical computation
Point clouds may contain hundreds of thousands of points. Keep intermediate
arrays small; an N-by-N float64 array costs 8*N*N bytes and can exhaust host RAM.
- Before fitting or decomposing a point cloud, filter invalid points and
  downsample to at most 10,000 points (fewer if sufficient). For example:
  if len(P) > 10000:
      P = P[np.random.default_rng(0).choice(len(P), 10000, replace=False)]
- Always use reduced SVD for tall point clouds or design matrices:
  U, s, Vt = np.linalg.svd(P - P.mean(axis=0), full_matrices=False)
  If only singular values are needed, use compute_uv=False. Never request a
  full N-by-N U matrix for an N-by-3 cloud; PCA needs only the small Vt matrix.
- For weighted least squares, scale rows by sqrt(weights) using broadcasting:
  sw = np.sqrt(weights)
  coef = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)[0]
  Here b is a one-dimensional target. For multiple targets use b * sw[:, None].
  Never construct an N-by-N diagonal weight/residual matrix with np.diag,
  np.eye, or np.tile. Keep residuals and weights as one-dimensional arrays.
- Avoid all-pairs distance matrices and other quadratic-size intermediates;
  use bounded samples, nearest-neighbor queries, or small chunks instead.
"""


def install_episode_guides(worker):
    """Attach optional operating guides and numerical memory guidance to the prompt."""
    from pyrualean import play
    from pyrualean.hosts.common import resolve_rpent_root
    from pyrualean.robots import get_adapter

    class GuidedEpisode(LiberoBudgetEpisodeMixin, worker.RobotEpisode):
        def start(self):
            mode = self.config.get("guides", "off")
            if mode not in ("auto", "on", "off"):
                raise ValueError(f"Unsupported guide mode: {mode}")
            source = None
            if mode != "off":
                adapter = get_adapter(self.config.get("robot", "libero"))
                if adapter.guides_subdir:
                    source = (
                        resolve_rpent_root(self.config.get("rpent_root"))
                        / adapter.guides_subdir
                    )
                elif mode == "on":
                    raise ValueError(
                        f"Robot {adapter.name!r} has no default operating guides"
                    )
            original_prompt = play.build_prompt

            def build_prompt_with_guides(*args, **kwargs):
                if source is not None:
                    files = play.copy_guides(
                        source,
                        self.output / "workspace" / "guides",
                        adapter.guide_names,
                    )
                    record = {"mode": mode, "source": str(source), "files": files}
                    (self.output / "guides.json").write_text(
                        json.dumps(record, indent=2) + "\n", encoding="utf-8"
                    )
                    kwargs["guides"] = True
                prompt = (
                    original_prompt(*args, **kwargs) + "\n" + MEMORY_SAFE_COMPUTE_PROMPT
                )
                if self.config.get("concise_reasoning"):
                    prompt += (
                        "\nKeep reasoning brief. Use the latest observation to choose the next action. "
                        "Avoid repeating earlier analysis. If stuck, check one new observation or change approach.\n"
                    )
                return prompt

            # PyRUA imports build_prompt inside start(); this process hosts only one episode at a time.
            play.build_prompt = build_prompt_with_guides
            try:
                return super().start()
            finally:
                play.build_prompt = original_prompt

    worker.RobotEpisode = GuidedEpisode


def main():
    mode = sys.argv.pop(1)
    if mode == "worker":
        from pyrualean.hosts import rpent_libero
        from pyrualean.integrations.verl import worker

        # This process serves exactly one episode. Reuse PyRUA's host setup,
        # swapping only its private server startup for bank-aware resets.
        rpent_libero.init_mujoco_runtime = boot_pool_server
        install_episode_guides(worker)
        worker.main()
    elif mode == "pooled-worker":
        _run_pooled_worker()
    elif mode == "server":
        report = _prepare_render_environment()
        from robots.libero import env_server

        _configure_gpu_render_device(report)
        Path(os.environ["LIBERO_RENDER_RECORD"]).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        env_server.make_env = make_bank_env
        env_server.main()
    elif mode == "pooled-server":
        report = _prepare_render_environment()
        _serve_pooled_env_server(report)
    else:
        raise ValueError(f"Unknown simulator mode {mode!r}")


if __name__ == "__main__":
    main()
