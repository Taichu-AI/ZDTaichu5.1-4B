"""Opt-in RoboTwin startup/render accelerators.

Profiling on an H200 (RoboTwin ``demo_randomized``, ``place_shoe``) shows the
per-episode cost is dominated by two things that are recomputed although nothing
about them changes between episodes:

1. ``Robot.set_planner`` builds **two** cuRobo ``MotionGen`` graphs and runs
   ``warmup()`` on each -- ~24 s of a ~28 s ``setup_demo``. The graphs depend only
   on the embodiment/URDF config and the arm base pose, never on the episode seed
   or scene contents, so a pooled simulator process can reuse them.
2. Every ``get_obs`` ray-traces four cameras at 32 samples/pixel, path depth 8
   with the OIDN denoiser (~300 ms/observation). Training does not need that
   fidelity, and the sample count is configurable.

Both patches are installed inside the pooled simulator process *before* the first
episode starts, so Ray workers pick them up without touching the installed
RoboTwin/RPent wheels.

Environment switches (all optional):

``ROBOTWIN_PLANNER_CACHE``   default ``1``. Reuse cuRobo graphs across episodes.
``ROBOTWIN_RT_SPP``          ray-tracing samples/pixel, e.g. ``8``.
``ROBOTWIN_RT_DEPTH``        ray-tracing path depth, e.g. ``4``.
``ROBOTWIN_RT_DENOISER``     ``oidn`` (RoboTwin default) or ``none``.
``ROBOTWIN_RT_SHADER``       ``rt`` (default) or ``default`` (rasterizer).
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any


def _truthy(value: str | None, default: bool = True) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _planner_key(
    origin_pose: Any, active_joints: Any, all_joints: Any, robot_config: Any
) -> str:
    """Hash the inputs that fully determine a cuRobo ``MotionGen`` graph."""
    pose = origin_pose
    payload = {
        "p": [round(float(x), 6) for x in pose.p],
        "q": [round(float(x), 6) for x in pose.q],
        "active": list(active_joints),
        "all": list(all_joints),
        "config": robot_config,
    }
    try:
        return json.dumps(payload, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return repr(payload)


def install_planner_cache() -> dict:
    """Reuse cuRobo MotionGen graphs between episodes of one simulator process.

    A pooled env_server runs episodes strictly sequentially, so a shared
    ``MotionGen`` is never used concurrently. The planner is stateless between
    ``plan_path`` calls (cuRobo resets its internal buffers per call), so reusing
    the warmed graph returns identical trajectories while skipping construction
    and ``warmup()``.
    """
    try:
        from robotwin.envs.robot import planner as planner_mod
        from robotwin.envs.robot import robot as robot_mod
    except Exception as exc:  # noqa: BLE001
        return {"planner_cache": False, "reason": f"{type(exc).__name__}: {exc}"}

    cls = getattr(planner_mod, "CuroboPlanner", None)
    if cls is None:
        return {"planner_cache": False, "reason": "CuroboPlanner unavailable"}
    if getattr(cls, "_robotwin_cache_installed", False):
        return {"planner_cache": True, "reason": "already installed"}

    original_init = cls.__init__
    cache: dict[str, dict] = {}
    lock = threading.Lock()
    stats = {"hits": 0, "misses": 0}

    def __init__(
        self, robot_origion_pose, active_joints_name, all_joints, robot_config=None
    ):
        key = _planner_key(
            robot_origion_pose, active_joints_name, all_joints, robot_config
        )
        with lock:
            cached = cache.get(key)
        if cached is not None:
            # Share the warmed graphs; keep per-episode bookkeeping separate.
            self.__dict__.update({k: v for k, v in cached.items()})
            with lock:
                stats["hits"] += 1
            return
        original_init(
            self,
            robot_origion_pose,
            active_joints_name,
            all_joints,
            robot_config=robot_config,
        )
        with lock:
            cache[key] = dict(self.__dict__)
            stats["misses"] += 1

    cls.__init__ = __init__
    cls._robotwin_cache_installed = True
    cls._robotwin_cache_stats = stats
    # ``robot.py`` imported the class by name, so patch that binding too.
    if getattr(robot_mod, "CuroboPlanner", None) is not None:
        robot_mod.CuroboPlanner = cls
    return {"planner_cache": True, "stats": stats}


def install_ray_tracing() -> dict:
    """Pin RoboTwin's hardcoded ray-tracing quality to configurable values.

    ``Base_Task.setup_scene`` calls these setters with fixed literals on every
    episode, so the setters themselves are wrapped rather than the call site.
    """
    spp = os.environ.get("ROBOTWIN_RT_SPP", "").strip()
    depth = os.environ.get("ROBOTWIN_RT_DEPTH", "").strip()
    denoiser = os.environ.get("ROBOTWIN_RT_DENOISER", "").strip()
    shader = os.environ.get("ROBOTWIN_RT_SHADER", "").strip()
    if not any((spp, depth, denoiser, shader)):
        return {"ray_tracing": False, "reason": "no RT overrides requested"}

    import sapien.render as render

    applied: dict[str, Any] = {}
    if spp:
        value = int(spp)
        original = render.set_ray_tracing_samples_per_pixel
        render.set_ray_tracing_samples_per_pixel = lambda _ignored, _v=value: original(
            _v
        )
        applied["spp"] = value
    if depth:
        value = int(depth)
        original = render.set_ray_tracing_path_depth
        render.set_ray_tracing_path_depth = lambda _ignored, _v=value: original(_v)
        applied["depth"] = value
    if denoiser:
        original = render.set_ray_tracing_denoiser
        render.set_ray_tracing_denoiser = lambda _ignored, _v=denoiser: original(_v)
        applied["denoiser"] = denoiser
    if shader:
        original = render.set_camera_shader_dir
        render.set_camera_shader_dir = lambda _ignored, _v=shader: original(_v)
        applied["shader"] = shader
    return {"ray_tracing": True, **applied}


def install() -> dict:
    """Install every enabled accelerator; safe to call more than once."""
    report: dict[str, Any] = {}
    if _truthy(os.environ.get("ROBOTWIN_PLANNER_CACHE"), default=True):
        report.update(install_planner_cache())
    report.update(install_ray_tracing())
    if report:
        print(f"[sim_optimize] {json.dumps(report, default=str)}", flush=True)
    return report
