# CPU EGL probing is adapted from Xiaomi-Robotics-1/eval_robocasa365/rendering.py.
# Copyright (C) 2026 Xiaomi Corporation. Licensed under Apache-2.0 (see LICENSE).
"""Select Mesa CPU EGL only in simulator children, preserving model GPU access."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any


def software_device_index(extensions: list[str]) -> int:
    for index, value in enumerate(extensions):
        if "EGL_MESA_device_software" in value.split():
            return index
    raise RuntimeError("Mesa exposes no EGL_MESA_device_software device; no GPU fallback is used")


def probe_software_device() -> dict[str, Any]:
    """Run in a fresh process whose vendor and platform already select Mesa EGL."""
    import ctypes

    from mujoco.egl import GLContext
    from mujoco.egl import egl_ext as egl

    address = egl.eglGetProcAddress(b"eglQueryDeviceStringEXT")
    if not address:
        raise RuntimeError("eglQueryDeviceStringEXT is unavailable")
    query = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(address)
    extensions = [
        (query(device, 0x3055) or b"").decode(errors="replace")
        for device in egl.eglQueryDevicesEXT()
    ]
    index = software_device_index(extensions)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(index)
    context = GLContext(max_width=16, max_height=16)
    try:
        context.make_current()
        # Resolve against this EGL implementation. A conda libOpenGL can
        # otherwise report an empty string for a valid Mesa EGL context.
        address = egl.eglGetProcAddress(b"glGetString")
        if not address:
            raise RuntimeError("glGetString is unavailable through EGL")
        get_string = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_uint)(address)
        graphics = {
            name: (get_string(value) or b"").decode(errors="replace")
            for name, value in (
                ("GL_VENDOR", 0x1F00),
                ("GL_RENDERER", 0x1F01),
                ("GL_VERSION", 0x1F02),
            )
        }
        if not graphics["GL_RENDERER"]:
            raise RuntimeError("The Mesa software device has no current OpenGL renderer")
    finally:
        context.free()
    return {"mode": "cpu", "device": index, "extensions": extensions, "opengl": graphics}


def cpu_render_environment() -> tuple[dict[str, str], dict[str, Any]]:
    """Verify software EGL in a child and return overrides without mutating the parent."""
    vendor = Path(
        os.environ.get("MESA_EGL_VENDOR_FILE", "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    ).expanduser()
    if not vendor.is_file():
        raise FileNotFoundError(f"Mesa EGL vendor file missing: {vendor}; set MESA_EGL_VENDOR_FILE")
    overrides = {
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "__EGL_VENDOR_LIBRARY_FILENAMES": str(vendor.resolve()),
        "LIBGL_ALWAYS_SOFTWARE": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    environment = {**os.environ, **overrides}
    environment.pop("MUJOCO_EGL_DEVICE_ID", None)
    process = subprocess.run(
        [sys.executable, "-m", "pyrualean.hosts.mujoco_rendering", "--probe"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if process.returncode:
        detail = (process.stderr or process.stdout)[-3000:]
        raise RuntimeError(f"Mesa CPU EGL probe failed: {detail}")
    report = json.loads(process.stdout)
    overrides["MUJOCO_EGL_DEVICE_ID"] = str(report["device"])
    return overrides, report


def init_mujoco_runtime(
    spec: Any,
    args: Namespace,
    out_dir: Path,
    events: Any,
    components: set[str] | None,
    *,
    robot: str,
    render_mode: str,
    rpent_root: Path,
) -> tuple[list[Any], dict[str, Any]]:
    """Attach RPent to our CPU env, retaining its VLA/SAM startup and env identity checks."""
    if render_mode not in ("gpu", "cpu"):
        raise ValueError("render_mode must be 'gpu' or 'cpu'")
    if render_mode == "gpu":
        return spec.init_runtime(args, out_dir, events, components)
    if robot not in ("libero", "robocasa"):
        raise ValueError("CPU rendering is supported only for LIBERO and RoboCasa")
    if args.env_endpoint is not None:
        raise ValueError(
            "render_mode='cpu' requires a private env; external env rendering is unknown"
        )

    from rpent.utils.daemon import ProcessDaemon, pick_free_port

    host, port = "127.0.0.1", pick_free_port()
    env_args = ["--transport", "http", "--host", host, "--port", str(port), "--parent-watch"]
    if robot == "libero":
        env_args += [
            "--suite",
            args.suite,
            "--task",
            str(args.task),
            "--seed",
            str(args.seed),
            "--max-episode-steps",
            str(args.max_episode_steps),
        ]
    else:
        env_args += ["--task-name", args.task_name, "--split", args.split, "--seed", str(args.seed)]
    overrides = {"CUDA_VISIBLE_DEVICES": "", "ROBOT_PLATFORM": robot.upper()}
    if robot == "libero":
        overrides["LIBERO_TYPE"] = args.libero_type
    else:
        overrides["RLDX_RESET_SEED"] = ""
    daemon = ProcessDaemon(
        name="env_server",
        cmd=[
            sys.executable,
            "-m",
            "pyrualean.hosts.mujoco_env_server",
            "--robot",
            robot,
            "--rpent-root",
            str(rpent_root),
            "--render-report",
            str(out_dir / "render.json"),
            "--",
            *env_args,
        ],
        env_overrides=overrides,
        log_path=str(out_dir / "env_server.log"),
    )
    attached = Namespace(**vars(args))
    attached.env_endpoint = f"http://{host}:{port}"
    try:
        daemon.start()
        daemons, runtime = spec.init_runtime(attached, out_dir, events, components)
    except BaseException:
        with contextlib.suppress(Exception):
            daemon.stop()
        raise
    return [daemon, *daemons], runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(probe_software_device()))


if __name__ == "__main__":
    main()
