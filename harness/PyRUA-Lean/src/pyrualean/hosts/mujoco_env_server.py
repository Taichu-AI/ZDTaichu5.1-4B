"""Start an unmodified RPent MuJoCo server with verified Mesa CPU rendering."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

from .common import resolve_rpent_root
from .mujoco_rendering import cpu_render_environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("libero", "robocasa"), required=True)
    parser.add_argument("--rpent-root", required=True)
    parser.add_argument("--render-report", type=Path, required=True)
    parser.add_argument("env_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    env_args = args.env_args[1:] if args.env_args[:1] == ["--"] else args.env_args
    if any(value == "--cuda-device" or value.startswith("--cuda-device=") for value in env_args):
        parser.error("CPU env must not receive --cuda-device; VLA/SAM GPU selection is separate")
    root = resolve_rpent_root(args.rpent_root)
    overrides, report = cpu_render_environment()
    os.environ.update(overrides)
    args.render_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"CPU EGL renderer: {report['opengl']['GL_RENDERER']}; simulator CUDA hidden", flush=True)
    entry = root / "robots" / args.robot / "env_server.py"
    sys.argv = [str(entry), *env_args]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
