"""Launch the native RPent env with only its reset future deadline replaced."""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def main():
    native = Path(os.environ["PYRUALEAN_ROBOTWIN_NATIVE_SERVER"]).resolve()
    sys.path.insert(0, str(native.parents[2]))
    from robotwin.envs.vector_env import VectorEnv

    from pyrualean.hosts.robotwin_startup import reset_vector_env

    VectorEnv.reset = reset_vector_env
    print(f"[startup] native reset deadline={os.environ['ROBOTWIN_RESET_TIMEOUT_S']}s", flush=True)
    runpy.run_path(str(native), run_name="__main__")


if __name__ == "__main__":
    main()
