#!/usr/bin/env python3
"""Bootstrap Real and dispatch to official PyRUA-Lean through the live extension."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "environment":
        from pyrualean_real.hosts.real_robot_common.environment import main
        del sys.argv[1]
        main()
    else:
        from pyrualean_real.play import main
        raise SystemExit(main(sys.argv[1:]))
