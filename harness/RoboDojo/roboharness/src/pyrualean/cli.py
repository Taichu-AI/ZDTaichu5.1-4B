"""Public CLI for independent Physical and pure coding modes."""
from __future__ import annotations
import argparse
import sys
from . import __version__

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "code":
        import os
        from pathlib import Path
        worker = Path(__file__).resolve().parents[2] / "modes/coding/scripts/lean_remote_worker.py"
        if not worker.is_file():
            raise SystemExit("Pure coding requires the RoboHarness source checkout; run its scripts/lean_remote_worker.py --control-mode code")
        os.execv(sys.executable, [sys.executable, str(worker), *argv[1:]])
    if argv and argv[0] == "play":
        from .play import main as play
        return play(argv[1:])
    parser = argparse.ArgumentParser(prog="roboharness", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("code", help="run isolated pure coding (code --help for options)")
    sub.add_parser("play", help="run Physical (play --help for simulation options)")
    sub.add_parser("api", help="show Physical robot API and physical workspace instructions")
    args = parser.parse_args(argv)
    if args.command == "api":
        import inspect
        from .physical.system.prompts import COMMON
        from .physical.system.toolkit import Actions, PhysicalTools
        from .physical.system.workspace import StateView
        from .physical.perception import PerceptionTools
        print(COMMON)
        for prefix, cls in [('robot', Actions), ('tools', PerceptionTools),
                            ('tools', PhysicalTools), ('workspace', StateView)]:
            for name, method in inspect.getmembers(cls, inspect.isfunction):
                if not name.startswith('_'):
                    print(f"{prefix}.{name}{inspect.signature(method)}")
                    print(inspect.getdoc(method) or '')
    return 0
