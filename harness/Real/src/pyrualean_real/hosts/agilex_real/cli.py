"""AgileX options for the shared pyrualean.play CLI."""
import os
import time
from pathlib import Path

from pyrualean.hosts.rpent_robotwin import Cell
from .config import CALIBRATION


def add_cell_args(parser):
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("instruction", nargs="?", help="RoboTwin task instruction")
    task.add_argument("--task", help="RoboTwin task instruction")


def add_boot_args(parser):
    parser.add_argument("--agilex", action="store_true", help="use the AgileX Piper arms")
    parser.add_argument("--execute", action="store_true", help="enable physical motion")
    parser.add_argument("--config", "--calibration", dest="calibration", type=Path,
                        default=CALIBRATION, help="robot YAML; default: scripts/configs/agilex.yaml")


def defaults(parser):
    parser.set_defaults(
        out=Path("runs") / time.strftime(f"agilex-%Y%m%d-%H%M%S-{os.getpid()}"),
        runtime="openai", model="taichu", base_url="http://127.0.0.1:18057/v1",
        images="on-demand", feedback="rich", primitives="no-vla", max_turns=60,
        budget_s=3600, openai_temperature=0., openai_max_tokens=16384,
        openai_timeout_s=900., openai_nudges=0,
    )


def validate(parser, args):
    if args.primitives != "no-vla" or args.arm != "cells":
        parser.error("--agilex requires --arm cells and --primitives no-vla")
    if not (args.task or args.instruction or "").strip() or min(
            args.budget_s, args.max_episode_steps) <= 0 or (
            args.max_turns is not None and args.max_turns <= 0):
        parser.error("provide a task and positive budgets")
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    if not args.calibration.is_file():
        parser.error(f"cannot read calibration: {args.calibration}")
    print("输出目录", args.out.resolve())


def cell_from_args(args):
    return Cell("demo_randomized", args.task or args.instruction, 0,
                args.max_episode_steps, cuda_device=args.cuda_device)


def boot_options(args):
    return dict(agilex=True, execute=args.execute, calibration=str(args.calibration.resolve()))
