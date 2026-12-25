"""RealMan live task options for the shared pyrualean.play CLI."""
import os
import time
from pathlib import Path

from . import DEFAULT_CONFIG, Cell


def add_cell_args(parser):
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("instruction", nargs="?", help="LIBERO task instruction")
    task.add_argument("--task", help="LIBERO task instruction")


def add_boot_args(parser):
    parser.add_argument("--realman", action="store_true", help="use the RealMan right arm")
    parser.add_argument("--config", "--realman-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--execute", action="store_true", help="enable physical motion")
    parser.add_argument("--sam3-endpoint", default=os.getenv("SAM3_ENDPOINT", "127.0.0.1:8790"))


def defaults(parser):
    parser.set_defaults(
        out=Path("runs")/time.strftime(f"realman-%Y%m%d-%H%M%S-{os.getpid()}"),
        runtime="openai", model="taichu", base_url="http://127.0.0.1:18057/v1",
        api_key_env=None, images="on-demand", feedback="pure",
        max_turns=60, budget_s=3600, primitives="no-vla", openai_temperature=0.,
        openai_max_tokens=16384, openai_timeout_s=600., openai_nudges=10,
    )


def validate(parser, args):
    if args.primitives != "no-vla":
        parser.error("--realman requires --primitives no-vla")
    if not (args.task or args.instruction or "").strip() or min(
            args.budget_s, args.max_turns, args.max_episode_steps) <= 0:
        parser.error("provide a task and positive budgets")
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    print("输出目录", args.out.resolve())


def cell_from_args(args):
    return Cell("libero_object", 0, 0, args.max_episode_steps, cuda_device=args.cuda_device)


def boot_options(args):
    return dict(realman=True, task_language=args.task or args.instruction,
                execute=args.execute, config=str(args.config.resolve()),
                sam3_endpoint=args.sam3_endpoint)


