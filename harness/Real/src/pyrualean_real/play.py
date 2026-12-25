"""Run live tasks with the adjacent official pyrualean.play implementation."""
import argparse
import importlib
import json
import os
from pathlib import Path
import time

from pyrualean import play as official
from pyrualean.arms import IMAGE_POLICIES

from .bootstrap import OFFICIAL_ROOT, REAL_ROOT
from .runtime import Episode, HOSTS, conclude_result, live_extensions, run_openai_agent

build_prompt = official.build_prompt


def play_episode(cell, out_dir, *, robot="libero", boot_options=None, **options):
    options.setdefault("runtime", "openai")
    boot_options = dict(boot_options or {})
    machines = [name for name in HOSTS if boot_options.get(name)]
    if len(machines) != 1:
        raise ValueError("select exactly one of agilex, aubo or realman")
    machine = machines[0]
    if robot != HOSTS[machine][0] or options.get("primitives") != "no-vla":
        raise ValueError(f"{machine} requires {HOSTS[machine][0]} and no-vla")
    if options.get("arm") != "cells" or options.get("runtime", "openai") != "openai":
        raise ValueError("real tasks require --arm cells --runtime openai")
    if any(key in boot_options for key in ("snapshot", "snapshot_path", "offline", "calls")):
        raise ValueError("recording replay and offline modes were removed")
    out = Path(out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory must be empty: {out}")
    episode = Episode(machine, bool(boot_options.get("execute")), out)
    cwd = Path.cwd()
    try:
        with live_extensions(episode, run_openai_agent):
            result = official.play_episode(cell, out, robot=robot, boot_options=boot_options, **options)
    finally:
        os.chdir(cwd)
    result.setdefault("host", {})["official_root"] = str(OFFICIAL_ROOT)
    result["host"]["real_root"] = str(REAL_ROOT)
    return conclude_result(episode, result)


def main(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    choice = pre.add_mutually_exclusive_group(required=True)
    for name in HOSTS:
        choice.add_argument("--" + name, action="store_true")
    known, _ = pre.parse_known_args(argv)
    machine = next(name for name in HOSTS if getattr(known, name))
    host = importlib.import_module(HOSTS[machine][1])
    cli = importlib.import_module(HOSTS[machine][1] + ".cli") if machine != "aubo" else host
    parser = argparse.ArgumentParser(prog=f"run_{machine}_task.sh", allow_abbrev=False,
        description="Real-time robot task using the unchanged official pyrualean.play")
    parser.add_argument("--robot", default=HOSTS[machine][0])
    parser.add_argument("--arm", default="cells", choices=("cells",))
    parser.add_argument("--runtime", default="openai", choices=("openai",))
    cli.add_cell_args(parser)
    cli.add_boot_args(parser)
    parser.add_argument("--out", type=Path,
        default=REAL_ROOT / "runs" / time.strftime(f"{machine}-%Y%m%d-%H%M%S-{os.getpid()}"))
    parser.add_argument("--cuda-device", type=int)
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    parser.add_argument("--model", default="taichu")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--images", default="on-demand", choices=IMAGE_POLICIES)
    parser.add_argument("--feedback", default="rich" if machine == "agilex" else "pure",
                        choices=("rich", "pure"))
    parser.add_argument("--primitives", default="no-vla", choices=("no-vla",))
    parser.add_argument("--max-turns", type=int, default=60)
    parser.add_argument("--budget-s", type=float, default=3600)
    parser.add_argument("--openai-temperature", type=float, default=0.)
    parser.add_argument("--openai-max-tokens", type=int, default=16384)
    parser.add_argument("--openai-timeout-s", type=float, default=900 if machine == "agilex" else 600)
    parser.add_argument("--openai-nudges", type=int, default=0 if machine == "agilex" else 10)
    parser.add_argument("--openai-tool-choice", choices=("auto", "required"), default="auto")
    parser.add_argument("--openai-extra-body")
    parser.add_argument("--image-max-side", type=int, default=0)
    parser.add_argument("--max-consecutive-timeouts", type=int, default=2)
    args = parser.parse_args(argv)
    if args.robot != HOSTS[machine][0]:
        parser.error(f"{machine} requires --robot {HOSTS[machine][0]}")
    if not (args.task or getattr(args, "instruction", None) or "").strip():
        parser.error("provide a task instruction")
    if min(args.budget_s, args.max_episode_steps, args.max_turns, args.openai_timeout_s) <= 0:
        parser.error("budgets and timeouts must be positive")
    if args.max_consecutive_timeouts < 0:
        parser.error("--max-consecutive-timeouts must be nonnegative")
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    cell = cli.cell_from_args(args)
    options = cli.boot_options(args)
    model_options = dict(temperature=args.openai_temperature, max_tokens=args.openai_max_tokens,
        request_timeout_s=args.openai_timeout_s, nudges=args.openai_nudges,
        tool_choice=args.openai_tool_choice, image_max_side=args.image_max_side,
        max_consecutive_timeouts=args.max_consecutive_timeouts)
    if args.openai_extra_body:
        try:
            extra = json.loads(args.openai_extra_body)
        except ValueError as exc:
            parser.error(str(exc))
        if not isinstance(extra, dict):
            parser.error("--openai-extra-body requires a JSON object")
        model_options["extra_body"] = extra
    result = play_episode(cell, args.out, robot=args.robot, boot_options=options,
        arm=args.arm, runtime=args.runtime, primitives=args.primitives, model=args.model,
        base_url=args.base_url, api_key_env=args.api_key_env, images=args.images,
        feedback=args.feedback, max_turns=args.max_turns, budget_s=args.budget_s,
        openai_options=model_options)
    print(json.dumps(dict(status=result["status"], out=str(args.out.resolve()),
                         error=result.get("error")), ensure_ascii=False))
    return 2 if result.get("error") or result["status"] in ("planner_error", "boot_error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
