"""Local scheduler with explicit per-GPU slots for the Actor-only base harness."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def process_ticks(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def terminate_owned(process, ticks):
    """Send only this worker SIGTERM; its handler owns simulator cleanup."""
    if (
        process.poll() is None
        and ticks is not None
        and process_ticks(process.pid) == ticks
    ):
        process.send_signal(signal.SIGTERM)
        return True
    return False


def validate_cases(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a nonempty JSON list")
    result, seen = [], set()
    for case in cases:
        task, layout, seed = case.get("task"), case.get("layout"), case.get("eval_seed")
        if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", task):
            raise ValueError("task must be a simple task identifier")
        if (
            type(layout) is not int
            or layout < 0
            or type(seed) is not int
            or seed not in (0, 1, 2)
        ):
            raise ValueError(
                "layout must be nonnegative and eval_seed must be 0, 1, or 2"
            )
        identity = f"{task}-seed{seed}-layout{layout}"
        if identity in seen:
            raise ValueError(f"duplicate case: {identity}")
        seen.add(identity)
        result.append(dict(task=task, layout=layout, eval_seed=seed, id=identity))
    return result


def classify_result(root, returncode):
    """No missing verdict, interrupted run, or infrastructure error is a task failure."""
    try:
        result = json.loads((Path(root) / "result.json").read_text())
    except (OSError, ValueError):
        return "infrastructure", {
            "reason": "missing_or_invalid_result",
            "returncode": returncode,
        }
    if (
        returncode != 0
        or result.get("infrastructure_error")
        or result.get("native_verified") is not True
        or result.get("score_eligible") is not True
    ):
        return "infrastructure", result
    if result.get("native_success") is True:
        return "success", result
    if result.get("native_success") is False:
        return "failed", result
    return "infrastructure", result


def worker_command(args, case, gpu, destination):
    cmd = [sys.executable, str(Path(__file__).with_name("run.py"))]
    for name in (
        "runtime",
        "machine_config",
        "model_config",
        "model",
        "harness_root",
        "actor_calls",
        "phase_seconds",
        "reasoning_effort",
        "api_protocol",
        "actor_template",
    ):
        value = getattr(args, name, None)
        if value is not None:
            cmd += ["--" + name.replace("_", "-"), str(value)]
    for name in ("task", "layout", "eval_seed"):
        cmd += ["--" + name.replace("_", "-"), str(case[name])]
    return cmd + ["--gpu", str(gpu), "--out", str(destination)]


def run_batch(args, cases, command_factory=worker_command):
    capacity = getattr(args, "workers_per_gpu", 1)
    if not 1 <= capacity <= 8:
        raise ValueError("workers_per_gpu must be between 1 and 8")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "workers").mkdir()
    (root / "episodes").mkdir()
    frozen = json.dumps(cases, sort_keys=True).encode()
    # Infrastructure outcomes (never ordinary failures) may be retried on another GPU.
    retries = max(0, int(getattr(args, "infrastructure_retries", 0) or 0))
    write_json(
        root / "manifest.json",
        dict(
            mode="base",
            cases=cases,
            cases_sha256=hashlib.sha256(frozen).hexdigest(),
            arguments={
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
            created_at=time.time(),
            scheduler_pid=os.getpid(),
            scheduler_start_ticks=process_ticks(os.getpid()),
            retry_policy=("infrastructure_only" if retries else "none"),
            infrastructure_retries=retries,
            gpu_slots=args.gpus,
            workers_per_gpu=capacity,
            infrastructure_tolerance=max(
                1, int(getattr(args, "infrastructure_tolerance", 1) or 1)
            ),
        ),
    )
    from collections import deque

    jobs = deque(cases)
    attempts = {case["id"]: 0 for case in cases}
    failed_gpus = {case["id"]: set() for case in cases}
    inflight = [0]
    stop, lock = threading.Event(), threading.Lock()
    states = {case["id"]: dict(state="queued") for case in cases}
    slots = [
        (gpu, str(gpu) if capacity == 1 else f"{gpu}:{slot}")
        for slot in range(capacity)
        for gpu in args.gpus
    ]
    lanes = {key: dict(state="starting", gpu=gpu) for gpu, key in slots}
    blocked_gpus = set()
    # Consecutive infrastructure outcomes per GPU; a GPU pauses only after this many in a row.
    tolerance = max(1, int(getattr(args, "infrastructure_tolerance", 1) or 1))
    streak = {gpu: 0 for gpu in args.gpus}
    # Optional: at most one simulator initialising per GPU. A start counts as finished once
    # the episode issues its first model request, exits, or exceeds the boot timeout.
    serialize = bool(getattr(args, "serialize_gpu_startup", False))
    boot_timeout = float(getattr(args, "gpu_startup_timeout", 1200) or 1200)
    booting = {gpu: None for gpu in args.gpus}

    def save():
        counts = {
            name: sum(s["state"] == name for s in states.values())
            for name in ("queued", "running", "success", "failed", "infrastructure")
        }
        valid = counts["success"] + counts["failed"]
        write_json(
            root / "status.json",
            dict(
                updated_at=time.time(),
                stopped=stop.is_set(),
                counts=counts,
                native_success_rate=counts["success"] / valid if valid else None,
                cases=states,
                lanes=lanes,
            ),
        )

    def interrupt(signum, frame):
        stop.set()

    previous = {
        sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)
    }

    def lane(gpu, lane_key):
        while not stop.is_set():
            with lock:
                if gpu in blocked_gpus:
                    break
                case = None
                for index, candidate in enumerate(
                    jobs
                ):  # prefer a case that has not failed on this GPU
                    if gpu not in failed_gpus[candidate["id"]]:
                        case = candidate
                        del jobs[index]
                        break
                if case is None and jobs:
                    # Only reuse a GPU a case already failed on when no other GPU can take it.
                    others = [
                        g for g in args.gpus if g != gpu and g not in blocked_gpus
                    ]
                    if not others or failed_gpus[jobs[0]["id"]] >= set(others):
                        case = jobs.popleft()
                if case is None:
                    if inflight[0] == 0:
                        break
                    wait = True
                else:
                    wait = False
                    inflight[0] += 1
                    attempts[case["id"]] += 1
            if wait:  # a running case may still be requeued for an infrastructure retry
                time.sleep(2)
                continue
            attempt = attempts[case["id"]]
            name = case["id"]
            destination = (
                root
                / "episodes"
                / (name if attempt == 1 else f"{name}-attempt{attempt}")
            )
            record = dict(
                case=case,
                gpu=gpu,
                lane=lane_key,
                out=str(destination),
                started_at=time.time(),
                attempt=attempt,
            )
            try:
                with (root / "workers" / f"{destination.name}.log").open("w") as log:
                    environment = dict(os.environ)
                    if getattr(args, "allocation_dir", None):
                        allocation = args.allocation_dir / f"gpu{gpu}.json"
                        if not allocation.is_file():
                            raise ValueError(f"missing GPU allocation: {allocation}")
                        environment["ROBOHARNESS_GPU_SHARED_ALLOCATION"] = str(
                            allocation.resolve()
                        )
                    if serialize:
                        while not stop.is_set():
                            with lock:
                                if booting[gpu] is None:
                                    booting[gpu] = str(destination)
                                    break
                            time.sleep(1)
                    boot_started = time.monotonic()
                    proc = subprocess.Popen(
                        command_factory(args, case, gpu, destination),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        env=environment,
                    )
                    ticks = process_ticks(proc.pid)
                    record.update(pid=proc.pid, start_ticks=ticks)
                    write_json(root / "workers" / f"{destination.name}.json", record)
                    with lock:
                        history = states[name].get("attempts", [])
                        states[name] = dict(state="running", attempts=history, **record)
                        lanes[lane_key] = dict(state="running", gpu=gpu, case=name)
                        save()
                    sent = False
                    while proc.poll() is None:
                        if stop.is_set() and not sent:
                            sent = terminate_owned(proc, ticks)
                        if (
                            serialize
                            and booting[gpu] == str(destination)
                            and (
                                any((destination / "model").glob("*/*.request.json"))
                                or time.monotonic() - boot_started > boot_timeout
                            )
                        ):
                            with lock:
                                booting[gpu] = None
                        time.sleep(0.2)
                    code = proc.returncode
                    if serialize and booting[gpu] == str(destination):
                        with lock:
                            booting[gpu] = None
                state, result = classify_result(destination, code)
                record.update(returncode=code, result=result, finished_at=time.time())
            except Exception as exc:
                state = "infrastructure"
                record.update(
                    error=f"{type(exc).__name__}: {exc}", finished_at=time.time()
                )
            with lock:
                inflight[0] -= 1
                history = states[name].get("attempts", []) + [
                    dict(attempt=attempt, gpu=gpu, out=str(destination), state=state)
                ]
                retry = (
                    state == "infrastructure"
                    and attempt <= retries
                    and not stop.is_set()
                )
                if retry:
                    failed_gpus[name].add(gpu)
                    jobs.append(case)
                    states[name] = dict(
                        state="queued", retry_pending=True, attempts=history, case=case
                    )
                else:
                    states[name] = dict(state=state, attempts=history, **record)
                streak[gpu] = streak[gpu] + 1 if state == "infrastructure" else 0
                if streak[gpu] >= tolerance:
                    blocked_gpus.add(gpu)
                paused = gpu in blocked_gpus
                lanes[lane_key] = dict(
                    state="paused_infrastructure" if paused else "available",
                    gpu=gpu,
                    last_case=name,
                    infrastructure_streak=streak[gpu],
                )
                write_json(root / "workers" / f"{destination.name}.json", record)
                save()
            # Fail closed once a GPU reaches the consecutive-infrastructure tolerance; the
            # infrastructure case itself is never retried or scored.
            if paused:
                break
        with lock:
            if lanes[lane_key]["state"] != "paused_infrastructure":
                lanes[lane_key] = dict(
                    state="paused_infrastructure"
                    if gpu in blocked_gpus
                    else "stopped"
                    if stop.is_set()
                    else "queue_empty",
                    gpu=gpu,
                )
            save()

    try:
        with lock:
            save()
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            futures = [pool.submit(lane, gpu, key) for gpu, key in slots]
            for future in futures:
                future.result()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        with lock:
            save()
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--cases", type=Path, help="JSON list of task/layout/eval_seed objects"
    )
    selection.add_argument("--tasks", nargs="+")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--layouts", default="0,1,2")
    parser.add_argument("--gpus", required=True, help="Comma-separated GPU indices")
    parser.add_argument("--workers-per-gpu", type=int, default=1, choices=range(1, 9))
    parser.add_argument(
        "--serialize-gpu-startup",
        action="store_true",
        help="Allow only one simulator to initialise at a time on each GPU",
    )
    parser.add_argument(
        "--gpu-startup-timeout",
        type=float,
        default=1200,
        help="Seconds after which a still-booting simulator stops blocking its GPU",
    )
    parser.add_argument(
        "--infrastructure-retries",
        type=int,
        default=0,
        help="Retry an infrastructure outcome up to this many extra times, preferring another GPU (ordinary failures are never retried)",
    )
    parser.add_argument(
        "--infrastructure-tolerance",
        type=int,
        default=1,
        help="Pause a GPU after this many consecutive infrastructure outcomes on it (default 1)",
    )
    parser.add_argument(
        "--allocation-dir",
        type=Path,
        help="Explicit host allocation directory containing gpuN.json",
    )
    for name in ("out", "runtime", "machine-config", "model-config", "harness-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--actor-calls", type=int, default=100)
    parser.add_argument(
        "--phase-seconds",
        type=float,
        default=0,
        help="Wall-clock phase limit in seconds; 0 disables it (native/action and Actor-call budgets still apply)",
    )
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument(
        "--api-protocol",
        choices=("chat_completions", "responses"),
        default="chat_completions",
    )
    parser.add_argument(
        "--actor-template",
        choices=(
            "original",
            "no-public-format-v1",
            "original-persist-v1",
            "claude-public-v1",
            "three-field-v1",
            "three-field-v2",
            "fable-checklist-v1",
        ),
        default="original",
        help="Passed to every run.py worker",
    )
    args = parser.parse_args()
    try:
        args.gpus = [int(value) for value in args.gpus.split(",")]
        if not args.gpus or len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
            raise ValueError("GPU indices must be unique and nonnegative")
        if args.workers_per_gpu > 1 and not args.allocation_dir:
            raise ValueError(
                "Multiple workers per GPU require an explicit allocation directory"
            )
        cases = (
            json.loads(args.cases.read_text())
            if args.cases
            else [
                dict(task=task, layout=int(layout), eval_seed=int(seed))
                for task in args.tasks
                for seed in args.seeds.split(",")
                for layout in args.layouts.split(",")
            ]
        )
        cases = validate_cases(cases)
        if args.actor_calls <= 0 or args.phase_seconds < 0:
            raise ValueError(
                "actor_calls must be positive and phase_seconds nonnegative"
            )
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    states = run_batch(args, cases)
    return 0 if all(s["state"] in ("success", "failed") for s in states.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
