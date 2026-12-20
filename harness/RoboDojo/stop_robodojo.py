#!/usr/bin/env python3
"""Stop a local RoboHarness RoboDojo batch and preserve its results."""

from __future__ import annotations

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import select
import signal
import sys


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def stop_local(root: Path) -> int:
    batch = root / "batch"
    manifest = read(batch / "manifest.json")
    pid = int(manifest["scheduler_pid"])
    ticks = int(manifest["scheduler_start_ticks"])
    if manifest.get("mode") != "base" or pid <= 1 or ticks <= 0:
        raise ValueError(f"Invalid RoboHarness scheduler identity in {batch / 'manifest.json'}")

    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        print(f"Scheduler PID {pid} has already exited.")
        return 0
    try:
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        if poll.poll(0):
            print(f"Scheduler PID {pid} has already exited.")
            return 0
        proc = Path("/proc") / str(pid)
        fields = (proc / "stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()
        argv = (proc / "cmdline").read_bytes().split(b"\0")
        if int(fields[19]) != ticks:
            raise ValueError(f"Scheduler PID {pid} has been reused.")
        script = os.fsencode(root / "base/batch.py")
        destination = [b"--out", os.fsencode(batch)]
        if script not in argv or not any(
            argv[i : i + 2] == destination for i in range(argv.index(script) + 1, len(argv))
        ):
            raise ValueError(f"Scheduler PID {pid} does not match the requested batch.")
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        print(f"Sent SIGTERM to RoboHarness scheduler PID {pid}. Waiting up to 60 seconds.", flush=True)
        if not poll.poll(60_000):
            print(f"Scheduler PID {pid} is still exiting. Check {batch / 'status.json'}.", file=sys.stderr)
            return 1
    except (FileNotFoundError, ProcessLookupError):
        print(f"Scheduler PID {pid} has already exited.")
        return 0
    finally:
        os.close(fd)

    status = read(batch / "status.json")
    if status["stopped"] and status["counts"]["running"] == 0:
        print(f"Batch stopped. Results are in {batch}.")
        return 0
    raise ValueError(f"Scheduler exited without confirming the stop in {batch / 'status.json'}")


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Run directory containing plan.json and batch/")
    args = parser.parse_args()
    return stop_local(args.run_dir.expanduser().resolve(strict=True))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, AttributeError) as error:
        print(f"RoboHarness stop: {error}", file=sys.stderr)
        raise SystemExit(1)
