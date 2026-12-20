"""External RSS watchdog for Python cells (never runs inside the cell's GIL)."""

import json
import logging
import math
import threading
import time
from pathlib import Path

import psutil

logger = logging.getLogger(__name__)
CHECK_INTERVAL_S = 0.1


def tree_rss(process):
    """RSS sum is deliberately conservative: shared pages can be counted twice."""
    total = 0
    for child in [process, *process.children(recursive=True)]:
        try:
            total += child.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return total


class RssWatchdog:
    def __init__(self, pid, limit_bytes, on_limit):
        self.process = psutil.Process(pid)
        self.limit_bytes = limit_bytes
        self.on_limit = on_limit
        self.stop = threading.Event()
        self.exceeded = None
        self.error = None
        self.thread = threading.Thread(
            target=self._run, name="python-rss-watchdog", daemon=True
        )

    def _run(self):
        try:
            self._poll()
        except Exception as error:
            self.error = error
            logger.exception("Python RSS watchdog failed for PID %s", self.process.pid)
            # Do not let an unmonitored numerical call continue indefinitely.
            try:
                self.process.kill()
            except psutil.NoSuchProcess:
                pass

    def _poll(self):
        while not self.stop.is_set():
            try:
                rss = tree_rss(self.process)
            except psutil.NoSuchProcess:
                return
            if rss > self.limit_bytes:
                self.exceeded = dict(
                    pid=self.process.pid,
                    rss_bytes=rss,
                    limit_bytes=self.limit_bytes,
                    check_interval_s=CHECK_INTERVAL_S,
                    reason="code_memory_limit",
                    timestamp=time.time(),
                )
                self.on_limit(self.exceeded)
                return
            self.stop.wait(CHECK_INTERVAL_S)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()


def guarded_execute(session, name, arguments, execute):
    """Settle an interrupted cell using the last confirmed state, never retry its code."""
    if getattr(session, "_memory_terminal_reply", None) is not None:
        return session._memory_terminal_reply
    limit_gib = float(session.config.get("python_memory_limit_gib", 0))
    if not math.isfinite(limit_gib) or limit_gib < 0:
        raise ValueError("python_memory_limit_gib must be finite and nonnegative")
    if name != "python" or not limit_gib:
        return execute()
    worker = getattr(session, "_worker", None)
    owner = worker if worker is not None else session
    process = owner.process
    # Resolve before submitting the cell; fail visibly if the process cannot be inspected.
    watched = psutil.Process(process.pid)
    tree_rss(watched)
    record_path = Path(session.output) / "memory-limit.json"

    def terminate(record):
        logger.error(
            "Python RSS limit exceeded: %s; episode=%s", record, session.output
        )
        try:
            record_path.write_text(
                json.dumps(dict(record, name=name, arguments=arguments), indent=2)
                + "\n"
            )
        finally:
            # Kill descendants too: some numerical helpers/env servers hold large arrays.
            try:
                children = watched.children(recursive=True)
            except psutil.NoSuchProcess:
                children = []
            for target in [*reversed(children), watched]:
                try:
                    target.kill()
                except psutil.NoSuchProcess:
                    pass

    error = None
    with RssWatchdog(process.pid, int(limit_gib * 1024**3), terminate) as guard:
        try:
            reply = execute()
        except Exception as caught:
            error = caught
    if guard.exceeded is None:
        if guard.error is not None:
            raise RuntimeError("Python RSS monitoring failed") from guard.error
        if error is not None:
            raise error
        return reply
    if worker is not None:
        session._healthy = False
    previous = dict(
        getattr(session, "latest", None) or (session.ready or {}).get("episode", {})
    )
    # No post-kill environment query is possible. Explicitly preserve its provenance.
    episode = dict(
        previous,
        terminal=True,
        reason="code_memory_limit",
        interrupted_tool=True,
        environment_state_confirmed=False,
        memory_limit=guard.exceeded,
    )
    result = dict(
        exception="PythonMemoryLimitExceeded: Python process tree exceeded the RSS limit",
        termination_reason="code_memory_limit",
        memory_limit=guard.exceeded,
        primitive_effects_unknown=True,
    )
    reply = dict(result=result, images=[], episode=episode)
    session._memory_terminal_reply = reply
    (Path(session.output) / "episode-result.json").write_text(
        json.dumps(episode, indent=2) + "\n"
    )
    with (Path(session.output) / "tool-calls.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(name=name, arguments=arguments, **reply)) + "\n")
    return reply
