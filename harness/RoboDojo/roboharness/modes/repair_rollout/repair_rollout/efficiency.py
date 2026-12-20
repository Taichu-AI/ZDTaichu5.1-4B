"""Durable small control artifacts and exclusive monotonic phase accounting.

No simulator/provider imports. This is not a live workspace staging layer.
"""

from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from functools import wraps


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sync_file(path):
    """Make existing evidence durable without rewriting its original bytes."""
    path = Path(path)
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def sync_tree(root):
    """One final evidence fence; sync each directory once, preserve all bytes."""
    root = Path(root)
    directories = {root, root.parent}
    for path in root.rglob("*"):
        if path.is_file():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
            directories.add(path.parent)
        elif path.is_dir():
            directories.add(path)
    for path in sorted(directories, key=lambda p: len(p.parts), reverse=True):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def commit_json(path, value):
    """Publish exact bytes durably; unchanged bytes cause no metadata rewrite."""
    path = Path(path)
    raw = (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.read_bytes() == raw:
            return hashlib.sha256(raw).hexdigest()
    except FileNotFoundError:
        pass
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        if path.read_bytes() != raw:
            raise OSError("control artifact readback mismatch")
        return hashlib.sha256(raw).hexdigest()
    finally:
        Path(name).unlink(missing_ok=True)


class PhaseTrace:
    """One worker thread's exclusive phases; nested scopes split outer spans.

    Transport is the actual adapter call, not necessarily bare HTTP. Native
    execution includes toolkit planning/perception; neither is GPU compute time.
    Records are buffered and explicitly flushed; an abrupt kill can lose a tail.
    """

    def __init__(self, path, **identity):
        self.path = Path(path)
        self.identity = identity
        self.stack = []
        self.start = time.monotonic_ns()
        self.monotonic_origin_ns = self.start
        self.wall_origin = time.time()
        self.boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.events = []

    def _end(self):
        now = time.monotonic_ns()
        if self.stack:
            name, fields = self.stack[-1]
            self.events.append(
                dict(
                    self.identity,
                    **fields,
                    phase=name,
                    begin_ns=self.start,
                    end_ns=now,
                    elapsed_s=(now - self.start) / 1e9,
                    wall_origin=self.wall_origin,
                    monotonic_origin_ns=self.monotonic_origin_ns,
                    boot_id=self.boot_id,
                    pid=os.getpid(),
                )
            )
        self.start = now

    @contextmanager
    def phase(self, name, **fields):
        self._end()
        self.stack.append((name, fields))
        try:
            yield
        finally:
            self._end()
            self.stack.pop()

    def flush(self):
        if self.stack:
            raise RuntimeError("flush after closing all phase scopes")
        commit_json(
            self.path,
            dict(
                schema="exclusive-worker-phases-v1",
                semantics="exclusive wall time, not GPU compute; transport includes adapter IO",
                spans=self.events,
            ),
        )


def phase(owner, name, **fields):
    trace = getattr(owner, "trace", None)
    return trace.phase(name, **fields) if trace is not None else nullcontext()


def timed(name):
    def decorate(fn):
        @wraps(fn)
        def wrapped(self, *args, **kwargs):
            with phase(self, name, source=str(self.root)):
                return fn(self, *args, **kwargs)

        return wrapped

    return decorate
