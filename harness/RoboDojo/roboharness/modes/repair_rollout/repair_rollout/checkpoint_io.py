"""Bounded local checkpoint hot writes with byte-preserving async publication.

Only immutable PNG/namespace leaves are staged. Their external logical paths
never change, and the checkpoint JSON is exposed only after ``fence`` succeeds.
Native RPC, workspace and transport paths are deliberately not redirected.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import tempfile
import time

from .efficiency import digest


class CheckpointPublisher:
    def __init__(self, logical_root, local_root, *, max_pending=8):
        self.logical_root = Path(logical_root).resolve()
        key = hashlib.sha256(str(self.logical_root).encode()).hexdigest()[:20]
        self.local_root = Path(local_root) / str(os.getpid()) / key
        self.local_root.mkdir(parents=True, exist_ok=False)
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="checkpoint-publish"
        )
        self.pending = []
        self.closed = False
        self.max_pending = max_pending
        self.stats = dict(
            staged_files=0,
            staged_bytes=0,
            published_files=0,
            published_bytes=0,
            local_write_wall_s=0.0,
            background_publish_wall_s=0.0,
            fence_wait_wall_s=0.0,
        )

    def submit(self, logical_path, payload, *, mode=0o644):
        if self.closed:
            raise RuntimeError("checkpoint publisher already closed")
        logical = Path(logical_path).resolve()
        relative = logical.relative_to(self.logical_root)
        local = self.local_root / relative
        if local.exists():
            raise ValueError("immutable checkpoint leaf already staged")
        started = time.monotonic()
        local.parent.mkdir(parents=True, exist_ok=True)
        with local.open("xb") as stream:
            stream.write(payload)
        local.chmod(mode)
        self.stats["local_write_wall_s"] += time.monotonic() - started
        expected = hashlib.sha256(payload).hexdigest()
        self.stats["staged_files"] += 1
        self.stats["staged_bytes"] += len(payload)
        if len(self.pending) >= self.max_pending:
            self.pending.pop(0).result()
        self.pending.append(
            self.executor.submit(self._publish, local, logical, expected, mode)
        )

    def _publish(self, local, logical, expected, mode):
        started = time.monotonic()
        logical.parent.mkdir(parents=True, exist_ok=True)
        if logical.exists():
            raise ValueError("immutable external checkpoint leaf already exists")
        fd, name = tempfile.mkstemp(prefix="." + logical.name + ".", dir=logical.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                os.fchmod(stream.fileno(), mode)
                stream.write(local.read_bytes())
                stream.flush()
                os.fsync(stream.fileno())
            if digest(name) != expected:
                raise OSError("checkpoint publication byte mismatch")
            os.replace(name, logical)
            directory = os.open(logical.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            if digest(logical) != expected:
                raise OSError("checkpoint publication readback mismatch")
            self.stats["published_files"] += 1
            self.stats["published_bytes"] += logical.stat().st_size
        finally:
            Path(name).unlink(missing_ok=True)
            self.stats["background_publish_wall_s"] += time.monotonic() - started

    def fence(self):
        started = time.monotonic()
        try:
            for future in self.pending:
                future.result()
            self.pending.clear()
        finally:
            self.stats["fence_wait_wall_s"] += time.monotonic() - started

    def close(self):
        if self.closed:
            return
        try:
            self.fence()
        finally:
            self.closed = True
            self.executor.shutdown(wait=True)
        # Delete local hot leaves only after every published byte is committed.
        import shutil

        shutil.rmtree(self.local_root)
