"""Process-owned immutable source templates; never cache assets or mutable runs."""
import atexit
import os
from pathlib import Path
import shutil
import socket
import tempfile
import threading


class SourceCache:
    def __init__(self, parent):
        self.parent = Path(parent)
        self.directory = None
        self.entries = {}
        self.lock = threading.RLock()
        self.copies = 0
        self.loads = 0

    def copy(self, source, target, loader):
        source, target = Path(source).resolve(), Path(target)
        # An entry becomes visible only after its entire copy succeeds. All
        # consumers receive independent files, including configuration files.
        with self.lock:
            if self.directory is None:
                self.parent.mkdir(parents=True, exist_ok=True)
                self.directory = Path(tempfile.mkdtemp(prefix=f'source-{os.getpid()}-', dir=self.parent))
            cached = self.entries.get(source)
            if cached is None:
                cached = self.directory / str(len(self.entries))
                try:
                    loader(source, cached)
                except BaseException:
                    shutil.rmtree(cached, ignore_errors=True)
                    raise
                self.entries[source] = cached
                self.loads += 1
            shutil.copytree(cached, target)
            self.copies += 1

    def stats(self):
        with self.lock:
            return dict(templates=len(self.entries), source_loads=self.loads,
                        copies=self.copies, hits=self.copies-self.loads,
                        lifetime='this worker process', independent_files=True)

    def close(self):
        with self.lock:
            if self.directory is not None:
                shutil.rmtree(self.directory)
                self.directory = None
                self.entries.clear()


_lock = threading.Lock()
_cache = None


def copy(source, target, loader):
    """Opt-in only for a frozen Physical worker's node-local bench layouts."""
    global _cache
    local = os.environ.get('ROBOHARNESS_NATIVE_LOCAL_ROOT')
    if not local or os.environ.get('ROBOHARNESS_NATIVE_SOURCE_CACHE') != '1':
        return loader(source, target)
    with _lock:
        if _cache is None:
            _cache = SourceCache(Path(local) / socket.gethostname() / 'source-templates')
            atexit.register(_cache.close)
        cache = _cache
    return cache.copy(source, target, loader)


def stats():
    with _lock:
        cache = _cache
    return cache.stats() if cache is not None else None
