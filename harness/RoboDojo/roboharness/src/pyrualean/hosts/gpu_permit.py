"""Opt-in per-host worker GPU lease with finite native-process tokens."""
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import threading
import time


class GpuPermit:
    _lock = threading.RLock()
    _owners = {}

    def __init__(self, key):
        self.key, self.active, self.pid = key, True, os.getpid()
        self.process = None
        self.process_group = None

    @staticmethod
    def _foreign_native(gpu):
        # Old workers do not hold our lock. Never admit beside a foreign/orphan
        # RoboHarness native renderer just because its worker lease is absent.
        for path in Path('/proc').iterdir():
            if not path.name.isdigit():continue
            try:
                argv=path.joinpath('cmdline').read_bytes().decode(errors='replace').split('\0')
                if not any('lean_sim_bootstrap.py' in value for value in argv):continue
                if not any('eval_client/main.py' in value for value in argv):continue
                target=int(argv[argv.index('--device_id')+1])
                if target != gpu:continue
                ancestor=int(path.name);seen=set()
                while ancestor>1 and ancestor not in seen and ancestor!=os.getpid():
                    seen.add(ancestor)
                    row=Path('/proc',str(ancestor),'stat').read_text().rsplit(')',1)[1].split()
                    ancestor=int(row[1])
                if ancestor!=os.getpid():return int(path.name)
            except (OSError,ValueError,IndexError):continue
        return None

    @classmethod
    def acquire(cls, directory, gpu, owner, should_cancel=None, wait_s=30, max_per_owner=1):
        allocation = os.environ.get('ROBOHARNESS_GPU_SHARED_ALLOCATION')
        if allocation:
            from .shared_gpu_permit import SharedGpuPermit
            return SharedGpuPermit.acquire(directory, gpu, owner, allocation,
                should_cancel=should_cancel, wait_s=wait_s)
        if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
            raise ValueError('GPU permit requires a nonnegative physical GPU integer')
        if isinstance(max_per_owner, bool) or not isinstance(max_per_owner, int) or not 1 <= max_per_owner <= 6:
            raise ValueError('native GPU token cap must be an integer from 1 through 6')
        if isinstance(wait_s, bool) or not isinstance(wait_s, (int, float)) or not math.isfinite(wait_s) or not 0 < wait_s <= 600:
            raise ValueError('native GPU admission wait must be finite, positive and at most 600 seconds')
        root = Path(directory).resolve()/socket.gethostname()
        root.mkdir(parents=True, exist_ok=True)
        path = root/('gpu-%d.lock'%gpu);key=str(path)
        deadline = time.monotonic()+wait_s
        while True:
            if should_cancel and should_cancel():
                raise RuntimeError('GPU permit wait cancelled')
            foreign=cls._foreign_native(gpu)
            if foreign is not None:
                raise RuntimeError('foreign native process still owns GPU %d: PID %d'%(gpu,foreign))
            with cls._lock:
                entry = cls._owners.get(key)
                if entry is not None and entry['pid'] != os.getpid():
                    # Forked children are separate workers, never inherit owner privileges.
                    entry['stream'].close();del cls._owners[key];entry=None
                if entry is not None:
                    if entry['cap'] != max_per_owner:
                        raise ValueError('native GPU token cap differs within one worker')
                    if entry['count'] < max_per_owner:
                        entry['count'] += 1
                        return cls(key)
                else:
                    stream = path.open('a+')
                    try:
                        # Across workers this remains an exclusive host-level lease.
                        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        stream.close()
                    else:
                        stream.seek(0);stream.truncate()
                        json.dump(dict(pid=os.getpid(),gpu=gpu,owner=str(owner),
                                       native_tokens=max_per_owner),stream);stream.flush()
                        cls._owners[key]=dict(stream=stream,count=1,cap=max_per_owner,pid=os.getpid())
                        return cls(key)
            if should_cancel is None or time.monotonic() >= deadline:
                raise RuntimeError('native physical GPU permit is busy: '+key)
            time.sleep(.05)

    def bind_process(self, process):
        self.process = process
        try:self.process_group = os.getpgid(process.pid)
        except (AttributeError, ProcessLookupError):self.process_group = getattr(process,'pid',None)

    def _live_process_group(self):
        if self.process_group is None:return None
        for path in Path('/proc').iterdir():
            if not path.name.isdigit():continue
            try:
                stat=path.joinpath('stat').read_text().rsplit(')',1)[1].split()
                if stat[0]!='Z' and int(stat[2])==self.process_group:return int(path.name)
            except (OSError,ValueError,IndexError):continue
        return None

    def stop(self):
        with self._lock:
            if not self.active or self.pid != os.getpid():return
            if self.process is not None and (self.process.poll() is None or self._live_process_group() is not None):
                # Keep registry/FD held; never return a token for a live native client.
                raise RuntimeError('native GPU permit still owns a live process')
            self.active=False
            entry=self._owners[self.key];entry['count']-=1
            if entry['count']==0:
                fcntl.flock(entry['stream'].fileno(),fcntl.LOCK_UN)
                entry['stream'].close();del self._owners[self.key]
