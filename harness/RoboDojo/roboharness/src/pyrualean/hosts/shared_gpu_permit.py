"""Explicit allocation-bound native tokens shared by independent workers.

The existing whole-GPU lock is held SHARED while any token is live, so legacy
exclusive owners remain incompatible. Each main/prewarm native consumes one
EXCLUSIVE token. No setting changes the legacy default or reclaims a process.
"""
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time


def generation(pid):
    try:
        row = Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
        return row[19] if row[0] not in ('Z','X') else None
    except (OSError,IndexError):
        return None


class SharedGpuPermit:
    def __init__(self, stream, lease, record):
        self.stream, self.lease, self.record = stream, lease, record
        self.active, self.process, self.process_group = True, None, None
        self.pid = os.getpid()

    @staticmethod
    def _write(stream, record):
        stream.seek(0);stream.truncate()
        json.dump(record,stream);stream.flush();os.fsync(stream.fileno())

    @staticmethod
    def device_uuid(gpu):
        from .native_admission import gpu_query
        output, _ = gpu_query(['-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'])
        return output.strip()

    @staticmethod
    def _registered_workers(directory):
        owners = set()
        for path in directory.glob('token-*.lock'):
            with path.open('a+') as stream:
                try:
                    fcntl.flock(stream,fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    try:
                        stream.seek(0);row=json.load(stream)
                        if generation(row['pid']) == row['start_ticks']:
                            owners.add(row['pid'])
                    except (ValueError,KeyError):
                        pass
                else:
                    fcntl.flock(stream,fcntl.LOCK_UN)
        return owners

    @staticmethod
    def _retains_fd(pid, path, *, exclude_fd=None):
        """Same live inode, not just a stale pathname or an open probe FD."""
        try:
            expected=Path(path).stat()
            for fd in Path('/proc',str(pid),'fd').iterdir():
                if pid==os.getpid() and int(fd.name)==exclude_fd:continue
                try:
                    actual=fd.stat()
                    if (actual.st_dev,actual.st_ino)==(expected.st_dev,expected.st_ino):return True
                except OSError:continue
        except OSError:pass
        return False

    @staticmethod
    def _bound_native(row):
        if 'native_pid' not in row:return True  # reserved before spawn/cold gate
        try:
            pid=row['native_pid']
            if (type(pid) is not int or generation(pid)!=row['native_start_ticks']
                    or os.getpgid(pid)!=row['native_process_group']):return False
            seen=set()
            while pid>1 and pid not in seen:
                if pid==row['pid']:return True
                seen.add(pid)
                pid=int(Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[1])
        except (OSError,ValueError,IndexError,KeyError):pass
        return False

    @classmethod
    def _registered_tokens(cls, directory, allocation):
        """Retained, allocation-bound leases still consume capacity after lock loss.

        Shared-FS flock is not the only proof of an active token. A live worker
        with both original token/GPU FDs and exact process/native generations
        may not be classified as foreign or have its token reused merely because
        the server currently grants another flock. Unbound, changed or stale
        metadata alone never grants this fallback ownership.
        """
        occupied={}
        for path in directory.glob('token-*.lock'):
            with path.open('a+') as stream:
                held=False
                try:
                    try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:held=True
                    stream.seek(0)
                    try:row=json.load(stream)
                    except ValueError:continue
                    try:
                        valid=(type(row['pid']) is int and generation(row['pid'])==row['start_ticks']
                            and row['gpu']==allocation['physical_gpu'] and row['gpu_uuid']==allocation['gpu_uuid']
                            and row['allocation_id']==allocation['allocation_id']
                            and row['native_capacity']==allocation['native_capacity']
                            and type(row['token']) is int and 0<=row['token']<allocation['native_capacity']
                            and path.name==f"token-{row['token']}.lock")
                    except KeyError:valid=False
                    if not valid:continue
                    retained=(not held and cls._retains_fd(row['pid'],path,exclude_fd=stream.fileno())
                        and cls._retains_fd(row['pid'],directory.parent/f"gpu-{row['gpu']}.lock")
                        and cls._bound_native(row))
                    if held or retained:occupied[path.name]=row
                finally:
                    if not held:fcntl.flock(stream,fcntl.LOCK_UN)
        return occupied

    @staticmethod
    def _foreign_native(gpu, owners):
        for path in Path('/proc').iterdir():
            if not path.name.isdigit():continue
            try:
                argv=path.joinpath('cmdline').read_bytes().decode(errors='replace').split('\0')
                if not any('lean_sim_bootstrap.py' in v for v in argv):continue
                if not any('eval_client/main.py' in v for v in argv):continue
                if int(argv[argv.index('--device_id')+1]) != gpu:continue
                ancestor=int(path.name);seen=set()
                while ancestor>1 and ancestor not in owners and ancestor not in seen:
                    seen.add(ancestor)
                    ancestor=int(Path('/proc',str(ancestor),'stat').read_text().rsplit(')',1)[1].split()[1])
                if ancestor not in owners:return int(path.name)
            except (OSError,ValueError,IndexError):continue
        return None

    @classmethod
    def acquire(cls, root, gpu, owner, allocation_path, *, should_cancel=None, wait_s=30):
        allocation_path=Path(allocation_path).resolve()
        allocation=json.loads(allocation_path.read_text())
        cap=allocation.get('native_capacity')
        if (allocation.get('schema')!='shared-native-allocation-v1'
                or allocation.get('admitted') is not True
                or allocation.get('host')!=socket.gethostname()
                or type(gpu) is not int or allocation.get('physical_gpu')!=gpu
                or type(cap) is not int or not 1<=cap<=8
                or not allocation.get('allocation_id') or not allocation.get('gpu_uuid')):
            raise ValueError('explicit host/GPU/capacity native allocation required')
        if cls.device_uuid(gpu) != allocation['gpu_uuid']:
            raise ValueError('shared native allocation physical GPU UUID mismatch')
        if isinstance(wait_s,bool) or not isinstance(wait_s,(int,float)) or not math.isfinite(wait_s) or not 0<=wait_s<=600:
            raise ValueError('shared native admission wait must be 0 (until cancelled) or at most 600 seconds')
        root=Path(root).resolve()/socket.gethostname();root.mkdir(parents=True,exist_ok=True)
        directory=root/f'gpu-{gpu}.shared';directory.mkdir(exist_ok=True)
        deadline=None if wait_s==0 else time.monotonic()+wait_s
        foreign_identity, foreign_since = None, None
        while True:
            if should_cancel and should_cancel():raise RuntimeError('shared GPU native admission cancelled')
            if json.loads(allocation_path.read_text()) != allocation:
                raise ValueError('shared native allocation revoked or changed while waiting')
            with (directory/'registry.lock').open('a+') as guard:
                fcntl.flock(guard,fcntl.LOCK_EX)
                binding=directory/'allocation.json'
                if binding.exists():
                    if json.loads(binding.read_text()) != allocation:
                        raise ValueError('shared GPU allocation changed; new permit directory required')
                else:
                    binding.write_text(json.dumps(allocation,sort_keys=True)+'\n')
                occupied=cls._registered_tokens(directory,allocation)
                owners={row['pid'] for row in occupied.values()}
                foreign=cls._foreign_native(gpu,owners)
                if foreign is not None:
                    identity = (foreign, generation(foreign))
                    if identity != foreign_identity:
                        foreign_identity, foreign_since = identity, time.monotonic()
                    if time.monotonic()-foreign_since >= 10 or (deadline is not None and time.monotonic() >= deadline):
                        raise RuntimeError(f'foreign native process still owns GPU {gpu}: PID {foreign}')
                    # A sibling can be publishing its spawn receipt or finishing
                    # native cleanup. Recheck ownership without granting a token
                    # and without holding the registry lock needed by that writer.
                    fcntl.flock(guard,fcntl.LOCK_UN)
                    time.sleep(.1)
                    continue
                foreign_identity, foreign_since = None, None
                lease=(root/f'gpu-{gpu}.lock').open('a+')
                try:
                    fcntl.flock(lease,fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                else:
                    for token in range(cap):
                        if f'token-{token}.lock' in occupied:continue
                        stream=(directory/f'token-{token}.lock').open('a+')
                        try:fcntl.flock(stream,fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            stream.close();continue
                        record=dict(pid=os.getpid(),start_ticks=generation(os.getpid()),
                            gpu=gpu,gpu_uuid=allocation['gpu_uuid'],allocation_id=allocation['allocation_id'],
                            native_capacity=cap,token=token,owner=str(owner),acquired_at=time.time())
                        try:
                            # Revocation during a full-pool wait must not admit
                            # a native after root has returned the GPU to training.
                            if json.loads(allocation_path.read_text()) != allocation:
                                raise ValueError('shared native allocation revoked or changed while waiting')
                            cls._write(stream,record)
                            return cls(stream,lease,record)
                        except BaseException:
                            stream.close();lease.close();raise
                    lease.close()
            if deadline is not None and time.monotonic()>=deadline:raise RuntimeError('shared GPU native capacity exhausted')
            time.sleep(.2 if wait_s==0 else .05)

    def bind_process(self, process):
        self.process=process
        self.process_group=os.getpgid(process.pid)
        with (Path(self.stream.name).parent/'registry.lock').open('a+') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            self.record.update(native_pid=process.pid,native_start_ticks=generation(process.pid),
                               native_process_group=self.process_group)
            self._write(self.stream,self.record)

    def _live_group(self):
        if self.process_group is None:return False
        for path in Path('/proc').iterdir():
            if not path.name.isdigit():continue
            try:
                row=path.joinpath('stat').read_text().rsplit(')',1)[1].split()
                if row[0]!='Z' and int(row[2])==self.process_group:return True
            except (OSError,ValueError,IndexError):continue
        return False

    def stop(self):
        if not self.active or self.pid!=os.getpid():return
        if self.process is not None and (self.process.poll() is None or self._live_group()):
            raise RuntimeError('shared GPU token still owns a live native process')
        self.active=False
        fcntl.flock(self.stream,fcntl.LOCK_UN);self.stream.close()
        fcntl.flock(self.lease,fcntl.LOCK_UN);self.lease.close()
