"""Cross-process, host-scoped admission for cold native initialization only."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import time
import tempfile
import uuid
from contextlib import contextmanager


@contextmanager
def demand(directory):
    directory = Path(directory)/'.startup-demand'
    path = directory/(uuid.uuid4().hex+'.json')
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(pid=os.getpid(), generation=_generation(os.getpid()),
                                        host=socket.gethostname())))
    except OSError:
        # Priority is an optimization, never a reason to reject a valid trial.
        path = None
    try:
        yield
    finally:
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def startup_priority(owner):
    path = Path(owner)
    if 'debug_prewarm' not in path.parts:
        return 1 if 'debug_trials' in path.parts or 'debug_batches' in path.parts else 0
    for flag in (path.parent/'.startup-demand').glob('*.json'):
        try:
            row = json.loads(flag.read_text())
            if row.get('host') == socket.gethostname() and _generation(row['pid']) == row['generation']:
                return 1
        except (OSError, ValueError, KeyError):
            pass
    return 2


def pressure_limit(maximum):
    """Bound extra cold starts; never terminate an existing SDK on pressure."""
    from .native_admission import host_resources, insufficient
    resources = host_resources()
    if insufficient(resources):
        return 0
    if resources.get('pid_accounting_available'):
        # A high absolute thread count is normal on large Slurm nodes. Respect
        # actual cgroup headroom, including limits inherited from ancestors.
        headrooms = [resources.get('host_ram_available_bytes'),
                     (resources.get('memory') or {}).get('remaining'),
                     (resources.get('address_space') or {}).get('remaining')]
        known = [value for value in headrooms if value is not None]
        capacity = min(maximum, max(1, min(known)//(16*1024**3))) if known else min(maximum, 2)
        pids = (resources.get('pids') or {}).get('remaining')
        if pids is not None:
            capacity = min(capacity, max(1, pids//512))
        return capacity
    candidates = (Path('/sys/fs/cgroup/pids/pids.current'), Path('/sys/fs/cgroup/pids.current'))
    for path in candidates:
        try:
            current = int(path.read_text())
        except (OSError, ValueError):
            continue
        return min(maximum, 2) if current >= 8000 else maximum
    # Unknown host pressure does not justify additional simultaneous SDK boots.
    return min(maximum, 2)


def _generation(pid):
    try:
        fields = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
        return fields[19] if fields[0] not in ('Z', 'X') else None
    except (OSError, IndexError):
        return None


def _first_waiter(directory, now, aging_s):
    rows = []
    for path in directory.glob('wait-*.json'):
        try:
            value = json.loads(path.read_text())
            if _generation(value['pid']) != value['generation']:
                path.unlink(missing_ok=True)
                continue
            # Waiting eventually outranks newly arriving background/foreground
            # requests; no type of task is allowed to starve indefinitely.
            priority = max(0, value['priority']-int((now-value['requested_at'])/aging_s))
            rows.append((priority, value['requested_at'], value['token']))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return min(rows)[2] if rows else None


class StartupPermit:
    def __init__(self, stream, *, waited_s, slot, priority=0, effective_limit=2):
        self.stream = stream
        self.waited_s, self.slot = waited_s, slot
        self.priority, self.effective_limit = priority, effective_limit

    @classmethod
    def acquire(cls, root, owner, *, maximum=2, should_cancel=None, wait_s=600,
                priority=0, priority_fn=None, queue_root=None, aging_s=120,
                limit_fn=None):
        if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= 32:
            raise ValueError('host startup maximum must be between 1 and 32')
        if (isinstance(wait_s, bool) or not isinstance(wait_s, (int, float))
                or not math.isfinite(wait_s) or not 0 <= wait_s <= 600):
            raise ValueError('host startup wait must be 0 (until cancelled) or at most 600 seconds')
        if isinstance(priority, bool) or not isinstance(priority, int) or not 0 <= priority <= 2:
            raise ValueError('startup priority must be 0 (main), 1 (needed branch), or 2 (spare)')
        if not isinstance(aging_s, (int, float)) or not math.isfinite(aging_s) or aging_s <= 0:
            raise ValueError('startup aging interval must be finite and positive')
        directory = Path(root)/socket.gethostname()
        directory.mkdir(parents=True, exist_ok=True)
        # Queue polling and fairness locks stay node-local. Only the head waiter
        # touches legacy capacity locks, avoiding every waiter hammering shared FS.
        key = hashlib.sha256(str(directory.resolve()).encode()).hexdigest()[:20]
        queue = Path(queue_root or Path(tempfile.gettempdir())/'roboharness-start-queue')/key
        queue.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        last_pressure_saved = -float('inf')
        token = uuid.uuid4().hex
        ticket = queue/f'wait-{token}.json'
        row = dict(token=token, pid=os.getpid(), generation=_generation(os.getpid()),
                   owner=str(owner), requested_at=time.time(), priority=priority)
        ticket.write_text(json.dumps(row))
        try:
            with (queue/'queue.lock').open('a+') as guard:
                while True:
                    if should_cancel and should_cancel():
                        raise RuntimeError('native startup admission cancelled')
                    if priority_fn:
                        updated = priority_fn()
                        if isinstance(updated, int) and not isinstance(updated, bool) and 0 <= updated <= 2 and updated != row['priority']:
                            row['priority'] = updated
                            temp = ticket.with_suffix('.tmp')
                            temp.write_text(json.dumps(row))
                            temp.replace(ticket)
                    fcntl.flock(guard, fcntl.LOCK_EX)
                    try:
                        if _first_waiter(queue, time.time(), aging_s) == token:
                            count = min(maximum, max(0, int(limit_fn(maximum)))) if limit_fn else maximum
                            if count == 0 and time.monotonic()-last_pressure_saved >= 5 and Path(owner).is_dir():
                                from .native_admission import host_resources, insufficient
                                info=host_resources()
                                record=dict(at=time.time(),effective_startup_capacity=0,
                                            resources=info,reasons=insufficient(info))
                                try:
                                    path=Path(owner)/'native-startup-resource-wait.json'
                                    temporary=path.with_suffix('.tmp')
                                    temporary.write_text(json.dumps(record,indent=2)+'\n')
                                    temporary.replace(path)
                                except OSError:
                                    pass
                                last_pressure_saved=time.monotonic()
                            free, occupied = [], 0
                            try:
                                for index in range(maximum):
                                    stream = (directory/f'start-{index}.lock').open('a+')
                                    try:
                                        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                    except BlockingIOError:
                                        stream.close()
                                        occupied += 1
                                        continue
                                    free.append((index, stream))
                            except BaseException:
                                for _, opened in free:
                                    opened.close()
                                raise
                            selected = free.pop(0) if occupied < count and free else None
                            for _, unused in free:
                                unused.close()
                            if selected is not None:
                                index, stream = selected
                                try:
                                    stream.seek(0)
                                    stream.truncate()
                                    json.dump(dict(row, acquired_at=time.time(), effective_limit=count), stream)
                                    stream.flush()
                                except BaseException:
                                    stream.close()
                                    raise
                                ticket.unlink(missing_ok=True)
                                return cls(stream, waited_s=time.monotonic()-started, slot=index,
                                           priority=row['priority'], effective_limit=count)
                    finally:
                        fcntl.flock(guard, fcntl.LOCK_UN)
                    if wait_s and time.monotonic()-started >= wait_s:
                        raise TimeoutError('host native startup slots unavailable; no simulator launched')
                    time.sleep(.1)
        finally:
            ticket.unlink(missing_ok=True)

    def stop(self):
        stream, self.stream = self.stream, None
        if stream is not None:
            fcntl.flock(stream, fcntl.LOCK_UN)
            stream.close()
