"""Serialize transient DA3 GPU workers within an admitted shared allocation."""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import time


@dataclass(frozen=True)
class DA3Permit:
    pass_fds: tuple = ()
    waited_s: float = 0.0
    gpu_uuid: str | None = None


def _allocation(path, config, environ):
    row = json.loads(Path(path).read_bytes())
    gpu, uuid = row.get('physical_gpu'), row.get('gpu_uuid')
    if not (row.get('schema') == 'shared-native-allocation-v1'
            and row.get('admitted') is True and row.get('host') == socket.gethostname()
            and isinstance(gpu, int) and not isinstance(gpu, bool) and 0 <= gpu < 8
            and isinstance(uuid, str) and re.fullmatch(r'GPU-[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}', uuid)
            and type(row.get('native_capacity')) is int
            and 4 <= row['native_capacity'] <= 8
            and isinstance(row.get('allocation_id'), str) and row['allocation_id'].strip()):
        raise RuntimeError('DA3 shared GPU allocation is invalid or revoked')
    visible = config.get('cuda_visible_devices', environ.get('CUDA_VISIBLE_DEVICES'))
    device = str(config.get('device', 'cuda:0'))
    if visible is not None:
        if str(visible) not in (str(gpu), uuid) or device not in ('cuda', 'cuda:0'):
            raise RuntimeError('DA3 CUDA visibility does not match admitted physical GPU')
    elif device != 'cuda:' + str(gpu):
        raise RuntimeError('DA3 CUDA device does not match admitted physical GPU')
    return row


@contextmanager
def da3_gpu_permit(config, *, environ=None, should_cancel=None):
    """Wait outside inference timeout; an inherited FD covers the child lifetime.

    Shared rollout allocations enable this resource gate. Standalone callers
    without an allocation preserve their existing behavior. Only one *transient
    DA3 subprocess* holds the gate; main/native logical workers remain four.
    """
    env = os.environ if environ is None else environ
    path = env.get('ROBOHARNESS_GPU_SHARED_ALLOCATION')
    if path is None or not str(config.get('device', 'cuda:0')).startswith('cuda'):
        yield DA3Permit()
        return
    source = _allocation(path, config, env)
    directory = Path(env.get('ROBOHARNESS_DA3_GPU_PERMIT_DIR',
                            str(Path(tempfile.gettempdir()) / 'roboharness-da3-gpu-permits')))
    directory = directory / socket.gethostname()
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (directory / (source['gpu_uuid'] + '.lock')).open('a+') as stream:
        while True:
            if should_cancel and should_cancel():
                raise RuntimeError('DA3 GPU wait cancelled before inference')
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.1)
        if _allocation(path, config, env) != source:
            raise RuntimeError('DA3 allocation changed while waiting')
        yield DA3Permit((stream.fileno(),), time.monotonic() - started, source['gpu_uuid'])
        # Close only: LOCK_UN would release a live inherited child's lock too.
