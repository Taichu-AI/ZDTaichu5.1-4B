"""Read-only native launch headroom, separate from task or simulator state."""
import json
import os
from pathlib import Path
import resource
import subprocess
import time

GIB = 1024 ** 3


def gpu_query(arguments):
    """NVML queries may wait behind concurrent CUDA context initialization."""
    for attempt in range(3):
        try:
            return subprocess.check_output(['nvidia-smi', *arguments], text=True, timeout=30), attempt
        except subprocess.TimeoutExpired:
            if attempt == 2:
                raise
            time.sleep(.5 * (attempt + 1))


def _number(path):
    try:
        value = Path(path).read_text().strip()
        return None if value == 'max' else int(value)
    except (OSError, ValueError):
        return None


def _reclaimable(used_path):
    """Inactive page cache charged to a cgroup v2 memory controller (the kernel reclaims it on demand)."""
    stat = Path(used_path).with_name('memory.stat')
    if Path(used_path).name != 'memory.current':
        return 0
    try:
        for line in stat.read_text().splitlines():
            key, _, value = line.partition(' ')
            if key == 'inactive_file':
                return max(0, int(value))
    except (OSError, ValueError):
        pass
    return 0


def _pair(candidates, reclaim=False):
    rows = []
    for used_path, max_path in candidates:
        used, maximum = _number(used_path), _number(max_path)
        if used is not None and maximum is not None and maximum < 2**60:
            cache = min(used, _reclaimable(used_path)) if reclaim else 0
            rows.append(dict(used=used, limit=maximum, reclaimable=cache, remaining=max(0, maximum-(used-cache))))
    return min(rows, key=lambda x:x['remaining']) if rows else None


def cgroup_directories():
    """Include the unified Slurm task cgroup and all enforcing ancestors."""
    root = Path('/sys/fs/cgroup')
    directories = [root]
    try:
        for line in Path('/proc/self/cgroup').read_text().splitlines():
            hierarchy, controllers, relative = line.split(':', 2)
            if hierarchy != '0' or controllers or '..' in Path(relative).parts:
                continue
            current = root / relative.lstrip('/')
            while current != root:
                directories.append(current)
                current = current.parent
    except (OSError, ValueError):
        pass
    return directories


def host_resources():
    info = {}
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, value = line.split(':', 1)
            if key == 'MemAvailable':
                info['host_ram_available_bytes'] = int(value.split()[0])*1024
        status = Path('/proc/self/status').read_text().splitlines()
        virtual = next((int(x.split()[1])*1024 for x in status if x.startswith('VmSize:')), 0)
        soft, _ = resource.getrlimit(resource.RLIMIT_AS)
        if soft != resource.RLIM_INFINITY:
            info['address_space'] = dict(limit=soft, used=virtual, remaining=max(0,soft-virtual))
    except (OSError, ValueError):
        pass
    directories = cgroup_directories()
    info['pid_accounting_available'] = any(_number(d/'pids.current') is not None for d in directories)
    info['pids'] = _pair([(d/'pids.current', d/'pids.max') for d in directories] + [
        ('/sys/fs/cgroup/pids.current','/sys/fs/cgroup/pids.max'),
        ('/sys/fs/cgroup/pids/pids.current','/sys/fs/cgroup/pids/pids.max')])
    # Inactive page cache (e.g. simulator assets read from disk) is reclaimable, so it
    # does not count against the headroom available to a new simulator.
    info['memory'] = _pair([(d/'memory.current', d/'memory.max') for d in directories] + [
        ('/sys/fs/cgroup/memory.current','/sys/fs/cgroup/memory.max'),
        ('/sys/fs/cgroup/memory/memory.usage_in_bytes','/sys/fs/cgroup/memory/memory.limit_in_bytes')], reclaim=True)
    return info


def insufficient(info, gpu=None):
    minimum_ram = int(os.environ.get('ROBOHARNESS_NATIVE_MIN_HOST_RAM_BYTES', str(8*GIB)))
    minimum_pids = int(os.environ.get('ROBOHARNESS_NATIVE_MIN_PID_HEADROOM', '512'))
    minimum_gpu = int(os.environ.get('ROBOHARNESS_NATIVE_MIN_GPU_FREE_MIB', '16384'))
    reasons = []
    for name, remaining in [('host_ram',info.get('host_ram_available_bytes')),
                            ('cgroup_memory',(info.get('memory') or {}).get('remaining')),
                            ('address_space',(info.get('address_space') or {}).get('remaining'))]:
        if remaining is not None and remaining < minimum_ram:
            reasons.append(dict(resource=name,remaining=remaining,required=minimum_ram))
    remaining = (info.get('pids') or {}).get('remaining')
    if remaining is not None and remaining < minimum_pids:
        reasons.append(dict(resource='cgroup_pids',remaining=remaining,required=minimum_pids))
    if gpu is not None and gpu['free_mib'] < minimum_gpu:
        reasons.append(dict(resource='physical_gpu_memory',remaining=gpu['free_mib'],required=minimum_gpu))
    return reasons


def check_launch(gpu, directory):
    """Reject before Popen; never reclaim someone else's memory or processes."""
    output, retries = gpu_query(['-i',str(gpu),
        '--query-gpu=index,uuid,memory.free,memory.total','--format=csv,noheader,nounits'],
        )
    value = output.strip().split(',')
    device = dict(index=int(value[0]),uuid=value[1].strip(),
                  free_mib=int(value[2]),total_mib=int(value[3]))
    info = host_resources()
    reasons = insufficient(info, device)
    receipt = dict(host=info,physical_gpu=device,accepted=not reasons,reasons=reasons,
                   gpu_query_retries=retries)
    path=Path(directory)/'native-resource-admission.json'
    path.write_text(json.dumps(receipt,indent=2)+'\n')
    if reasons:
        raise RuntimeError('native resource admission rejected before launch: '+
                           ', '.join(x['resource'] for x in reasons))
    return receipt
