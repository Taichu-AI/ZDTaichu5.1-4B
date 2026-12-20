"""Independent node-local source/config, with durable shared result paths."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import tarfile
import tempfile

PARTS = ('env', 'src', 'task', 'utils', 'scripts', 'env_cfg', 'XPolicyLab')
RECEIPT = 'native-local-layout.json'


def generation(pid):
    try:
        fields = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
        return fields[19] if fields[0] not in ('Z', 'X') else None
    except (OSError, IndexError):
        return None


def _save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def build(public, builder, *, results=None):
    """builder(local, results) copies ordinary source, never assets/weights."""
    public = Path(public).absolute()
    public.mkdir(parents=True, exist_ok=True)
    receipt = public/RECEIPT
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if (old['host'] == socket.gethostname() and old['pid'] == os.getpid()
                and old['generation'] == generation(os.getpid()) and not old.get('retired')
                and Path(old['local']).is_dir()):
            return public
        raise RuntimeError('local bench already belongs to a different or retired run')
    if any((public/name).exists() or (public/name).is_symlink() for name in PARTS):
        raise RuntimeError('refuse to mix a local bench with an existing source layout')
    parent = Path(os.environ['ROBOHARNESS_NATIVE_LOCAL_ROOT'])/socket.gethostname()
    parent.mkdir(parents=True, exist_ok=True)
    local = Path(tempfile.mkdtemp(prefix='run-', dir=parent)).resolve()
    owner = dict(host=socket.gethostname(), pid=os.getpid(), generation=generation(os.getpid()),
                 public=str(public), local=str(local), local_parent=str(parent.resolve()),
                 retired=False)
    (local/'.owner.json').write_text(json.dumps(owner))
    linked = []
    try:
        result_target = Path(results).absolute() if results is not None else public/'eval_result'
        result_target.mkdir(parents=True, exist_ok=True)
        if results is not None and not (public/'eval_result').exists():
            (public/'eval_result').symlink_to(result_target, target_is_directory=True)
        builder(local, result_target)
        for name in PARTS:
            if (local/name).exists():
                (public/name).symlink_to(local/name, target_is_directory=True)
                linked.append(public/name)
        # This link must work on other machines too; it never points into /tmp.
        if (local/'Assets').is_symlink() and not (public/'Assets').exists():
            (public/'Assets').symlink_to((local/'Assets').resolve(), target_is_directory=True)
        manifest = {}
        for name in PARTS:
            for path in (local/name).rglob('*') if (local/name).is_dir() else ():
                if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                    manifest[str(path.relative_to(local))] = hashlib.sha256(path.read_bytes()).hexdigest()
        from .source_cache import stats
        _save(receipt, dict(owner, source_files=manifest, results=str(result_target),
                            source_cache=stats()))
        return public
    except BaseException:
        for path in linked:
            path.unlink(missing_ok=True)
        shutil.rmtree(local)
        raise


def retire(public, *, allow_dead_owner=False):
    """Retire only a verified owner, after its native/server processes stop."""
    public = Path(public).absolute()
    receipt = public/RECEIPT
    if not receipt.is_file():
        return False
    value = json.loads(receipt.read_text())
    if value.get('retired'):
        return True
    if value['host'] != socket.gethostname() or value['public'] != str(public):
        raise RuntimeError('cannot retire a foreign node-local bench')
    ours = value['pid'] == os.getpid() and value['generation'] == generation(os.getpid())
    dead = generation(value['pid']) != value['generation']
    if not ours and not (allow_dead_owner and dead):
        raise RuntimeError('local bench owner is still alive or unverified')
    native_receipt = public.parent/'native-thread-config.json'
    if native_receipt.is_file():
        native = json.loads(native_receipt.read_text())
        if native.get('start_ticks') and generation(native['pid']) == str(native['start_ticks']):
            raise RuntimeError('native process is still using its local source directory')
    local = Path(value['local'])
    if local.parent.resolve() != Path(value['local_parent']).resolve():
        raise RuntimeError('local bench is outside its recorded private parent')
    marker = json.loads((local/'.owner.json').read_text())
    if any(marker[k] != value[k] for k in ('host', 'pid', 'generation', 'public', 'local')):
        raise RuntimeError('local bench ownership marker differs')
    archive = local/'source.tar.gz'
    with tarfile.open(archive, 'w:gz', dereference=False) as tar:
        for name in PARTS:
            if (local/name).exists():
                tar.add(local/name, arcname=name,
                        filter=lambda info: None if '__pycache__' in Path(info.name).parts
                        or info.name.endswith('.pyc') else info)
    temporary = public/'native-source.tar.gz.tmp'
    shutil.copyfile(archive, temporary)
    temporary.replace(public/'native-source.tar.gz')
    # Results/Assets/observations stay available through shared paths. Source
    # is archived rather than copying hundreds of small files back to shared FS.
    for name in PARTS:
        path = public/name
        if path.is_symlink() and path.readlink() == local/name:
            path.unlink()
    shutil.rmtree(local)
    _save(receipt, dict(value, retired=True, source_archive='native-source.tar.gz'))
    return True


class LocalBenchCleanup:
    def __init__(self, public):
        self.public = public

    def stop(self):
        retire(self.public)
