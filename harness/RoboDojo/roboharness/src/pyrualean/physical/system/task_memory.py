"""Campaign-scoped, concurrent append-only task knowledge; never live object poses."""
import copy
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import tempfile
import uuid


class TaskMemory:
    def __init__(self, root, task):
        if not isinstance(task, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',task):
            raise ValueError('canonical task name must contain only letters, digits, underscore or hyphen')
        self.task = task
        # No model-controlled filesystem traversal, even for unusual task names.
        self.root = Path(root) / task
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / 'memory.json'

    def _transaction(self, change=None):
        with (self.root/'memory.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = json.loads(self.path.read_text()) if self.path.exists() else dict(task=self.task, programs={}, skills={})
            if data['task'] != self.task:
                raise ValueError('task memory identity mismatch')
            if change:
                change(data)
                fd, name = tempfile.mkstemp(prefix='.memory-', dir=self.root)
                try:
                    with os.fdopen(fd, 'w') as stream:
                        json.dump(data, stream, ensure_ascii=False, indent=2)
                        stream.flush(); os.fsync(stream.fileno())
                    os.replace(name, self.path)
                finally:
                    if os.path.exists(name): os.unlink(name)
            return copy.deepcopy(data)

    def load(self):
        return self._transaction()

    def program(self, row):
        row = copy.deepcopy(row)
        key = 'bank_' + hashlib.sha256((row['code']+'\0'+row['preconditions']+'\0'+row.get('description','')).encode()).hexdigest()[:24]
        def append(data):
            if key in data['programs']:
                return
            fd, name = tempfile.mkstemp(prefix='.program-', dir=self.root)
            try:
                with os.fdopen(fd, 'w') as stream:
                    stream.write(row['code'])
                    stream.flush(); os.fsync(stream.fileno())
                os.replace(name, self.root/(key+'.py'))
            finally:
                if os.path.exists(name): os.unlink(name)
            data['programs'][key] = row
        self._transaction(append)
        return key

    def skill(self, row, key=None):
        key = key or 'skill_' + uuid.uuid4().hex[:24]
        self._transaction(lambda data: data['skills'].setdefault(key, copy.deepcopy(row)))
        return key
