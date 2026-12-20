"""Episode-local evidence and immutable action-function revisions (RGB only)."""
import ast
import copy
import hashlib
import json
import math
from numbers import Real
from pathlib import Path


_UNSET = object()
POSITION_REFERENCES = ('object_center', 'surface_point', 'contact_point',
                       'grasp_target', 'placement_target', 'tcp')


def plain(value):
    from dataclasses import asdict, is_dataclass
    if is_dataclass(value):
        return plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


class Workspace:
    def __init__(self, root, *, task_name=None, memory_root=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.data = dict(schema='physical-system-v1', epoch=0, evidence={}, objects={},
                         programs={}, operations={}, events=[], motion_scopes={}, memory={})
        self.task_name = task_name
        self.bank = None
        self.published_programs = set()
        self.skills = self.data.setdefault('skills', {})
        if task_name and memory_root:
            from .task_memory import TaskMemory
            self.bank = TaskMemory(memory_root, task_name)
            saved = self.bank.load()
            for key, row in saved['programs'].items():
                self.data['programs'][key] = copy.deepcopy(row)
                self.published_programs.add(key)
            self.skills.update(saved['skills'])
        self.flush()

    def flush(self):
        path = self.root / 'system_state.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(plain(self.data), indent=2, ensure_ascii=False) + '\n')
        temp.replace(path)

    def event(self, kind, **fields):
        self.data['events'].append(dict(index=len(self.data['events']), kind=kind, **plain(fields)))
        self.flush()

    def evidence(self, kind, value, sources=()):
        key = f"e{len(self.data['evidence']) + 1:04d}"
        self.data['evidence'][key] = dict(kind=kind, epoch=self.data['epoch'],
                                        sources=list(sources), value=plain(value))
        self.flush()
        return key

    def non_main_evidence(self, key, seen=None):
        seen = set() if seen is None else seen
        if key in seen:
            return False
        seen.add(key)
        row = self.data['evidence'].get(key, {})
        return row.get('kind') in ('branch_trial', 'branch_initialization_failure', 'motion_visualization') or any(
            self.non_main_evidence(parent, seen) for parent in row.get('sources', []))

    def require_evidence(self, ids, current=False):
        if not isinstance(ids, list) or not ids:
            raise ValueError('nonempty evidence_ids required; use captured RGB or inspection evidence')
        for key in ids:
            row = self.data['evidence'].get(key)
            if current and row and self.non_main_evidence(key):
                raise ValueError('synthetic/branch evidence is not a current main-scene observation')
            if row is None or (current and row['epoch'] != self.data['epoch']):
                raise ValueError(f'unknown or stale evidence: {key}; use the current returned RGB evidence ID, '
                                 'or capture tools.observe(label) inside a reusable program. '
                                 'Do not copy main-scene IDs into sandbox code or refresh old measurements by relabeling them.')

    def advance_motion(self, affected_objects=None):
        """Unknown impacts invalidate all; explicit names invalidate their dependants."""
        if affected_objects is not None and (not isinstance(affected_objects, list) or
                any(not isinstance(n, str) or not n.strip() for n in affected_objects)):
            raise ValueError('affected_objects must be object names, [] for free-space, or omitted')
        self.data['epoch'] += 1
        self.data['motion_scopes'][str(self.data['epoch'])] = copy.deepcopy(affected_objects)
        self.flush()

    def validate_affected(self, names, *, registered=True):
        if names is None:
            return
        if not isinstance(names, list) or any(not isinstance(n, str) or not n.strip() for n in names):
            raise ValueError('affected_objects must be a list of registered names, or omitted')
        if not registered:
            return
        missing = set(names) - set(self.data['objects']) - {'*'}
        if missing:
            raise ValueError('register affected objects first: ' + ', '.join(sorted(missing)))

    def _stale(self, name, epoch):
        related, todo = set(), [name]
        while todo:
            item = todo.pop()
            if item in related:
                continue
            related.add(item)
            todo.extend(self.data['objects'].get(item, {}).get('depends_on', []))
        for version in range(epoch+1, self.data['epoch']+1):
            # Missing metadata is treated conservatively, including old archives.
            affected = self.data['motion_scopes'].get(str(version))
            if affected is None or '*' in affected or related.intersection(affected):
                return True
        return False

    def _dependencies(self, name, depends_on):
        if depends_on is None:
            return copy.deepcopy(self.data['objects'].get(name, {}).get('depends_on', []))
        if not isinstance(depends_on, list) or any(not isinstance(n, str) or not n.strip()
                                                 for n in depends_on) or name in depends_on:
            raise ValueError('depends_on must name other registered objects')
        for parent in depends_on:
            if parent not in self.data['objects']:
                raise ValueError(f'unknown dependency: {parent}')
            todo, seen = [parent], set()
            while todo:
                item = todo.pop()
                if item == name:
                    raise ValueError('object dependencies cannot form a cycle')
                if item not in seen:
                    seen.add(item)
                    todo.extend(self.data['objects'].get(item, {}).get('depends_on', []))
        return list(dict.fromkeys(depends_on))

    def prepare_position(self, position, evidence_ids):
        """Validate an explicit world-coordinate estimate; never infer object truth."""
        self.require_evidence(evidence_ids, current=True)
        if not isinstance(position, dict):
            raise ValueError('position must contain xyz, reference and method')
        if set(position) - {'xyz', 'frame', 'unit', 'reference', 'method', 'uncertainty_m'}:
            raise ValueError('unsupported position field')
        if 'xyz' not in position:
            raise ValueError('position requires xyz (or null for unknown)')
        xyz = position['xyz']
        if xyz is not None:
            xyz = plain(xyz)
            if (not isinstance(xyz, list) or len(xyz) != 3 or
                    any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x)
                        for x in xyz)):
                raise ValueError('xyz must be three finite world coordinates in metres, or null')
            xyz = [float(x) for x in xyz]
        if position.get('frame', 'world') != 'world' or position.get('unit', 'm') != 'm':
            raise ValueError('convert position to world frame and metres before recording it')
        if position.get('reference') not in POSITION_REFERENCES:
            raise ValueError('specify which point xyz represents: ' + ', '.join(POSITION_REFERENCES))
        if not isinstance(position.get('method'), str) or not position['method'].strip():
            raise ValueError('position requires a measurement/estimation method')
        uncertainty = position.get('uncertainty_m')
        if uncertainty is not None and (isinstance(uncertainty, bool) or
                not isinstance(uncertainty, Real) or not math.isfinite(uncertainty) or uncertainty < 0):
            raise ValueError('uncertainty_m must be a nonnegative finite distance or null')
        return dict(xyz=xyz, frame='world', unit='m', reference=position['reference'],
                    method=position['method'], kind='unknown' if xyz is None else 'estimate',
                    uncertainty_m=float(uncertainty) if uncertainty is not None else None,
                    evidence_ids=list(evidence_ids), epoch=self.data['epoch'])

    def note(self, name, value, evidence_ids, *, position=_UNSET, depends_on=None):
        self.require_evidence(evidence_ids, current=True)
        dependencies = self._dependencies(name, depends_on)
        geometry = (self.prepare_position(position, evidence_ids) if position is not _UNSET
                    else copy.deepcopy(self.data['objects'].get(name, {}).get('position')))
        row = dict(value=plain(value), evidence_ids=list(evidence_ids),
                   epoch=self.data['epoch'], status='agent_observation')
        if dependencies:
            row['depends_on'] = dependencies
        if geometry is not None:
            row['position'] = geometry
        if 'size' in self.data['objects'].get(name, {}):
            row['size'] = copy.deepcopy(self.data['objects'][name]['size'])
        for field in ('measurement_binding', 'size_provenance'):
            if field in self.data['objects'].get(name, {}):
                row[field] = copy.deepcopy(self.data['objects'][name][field])
        self.data['objects'][name] = row
        self.flush()
        return self.read(name)

    def update_object(self, name, *, evidence_ids, xyz=_UNSET, reference=None, method=None,
                      uncertainty_m=None, state=None, certainty='uncertain', depends_on=None, size=_UNSET):
        """Record object state and an optional explicit spatial estimate.

        Omitting xyz preserves the old estimate with its OWN epoch. xyz=None
        explicitly records unknown; textual updates never refresh old geometry.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError('provide a nonempty object name')
        binding = self.data['objects'].get(name, {}).get('measurement_binding')
        if xyz is not _UNSET and binding and reference != binding['reference']:
            raise ValueError('bound object reference cannot change; use a distinct object/point ID')
        if size is not _UNSET:
            if size is not None and (not isinstance(size, (list, tuple)) or len(size) != 3 or
                    any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) or x <= 0 for x in size)):
                raise ValueError('size is three positive lengths in metres or null')
            self.require_evidence(evidence_ids, current=True)
            # Persist after the standard update succeeds, below.
        previous_size = copy.deepcopy(self.data['objects'].get(name, {}).get('size'))

        if not isinstance(certainty, str) or not certainty.strip():
            raise ValueError('certainty must be a nonempty description')
        certainty_note = None
        if certainty not in ('observed', 'uncertain'):
            # Free-form confidence must not stop an otherwise valid action or
            # silently upgrade an estimate to an observed fact.
            certainty_note, certainty = certainty, 'uncertain'
        if state is not None and (not isinstance(state, str) or not state.strip()):
            raise ValueError('state must be a nonempty description')
        if xyz is _UNSET and (reference is not None or method is not None or uncertainty_m is not None):
            raise ValueError('provide xyz (or null) when updating spatial metadata')
        if state is None and name in self.data['objects']:
            # Conversely, fresh geometry must not refresh an old "held" claim.
            self.require_evidence(evidence_ids, current=True)
            dependencies = self._dependencies(name, depends_on)
            geometry = (self.prepare_position(dict(xyz=xyz, reference=reference, method=method,
                                                  uncertainty_m=uncertainty_m), evidence_ids)
                        if xyz is not _UNSET else None)
            if geometry is not None:
                self.data['objects'][name]['position'] = geometry
            if depends_on is not None:
                self.data['objects'][name]['depends_on'] = dependencies
            self.flush()
            if size is not _UNSET:
                self.data['objects'][name]['size'] = plain(size)
                self.data['objects'][name]['size_provenance'] = dict(evidence_ids=list(evidence_ids),epoch=self.data['epoch'])
                self.flush()
            return self.read(name)
        value = copy.deepcopy(self.data['objects'].get(name, {}).get('value', {}))
        if state is not None:
            value = dict(value) if isinstance(value, dict) else {}
            value.update(state=state, certainty=certainty)
            value.pop('certainty_note', None)
            if certainty_note is not None:
                value['certainty_note'] = certainty_note
        position = _UNSET if xyz is _UNSET else dict(xyz=xyz, reference=reference,
                                                    method=method, uncertainty_m=uncertainty_m)
        self.note(name, value, evidence_ids, position=position, depends_on=depends_on)
        if size is not _UNSET or previous_size is not None:
            self.data['objects'][name]['size'] = plain(size) if size is not _UNSET else previous_size
            if size is not _UNSET:
                self.data['objects'][name]['size_provenance'] = dict(evidence_ids=list(evidence_ids),epoch=self.data['epoch'])
            self.flush()
        return self.read(name)

    def bind_object(self, name, reference):
        """Declare Actor-selected identity and point meaning, not measured geometry."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError('object_id must be a nonempty stable name chosen by Actor')
        if reference not in POSITION_REFERENCES:
            raise ValueError('choose an explicit reference: '+', '.join(POSITION_REFERENCES))
        row = self.data['objects'].get(name)
        previous = (row or {}).get('measurement_binding', {}).get('reference')
        previous = previous or ((row or {}).get('position') or {}).get('reference')
        if previous and previous != reference:
            raise ValueError('object reference cannot change; use a distinct object/point ID')
        if row is None:
            row = dict(value={}, evidence_ids=[], epoch=self.data['epoch'], status='identity_declared')
            self.data['objects'][name] = row
        row['measurement_binding'] = dict(reference=reference, identity_source='actor_explicit')
        self.event('object_measurement_bound', name=name, reference=reference)
        return self.model_read(name)

    def confirm_unchanged(self, name, evidence_ids, explanation, fields=('position',)):
        """Model's visual consistency check; retains the original estimate provenance."""
        self.require_evidence(evidence_ids, current=True)
        if not isinstance(explanation, str) or not explanation.strip():
            raise ValueError('explain the new visual evidence supporting unchanged state')
        if not isinstance(fields, (list, tuple)) or not fields or any(f not in ('position', 'state') for f in fields):
            raise ValueError('fields must select position and/or state')
        row = copy.deepcopy(self.data['objects'][name])
        if 'position' in fields and 'position' not in row:
            raise ValueError('no position estimate to confirm; use update_object first')
        confirmation = dict(explanation=explanation, evidence_ids=list(evidence_ids),
                            epoch=self.data['epoch'], kind='agent_visual_consistency')
        for field in fields:
            target = row['position'] if field == 'position' else row
            target.setdefault('original_evidence_ids', copy.deepcopy(target['evidence_ids']))
            target.setdefault('original_epoch', target['epoch'])
            target['confirmation'] = confirmation
            target['evidence_ids'] = list(evidence_ids)
            target['epoch'] = self.data['epoch']
        self.data['objects'][name] = row
        self.event('object_confirmed_unchanged', name=name, fields=list(fields), confirmation=confirmation)
        return self.read(name)

    def remember(self, name, value, evidence_ids):
        """Store stable operating knowledge, not live poses or holding assertions."""
        self.require_evidence(evidence_ids)
        if not isinstance(name, str) or not name.strip():
            raise ValueError('memory needs a nonempty name')
        self.data['memory'][name] = dict(value=plain(value), evidence_ids=list(evidence_ids))
        self.event('memory_updated', name=name)
        return copy.deepcopy(self.data['memory'][name])

    def read(self, name):
        if name in self.data['objects']:
            result = copy.deepcopy(self.data['objects'][name])
            result['stale'] = self._stale(name, result['epoch'])
            if 'position' in result:
                result['position']['stale'] = self._stale(name, result['position']['epoch'])
            return result
        for kind in ('evidence', 'programs', 'operations', 'memory', 'rehearsals'):
            if name in self.data.get(kind, {}):
                return copy.deepcopy(self.data[kind][name])
        raise KeyError(name)

    def status(self):
        latest = next(reversed(self.data['operations']), None)
        op = self.data['operations'].get(latest, {})
        rehearsal = next((copy.deepcopy(row) for row in reversed(self.data.get('rehearsals', {}).values())
                          if row.get('next_role') == 'debugger'), None)
        return dict(epoch=self.data['epoch'], rehearsal=rehearsal, objects={k: self.read(k) for k in self.data['objects']},
                    memory=copy.deepcopy(self.data['memory']),
                    recent_evidence=list(self.data['evidence'])[-8:],
                    functions={k: {f: v[f] for f in ('name', 'status', 'parent', 'preconditions')}
                               for k, v in self.data['programs'].items()},
                    latest_operation=latest,
                    execution={k: copy.deepcopy(op[k]) for k in
                               ('id','program','complete','checkpoint','continuation_status',
                                'resumed_from','debug_trigger','next_role','expected','observation_review') if k in op})

    def program(self, name, code, preconditions, parent='', change_reason=''):
        if parent and parent not in self.data['programs']:
            raise ValueError('revision_of must name a saved function version')
        key = f"{name}_v{1 + sum(p['name'] == name for p in self.data['programs'].values())}"
        row = dict(name=name, code=code, preconditions=preconditions, parent=parent,
                   change_reason=change_reason, status='candidate', verifications=[],
                   sha256=hashlib.sha256(code.encode()).hexdigest())
        self.data['programs'][key] = row
        (self.root / (key + '.py')).write_text(code)
        self.event('program_created', program=key, parent=parent)
        return key

    def model_status(self):
        """Minimal public view; private audit metadata never enters default context."""
        objects = {}
        for name, row in self.data['objects'].items():
            pos = row.get('position')
            xyz = None
            if pos and not self._stale(name, pos['epoch']):
                xyz = copy.deepcopy(pos.get('xyz'))
            objects[name] = dict(size=copy.deepcopy(row.get('size')), position=xyz)
        programs = {}
        for key in sorted(self.published_programs):
            row = self.data['programs'][key]
            fn = next(n for n in ast.parse(row['code']).body if isinstance(n, ast.FunctionDef) and n.name == row['name'])
            programs[key] = dict(signature=row['name']+'('+ast.unparse(fn.args)+')',
                preconditions=row['preconditions'], description=row.get('description') or ast.get_docstring(fn) or 'Saved tested function; inspect source before adapting.')
        return dict(objects=objects, programs=programs,
                    skills={k:dict(text=v['text'],kind=v['kind']) for k,v in self.skills.items()})

    def model_read(self, name):
        for entries in self.model_status().values():
            if name in entries:
                return copy.deepcopy(entries[name])
        raise KeyError('unknown object, published program or skill: '+str(name))

    def add_skill(self, text, evidence_ids, kind='lesson', *, persist=True):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('skill text must be nonempty')
        if kind not in ('lesson','failure','local_success'):
            raise ValueError('kind must be lesson, failure or local_success; task_success needs native verdict')
        self.require_evidence(evidence_ids)
        row = dict(text=text, kind=kind, evidence_ids=list(evidence_ids),
                   source_task=self.task_name, source_episode=str(self.root.resolve()))
        if self.bank and persist:
            key = self.bank.skill(row)
        else:
            import uuid
            key = 'skill_'+uuid.uuid4().hex[:24]
        self.skills[key] = row
        self.event('skill_added', skill=key, value=row)
        return dict(skill_id=key, text=text, kind=kind)

    def publish_program(self, program_id, description=None, *, persist=True):
        row = self.data['programs'][program_id]
        if row['status'] not in ('branch_tested_candidate','branch_supported_main_candidate'):
            raise ValueError('only completed published branch programs enter the task bank')
        if description is not None and (not isinstance(description,str) or not description.strip()):
            raise ValueError('description must be nonempty text')
        if description:
            row['description'] = description
        row['source_task'] = self.task_name
        row['source_episode'] = str(self.root.resolve())
        self.published_programs.add(program_id)
        if self.bank and persist:
            self.bank.program(row)
        self.event('task_program_published', program_id=program_id)

    def finalize_task(self, native_success, experience=None):
        """Called only after the host's native verdict; never by model interfaces."""
        if native_success is not True:
            return None
        text = experience.strip() if isinstance(experience,str) and experience.strip() else None
        if text is None:
            completed = [r for r in self.data['operations'].values() if r.get('complete')]
            names = [self.data['programs'][r['program']]['name'] for r in completed]
            text = 'Native task success after recorded programs: '+(', '.join(names) or 'no completed program summary available')+'. No additional causal claim.'
        row = dict(text=text, kind='task_success', evidence_ids=list(self.data['evidence'])[-8:],
                   source_task=self.task_name, source_episode=str(self.root.resolve()))
        key = 'success_'+hashlib.sha256(str(self.root.resolve()).encode()).hexdigest()[:24]
        if self.bank:
            self.bank.skill(row, key)
        self.skills.setdefault(key,row)
        self.event('native_task_success_saved', skill=key)
        return key


class StateView:
    """Public objects/programs/skills with role-bound writes; audit stays private."""
    def __init__(self, store, owner=None):
        self._store, self._owner = store, owner

    def _object_write(self):
        if self._owner is not None and (self._owner.role != 'actor' or getattr(self._owner, '_debug_branch', False)):
            raise PermissionError('Only the main Actor may update or confirm objects; Debugger writes skills/programs.')

    def _evidence(self, ids, *, visual=False):
        if ids is not None:
            return ids
        keys = [k for k,r in self._store.data['evidence'].items()
                if r['epoch'] == self._store.data['epoch']
                and not self._store.non_main_evidence(k)
                and (not visual or r['kind'] == 'rgb')]
        return keys[-1:]

    def read(self, name):
        return self._store.model_read(name)

    def status(self):
        return self._store.model_status()

    def note(self, name, value, evidence_ids, *, depends_on=None):
        """Legacy object note; text is private audit, public objects stay spatial."""
        self._object_write()
        self._store.note(name, value, evidence_ids, depends_on=depends_on)
        return self._store.model_read(name)

    def bind_object(self, name, *, reference):
        """Choose a stable object/point ID explicitly before bound measurements.

        A SAM prompt is a selector, not an identity. Reuse this ID only after
        checking the visible instance; different point meanings need distinct IDs.
        """
        self._object_write()
        return self._store.bind_object(name, reference)

    def update_object(self, name, *, evidence_ids=None, size=_UNSET, xyz=_UNSET, reference=None, method=None,
                      uncertainty_m=None, state=None, certainty='uncertain', depends_on=None):
        """Actor records object size [length,width,height] and position, metres.

        xyz=None explicitly means unknown. Supplied xyz needs reference/method.
        Legacy state/certainty are archived privately and never public facts.
        """
        self._object_write()
        evidence_ids = self._evidence(evidence_ids)
        if xyz is not _UNSET:
            binding = self._store.data['objects'].get(name, {}).get('measurement_binding')
            if reference is None and binding:
                reference = binding['reference']
            if method is None:
                method = 'actor_estimate' if xyz is not None else 'actor_unlocalized'
        self._store.update_object(name, evidence_ids=evidence_ids, size=size, xyz=xyz,
            reference=reference, method=method, uncertainty_m=uncertainty_m,
            state=state, certainty=certainty, depends_on=depends_on)
        return self._store.model_read(name)

    def confirm_unchanged(self, name, evidence_ids=None, explanation=None, fields=('position',)):
        self._object_write()
        evidence_ids = self._evidence(evidence_ids, visual=True)
        self._store.confirm_unchanged(name,evidence_ids,explanation,fields)
        return self._store.model_read(name)

    def add_skill(self, text, evidence_ids=None, kind='lesson'):
        """Record supported text as lesson, failure or local_success, never task_success."""
        return self._store.add_skill(text,self._evidence(evidence_ids),kind,
            persist=not getattr(self._owner,'_debug_branch',False))

    def remember(self, name, value, evidence_ids):
        """Legacy textual lesson; object/live state does not become persistent geometry."""
        if not isinstance(value,str):
            raise ValueError('experience must be text; use Actor update_object for live geometry')
        return self.add_skill(name+': '+value,evidence_ids)
