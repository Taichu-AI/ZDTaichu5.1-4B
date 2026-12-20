"""Preserve declared continuation obligations, without inferring action semantics."""
import copy


def bind_consumer(engine, descriptor):
    if isinstance(descriptor, str):
        descriptor = {'id': descriptor}
    if not isinstance(descriptor, dict) or not isinstance(descriptor.get('id'), str) or not descriptor['id'].strip():
        raise ValueError('consumer needs a stable id and initially nonempty relations')
    key = descriptor['id']
    previous = engine._consumers.get(key)
    if previous is not None and not previous['active']:
        raise ValueError('consumer retired: declare a new id for a new plan')
    names = descriptor.get('relations')
    if names is None:
        if previous is None:
            raise ValueError('new consumer needs nonempty relations')
        names = previous['relations']
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or n not in engine._relations for n in names):
        raise ValueError('consumer relations must name registered executable relations')
    names = list(dict.fromkeys(names))
    if previous is not None and not set(previous['relations']).issubset(names):
        raise ValueError('cannot silently remove consumer relations; replace the plan explicitly')
    objects = {n: list(engine._relations[n]['objects']) for n in names}
    if any(not value or any(not isinstance(obj, str) or not obj.strip() for obj in value)
           for value in objects.values()):
        raise ValueError('consumer relations need explicit objects in define_relation')
    objects = {name: sorted(set(value)) for name, value in objects.items()}
    if previous is not None and any(previous['objects'][n] != objects[n] for n in previous['relations']):
        raise ValueError('consumer object binding changed; declare a new plan with fresh evidence')
    replacement = descriptor.get('replaces')
    if replacement is not None:
        if previous is not None or not isinstance(replacement, dict):
            raise ValueError('replacement belongs to a new consumer')
        old = engine._consumers.get(replacement.get('id'))
        reason = replacement.get('reason')
        if old is None or not old['active'] or not isinstance(reason, str) or not reason.strip():
            raise ValueError('replacement needs an active old consumer and a reason')
        old.update(active=False, retired_at=engine._epoch, retirement_reason=reason, replaced_by=key)
    entry = dict(id=key, active=True, relations=names, objects=objects,
                 created_at=previous['created_at'] if previous else engine._epoch)
    if replacement is not None:
        entry['replaces'] = copy.deepcopy(replacement)
    elif previous is not None and 'replaces' in previous:
        entry['replaces'] = copy.deepcopy(previous['replaces'])
    engine._consumers[key] = entry
    engine._event('consumer_binding', entry)
    return copy.deepcopy(entry)


def relation_closure(engine, names):
    """Include executable prerequisites; all share the same operation captures."""
    result = []

    def visit(name):
        if name in result:
            return
        for dep in engine._relations[name]['dependencies']:
            if dep.startswith('relation:'):
                visit(dep.split(':', 1)[1])
        result.append(name)

    for name in names:
        visit(name)
    return result
