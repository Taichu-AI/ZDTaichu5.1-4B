"""Replay revised measurements without promoting historical checks to current truth."""
import copy


def semantics(engine, names):
    return {n: {k: copy.deepcopy(engine._relations[n][k])
                for k in ('objects', 'scope')} for n in names}


def _fresh_test(engine, operation, checks, failed_epoch):
    if (operation.get('execution') != 'completed' or operation.get('verification_error')
            or operation.get('motion_end_epoch') != engine._epoch
            or operation.get('motion_start_epoch', -1) < failed_epoch
            or operation.get('motion_end_epoch', -1) <= failed_epoch):
        return False
    commands = operation.get('commands', [])
    if engine._robot.state().truncated or not commands or any(not c.get('ok') or c.get('error') for c in commands):
        return False
    values = [c.get('summary') or {} for c in commands]
    if any(v.get('truncated') or v.get('ik_error') for v in values):
        return False
    # Ledger receipts, not the Agent's claimed step count. Zero-step rejection
    # cannot establish a new physical test. Actual tests can move a view/arm.
    if not any(v.get('steps_used', 0) > 0 for v in values):
        return False
    for name in checks:
        check = operation.get('checks', {}).get(name, {})
        expected = {m: engine._programs[m][-1]['version'] for m in
                    [*engine._relations[name]['measurements'], engine._relations[name]['check']]}
        if check.get('status') != 'supported' or check.get('versions') != expected:
            return False
        for key in check.get('evidence', []):
            if engine.read(key).get('value', {}).get('valid') is not True:
                return False
    return True


def assess(engine, binding, description, probe_operation):
    """Only guard same-consumer revisions after an object-relation transport stop.

    Retired/new plans remain independent, not inferred from text or ID semantics.
    Source provenance is taken from workspace operations and archived frame IDs.
    """
    old = None
    for row in reversed(list(engine._records.values())):
        transport = row.get('segmented_continuation', {})
        same_consumer = row.get('plan', {}).get('consumer', {}).get('id') == binding['id']
        if same_consumer and transport.get('target_reached') and transport.get('status') == 'supported':
            return None
        if (row.get('kind') == 'effect_block' and same_consumer
                and transport.get('reason') == 'maintained_object_relation_unproven'):
            old = row
            break
    if old is None:
        return None
    old_description = old['plan']['on_supported']
    if old_description.get('programs') == description['programs']:
        return None
    checks = description['checks']
    transport = old['segmented_continuation']
    last = engine._operations[transport['segments'][-1]]
    failed_epoch = last['motion_end_epoch']
    source = {'anchor': transport['anchor_observation'], 'stop': last['after_observation'],
              'failed_epoch': failed_epoch, 'current_epoch': engine._epoch,
              'old_programs': copy.deepcopy(old_description['programs']),
              'new_programs': copy.deepcopy(description['programs'])}
    result = {'status': 'unknown', 'allowed': False, 'source': source,
              'reason': 'revised measurement does not yet establish current holding',
              'limitation': 'Replay preserves evidence continuity; it does not classify contact or validate the Agent predicate.'}
    same = old_description.get('relation_semantics') == semantics(engine, checks)
    result['same_declared_proposition'] = same
    # A genuinely new executed test must end at the current motion epoch. A
    # historical successful operation cannot refresh state after another motion.
    for operation in [probe_operation, *reversed(list(engine._operations.values()))]:
        if _fresh_test(engine, operation, checks, failed_epoch):
            result.update(status='supported', allowed=True, basis='new_measured_test',
                          operation=operation['id'])
            engine._event('measurement_revision_replay', result)
            return result
    names = list(dict.fromkeys(m for c in checks for m in engine._relations[c]['measurements']))
    if same:
        try:
            before = {m: engine._run_measurement(m, source['anchor']) for m in names}
            after = {m: engine._run_measurement(m, source['stop']) for m in names}
            result.update(before=before, after=after, replay_outcomes={})
            for name in checks:
                relation = engine._relations[name]
                b = {m: engine.read(before[m])['value'] for m in relation['measurements']}
                a = {m: engine.read(after[m])['value'] for m in relation['measurements']}
                deps = [d.split(':', 1)[1] for d in relation['dependencies'] if d.startswith('relation:')]
                if any(not isinstance(v, dict) or v.get('valid') is not True for v in [*b.values(), *a.values()]):
                    outcome = {'status': 'unknown', 'reason': 'historical view not valid under revised measurement'}
                elif any(result['replay_outcomes'].get(d, {}).get('status') != 'supported' for d in deps):
                    outcome = {'status': 'unknown', 'reason': 'historical prerequisite unresolved'}
                else:
                    outcome = engine._readonly_call(engine._functions[relation['check']], b, a)
                    if not isinstance(outcome, dict) or outcome.get('status') not in ('supported', 'unknown', 'contradicted'):
                        raise ValueError('replay check needs a valid status')
                result['replay_outcomes'][name] = outcome
            if engine._epoch == failed_epoch and all(v['status'] == 'supported' for v in result['replay_outcomes'].values()):
                result.update(status='supported', allowed=True, basis='replayed_old_pair')
            elif engine._epoch != failed_epoch:
                result['reason'] = 'historical replay cannot refresh state after intervening motion; obtain current measured test'
        except Exception as exc:
            result.update(reason='revised program cannot assess historical views', replay_error=repr(exc))
    else:
        result['reason'] = 'declared object/scope changed; old evidence cannot transfer; obtain a new measured test'
    engine._event('measurement_revision_replay', result)
    return result
