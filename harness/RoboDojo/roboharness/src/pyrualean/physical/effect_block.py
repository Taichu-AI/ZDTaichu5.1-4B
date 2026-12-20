"""A bounded probe whose measured effect selects its declared continuation."""
import copy

from .decision_contract import program
from .consumers import bind_consumer, relation_closure
from .revision_continuity import assess as assess_continuity
from .segmented_move import describe, run as run_segmented


def effect_block(engine, label, probe, *, effect, on_supported,
                 on_contradicted, consumer, requires=None, affects=None):
    """Execute probe, check its real before/after effect, then one continuation.

    effect names an existing executable relation and states the Agent's expected
    outcome. Text is archival, never a physical truth check. Unknown returns to the
    Agent without either continuation. Direct robot calls remain available; this
    block does not infer dependencies or task semantics from arbitrary Python.
    consumer binds a stable ID to declared object relations. Revisions remeasure
    all of them on the same captures before allowing supported continuation.
    """
    engine._assert_writable()
    if engine._active_operation is not None:
        raise RuntimeError('nested effect blocks unsupported')
    if not isinstance(effect, dict) or not isinstance(effect.get('expected'), str) or not effect['expected'].strip():
        raise ValueError('effect needs a nonempty expected outcome and registered check')
    check = effect.get('check')
    if check not in engine._relations:
        raise ValueError('effect check must name a registered executable relation')
    binding = bind_consumer(engine, consumer)
    checks = relation_closure(engine, [check, *binding['relations']])
    segmented = describe(engine, on_supported, binding) if isinstance(on_supported, dict) else None
    plan = {'probe': program(probe), 'on_supported': segmented if segmented is not None else program(on_supported),
            'on_contradicted': program(on_contradicted), 'effect': copy.deepcopy(effect),
            'requires': list(requires or []), 'affects': copy.deepcopy(affects)}
    plan['consumer'] = binding
    plan['checks'] = checks
    plan['effect_programs'] = {
        name: copy.deepcopy(engine._programs[name][-1])
        for c in checks for name in [*engine._relations[c]['measurements'], engine._relations[c]['check']]}
    key = f'f{len(engine._records):05d}'
    record = dict(kind='effect_block', label=str(label), epoch=engine._epoch,
                  plan=plan, status='pending', selected_branch=None,
                  execution='not_executed')
    engine._records[key] = record
    engine._event('effect_plan', {'id': key})
    try:
        record['probe_operation'] = f'op{len(engine._operations):05d}'
        result = engine.execute(str(label) + ':probe', action=lambda args: probe(),
                                checks=checks, requires=requires, affects=affects)
        record['probe_operation'] = result['id']
        if result['execution'] == 'blocked':
            record.update(status='unknown', execution='blocked',
                          reason='probe dependency unsupported', blocked_by=result['blocked_by'])
        else:
            outcome = copy.deepcopy(result['checks'][check])
            record.update(status=outcome['status'], outcome=outcome,
                          execution='probe_completed')
            record['consumer_outcomes'] = {name: copy.deepcopy(result['checks'][name])
                                           for name in binding['relations']}
            missing = [name for name, value in record['consumer_outcomes'].items()
                       if value['status'] != 'supported']
            # A successful local effect does not erase another declared obligation.
            # Failed-effect repair remains independent of these continuation guards.
            if outcome['status'] == 'supported' and missing:
                record.update(status='unknown', execution='continuation_blocked',
                              blocked_by=missing, revision_required=True,
                              reason='consumer relations unresolved; repair evidence or explicitly revise plan')
            if segmented is not None and record['status'] == 'supported':
                continuity = assess_continuity(engine, binding, segmented, result)
                if continuity is not None:
                    record['revision_continuity'] = continuity
                    if not continuity['allowed']:
                        record.update(status='unknown', execution='continuation_blocked',
                                      reason=continuity['reason'], revision_required=True)
            # Unknown is deliberately not a default success or repair action.
            selected = {'supported': on_supported, 'contradicted': on_contradicted}.get(record['status'])
            if selected is not None:
                record['selected_branch'] = outcome['status']
                engine._event('effect_branch', {'id': key, 'branch': outcome['status']})
                if segmented is not None and record['status'] == 'supported':
                    continuation = run_segmented(engine, str(label) + ':transport', segmented, affects, archive=record)
                    record['segmented_continuation'] = continuation
                    record.update(status=continuation['status'],
                                  execution='completed' if continuation['target_reached'] else 'transport_stopped',
                                  revision_required=not continuation['target_reached'])
                else:
                    continuation = engine.execute(str(label) + ':' + outcome['status'],
                                                  action=lambda args: selected(), affects=affects,
                                                  requires=binding['relations'] if outcome['status'] == 'supported' else None)
                    record.update(continuation_operation=continuation['id'],
                                  execution=continuation['execution'])
            else:
                record.setdefault('reason', 'effect unknown: revise measurement or obtain evidence')
                record['revision_required'] = True
    except Exception as exc:
        record.update(execution='error', error=repr(exc), end_epoch=engine._epoch)
        engine._event('effect_error', {'id': key, 'error': repr(exc)})
        raise
    record['end_epoch'] = engine._epoch
    engine._event('effect_complete', {'id': key})
    return {'id': key, **{name: copy.deepcopy(record[name]) for name in
            ('status', 'selected_branch', 'execution', 'outcome', 'reason',
             'revision_required', 'revision_continuity', 'blocked_by', 'consumer_outcomes', 'probe_operation', 'continuation_operation', 'segmented_continuation')
            if name in record}}
