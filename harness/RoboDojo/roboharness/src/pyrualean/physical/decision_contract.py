"""Observation-bound decision agreement for one Agent-defined local operation."""
import copy
import dis
import hashlib
import inspect
import json


def program(function):
    if not callable(function):
        raise ValueError('decision and branch programs must be callable')
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError):
        source = dis.Bytecode(function).dis()
    return {'source': source, 'sha256': hashlib.sha256(source.encode()).hexdigest()}


def contract(engine, label, candidates, decision, branches, *, nominal_branch, affects=None):
    """candidates: [{measurement: id, scope: current|image_reference, rationale: str}].

    Both conditions validate executable provenance. Gate-off changes only whether
    disagreement blocks dispatch. Candidate agreement is not calibrated truth.
    """
    engine._assert_writable()
    if engine._active_operation is not None:
        raise RuntimeError('nested decision contracts unsupported')
    if not isinstance(branches, dict) or len(branches) < 2 or nominal_branch not in branches:
        raise ValueError('declare at least two branch programs and a nominal branch')
    if any(not isinstance(k, str) or not k for k in branches):
        raise ValueError('branch names must be nonempty strings')
    plan = {'decision_program': program(decision),
            'branch_programs': {k: program(v) for k, v in branches.items()},
            'nominal_branch': nominal_branch, 'candidates': copy.deepcopy(candidates),
            'candidate_coverage_complete': False, 'assumptions_origin': 'agent_declared'}
    if not isinstance(candidates, list) or len(candidates) < 2:
        raise ValueError('at least two observation-bound alternative measurements required')
    key = f'b{len(engine._records):05d}'
    rec = dict(kind='decision_contract', label=str(label), epoch=engine._epoch,
               plan=plan, gate_mode=engine._decision_gate, status='unknown', selected_branch=None,
               reason=None, assessments=[], execution='not_executed')
    engine._records[key] = rec
    engine._event('decision_plan', {'id': key})  # Persist before callbacks/motion.
    try:
        values = []
        source_ids = set()
        for item in candidates:
            if not isinstance(item, dict) or item.get('scope') not in ('current', 'image_reference') or not item.get('rationale'):
                raise ValueError('each candidate needs measurement, scope and rationale')
            mid = item['measurement']
            row = engine.read(mid)
            if row.get('kind') != 'measurement' or not row.get('program_sha256') or not row.get('observations'):
                raise ValueError('candidate requires executor.measure executable observation provenance')
            if not row.get('observation_input_used_syntactically'):
                raise ValueError('candidate program must use its captured observation input')
            obs = [engine.read(x) for x in row['observations']]
            if any(x.get('kind') != 'observation' for x in obs):
                raise ValueError('candidate must reference captured observations')
            if item['scope'] == 'current' and any(x['epoch'] != engine._epoch for x in obs):
                raise ValueError('current candidate observation is stale')
            value = row['value']
            if not isinstance(value, dict) or value.get('valid') is not True:
                raise ValueError('candidate measurement explicitly valid=True required')
            source_ids.add(mid)
            values.append(value)
            rec['assessments'].append({'measurement': mid, 'scope': item['scope'],
                                       'source_observations': row['observations'],
                                       'program_sha256': row['program_sha256'],
                                       'branch': None})
        if len(source_ids) < 2 or len({json.dumps(v, sort_keys=True) for v in values}) < 2:
            raise ValueError('duplicate evidence/values are not alternative explanations')
        code = getattr(decision, '__code__', None)
        rec['decision_argument_used_syntactically'] = bool(code and code.co_argcount and any(
            x.opname == 'LOAD_FAST' and x.argval == code.co_varnames[0] for x in dis.get_instructions(decision)))
        rec['constant_decision_suspected'] = not rec['decision_argument_used_syntactically']
        for assessment, value in zip(rec['assessments'], values):
            branch = engine._readonly_call(decision, copy.deepcopy(value))
            assessment['branch'] = branch
        valid = all(isinstance(x['branch'], str) and x['branch'] in branches for x in rec['assessments'])
        agreed = valid and len({x['branch'] for x in rec['assessments']}) == 1
        rec.update(status='candidate_agreement' if agreed else 'unknown',
                   reason='agreement_over_supplied_candidates_only' if agreed else 'undefined_or_disagreeing_branches')
        # Undefined outputs are protocol failure in BOTH arms. Off only bypasses disagreement.
        if valid and (agreed or engine._decision_gate == 'off'):
            rec['selected_branch'] = rec['assessments'][0]['branch'] if engine._decision_gate == 'on' else nominal_branch
        rec['assessment_epoch'] = engine._epoch
        engine._event('decision_assessed', {'id': key})
        if rec['selected_branch'] is not None:
            selected = branches[rec['selected_branch']]
            rec['execution'] = 'dispatching'
            rec['operation'] = f'op{len(engine._operations):05d}'
            engine._event('decision_dispatch', {'id': key, 'branch': rec['selected_branch']})
            result = engine.execute(str(label), action=lambda args: selected(), affects=affects)
            rec['operation'] = result['id']
            rec['execution'] = result.get('execution', 'completed')
        else:
            rec['execution'] = 'blocked'
    except Exception as exc:
        rec.update(status='unknown', reason=str(exc), error=repr(exc), execution='error', end_epoch=engine._epoch)
        engine._event('decision_error', {'id': key, 'error': repr(exc)})
        raise
    rec['end_epoch'] = engine._epoch
    engine._event('decision_complete', {'id': key})
    # Keep experimental gate assignment out of policy feedback; full archival record retains it.
    return {k: copy.deepcopy(rec[k]) for k in ('status', 'selected_branch', 'reason', 'assessments', 'execution')} | {'id': key}
