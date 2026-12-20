"""Physical-only, bounded native-command replay for scenes without live snapshots.

A replay is an independently reconstructed scene, not a restored physics snapshot.
No Python/model program is re-run, and no private object state is exposed.
"""
import copy
import json
import os
from pathlib import Path

import numpy as np

from ...hosts.physical_snapshot import plain, state_error
from .replay_diagnostics import Trace, differences

MAX_REPLAY_STEPS = 240
REPLAY_LIMIT_ENV = 'ROBOHARNESS_PHYSICAL_MAX_REPLAY_STEPS'


def _limit(status):
    """Resolve once at journal creation, without changing native action budgets."""
    requested = os.environ.get(REPLAY_LIMIT_ENV, str(MAX_REPLAY_STEPS)).strip()
    if requested == 'native':
        value = status.get('step_limit')
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            return None, requested, 'native replay limit requires a positive native step_limit'
        return value, requested, 'native_task_step_limit'
    try:
        numeric = int(requested) if requested.isascii() and requested.isdecimal() else 0
    except ValueError:
        numeric = 0
    if numeric <= 0:
        return None, requested, 'invalid replay limit: expected native or a positive integer'
    return numeric, requested, 'default_240' if REPLAY_LIMIT_ENV not in os.environ else 'explicit_step_limit'


def availability(native):
    """Auditable frozen limit/reason; ``available`` retains its boolean API."""
    journal = getattr(native, '_physical_replay', None)
    if journal is None:
        return dict(available=False, max_replay_steps=None, reason='replay journal not installed')
    cap = journal['max_replay_steps']
    reason = journal['reason']
    valid = journal['valid']
    count = len(journal['actions'])
    if valid and (cap is None or count > cap):
        valid, reason = False, 'native command history exceeds frozen replay limit'
    if valid and native._primitives.env.get_status().get('step') != count:
        valid, reason = False, 'incomplete native command history or native step sequence mismatch'
    return dict(available=bool(valid), max_replay_steps=cap, replay_steps=count,
                replay_limit_config=journal['replay_limit_config'],
                replay_limit_basis=journal['replay_limit_basis'], reason=reason if not valid else 'complete_acknowledged_prefix')


def _append_private(path, record):
    """Persist intent before dispatch and acknowledgement after dispatch.

    A last intent without acknowledgement is uncertain, never replayable. This
    infrastructure journal contains commands/proprioception, never object truth,
    and lives outside the model's workspace and tool results.
    """
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), 'a') as stream:
        stream.write(json.dumps(plain(record), allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def observation(env):
    obs = env.get_obs()
    return dict(state=plain(obs['state']),
                images={key: np.asarray(value['color']).copy() for key, value in obs['vision'].items()})


def enable_replay(native):
    """Install only for Physical, before its first action; coding never opts in."""
    if getattr(native, '_physical_replay', None) is not None or not getattr(native, 'branch_factory', None):
        return
    env = native._primitives.env
    status = env.get_status()
    cap, requested, basis = _limit(status)
    valid = cap is not None and status.get('step') == 0
    reason = ('ready' if valid else basis if cap is None else 'incomplete native command history: recording began after initial step')
    journal = dict(initial=observation(env), actions=[], valid=valid, reason=reason,
                   max_replay_steps=cap, replay_limit_config=requested, replay_limit_basis=basis)
    root = getattr(getattr(native, 'state', None), 'root', None)
    journal_path = None
    if root is not None:
        directory = Path(root).parent / 'physical-replay-private'
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        journal_path = directory / 'commands.jsonl'
        # An existing journal belongs to another process/run; never append a
        # fresh initial scene onto it and make it appear contiguous.
        journal_path.touch(mode=0o600, exist_ok=False)
        _append_private(journal_path, dict(kind='initial', schema='physical-native-journal-v1',
            native_step=env.get_status().get('step', 0), valid=journal['valid'],
            state=journal['initial']['state'], max_replay_steps=cap,
            replay_limit_config=requested, replay_limit_basis=basis, reason=reason))
        from PIL import Image
        for name, pixels in journal['initial']['images'].items():
            target = directory / (name + '.png')
            Image.fromarray(pixels).save(target)
            target.chmod(0o600)
    native._physical_replay = journal
    trace = Trace('main')
    if trace.path:
        trace.write(kind='initial', status=status, state=journal['initial']['state'])
    step = env.step

    def recorded(action):
        was_valid = journal['valid']
        if was_valid and len(journal['actions']) >= journal['max_replay_steps']:
            journal['valid'] = False
            journal['reason'] = 'native command history exceeds frozen replay limit'
        before = env.get_status().get('step')
        if journal['valid'] and before != len(journal['actions']):
            journal['valid'] = False
            journal['reason'] = 'incomplete native command history: native step sequence mismatch'
        saved = copy.deepcopy(action)
        if journal_path and was_valid:
            _append_private(journal_path, dict(kind='intent', before=before, action=saved,
                valid=journal['valid'], max_replay_steps=cap, reason=journal['reason']))
        try:
            result = step(action)
        except BaseException:
            journal['valid'] = False
            journal['reason'] = 'incomplete native command history: unacknowledged native step'
            if journal_path and was_valid:
                _append_private(journal_path, dict(kind='uncertain', before=before, valid=False,
                    max_replay_steps=cap, reason=journal['reason']))
            raise
        after = env.get_status().get('step')
        if trace.path:
            trace.write(kind='ack', before=before, after=after, status=env.get_status(),
                        state=plain(env.get_obs()['state']))
        if isinstance(before, bool) or not isinstance(before, int) or after != before + 1:
            journal['valid'] = False
            journal['reason'] = 'incomplete native command history: native step acknowledgement mismatch'
        if journal['valid']:
            journal['actions'].append(saved)
        if journal_path and was_valid:
            row = dict(kind='ack', before=before, after=after, valid=journal['valid'])
            if not journal['valid']:
                row.update(max_replay_steps=cap, reason=journal['reason'])
            _append_private(journal_path, row)
        return result

    env.step = recorded


def available(native):
    """A complete, acknowledged prefix within the initialization budget."""
    return availability(native)['available']


def prepare(native, path):
    journal = getattr(native, '_physical_replay', None)
    env = native._primitives.env
    audit = availability(native)
    if not audit['available']:
        raise ValueError(f"bounded replay unavailable (limit={audit['max_replay_steps']}): {audit['reason']}")
    value = dict(initial=copy.deepcopy(journal['initial']), actions=copy.deepcopy(journal['actions']),
                 endpoint=observation(env), **audit)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(dict(actions=value['actions'], initial_state=value['initial']['state'],
                                         endpoint_state=value['endpoint']['state'], **audit)), allow_nan=False))
    path.chmod(0o600)
    return value


def restore(child_env, plan, check_cancelled, *, endpoint_restore=None, validation_protocol="legacy", pose_tolerances=None):
    from .branch import compare_rgb
    from .approximate_task_state import PROTOCOL, robot_comparison, tolerances
    if validation_protocol not in ('legacy', PROTOCOL):
        raise ValueError('unknown restore validation protocol')
    approximate = validation_protocol == PROTOCOL
    limits = tolerances(**(pose_tolerances or {}))
    cap = plan.get('max_replay_steps', MAX_REPLAY_STEPS)
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0 or len(plan['actions']) > cap:
        raise ValueError(f'bounded replay exceeds or lacks a valid frozen replay limit ({cap})')
    if plan.get('available') is False:
        raise ValueError('bounded replay plan has no complete acknowledged prefix')
    if plan.get('replay_steps', len(plan['actions'])) != len(plan['actions']):
        raise ValueError('bounded replay plan length differs from its acknowledged prefix')
    trace = Trace('child')
    child_status = child_env.get_status()
    if child_status.get('step') != 0:
        raise ValueError('replay child must begin at native step zero')
    if plan.get('replay_limit_config') == 'native':
        child_limit = child_status.get('step_limit')
        if isinstance(child_limit, bool) or not isinstance(child_limit, int) or child_limit != cap:
            raise ValueError('replay child native step_limit differs from the frozen task limit')
    check_cancelled()
    initial = observation(child_env)
    initial_rgb = compare_rgb(plan['initial']['images'], initial['images'])
    initial_error = state_error(plan['initial']['state'], initial['state'])
    if trace.path:
        trace.write(kind='initial', status=child_status,
                    comparison=differences(plan['initial']['state'], initial['state']))
    initial_pose = robot_comparison(plan['initial']['state'], initial['state'], limits) if approximate else None
    if (approximate and not initial_pose['accepted']) or (not approximate and (not initial_rgb['accepted'] or initial_error > 1e-4)):
        raise ValueError('replay initial scene does not match the recorded initial RGB/robot state')
    for index, action in enumerate(plan['actions']):
        check_cancelled()
        if child_env.get_status().get('step') != index:
            raise ValueError('replay child native step sequence mismatch')
        _, _, done, _ = child_env.step(copy.deepcopy(action))
        if trace.path:
            trace.write(kind='ack', before=index, after=child_env.get_status().get('step'),
                        status=child_env.get_status(), state=plain(child_env.get_obs()['state']), done=bool(done))
        if done:
            raise ValueError('replay child ended before reaching the main failure state')
        if child_env.get_status().get('step') != index + 1:
            raise ValueError('replay child native step acknowledgement mismatch')
    check_cancelled()
    final = observation(child_env)
    error = state_error(plan['endpoint']['state'], final['state'])
    alignment = compare_rgb(plan['endpoint']['images'], final['images'])
    before_correction = dict(max_robot_state_error=error, alignment=alignment)
    checkpoint = None
    if endpoint_restore is not None and (approximate or error > 1e-4 or not alignment['accepted']):
        # Replay reconstructs the interaction history, but numerical/contact
        # divergence can leave different object/joint positions at the end.
        # Correct the COMPLETE captured scene, not just robot proprioception.
        # This is infrastructure-private and never grants task success.
        checkpoint = endpoint_restore()
        check_cancelled()
        final = observation(child_env)
        error = state_error(plan['endpoint']['state'], final['state'])
    if trace.path:
        trace.write(kind='endpoint', status=child_env.get_status(),
                    comparison=differences(plan['endpoint']['state'], final['state']))
    final_pose = robot_comparison(plan['endpoint']['state'], final['state'], limits) if approximate else None
    if (approximate and not final_pose['accepted']) or (not approximate and error > 1e-4):
        raise ValueError(f'replayed robot state differs from main ({error})')
    receipt = dict(method='native_command_replay', replay_steps=len(plan['actions']),
                max_replay_steps=cap, replay_limit_config=plan.get('replay_limit_config', str(MAX_REPLAY_STEPS)),
                replay_limit_basis=plan.get('replay_limit_basis', 'legacy_default_240'),
                reason='complete_acknowledged_prefix',
                initial_alignment=initial_rgb, max_robot_state_error=error,
                contact_cache_restored=False, task_history_cloned=False,
                limitation='Replayed under the same frozen task/layout/seed; particle hidden state and future dynamics are not certified.')
    if approximate:
        receipt.update(validation_protocol=validation_protocol, initial_pose=initial_pose, final_pose=final_pose)
    if checkpoint is not None:
        receipt.update(method='native_command_replay_with_state_restore', endpoint_restore=checkpoint,
                       before_endpoint_restore=before_correction)
    return receipt
