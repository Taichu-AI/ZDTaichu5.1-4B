"""Bounded parallel candidates restored from one frozen, read-only handoff origin.

Workers never access the main robot or workspace. Only the caller imports
programs/evidence; branch estimates and memories stay in their private stores.
"""
import ast
import copy
import inspect
import os
import threading
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from .branch import BranchTrials
from .workspace import Workspace


class BatchPhases:
    """Live union accounting: exempt idle setup only when no candidate runs."""
    def __init__(self, clock):
        self.clock = clock
        self.lock = threading.RLock()
        self.executing = 0
        self.open = False
        self.infra = None

    def _sync(self):
        exempt = self.open and self.executing == 0 and self.clock is not None
        if self.infra is not None and not exempt:
            scope, self.infra = self.infra, None
            scope.__exit__(None, None, None)
        elif exempt and self.infra is None:
            self.infra = self.clock.infrastructure('branch_batch_initialization_cleanup')
            self.infra.__enter__()

    def __enter__(self):
        with self.lock:
            self.open = True
            self._sync()
        return self

    def __exit__(self, *exc):
        with self.lock:
            self.open = False
            self._sync()

    @contextmanager
    def candidate(self):
        with self.lock:
            self.executing += 1
            self._sync()
        try:
            yield
        finally:
            with self.lock:
                self.executing -= 1
                self._sync()


class BatchTrials:
    def __init__(self, branches):
        self.branches = branches

    def run(self, args):
        parent, owner = self.branches, self.branches.owner
        state = parent.assert_start()
        budget_key = parent.budget_key(state)
        candidates = args.get('candidates')
        parallelism = requested_parallelism = args.get('parallelism', 2)
        if not isinstance(candidates, list) or not candidates:
            raise ValueError('candidates must be a nonempty list')
        if isinstance(parallelism, bool) or not isinstance(parallelism, int) or not 1 <= parallelism <= 10:
            raise ValueError('parallelism must be an integer between 1 and 10')
        parallel_limit = int(os.environ.get('ROBOHARNESS_BATCH_MAX_PARALLELISM', '10'))
        if not 1 <= parallel_limit <= 10:
            raise ValueError('ROBOHARNESS_BATCH_MAX_PARALLELISM must be between 1 and 10')
        parallelism = min(parallelism, parallel_limit)
        used = parent.budgets.get(budget_key, 0)
        if len(candidates) > parent.max_trials-used:
            raise ValueError('batch exceeds remaining per-starting-scene candidate budget')
        candidates = copy.deepcopy(candidates)
        for candidate in candidates:
            if not isinstance(candidate, dict) or set(candidate) != {'name','code','parameters','expected','preconditions'}:
                raise ValueError('each candidate needs name/code/parameters/expected/preconditions')
            tree = owner._validate(candidate['code'], action=True, name=candidate['name'])
            if any(isinstance(node, (ast.Yield, ast.YieldFrom)) for node in ast.walk(tree)):
                raise ValueError('batch candidates must run to completion; yield is unsupported; use sandbox_trial/resume')
        parent.check_cancelled()
        parent.close('batch replaces active diagnostic trial')
        identity = (owner.pending['id'], state[0])
        if state in parent.unavailable_states:
            raise RuntimeError(parent.unavailable_states[state])
        with parent.infrastructure('branch_batch_origin'):
            parent.prepare_origin(state, identity, owner.store.root/'debug_trials')
        # Reserve every submitted candidate, including initialization failures;
        # no retry or later handoff replenishes this shared origin budget.
        parent.budgets[budget_key] = used+len(candidates)
        parent.count = used+len(candidates)
        batch_root = owner.store.root/'debug_batches'/f'{identity[0]}-e{state[0]}-from{used+1}'
        batch_root.mkdir(parents=True, exist_ok=False)
        public = copy.deepcopy(owner.store.data)
        native = owner.robo._backend.toolkit
        factory = getattr(owner, '_branch_acquire', None) or getattr(native, 'branch_factory', None)
        release = getattr(owner, '_branch_release', None)
        if factory is None:
            raise RuntimeError('independent scene branch unavailable on this backend')
        cancel = native._primitives.cancelled
        clock = getattr(owner, '_budget_clock', None)
        phases = BatchPhases(clock)
        grips = copy.deepcopy(getattr(native._primitives, '_grip_commands', {}))
        pending = copy.deepcopy(owner.pending)
        cameras = tuple(owner.robo.CAMERAS)
        sam3_client = getattr(native._primitives, 'sam3_client', None)
        warm = parent.prewarmed
        acquisition = threading.Lock()

        def isolated_factory(directory, *, should_cancel=None):
            parameters = inspect.signature(factory).parameters
            if getattr(owner, '_branch_acquire', None) is not None and 'prewarmed' in parameters:
                # The adapter atomically claims ready slots or leases idle
                # processes itself. Do not hold a batch lock across a wait or
                # rebuild: other candidates may already be able to run.
                return factory(directory, should_cancel=should_cancel, prewarmed=warm)
            # Checking consumed + claiming is atomic even for legacy FreshChild.
            # Release acquisition lock before restore/candidate execution.
            with acquisition:
                if warm is not None and not warm.consumed:
                    result = warm.take(check)
                    return result
            if 'should_cancel' in parameters:
                return factory(directory, should_cancel=should_cancel)
            return factory(directory)

        def check():
            if cancel.is_set():
                from ...hosts.robodojo_native import Cancelled
                raise Cancelled()
            if clock and clock.remaining() <= 0:
                raise TimeoutError(clock.reason() or 'physical time budget exhausted')

        def execute(index, candidate):
            directory = batch_root/f'candidate-{index+1:03d}'
            store = Workspace(directory)
            store.data = copy.deepcopy(public)
            store.flush()
            # This facade has no main env, image(), state(), toolkit execution,
            # mutable system guard, or shared pending operation.
            facade_native = SimpleNamespace(branch_factory=isolated_factory,
                _primitives=SimpleNamespace(_grip_commands=copy.deepcopy(grips),
                    sam3_client=sam3_client))
            backend = SimpleNamespace(toolkit=facade_native, env_steps=lambda: state[1])
            proxy = SimpleNamespace(role='debugger', pending=copy.deepcopy(pending),
                store=store, _batch_thread=True, _batch_execution=phases.candidate, robo=SimpleNamespace(_backend=backend, CAMERAS=cameras),
                _validate=lambda *a, **kw: None)
            if release is not None:
                proxy._branch_release = release
            branch = BranchTrials(proxy)
            branch.check_cancelled = check
            branch.origin, branch.snapshot = identity, parent.snapshot
            branch.replay_plan = copy.deepcopy(parent.replay_plan)
            branch.main_refresh = copy.deepcopy(parent.main_refresh)
            branch.complete_fluid_copy = parent.complete_fluid_copy
            branch.main_robot_state = copy.deepcopy(parent.main_robot_state)
            branch.main_images = {k:v.copy() for k,v in parent.main_images.items()}
            # Independent local budget; global reservation already happened.
            try:
                check()
                value, images = branch.trial(candidate)
                return dict(value=value, images=images, store=store, steps=branch.total_steps)
            except Exception as exc:
                return dict(value=dict(scope='independent_scene_initialization' if not getattr(branch, '_candidate_started', False) else
                    'independent_physical_scene_branch', error=f'{type(exc).__name__}: {exc}',
                    candidate_executed=getattr(branch, '_candidate_started', False), execution_ok=False), images=[], store=store,
                    steps=getattr(branch, '_candidate_steps', [0])[0])
            finally:
                branch.close('batch candidate finished or cancelled')

        def safe_execute(index, candidate):
            try:
                return execute(index, candidate)
            except Exception as exc:
                # Filesystem/runner setup can fail before a local store exists.
                return dict(value=dict(scope='independent_scene_initialization',
                    error=f'{type(exc).__name__}: {exc}', candidate_executed=False,
                    execution_ok=False), images=[], store=None, steps=0)

        # No eager child acquisition. Each running worker acquires, executes,
        # and releases its own child before queued candidates can start.
        with phases, ThreadPoolExecutor(max_workers=min(parallelism, len(candidates)), thread_name_prefix='physical-candidate') as pool:
            futures = [pool.submit(safe_execute, i, candidate) for i,candidate in enumerate(candidates)]
            outputs = [future.result() for future in futures]
        parent.assert_start()
        rows, images = [], []
        for i, (candidate, output) in enumerate(zip(candidates, outputs)):
            value = copy.deepcopy(output['value'])
            value.pop('evidence_id', None)
            local_program = value.pop('candidate_program_id', None)
            prefix = ((output['store'].root if output['store'] else batch_root/f'candidate-{i+1:03d}')
                      .relative_to(owner.store.root))
            value['images'] = {name:str(prefix/Path(path)) for name,path in value.get('images', {}).items()}
            value.update(candidate_index=i+1, candidate_name=candidate['name'],
                trial=f'{identity[0]}-trial{used+i+1}', main_operation=identity[0], main_epoch=state[0],
                main_native_steps_unchanged=True)
            value.setdefault('candidate_executed', bool(local_program))
            parent.total_steps += output['steps']
            value['total_debug_native_steps'] = parent.total_steps
            if local_program:
                local = output['store'].read(local_program)
                program = owner.store.program(local['name'],local['code'],local['preconditions'],
                    change_reason='candidate exercised in isolated batch branch')
                owner.store.data['programs'][program]['status'] = local['status']
                value['candidate_program_id'] = program
            kind = 'branch_trial' if local_program else 'branch_initialization_failure'
            key = owner.store.evidence(kind, value)
            if local_program:
                owner.store.data['programs'][program]['branch_evidence'] = key
            owner.store.event('batch_candidate_completed', candidate_index=i+1, evidence=key)
            rows.append(dict(value, evidence_id=key))
            images.extend((f'candidate_{i+1}_{name}', data) for name,data in output['images'])
        overview = [dict(candidate_name=row['candidate_name'], evidence_id=row['evidence_id'],
            execution_ok=row.get('execution_ok', False), candidate_executed=row.get('candidate_executed', False),
            native_steps=row.get('native_steps', output['steps']),
            error=str(row.get('error') or '')[:400],
            exception=str((row.get('result') or {}).get('exception') or '')[:400],
            requested_images=[f'candidate_{i+1}_{name}' for name, _ in output['images']])
            for i, (row, output) in enumerate(zip(rows, outputs))]
        return dict(scope='independent_physical_scene_batch', candidate_overview=overview, candidates=rows,
            trials_used=parent.budgets[budget_key], trials_remaining=parent.max_trials-parent.budgets[budget_key],
            parallelism=min(parallelism,len(candidates)), total_debug_native_steps=parent.total_steps,
            requested_parallelism=requested_parallelism, resource_parallel_limit=parallel_limit,
            main_native_steps_unchanged=True,
            budget_accounting='Only initialization/cleanup intervals with no candidate executing are infrastructure; any candidate execution is charged to policy time.'), images
