"""Independent state-copy/replay diagnostic trials; never overwrite main state."""
import ast
import copy
from contextlib import nullcontext
import io
import inspect
import time
import numpy as np
from PIL import Image
from pathlib import Path

from ...hosts.common import stop_all
from ...hosts.robodojo_native import NativeBackend
from ...robodojo_xpl_rgb_physical import RobodojoPhysicalRobot


class BranchTrials:
    def __init__(self, owner):
        self.owner=owner
        self.origin=None
        self.snapshot=None
        self.count=0
        self.total_steps=0
        self.unavailable = None
        self.main_images = None
        self.main_robot_state = None
        self.complete_fluid_copy = False
        self.replay_plan = None
        self.active = None
        self.budgets = {}
        self._budget_origins = {}
        self.unavailable_states = {}
        self.prewarmed = None

    def infrastructure(self, phase):
        clock = getattr(self.owner, '_budget_clock', None)
        return clock.infrastructure(phase) if clock else nullcontext()

    def check_cancelled(self):
        self.owner.robo._backend.toolkit._primitives._check_cancelled()
        clock = getattr(self.owner, '_budget_clock', None)
        if clock and clock.remaining() <= 0:
            raise TimeoutError(clock.reason() or 'physical time budget exhausted')

    def prewarm(self):
        """Opt-in: one episode-initial child; actual replay still waits for trial."""
        import os
        if os.environ.get('ROBOHARNESS_PREWARM_FRESH_CHILD') != '1' or self.prewarmed is not None:
            return
        factory = getattr(self.owner.robo._backend.toolkit, 'branch_prewarm_factory', None)
        if factory is not None:
            from .prewarm import FreshPool
            capacity = int(os.environ.get('ROBOHARNESS_PREWARM_MAX_READY', '1'))
            starting = int(os.environ.get('ROBOHARNESS_PREWARM_MAX_STARTING', '1'))
            total = int(os.environ.get('ROBOHARNESS_MAX_PREWARM_STARTS', str(capacity)))
            replenish = os.environ.get('ROBOHARNESS_PREWARM_REPLENISH', '0')
            if replenish not in ('0', '1'):
                raise ValueError('ROBOHARNESS_PREWARM_REPLENISH must be 0 or 1')
            gpu_list = os.environ.get('ROBOHARNESS_PREWARM_GPU_DEVICES', '').strip()
            gpu_slots = os.environ.get('ROBOHARNESS_PREWARM_GPU_SLOTS', '').strip()
            if gpu_list and gpu_slots:
                raise ValueError('prewarm GPU_DEVICES and GPU_SLOTS are mutually exclusive')
            if gpu_slots:
                devices = [int(value.strip()) for value in gpu_slots.split(',')]
                if len(devices) != capacity or any(value < 0 for value in devices):
                    raise ValueError('prewarm GPU_SLOTS requires exactly capacity nonnegative physical GPU IDs')
                if not os.environ.get('ROBOHARNESS_PHYSICAL_GPU_PERMIT_DIR'):
                    raise ValueError('explicit GPU_SLOTS requires host GPU lifetime permits')
                native_cap = int(os.environ.get('ROBOHARNESS_PHYSICAL_MAX_NATIVE_PER_GPU', '2'))
                if not 1 <= native_cap <= 6 or any(devices.count(gpu) > native_cap for gpu in set(devices)):
                    raise ValueError('prewarm GPU_SLOTS exceeds the per-GPU native lifetime cap')
            elif gpu_list:
                devices = [int(value.strip()) for value in gpu_list.split(',')]
                if len(set(devices)) != len(devices) or any(value < 0 for value in devices):
                    raise ValueError('prewarm GPU devices must be distinct nonnegative physical IDs')
                if capacity > len(devices):
                    raise ValueError('cross-GPU capacity requires one explicitly reserved GPU per slot')
                if not os.environ.get('ROBOHARNESS_PHYSICAL_GPU_PERMIT_DIR'):
                    raise ValueError('cross-GPU pool requires explicit host GPU permit directory')
            if gpu_list or gpu_slots:
                original_factory = factory
                def factory(directory, should_cancel):
                    index = int(directory.name.rsplit('-', 1)[-1])
                    return original_factory(directory, should_cancel, cuda_device=devices[index % len(devices)])
            self.prewarmed = FreshPool(factory, self.owner.store.root/'debug_prewarm'/'fresh-pool',
                max_ready=capacity, max_starting=starting, max_prewarm_starts=total, replenish=replenish=='1')

    def close_prewarm(self):
        if self.prewarmed is not None:
            result = self.prewarmed.close()
            self.owner.store.event('fresh_child_prewarm_closed', prewarm=result)

    def state_key(self):
        return self.owner.store.data['epoch'], self.owner.robo._backend.env_steps()

    def budget_key(self, state=None):
        # Evidence epochs may advance on a zero-step rejection. They still guard
        # scene freshness, but cannot grant another physical experimentation quota.
        state = self.state_key() if state is None else state
        return self._budget_origins.setdefault(state[1], state)

    def assert_start(self):
        owner = self.owner
        if owner.role != 'debugger' or not owner.pending:
            raise ValueError('sandbox needs a pending rehearsal or repair request')
        current = self.state_key()
        expected = (owner.pending.setdefault('main_epoch', current[0]),
                    owner.pending.setdefault('main_native_step', current[1]))
        if current != expected:
            self.close('main starting state changed')
            raise ValueError('main scene changed since this rehearsal/repair request; cached starting point is stale')
        return current

    @property
    def max_trials(self):
        return 6

    def assert_budget(self):
        if self.budgets.get(self.budget_key(), 0) >= self.max_trials:
            raise ValueError('six branch trials used for this starting scene; reset or a new request cannot replenish the budget')

    def reset(self, args):
        state = self.assert_start()
        if not str(args.get('reason', '')).strip():
            raise ValueError('reset requires a concrete reason')
        active = self.active
        if active and 'program' in active:
            self.owner.store.data['programs'][active['program']]['status'] = 'branch_abandoned_candidate'
        self.close('explicit reset: ' + args['reason'])
        used = self.budgets.get(self.budget_key(state), 0)
        value = dict(request=self.owner.pending['id'], reason=args['reason'],
                     restored=False, restore_deferred=True, active_trial_closed=active is not None,
                     next_action='sandbox_trial initializes the same rehearsal/repair starting point',
                     starting_epoch=state[0], starting_native_step=state[1],
                     trials_used=used, trials_remaining=max(0, self.max_trials-used),
                     total_debug_native_steps=self.total_steps,
                     initialization_unavailable=self.unavailable_states.get(state),
                     history_preserved=True, images=[])
        self.owner.store.event('sandbox_reset', **value)
        return value, []

    def trial(self,args):
        from .toolkit import PhysicalToolkit
        owner=self.owner
        state = self.assert_start()
        self.assert_budget()
        owner._validate(args['code'], action=True, name=args['name'])
        tree=ast.parse(args['code'])
        self.close('replaced by a new diagnostic trial')
        native=owner.robo._backend.toolkit
        factory=getattr(owner, '_branch_acquire', None) or getattr(native,'branch_factory',None)
        if factory is None:
            raise RuntimeError('independent scene branch unavailable on this backend')
        identity=(owner.pending['id'],owner.store.data['epoch'])
        root=owner.store.root/'debug_trials'
        if state in self.unavailable_states:
            raise RuntimeError(self.unavailable_states[state])
        if self.unavailable and self.unavailable[0] == identity:
            raise RuntimeError(self.unavailable[1])
        self.prepare_origin(state, identity, root)

        if self.count>=self.max_trials:
            raise ValueError('six branch trials used for this failed scene; return best supported repair or limitations')
        self.count=self.budgets.get(self.budget_key(state), 0)+1
        self.budgets[self.budget_key(state)]=self.count
        directory=root/f'{identity[0]}-e{identity[1]}-trial{self.count}'
        directory.mkdir(parents=True,exist_ok=False)
        before_step=owner.robo._backend.env_steps()
        child,daemons=None,[]
        timing={}
        try:
            self.check_cancelled()
            started=time.monotonic()
            with self.infrastructure('branch_boot'):
                warm = self.prewarmed
                parameters = inspect.signature(factory).parameters
                def cancelled():
                    self.check_cancelled()
                    return False
                if getattr(owner, '_branch_acquire', None) is not None and 'prewarmed' in parameters:
                    # An explicit lifecycle adapter chooses ready fresh versus
                    # an idle process. A merely starting fresh must not force
                    # a wait before an already-owned process can be rebuilt.
                    child,daemons=factory(directory/'native', should_cancel=cancelled, prewarmed=warm)
                elif warm is not None and not warm.consumed:
                    child,daemons = warm.take(self.check_cancelled)
                    owner.store.event('fresh_child_prewarm_consumed', prewarm=warm.stats)
                else:
                    if 'should_cancel' in parameters:
                        child,daemons=factory(directory/'native', should_cancel=cancelled)
                    else:
                        child,daemons=factory(directory/'native')
            timing['boot_s']=time.monotonic()-started
            # Rebuilt env-only generations need the same read-only inference
            # service. Preserve an independent child service if main has none.
            sam3_client = getattr(native._primitives, 'sam3_client', None)
            if sam3_client is not None:
                child._primitives.sam3_client = sam3_client
            self.check_cancelled()
            child_env=child._primitives.env
            try:
                started=time.monotonic()
                if self.replay_plan is None:
                    with self.infrastructure('branch_restore'):
                        restore_receipt=child_env.physical_control('restore',self.snapshot)
                else:
                    from .replay import restore
                    with self.infrastructure('branch_replay'):
                        restore_receipt=restore(child_env,self.replay_plan,self.check_cancelled)
                timing['replay_s' if self.replay_plan is not None else 'restore_s']=time.monotonic()-started
                # Both sides receive the same fixed render-only settling fence.
                # Never retry a comparison until it happens to pass.
                started=time.monotonic()
                refresh=getattr(child_env, 'refresh_physical_observation', None)
                with self.infrastructure('branch_render_refresh'):
                    child_refresh=refresh() if refresh else None
                if child_refresh is not None:
                    child_refresh=dict(child_refresh)
                    child_refresh.pop('scene_copy_preferred', None)
                timing['refresh_s']=time.monotonic()-started
                if self.complete_fluid_copy and self.main_robot_state is not None:
                    from ...hosts.physical_snapshot import state_error
                    error=state_error(self.main_robot_state, child_env.get_obs()['state'])
                    if error > 1e-4:
                        raise ValueError(f'copied robot state differs from main ({error})')
                    restore_receipt['max_robot_state_error']=error
                restore_receipt.update(timing=timing, main_refresh=self.main_refresh, branch_refresh=child_refresh)
            except Exception as exc:
                self.unavailable=(identity, 'Independent state restore failed for this unchanged scene: '+str(exc))
                self.unavailable_states[state] = self.unavailable[1]
                raise
            child.state.record(child_env.get_obs(),child_env.get_status())
            # Preserve grip command intent without exposing snapshot object poses to Python.
            child._primitives._grip_commands=copy.deepcopy(getattr(native._primitives,'_grip_commands',{}))
            original_step=child_env.step
            local_steps=[0]
            self._candidate_steps = local_steps
            def limited_step(command):
                self.check_cancelled()
                if local_steps[0]>=120:
                    raise RuntimeError('diagnostic trial native-action budget exhausted (120)')
                local_steps[0]+=1
                return original_step(command)
            child_env.step=limited_step
            self._step_wrapper = (child, child_env, original_step)
            robot=RobodojoPhysicalRobot(NativeBackend(child))
            kit=PhysicalToolkit(robot,arm='cells',workspace=directory/'workspace',max_turns=1,feedback='pure', _branch_lifecycle=False)
            kit._debug_branch = True
            kit._batch_thread = getattr(owner, '_batch_thread', False)
            start=kit.capture('independent '+owner.pending.get('kind', 'repair')+' starting scene; '+
                              ('native command replay' if self.replay_plan is not None else 'state copy'))
            branch_images = {camera: np.asarray(robot.image(camera)).copy() for camera in robot.CAMERAS}
            alignment = compare_rgb(self.main_images, branch_images)
            if not alignment['accepted']:
                value = dict(scope='independent_scene_initialization', main_operation=identity[0],
                    main_epoch=identity[1], alignment=alignment, candidate_executed=False,
                    native_steps=0, main_native_steps_unchanged=owner.robo._backend.env_steps()==before_step,
                    initialization=restore_receipt,
                    error='Branch initial RGB differs from the failure scene; candidate was NOT executed. '
                          'Do not diagnose this initialization mismatch as a failed robot action.')
                image_rows = []
                from ...arms import _to_png
                for camera in owner.robo.CAMERAS:
                    image_rows += [('main_'+camera, _to_png(self.main_images[camera])),
                                   ('branch_'+camera, _to_png(branch_images[camera]))]
                paths={}
                for name, data in image_rows:
                    filename=directory/(name+'.png');filename.write_bytes(data)
                    paths[name]=str(filename.relative_to(owner.store.root))
                value['images']=paths
                key=owner.store.evidence('branch_initialization_failure',value)
                owner.store.event('branch_initialization_failed',evidence=key,restore=restore_receipt)
                self.unavailable=(identity, 'Branch initial-frame validation failed for this unchanged scene; '
                                  'handoff the infrastructure limitation instead of repeating the same trial.')
                self.unavailable_states[state] = self.unavailable[1]
                return dict(value,evidence_id=key),image_rows

            # Copy public estimates, never infrastructure truth, into trial-local workspace.
            kit.store.data['objects']=copy.deepcopy(owner.store.data['objects'])
            for name,obj in kit.store.data['objects'].items():
                original=owner.store.read(name)
                obj.update(epoch=-1 if original['stale'] else 0,evidence_ids=[start],
                           provenance='public main-scene estimate copied into branch')
                if obj.get('position'):
                    obj['position'].update(epoch=-1 if original['position']['stale'] else 0,evidence_ids=[start])
            kit.store.flush()
            # Capture/serialization may consume the last active milliseconds.
            # Reject before starting even a non-motion candidate program.
            self.check_cancelled()
            started=time.monotonic()
            execution_scope = getattr(owner, '_batch_execution', nullcontext)
            with execution_scope():
                # Phase transition changes the live deadline: recheck AFTER
                # leaving collective initialization exemption.
                self.check_cancelled()
                self._candidate_started = True
                result=kit.execute_tool('act',dict(name=args['name'],code=args['code'],parameters=args['parameters'],
                    expected=args['expected'],preconditions=args['preconditions'],evidence_ids=[start],
                    profile='transit',program_id='',revision_of='',change_reason='',review='auto'))
            timing['candidate_s']=time.monotonic()-started
            self.active = dict(kit=kit, child=child, daemons=daemons, directory=directory,
                identity=identity, args=copy.deepcopy(args), before_step=before_step,
                local_steps=local_steps, reported_steps=0, alignment=alignment,
                restore_receipt=restore_receipt, image_index=0, results=[])
            child = None  # Session now owns child lifetime, including checkpoints.
            try:
                return self._result(result)
            except BaseException:
                self.close('trial result failed')
                raise
        finally:
            if child is not None and (self.active is None or self.active['child'] is not child):
                with self.infrastructure('branch_cleanup'):
                    self.release_child(child, daemons, 'trial initialization or execution failed', reusable=False)

    def prepare_origin(self, state, identity, root):
        """Freeze once on the caller thread; workers only restore this origin."""
        owner = self.owner
        native = owner.robo._backend.toolkit
        if identity != self.origin:
            snapshot=root/f"{identity[0]}-e{identity[1]}.private.json"
            from ...hosts.physical_snapshot import SnapshotUnsupported
            from .replay import available, prepare
            self.replay_plan = None
            try:
                refresh=getattr(native._primitives.env, 'refresh_physical_observation', None)
                self.main_refresh=refresh() if refresh else None
                prefer_copy=False
                if self.main_refresh is not None:
                    self.main_refresh=dict(self.main_refresh)
                    prefer_copy=bool(self.main_refresh.pop('scene_copy_preferred', False))
                self.main_robot_state=copy.deepcopy(native._primitives.env.get_obs()['state'])
                # Reconstruct contact/grasp history by replay when a complete
                # bounded prefix exists. Tensor-only snapshots cannot certify
                # the contact state of a held object.
                self.complete_fluid_copy=prefer_copy
                if not prefer_copy and available(native):
                    self.replay_plan = prepare(native, snapshot.with_suffix('.replay.private.json'))
                else:
                    import uuid
                    # Every complete scene snapshot contains private simulator
                    # state, including the rigid fallback when replay is absent.
                    workspace=Path(owner.workspace).resolve()
                    native_root=getattr(native.state, 'root', None)
                    parent=Path(native_root).resolve().parent if native_root else workspace.parent
                    if parent.is_relative_to(workspace):
                        parent=workspace.parent
                    private=parent/'physical-scene-private'
                    private.mkdir(parents=True,exist_ok=True,mode=0o700)
                    private.chmod(0o700)
                    snapshot=private/(uuid.uuid4().hex+'.private.json')
                    try:
                        native._primitives.env.physical_control('snapshot',snapshot)
                    except SnapshotUnsupported as exc:
                        if not prefer_copy:
                            raise SnapshotUnsupported(str(exc) + '; bounded native replay unavailable') from exc
                        raise
                    if snapshot.exists():
                        snapshot.chmod(0o600)

            except Exception as exc:
                self.unavailable=(identity, 'Independent snapshot unavailable for this scene: '+str(exc))
                self.unavailable_states[state] = self.unavailable[1]
                raise
            # Commit the cache identity only AFTER a successful snapshot.
            self.origin, self.snapshot, self.count = identity, snapshot, self.budgets.get(self.budget_key(state), 0)
            native.state.record(native._primitives.env.get_obs(), native._primitives.env.get_status())
            self.main_images = {camera: np.asarray(owner.robo.image(camera)).copy() for camera in owner.robo.CAMERAS}


    def release_child(self, child, daemons, reason, *, reusable):
        """Optional explicit lifecycle adapter; default remains exact disposal.

        Adapters must own their lease atomically and clean on failure. Batch
        adapters must be thread-safe and must not read/mutate the main scene.
        """
        wrapper = getattr(self, '_step_wrapper', None)
        if wrapper is not None and wrapper[0] is child:
            wrapper[1].step = wrapper[2]
            self._step_wrapper = None
        release = getattr(self.owner, '_branch_release', None)
        if release is None:
            return stop_all(child, daemons)
        try:
            result = release(child, daemons, reason=reason, reusable=reusable)
            if result is False:
                self.owner.store.event('branch_release_incomplete', reason=reason, reusable=reusable)
            return result
        except BaseException:
            # An adapter exception cannot leak an uncertain native lease.
            stop_all(child, daemons)
            raise

    def close(self, reason='trial ended'):
        session, self.active = self.active, None
        if session:
            discarded = False
            try:
                session['kit'].discard_continuation(reason)
                session['kit']._globals.clear()
                session['kit']._displayed.clear()
                discarded = True
            finally:
                with self.infrastructure('branch_cleanup'):
                    self.release_child(session['child'], session['daemons'], reason,
                        reusable=discarded and session.get('reusable', False))

    def resume(self, args):
        session = self.active
        if not session or not session['kit']._continuation:
            raise ValueError('no paused independent trial')
        owner, kit = self.owner, session['kit']
        identity=(owner.pending['id'],owner.store.data['epoch']) if owner.pending else None
        if identity != session['identity'] or owner.robo._backend.env_steps()!=session['before_step']:
            self.close('main scene changed')
            raise ValueError('main scene changed; cannot resume this trial')
        if not str(args.get('explanation','')).strip():
            raise ValueError('explain the observed checkpoint before continuing')
        try:
            pending=kit.pending
            value, images=kit._resume(dict(operation=pending['id'], evidence_ids=[pending['after']],
                                          explanation=args['explanation']))
            from ...arms import ArmResult
            value['images']=[name for name,_ in images]
            return self._result(ArmResult(value,[data for _,data in images]))
        except BaseException:
            self.close('branch resume failed')
            raise

    def _result(self, result):
        owner, session = self.owner, self.active
        kit, args, identity = session['kit'], session['args'], session['identity']
        steps=session['local_steps'][0]
        self.total_steps += steps-session['reported_steps']
        session['reported_steps']=steps
        session['results'].append(result.result)
        paused=bool(kit._continuation)
        execution_ok=not(result.result.get('error') or result.result.get('exception'))
        value=dict(trial=f'{identity[0]}-trial{self.count}',candidate_name=args['name'],scope='independent_physical_scene_branch',
            main_operation=identity[0],main_epoch=identity[1],native_steps=steps,
            purpose='rehearsal' if owner.pending.get('kind') == 'rehearsal' else 'repair',
            initial_alignment=session['alignment'],initialization=session['restore_receipt'],
            total_debug_native_steps=self.total_steps,result=result.result,
            segments=copy.deepcopy(session['results']),paused=paused,
            main_native_steps_unchanged=owner.robo._backend.env_steps()==session['before_step'],
            limitations=['Independent reconstruction does not clone contact caches or task history.',
                         'Branch task verdict never certifies main task completion.'])
        # Preserve full diagnostic captures on disk independently of which
        # images the candidate explicitly asked to send to the model.
        op = result.result.get('operation')
        archived = kit.operation_images(op, include_archived=True) if op else []
        requested = list(zip(result.result.get('images',[]),result.images))
        saved_images={}
        for name,data in archived + requested:
            if name in saved_images:
                continue
            filename=session['directory']/f"image-{session['image_index']:03d}.png"
            session['image_index']+=1
            filename.write_bytes(data)
            saved_images[name]=str(filename.relative_to(owner.store.root))
        value['images']=saved_images
        if 'program' not in session:
            session['program']=owner.store.program(args['name'],args['code'],args['preconditions'],
                change_reason='candidate exercised in independent rehearsal/repair branch')
        program=session['program']
        owner.store.data['programs'][program]['status']=(
            'branch_paused_candidate' if paused else
            'branch_tested_candidate' if execution_ok else 'branch_execution_failed')
        value.update(execution_ok=execution_ok and not paused,candidate_program_id=program)
        key=owner.store.evidence('branch_trial',value)
        owner.store.data['programs'][program]['branch_evidence']=key
        owner.store.event('branch_trial_paused' if paused else 'branch_trial_completed',
                          evidence=key,program=program,native_steps=steps)
        if not paused:
            session['reusable'] = execution_ok
            self.close('trial finished')
        return dict(value,evidence_id=key),[(f'branch_{i}',data) for i,data in enumerate(result.images)]

    def publish(self,args):
        owner=self.owner
        self.assert_start()
        evidence = args.get('trial_evidence')
        if args.get('candidate'):
            # A resumed candidate has several evidence records for the same
            # program. Select its final record without confusing it with a
            # separately tested candidate of the same name.
            matches = {row['value'].get('candidate_program_id', key): key
                       for key,row in owner.store.data['evidence'].items()
                       if row['kind'] == 'branch_trial'
                       and row['value'].get('candidate_name') == args['candidate']
                       and row['value'].get('main_operation') == owner.pending['id']
                       and row['epoch'] == owner.store.data['epoch']}
            if len(matches) != 1:
                raise ValueError('candidate name must identify exactly one trial in this handoff; use trial_evidence otherwise')
            selected = next(iter(matches.values()))
            if evidence and evidence != selected:
                raise ValueError('candidate and trial_evidence identify different trials')
            evidence = selected
        if not evidence:
            raise ValueError('publish requires trial_evidence or an unambiguous candidate name')
        args = dict(args, trial_evidence=evidence)
        trial=owner.store.read(evidence)
        if trial['kind']!='branch_trial':
            raise ValueError('publish needs branch_trial evidence')
        program=trial['value']['candidate_program_id']
        if not trial['value'].get('execution_ok', False) or owner.store.read(program)['status'] != 'branch_tested_candidate':
            raise ValueError('candidate execution failed; repair it in another trial before publishing')
        if not trial['value'].get('main_native_steps_unchanged'):
            raise ValueError('main scene changed during trial; candidate cannot be published')
        if trial['epoch'] != owner.store.data['epoch']:
            raise ValueError('main scene changed since trial; test from the new state')
        if trial['value']['main_operation']!=owner.pending['id']:
            raise ValueError('trial belongs to another operation')
        diagnostic_program=program
        row=owner.store.read(program)
        source=row['code']
        clean=main_program(source)
        if clean != source:
            program=owner.store.program(row['name'], clean, row['preconditions'],
                parent=diagnostic_program, change_reason='Remove debugger-only pauses; keep motion code and observation reads')
            owner.store.data['programs'][program].update(status='branch_supported_main_candidate',
                branch_evidence=args['trial_evidence'], diagnostic_program_id=diagnostic_program)
        note=dict(program_id=program,diagnostic_program_id=diagnostic_program,experience=args['experience'],applicability=args['applicability'],
                  purpose='rehearsal' if owner.pending.get('kind') == 'rehearsal' else 'repair',
                  main_evidence_id=owner.pending['after'],
                  parameters=trial['value']['result'].get('operation', {}).get('parameters', {}),
                  evidence_ids=[args['trial_evidence']],status='branch_supported_requires_main_validation')
        # The original unexecuted rehearsal and the tested/exported function can
        # have similar names. Hand back the exact executable version explicitly.
        published = owner.store.read(program)
        note['source_program_id'] = owner.pending['program']
        note['reuse_arguments'] = dict(name=published['name'], program_id=program, code='',
            parameters=copy.deepcopy(note['parameters']), expected=owner.pending['expected'],
            preconditions=published['preconditions'])
        note['problem_id'] = owner.debugging.published(program)
        note['outcome'] = 'repair_published'
        owner.store.data['memory']['repair_'+program]=note
        owner.store.event('repair_published',**note)
        owner.last_judgment=dict(operation=owner.pending['id'],program=program,status='branch_candidate',
                                 explanation=args['experience'])
        self.close('repair published')
        owner.last_handoff=note
        owner.discard_continuation('branch repair returned to actor')
        owner.pending['returned_to_actor']=True
        owner.pending['next_role']='actor'
        owner.pending=None
        owner.role='actor'
        return note,[]


def compare_rgb(main, branch):
    """Conservative render-consistency screen, not proof of contact-state equivalence.

    Tiles catch local hand/object differences that a whole-image mean can hide.
    Thresholds are engineering defaults and require real-scene calibration.
    """
    metrics = {}
    accepted = bool(main) and main.keys() == branch.keys()
    for camera, image in main.items():
        other = branch.get(camera)
        if other is None or image.shape != other.shape or image.ndim != 3:
            metrics[camera] = {'accepted':False, 'reason':'missing or different image shape'}
            accepted = False
            continue
        if not np.isfinite(image).all() or not np.isfinite(other).all():
            metrics[camera] = {'accepted':False, 'reason':'nonfinite image'}
            accepted = False
            continue
        delta = np.abs(image[...,:3].astype(float)-other[...,:3].astype(float)).mean(axis=2)
        tiles = [float(delta[y:y+32,x:x+32].mean()) for y in range(0,len(delta),32)
                 for x in range(0,delta.shape[1],32)]
        mae, maximum = float(delta.mean()), max(tiles,default=float('inf'))
        passed = mae <= 5. and maximum <= 25.
        metrics[camera] = dict(accepted=passed, mean_absolute_error=mae, max_tile_error=maximum)
        accepted = accepted and passed
    return dict(accepted=bool(accepted), cameras=metrics, thresholds=dict(mae=5.,tile_mae=25.,tile_size=32),
                meaning='RGB initialization consistency only; contact caches and future dynamics are not verified')


def main_program(source):
    """Remove only debugger pause/record syntax; preserve physical commands and control flow."""
    tree=ast.parse(source)
    changed=False
    class Deploy(ast.NodeTransformer):
        def visit_Expr(self, node):
            nonlocal changed
            if isinstance(node.value, ast.Yield):
                call=node.value.value
                if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
                        and isinstance(call.func.value,ast.Name) and call.func.value.id=='robot'
                        and call.func.attr=='checkpoint'):
                    raise ValueError('only standalone robot.checkpoint yields can be published')
                changed=True
                return ast.copy_location(ast.Pass(),node)
            return self.generic_visit(node)
        def visit_Yield(self,node):
            raise ValueError('checkpoint must be a standalone statement for main-scene reuse')
        def visit_Call(self,node):
            nonlocal changed
            node=self.generic_visit(node)
            if (isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name)
                    and node.func.value.id=='tools' and node.func.attr=='record_point'):
                changed=True
                label=next((k.value for k in node.keywords if k.arg=='label'),None)
                if label is None:
                    label=node.args[0] if node.args else ast.Constant('debug observation')
                return ast.copy_location(ast.Call(func=ast.Attribute(value=ast.Name(id='tools',ctx=ast.Load()),
                    attr='observe',ctx=ast.Load()),args=[label],keywords=[]),node)
            return node
    tree=Deploy().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) if changed else source
