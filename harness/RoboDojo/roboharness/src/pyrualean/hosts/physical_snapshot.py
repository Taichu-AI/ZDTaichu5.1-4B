"""Infrastructure-only rigid/articulated/cloth scene snapshots. Never return object truth to agents.

This copies rigid/robot state, not PhysX contact caches or task evaluator history.
Branches are local manipulation tests; their native verdict is not the main verdict.
"""
import json
from pathlib import Path
import numpy as np


class SnapshotUnsupported(ValueError):
    """This scene has no validated live snapshot interface."""


def published_cloth_restore_enabled():
    """Use the validated published-state path only when live tensors are absent.

    Capture still requires the SDK's live publication flags, exact topology and
    finite state. Keep the earlier opt-out compatible for frozen deployments.
    """
    import os
    return os.environ.get('ROBOHARNESS_PUBLISHED_CLOTH_RESTORE',
        os.environ.get('ROBOHARNESS_EXPERIMENTAL_PUBLISHED_CLOTH_REBUILD', '1')) == '1'


# This is native component evidence, not a task-family compatibility claim.
# Keep one scope table for host admission and in-process mutation authority.
# Adding a scope requires original replay/RGB/proprio gates, isolated frontend
# generations, and exact native cleanup; the default opt-in remains unchanged.
BRANCH_REBUILD_SCOPES = frozenset({
    ('stack_bowls', 0, 0),
    # Three native generations/two rebuilds; 38-command held-bottle prefix.
    # analysis/physical-reuse-expansion-20261029/bottles-v2/supplemental-audit.json
    ('put_bottles_into_dustbin', 0, 0),
    # Same three-generation component, native rigid spheres; prefix7 steps.
    # analysis/physical-reuse-expansion-20261029/balls-v2/validation.json
    ('pour_balls_into_vase', 0, 0),
})


def branch_rebuild_supported(task, layout, eval_seed):
    return (task, layout, eval_seed) in BRANCH_REBUILD_SCOPES


def plain(x):
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {k:plain(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)):
        return [plain(v) for v in x]
    return x


def robots(env):
    unique=[]
    for robot in env.robot_manager.robot_key:
        if not any(robot is r for r in unique):
            unique.append(robot)
    return unique


def canonical_control(value):
    """Native MetaControl accepts scalar velocity or a per-joint vector.

    Startup and executed commands use different encodings of the same zero
    velocity. Normalize that cache without weakening physical state validation.
    """
    result = plain(value)
    for controls in result:
        for command in controls.values():
            if isinstance(command, dict) and 'position' in command:
                shape = np.asarray(command['position']).shape
                command['velocity'] = np.broadcast_to(
                    np.asarray(command.get('velocity', 0), dtype=float), shape).tolist()
    return result


class _LiveClothView:
    """Bind a supported live PhysX particle view, never a USD point fallback."""
    def __init__(self, physics_view):
        self._physics_view = physics_view

    def _get(self, name):
        value = getattr(self._physics_view, name)()
        value = value.reshape(self._physics_view.count, -1, 3)
        return value.clone() if hasattr(value, 'clone') else value.copy()

    def get_world_positions(self):
        return self._get('get_positions')

    def get_velocities(self):
        return self._get('get_velocities')

    def _set(self, setter, getter, values):
        import torch
        template = getattr(self._physics_view, getter)()
        indices = (torch.arange(self._physics_view.count, dtype=torch.int32, device=template.device)
                   if hasattr(template, 'device') else np.arange(self._physics_view.count, dtype=np.uint32))
        getattr(self._physics_view, setter)(values.reshape(template.shape), indices)

    def set_world_positions(self, values):
        self._set('set_positions', 'get_positions', values)

    def set_velocities(self, values):
        self._set('set_velocities', 'get_velocities', values)


def live_cloth_prim_view(env, body):
    view = body._cloth_prim_view
    if getattr(view, '_physics_view', None) is not None:
        return view
    # RoboDojo's garment wrapper can keep a CPU/USD-only ClothPrim even though
    # the simulation itself uses the GPU pipeline. Bind that existing live cloth;
    # reading/writing USD points would not establish live particle restoration.
    sim_view = getattr(env.sim.sim, 'physics_sim_view', None)
    if sim_view is None:
        raise SnapshotUnsupported('cloth live physics simulation view unavailable')
    cached = getattr(body, '_physical_branch_cloth_view', None)
    if cached is not None and cached[0] is sim_view:
        return cached[1]
    raw = sim_view.create_particle_cloth_view(body.mesh_prim_path)
    if raw is None or getattr(raw, '_backend', raw) is None:
        raise SnapshotUnsupported('cloth live particle access is unavailable on this physics backend; USD mesh writes are not live restoration')
    if raw.count != 1:
        raise ValueError('expected exactly one live cloth at ' + body.mesh_prim_path)
    view = _LiveClothView(raw)
    body._physical_branch_cloth_view = (sim_view, view)
    return view


def capture(env):
    scene=env.scene_manager
    fluid_state=None
    for attr in ('_fluid_objects',):
        if any(getattr(scene,attr,[])):
            from .physical_fluid_snapshot import capture as capture_fluid
            fluid_state=capture_fluid(env)
    if env.num_envs != 1:
        raise ValueError('snapshot needs exactly one environment')
    bodies={}
    dynamic={}
    for name,body in scene._rigid_and_dynamic_objects[0].items():
        missing = [method for method in ('get_world_pose', 'get_linear_velocity', 'get_angular_velocity',
                                        'set_world_pose', 'set_linear_velocity', 'set_angular_velocity')
                   if not callable(getattr(body, method, None))]
        if missing:
            from . import physical_dynamic_snapshot
            if physical_dynamic_snapshot.enabled(env, body):
                dynamic[name] = physical_dynamic_snapshot.capture(env, body)
                continue
            raise SnapshotUnsupported(
                f'{name} ({type(body).__name__}) has no complete live rigid state interface: '
                + ', '.join(missing) + '; use native replay instead of inventing velocities')
        pos,quat=body.get_world_pose()
        bodies[name]=dict(position=plain(pos),orientation=plain(quat),
            linear_velocity=plain(body.get_linear_velocity()),angular_velocity=plain(body.get_angular_velocity()))
    articulations = {}
    for name, body in getattr(scene, '_articulation_objects', [{}])[0].items():
        pos, quat = body.get_world_pose()
        action = body.get_applied_action()
        articulations[name] = dict(position=plain(pos), orientation=plain(quat),
            linear_velocity=plain(body.get_linear_velocity()), angular_velocity=plain(body.get_angular_velocity()),
            joint_positions=plain(body.get_joint_positions()), joint_velocities=plain(body.get_joint_velocities()),
            drive_targets={key: plain(getattr(action, key, None)) for key in
                           ('joint_positions', 'joint_velocities', 'joint_efforts', 'joint_indices')})
    cloth = {}
    for name, body in getattr(scene, '_garment_objects', [{}])[0].items():
        try:
            view = live_cloth_prim_view(env, body)
        except SnapshotUnsupported:
            if not published_cloth_restore_enabled():
                raise
            from .physical_cloth_snapshot import capture as capture_published_cloth
            cloth[name] = capture_published_cloth(env, body)
        else:
            cloth[name] = dict(positions=plain(view.get_world_positions()), velocities=plain(view.get_velocities()))
    robot_states=[]
    for robot in robots(env):
        data=robot.data
        robot_states.append(dict(root_state=plain(data.root_state_w),
            joint_pos=plain(data.joint_pos),joint_vel=plain(data.joint_vel),
            joint_pos_target=plain(data.joint_pos_target),joint_vel_target=plain(data.joint_vel_target)))
    value=dict(schema='physical-scene-branch-v2',task=env.task_name,bodies=bodies,robots=robot_states,articulations=articulations,cloth=cloth,
        prev_control=canonical_control(env.robot_manager.control_manager.prev_control))
    if fluid_state is not None:
        value.update(schema='physical-scene-branch-v3-fluid',fluid=fluid_state)
    if dynamic:
        value.update(schema='physical-scene-branch-v4-dynamic', dynamic=dynamic)
    return value


def restore(env,state):
    import torch
    state = dict(state, prev_control=canonical_control(state['prev_control']))
    current=capture(env)
    if state['schema']!=current['schema'] or state['task']!=current['task']:
        raise ValueError('snapshot task/schema mismatch')
    if set(state['bodies'])!=set(current['bodies']) or len(state['robots'])!=len(current['robots']):
        raise ValueError('snapshot topology mismatch')
    for group in ('articulations', 'cloth', 'fluid', 'dynamic'):
        if set(state.get(group, {})) != set(current.get(group, {})):
            raise ValueError('snapshot topology mismatch: ' + group)
    # Dynamic derived mesh topology differs before restore. Validate the
    # complete particle payload here and each mesh separately before writes.
    def without_derived(value):
        result=dict(value)
        if 'fluid' in result:
            result['fluid']={n:{k:v for k,v in d.items() if k!='isosurface'} for n,d in result['fluid'].items()}
        return result
    validate_shapes(without_derived(state), without_derived(current))
    if 'fluid' in state:
        from .physical_fluid_snapshot import validate_restore as validate_fluid_restore
        validate_fluid_restore(state['fluid'], current['fluid'])
    dynamic_payload = []
    if state.get('dynamic'):
        from .physical_dynamic_snapshot import prepare_restore, commit_restore
        for name, data in state['dynamic'].items():
            body = env.scene_manager._rigid_and_dynamic_objects[0][name]
            dynamic_payload.extend(prepare_restore(env, body, data))
    import os
    restore_clock = getattr(env.sim.sim, 'current_time', None)
    render_sync_count = 0
    cloth_reinstantiated = 0
    published_cloth = {name: data for name, data in state.get('cloth', {}).items()
                       if data.get('readback_mode') == 'native_published_cloth_reinstantiation'}
    if published_cloth:
        if not published_cloth_restore_enabled():
            raise SnapshotUnsupported('published cloth reconstruction is not enabled')
        from .physical_cloth_snapshot import restore as restore_published_cloth
        # Consume all reconstruction notifications before restoring the other
        # bodies, velocities and robot drive state below.
        cloth_reinstantiated = restore_published_cloth(env, published_cloth)
    # Fluid and supported published-cloth scenes publish rigid motion to USD,
    # whereas the SDK's live rigid
    # setters can update only PhysX. This scope passed native full-copy and
    # main/branch isolation checks; other scene families keep their old default.
    sync_default = '1' if state.get('fluid') or published_cloth else '0'
    if os.environ.get('ROBOHARNESS_RESTORE_RENDER_SYNC', sync_default) == '1':
        # Consume native USD change notifications BEFORE restoring velocities,
        # particles and drive targets. Publishing after physical restoration
        # can feed a USD teleport back into PhysX and invalidate that state.
        render_sync_count = synchronize_rigid_render_poses(env, state['bodies'])
        if render_sync_count:
            env.sim.sim.render()
    def like(values, template):
        if hasattr(template, 'detach'):
            return torch.as_tensor(values, device=template.device, dtype=template.dtype)
        return np.asarray(values, dtype=np.asarray(template).dtype)
    for name,data in state['bodies'].items():
        body=env.scene_manager._rigid_and_dynamic_objects[0][name]
        pos,quat=body.get_world_pose()
        body.set_world_pose(position=like(data['position'],pos),orientation=like(data['orientation'],quat))
        body.set_linear_velocity(like(data['linear_velocity'],body.get_linear_velocity()))
        body.set_angular_velocity(like(data['angular_velocity'],body.get_angular_velocity()))
    if dynamic_payload:
        commit_restore(dynamic_payload)
    for name, data in state.get('articulations', {}).items():
        from isaacsim.core.utils.types import ArticulationAction
        body = env.scene_manager._articulation_objects[0][name]
        pos, quat = body.get_world_pose()
        body.set_world_pose(position=like(data['position'], pos), orientation=like(data['orientation'], quat))
        body.set_linear_velocity(like(data['linear_velocity'], body.get_linear_velocity()))
        body.set_angular_velocity(like(data['angular_velocity'], body.get_angular_velocity()))
        body.set_joint_positions(like(data['joint_positions'], body.get_joint_positions()))
        body.set_joint_velocities(like(data['joint_velocities'], body.get_joint_velocities()))
        targets = {key: np.asarray(value) for key, value in data['drive_targets'].items() if value is not None}
        body.apply_action(ArticulationAction(**targets))
    for name, data in state.get('cloth', {}).items():
        if name in published_cloth:
            continue
        view = live_cloth_prim_view(env, env.scene_manager._garment_objects[0][name])
        view.set_world_positions(like(data['positions'], view.get_world_positions()))
        view.set_velocities(like(data['velocities'], view.get_velocities()))
    for robot,data in zip(robots(env),state['robots']):
        def tensor(key):
            return torch.tensor(data[key],device=robot.device,dtype=robot.data.joint_pos.dtype)
        robot.write_root_state_to_sim(tensor('root_state'))
        robot.write_joint_state_to_sim(tensor('joint_pos'),tensor('joint_vel'))
        robot.set_joint_position_target(tensor('joint_pos_target'))
        robot.set_joint_velocity_target(tensor('joint_vel_target'))
        robot.write_data_to_sim()
        robot.update(0)
    if 'fluid' in state:
        from .physical_fluid_snapshot import restore as restore_fluid
        restore_fluid(env,state['fluid'])
    env.robot_manager.control_manager.prev_control=state['prev_control']
    # Refresh articulation link transforms even when Fabric is disabled.
    view = getattr(env.sim.sim, "physics_sim_view", None)
    if view is not None:
        view.update_articulations_kinematic()
        # Tensor state writes do not publish link transforms to USD in non-Fabric
        # rendering. Flush transforms without advancing a physics timestep.
        from omni.physx import get_physx_interface
        get_physx_interface().update_transformations(False, True, True, False)
    env.sim.sim.render()
    if restore_clock is not None and env.sim.sim.current_time != restore_clock:
        raise RuntimeError('scene restoration advanced physics time')
    checked=capture(env)
    # Full copied arrays, including derived mesh, remain in the unchanged
    # original full-state error gate after restore/render.
    error = state_error(state, checked)
    import os
    approximate_report = None
    if os.environ.get('ROBOHARNESS_RESTORE_VALIDATION_PROTOCOL', 'legacy') == 'approximate-task-state-v1':
        from ..physical.system.approximate_task_state import compare, tolerances
        limits = tolerances(position_m=os.environ.get('ROBOHARNESS_RESTORE_POSITION_M', '.02'),
            orientation_deg=os.environ.get('ROBOHARNESS_RESTORE_ORIENTATION_DEG', '10'),
            gripper_m=os.environ.get('ROBOHARNESS_RESTORE_GRIPPER_M', '.005'))
        approximate_report = compare(state, checked, limits=limits)
        if not approximate_report['accepted']:
            raise RuntimeError('copied approximate task state verification failed: ' + str(approximate_report['failures']))
    elif error > 1e-4:
        raise RuntimeError(f'copied state verification failed ({error})')
    render_inputs_refreshed=0
    if cloth_reinstantiated:
        # Final scene writes/render can invalidate cloth render buffers. Rebind
        # identical owned mesh inputs here, after the complete physical restore.
        from .physical_cloth_snapshot import refresh_render_inputs
        render_inputs_refreshed=refresh_render_inputs(env,published_cloth)
    return {'restored':True, **({'approximate_task_state':approximate_report} if approximate_report is not None else {}), 'max_state_error':error, 'body_count':len(state['bodies']),
            'articulation_count':len(state.get('articulations', {})), 'cloth_count':len(state.get('cloth', {})),
            'contact_cache_restored':False, 'rigid_render_poses_synchronized':render_sync_count,
            **({'cloth_reinstantiated':cloth_reinstantiated,
                'cloth_render_inputs_refreshed':render_inputs_refreshed} if cloth_reinstantiated else {})}


def synchronize_rigid_render_poses(env, targets=None):
    live = [(name, body, getattr(body, '_rigid_prim_view', None))
            for name, body in env.scene_manager._rigid_and_dynamic_objects[0].items()
            if getattr(getattr(body, '_rigid_prim_view', None), '_physics_view', None) is not None]
    if not live:
        return 0
    from pxr import UsdGeom
    from isaacsim.core.prims.impl.xform_prim import XFormPrim
    cache = UsdGeom.XformCache()
    count = 0
    for name, body, view in live:
        prim = env.scene_manager.stage.GetPrimAtPath(body.prim_path)
        if not prim:
            raise RuntimeError('rigid render prim missing after restore: '+name)
        world = cache.GetLocalToWorldTransform(prim)
        rendered_q = world.ExtractRotationQuat().GetNormalized()
        rendered_q = np.asarray([rendered_q.GetReal(), *rendered_q.GetImaginary()])
        position, orientation = body.get_world_pose()
        if targets is not None:
            def like(value, template):
                if hasattr(template, 'new_tensor'):
                    return template.new_tensor(value)
                return np.asarray(value, dtype=np.asarray(template).dtype)
            position = like(targets[name]['position'], position)
            orientation = like(targets[name]['orientation'], orientation)
        p, q = np.asarray(plain(position)), np.asarray(plain(orientation))
        position_error = np.max(np.abs(np.asarray(world.ExtractTranslation())-p))
        orientation_error = min(np.max(np.abs(rendered_q-q)), np.max(np.abs(rendered_q+q)))
        if max(position_error, orientation_error) <= 1e-6:
            continue
        # Use the SDK's xform conversion while preserving the authored scale.
        # The caller flushes this USD publication before the complete physics
        # restoration; Fabric-only writes are overwritten by the USD delegate.
        XFormPrim.set_world_poses(view, positions=position.reshape(1,3),
                                orientations=orientation.reshape(1,4), usd=True)
        count += 1
    return count


def validate_shapes(saved, actual, path='state'):
    """Reject nonfinite, missing or different topology before writing ANY state."""
    if isinstance(saved, dict):
        if not isinstance(actual, dict) or saved.keys() != actual.keys():
            raise ValueError('snapshot topology mismatch: ' + path)
        for key in saved:
            validate_shapes(saved[key], actual[key], path + '.' + key)
    elif isinstance(saved, list) and saved and isinstance(saved[0], dict):
        if len(saved) != len(actual):
            raise ValueError('snapshot topology mismatch: ' + path)
        for i,(a,b) in enumerate(zip(saved,actual)):
            validate_shapes(a,b,path+str(i))
    elif saved is None or isinstance(saved, str):
        if actual != saved:
            raise ValueError('snapshot metadata mismatch: ' + path)
    else:
        a,b = np.asarray(saved, dtype=float), np.asarray(actual, dtype=float)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('snapshot invalid values/shape: ' + path)


def state_error(saved, actual):
    validate_shapes(saved, actual)
    if isinstance(saved, dict):
        return max((state_error(saved[k],actual[k]) for k in saved), default=0.)
    if isinstance(saved, list) and saved and isinstance(saved[0], dict):
        return max((state_error(a,b) for a,b in zip(saved,actual)), default=0.)
    if saved is None or isinstance(saved,str):
        return 0.
    a,b=np.asarray(saved,dtype=float),np.asarray(actual,dtype=float)
    return float(np.max(np.abs(a-b))) if a.size else 0.



def control(env,action):
    """Called by the simulator process; payload stays in a private shared file."""
    path=Path(action['path'])
    try:
        if action['pyrualean']=='branch_reset':
            import os, time
            if os.environ.get('ROBOHARNESS_WARMRESET_BRANCH') != '1':
                raise ValueError('native reset is restricted to an independent branch-only process')
            spec=json.loads(path.read_text())
            if env.num_envs != 1 or spec['task'] != env.task_name or int(spec['eval_seed']) != int(env.eval_seed):
                raise ValueError('branch reset requires identical task/layout pool seed and one environment')
            layout=int(spec['layout'])
            if list(env.current_env_seed_map.values()) != [layout]:
                raise ValueError('branch reset must preserve current frozen layout identity')
            if getattr(env, '_warmreset_layout', layout) != layout:
                raise ValueError('branch reset cannot change frozen layout')
            if not branch_rebuild_supported(env.task_name, layout, int(env.eval_seed)):
                raise SnapshotUnsupported('hard rebuild has no native validation for this task/layout/seed')
            if spec.get('method') != 'hard_rebuild':
                raise SnapshotUnsupported('only guarded hard rebuild is supported')
            if not action.get('request_id') or action.get('generation') != getattr(env, '_branch_rebuild_count', 0) + 1:
                raise ValueError('stale or missing reset request/generation')
            if spec.get('native_step_limit') != env.step_lim:
                raise ValueError('frozen native step limit mismatch')
            env._warmreset_layout=layout
            if spec.get('method') == 'hard_rebuild' and getattr(env, '_branch_rebuild_count', 0) >= 2:
                raise SnapshotUnsupported('two validated hard rebuilds exhausted; retire this process and use a fresh child')
            before=time.monotonic()
            old_sim_id=id(getattr(env,'sim',None))
            old_app_id=id(env.app)
            old_pid=os.getpid()
            if spec.get('method') == 'hard_rebuild':
                env._branch_rebuild_count = getattr(env, '_branch_rebuild_count', 0) + 1
                # Isolated branch only: destroy simulation/scene/capture objects,
                # then reconstruct EvalEnv in the SAME native PID and app.
                from copy import deepcopy
                import sys, gc
                config = deepcopy(env._branch_constructor_config)
                app = env.app
                old_transport = env.model_client
                module = sys.modules[type(env).__module__]
                transport_factory = module.WsModelClient
                env._branch_hard_rebuild_teardown = True
                try:
                    env.close()
                finally:
                    env._branch_hard_rebuild_teardown = False
                gc.collect()
                module.WsModelClient = lambda **kwargs: old_transport
                try:
                    type(env).__init__(env, config, app)
                finally:
                    module.WsModelClient = transport_factory
                if env.model_client is not old_transport:
                    raise RuntimeError('hard rebuild replaced branch transport')
            elif spec.get('method', 'soft_reset') != 'soft_reset':
                raise ValueError('unknown isolated reset method')
            env.reset(seed=[layout])
            # Native run_eval registers predicates after reset. Nested branch
            # reset must repeat this phase or an empty reward list means success.
            env.run_reward()
            if hasattr(env, 'get_score'):
                env.get_score()
            after=time.monotonic()
            if env.take_action_cnt != [0] or env.end_flag != [False] or env.success != [True]:
                raise RuntimeError('native reset did not clear episode control/termination counters')
            return dict(ok=True,operation='branch_reset',method=spec.get('method','soft_reset'),
                        request_id=action.get('request_id'), generation=action.get('generation'),
                        reset_s=after-before,layout=layout,eval_seed=int(env.eval_seed),
                        action_counts=list(env.take_action_cnt),success=list(env.success),
                        end_flags=list(env.end_flag),queue_lengths=[q.control_seq.qsize() for q in env.robot_manager.control_manager.control_queue],
                        pid=os.getpid(),old_pid=old_pid,old_app_id=old_app_id,old_sim_id=old_sim_id,new_sim_id=id(getattr(env,'sim',None)),
                        app_id=id(env.app) if hasattr(env,'app') else None,
                        capture_views=len(env.capture_manager.tiled_cameras),
                        render_products=len(env.capture_manager.tiled_render_products))
        if action['pyrualean']=='refresh':
            from env.camera_manager.capture.render_sync import wait_for_latest_cameras
            import os
            has_fluid = any(getattr(env.scene_manager, '_fluid_objects', []))
            groups=getattr(env.scene_manager,'_garment_objects',[])
            garments=groups[0] if groups else {}
            refresh_cloth = bool(garments) and published_cloth_restore_enabled()
            # Both sides use the same fixed fence, never render-until-accepted.
            # These calls do not advance physics, actions or task progress.
            minimum = int(os.environ.get('ROBOHARNESS_PHYSICAL_REFRESH_RENDER_PASSES',
                                         '8' if has_fluid or refresh_cloth else '2'))
            if not 2 <= minimum <= 16:
                raise ValueError('physical refresh render passes must be between2 and16')
            sim=env.sim.sim
            before=float(sim.current_time)
            cloth_inputs=0
            if refresh_cloth:
                # Use the same fixed publication on source AND branch,
                # each from its own unchanged mesh. Never inspect whether
                # an image comparison passed before doing this refresh.
                from .physical_cloth_snapshot import refresh_render_inputs
                cloth_inputs=refresh_render_inputs(env,
                    {name:dict(mesh_path=body.mesh_prim_path)for name,body in garments.items()})
            passes=wait_for_latest_cameras(sim,min_passes=minimum)
            after=float(sim.current_time)
            if after != before:
                raise RuntimeError('observation refresh advanced physics')
            return dict(ok=True,operation='refresh',render_passes=passes,physics_time_unchanged=True,
                        scene_copy_preferred=has_fluid,
                        **({'cloth_render_inputs_refreshed':cloth_inputs}if cloth_inputs else {}))
        if action['pyrualean']=='snapshot':
            state=capture(env)
            import os
            if os.environ.get('ROBOHARNESS_PRIVATE_NATIVE_DIAGNOSTICS') == '1':
                from .native_private_diagnostics import write_private
                write_private(env,path.with_suffix('.criteria.private.json'))
            if os.environ.get('ROBOHARNESS_WARMRESET_BRANCH') == '1':
                records = sum([env.scene_manager.layout_manager.get_layout_records(0, kind) for kind in ('Rigid', 'Dynamic')], [])
                labels = {record['inst_name']: record.get('label', record['inst_name']) for record in records}
                # Private audit identifies regenerated bodies by frozen semantic label.
                # This changes no simulator pose, joint, velocity, or drive target.
                state['bodies'] = {labels.get(name, name): value for name, value in state['bodies'].items()}
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(state))
            path.chmod(0o600)
            _render_audit(env, path, 'snapshot')
            return dict(ok=True,operation='snapshot',body_count=len(state['bodies']),
                        complete_fluid_state=bool(state.get('fluid')))
        result = restore(env,json.loads(path.read_text()))
        _render_audit(env, path, 'restore')
        return dict(ok=True,operation='restore',**result)
    except Exception as exc:
        if action.get('pyrualean') in ('restore', 'snapshot'):
            _render_audit(env, path, 'failed_'+action['pyrualean'])
        if action.get('pyrualean') == 'branch_reset':
            import traceback
            path.with_suffix('.native-error.private.json').write_text(json.dumps(dict(error=repr(exc),traceback=traceback.format_exc())))
        return dict(ok=False,error=f'{type(exc).__name__}: {exc}',unsupported=isinstance(exc, SnapshotUnsupported))


def _render_audit(env, path, operation):
    import os
    if os.environ.get('ROBOHARNESS_PRIVATE_RENDER_AUDIT') != '1':
        return
    try:
        from .physical_render_audit import write
        write(env, path, operation)
    except Exception:
        # Optional diagnostics cannot alter a valid native control outcome.
        pass
