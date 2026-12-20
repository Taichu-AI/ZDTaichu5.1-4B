"""Private robot-only replay evidence; never returned through model tool results."""
import json
import os
import uuid
from pathlib import Path

import numpy as np

from ...hosts.physical_snapshot import plain, state_error

DIAGNOSTICS_ENV = 'ROBOHARNESS_PHYSICAL_REPLAY_DIAGNOSTICS_DIR'


def differences(expected, actual):
    """Retain the gate's raw component metric and separately label physical units."""
    error = state_error(expected, actual)  # identical topology/nonfinite checks
    fields = {}
    for key in expected:
        a, b = np.asarray(expected[key], float), np.asarray(actual[key], float)
        delta = np.abs(a-b)
        row = dict(expected=a.tolist(), actual=b.tolist(), absolute_difference=delta.tolist(),
                   max_absolute_error=float(delta.max()) if delta.size else 0.)
        if key.endswith('_ee_pose'):
            row['units'] = ['m']*3 + ['dimensionless']*4
            row['position_distance_m'] = float(np.linalg.norm(a[:3]-b[:3]))
            qa, qb = a[3:], b[3:]
            norm = float(np.linalg.norm(qa)*np.linalg.norm(qb))
            row['quaternion_sign_invariant_angle_rad'] = (
                float(2*np.arccos(np.clip(abs(float(qa @ qb))/norm, 0, 1))) if norm else None)
        else:
            row['units'] = ['normalized_command_intent' if key.endswith('_ee_joint_state') else 'rad']*a.size
        fields[key] = row
    return dict(raw_gate_max_error=error, fields=fields)


class Trace:
    def __init__(self, role):
        self.path = None
        directory = os.environ.get(DIAGNOSTICS_ENV)
        if directory:
            root = Path(directory)
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.path = root / (role+'-'+uuid.uuid4().hex+'.private.jsonl')

    def write(self, **record):
        if self.path is None:
            return
        with os.fdopen(os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), 'a') as stream:
            stream.write(json.dumps(plain(record), allow_nan=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())


def capture_native_robot(env):
    """Read native robot/cache/time only, without render/update/physics writes.

    This deliberately works for fluid scenes: it never accesses scene objects
    or attempts to serialize an incomplete fluid snapshot. A coordinated native
    private hook must call it; it is not a public tool or snapshot capability.
    """
    manager = env.robot_manager
    sim = env.sim.sim
    result = dict(sim_time_s=float(sim.current_time),
                  sim_step_index=getattr(sim, 'current_time_step_index', None),
                  take_action_count=plain(getattr(env, 'take_action_cnt', None)),
                  episode_step=plain(getattr(env, 'episode_step', None)),
                  prev_control=plain(manager.control_manager.prev_control), robots={})
    for robot in manager.robot_list:
        if getattr(robot, 'type', None) != 'target':
            continue
        key = manager.robot_key[manager.robot_list.index(robot)]
        data = key.data
        state = dict(joint_names=list(key.joint_names),
                     joint_pos=plain(data.joint_pos), joint_vel=plain(data.joint_vel),
                     joint_pos_target=plain(data.joint_pos_target),
                     joint_vel_target=plain(data.joint_vel_target),
                     gripper_joint_indices=plain(robot.gripper_joint_indices),
                     gripper_scale=[float(v) for v in robot.gripper_scale],
                     gripper_move=dict(sign=int(robot.gripper_move['sign']),
                                       mimic=[str(v) if index == 0 else float(v)
                                              for index,v in enumerate(robot.gripper_move.get('mimic', []))]))
        if os.environ.get('ROBOHARNESS_PHYSICAL_NATIVE_BACKEND_TRACE') == '1':
            state['backend'] = capture_backend_robot_view(key.root_physx_view)
        result['robots'][robot.arm_name] = state
    return plain(result)


NATIVE_DIAGNOSTICS_ENV = 'ROBOHARNESS_PHYSICAL_NATIVE_ROBOT_TRACE_DIR'


def install_native_diagnostics(env):
    """Opt-in read-only wrappers: preserve original call count, values and return."""
    pending_reset_finish = getattr(env, '_physical_private_reset_finish', None)
    if pending_reset_finish is not None:
        pending_reset_finish()
        delattr(env, '_physical_private_reset_finish')
    directory = os.environ.get(NATIVE_DIAGNOSTICS_ENV)
    if not directory:
        return lambda: None
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    trace = Trace('native')
    trace.path = root / ('native-'+uuid.uuid4().hex+'.private.jsonl')
    sequence = env.process_control_info
    control = env.robot_manager.control_robot
    counter = [0]
    rigid_view = None
    if os.environ.get('ROBOHARNESS_PHYSICAL_PRIVATE_RIGID_TRACE') == '1':
        # Infrastructure-only native reads, never added to model observations.
        if env.num_envs != 1:
            raise ValueError('private rigid trace requires one environment')
        rigid_paths = enabled_rigid_body_paths(env.scene_manager.stage, '/World/envs/env_0/rigid')
        if not rigid_paths:
            raise ValueError('private rigid trace found no enabled RigidBodyAPI prims')
        rigid_view = env.sim.sim.physics_sim_view.create_rigid_body_view(rigid_paths)
        if getattr(rigid_view, '_backend', True) is None or rigid_view.count <= 0:
            raise ValueError('private rigid trace matched no native bodies')

    def private_state():
        state = capture_native_robot(env)
        if rigid_view is not None:
            state['private_rigid_backend'] = capture_rigid_backend_view(rigid_view)
        return state

    def metadata():
        return dict(native_step=plain(env.take_action_cnt),
                    collect_interval=int(env.obs_manager.collect_interval), dt_s=float(env.dt))

    def expanded(*args, **kwargs):
        result = sequence(*args, **kwargs)
        trace.write(kind='expanded', **metadata(), controls=plain(result))
        return result

    def applied(*args, **kwargs):
        counter[0] += 1
        before = private_state()
        result = control(*args, **kwargs)
        trace.write(kind='substep_control', substep_ordinal=counter[0], **metadata(),
                    before=before, after=private_state())
        return result

    env.process_control_info = expanded
    env.robot_manager.control_robot = applied

    def observed():
        trace.write(kind='observation', **metadata(), state=private_state())
    return observed


def capture_backend_robot_view(view):
    """Native backend robot reads only; no setters, new views or scene access."""
    methods = {
        'joint_pos': 'get_dof_positions',
        'joint_vel': 'get_dof_velocities',
        'joint_pos_target': 'get_dof_position_targets',
        'joint_vel_target': 'get_dof_velocity_targets',
        'actuation_force': 'get_dof_actuation_forces',
        'projected_joint_force': 'get_dof_projected_joint_forces',
    }
    result = {}
    for key,name in methods.items():
        try:
            result[key] = plain(getattr(view, name)())
        except Exception as exc:
            if key not in ('actuation_force', 'projected_joint_force'):
                raise
            # Force telemetry can be unsupported without enabling a sensor.
            # Preserve the raw diagnostic error; never change sensor/physics config.
            result[key] = dict(unavailable=True, error=type(exc).__name__+': '+str(exc))
    return result


def capture_rigid_backend_view(view):
    """Private native dynamic-body evidence; never a model observation/snapshot."""
    return dict(prim_paths=list(view.prim_paths), transforms_xyz_xyzw=plain(view.get_transforms()),
                velocities_linear_angular=plain(view.get_velocities()))


def enabled_rigid_body_paths(stage, root_path):
    """Read composed physics metadata; category Xforms are not physics actors."""
    from pxr import Usd, UsdPhysics
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        raise ValueError('private rigid metadata root is missing')
    return sorted(str(prim.GetPath()) for prim in Usd.PrimRange(root)
                  if prim.HasAPI(UsdPhysics.RigidBodyAPI)
                  and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get())


def capture_published_fluid_object(obj):
    """Separate rendered points from PhysX read-only simulationPoints readback."""
    import hashlib
    from pxr import PhysxSchema
    def fingerprint(value):
        if value is None:return dict(unavailable=True,reason='USD attribute has no value')
        array=np.asarray(value,dtype=np.float32)
        finite=bool(np.isfinite(array).all())
        return dict(shape=list(array.shape),sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                    max_absolute_component=float(np.max(np.abs(array))) if array.size and finite else None,
                    nonzero_components=int(np.count_nonzero(array)) if finite else None)
    instancer=obj.point_instancer
    return dict(initial_grid=fingerprint(obj.init_particle_positions),
                initial_velocity=fingerprint(obj.init_particle_velocities),
                published_positions=fingerprint(instancer.GetPositionsAttr().Get()),
                published_velocities=fingerprint(instancer.GetVelocitiesAttr().Get()),
                simulation_points=fingerprint(PhysxSchema.PhysxParticleSetAPI(instancer.GetPrim()).GetSimulationPointsAttr().Get()))


def published_fluid_fingerprints(env):
    """Readbacks are explicitly labeled; no particle-state restore is claimed."""
    import carb.settings
    result={name:capture_published_fluid_object(obj) for name,obj in env.scene_manager._fluid_objects[0].items()}
    settings=carb.settings.get_settings()
    return dict(sets=result,publication_settings={name:settings.get(name) for name in ['/physics/updateToUsd','/physics/updateParticlesToUsd','/physics/updateVelocitiesToUsd']})


def begin_private_reset_trace(env):
    """Read-only reset/settle step wrapper; caller must finish in finally."""
    directory=os.environ.get('ROBOHARNESS_PHYSICAL_PRIVATE_RESET_TRACE')
    if not directory:return lambda:None
    root=Path(directory);root.mkdir(parents=True,exist_ok=True,mode=0o700)
    trace=Trace('reset');trace.path=root/('reset-'+uuid.uuid4().hex+'.private.jsonl')
    original=env.sim.sim_step;counter=[0];view=[None]
    def state():
        try:
            value=capture_native_robot(env)
        except Exception as exc:
            value=dict(robot_sampling_unavailable=type(exc).__name__+': '+str(exc),
                       sim_time_s=float(env.sim.sim.current_time),
                       sim_step_index=env.sim.sim.current_time_step_index)
        try:
            if view[0] is None:
                paths=enabled_rigid_body_paths(env.scene_manager.stage,'/World/envs/env_0/rigid')
                candidate=env.sim.sim.physics_sim_view.create_rigid_body_view(paths)
                if getattr(candidate,'_backend',True) is None or candidate.count<=0:
                    raise ValueError('enabled rigid metadata has no native view yet')
                view[0]=candidate
            value['private_rigid_backend']=capture_rigid_backend_view(view[0])
        except Exception as exc:
            value['rigid_sampling_unavailable']=type(exc).__name__+': '+str(exc)
        try:
            value['published_fluid']=published_fluid_fingerprints(env)
        except Exception as exc:
            value['published_fluid_unavailable']=type(exc).__name__+': '+str(exc)
        return value
    trace.write(kind='reset_begin',state=state())
    def sampled(*args,**kwargs):
        counter[0]+=1
        before=state();result=original(*args,**kwargs)
        trace.write(kind='reset_step',ordinal=counter[0],before=before,after=state())
        return result
    env.sim.sim_step=sampled
    def restore():
        env.sim.sim_step=original
        trace.write(kind='reset_end',steps=counter[0],state=state())
    if os.environ.get('ROBOHARNESS_PHYSICAL_PRIVATE_RESET_FULL') == '1':
        def finish():
            import sys
            if sys.exc_info()[0] is not None:
                restore()
                return
            trace.write(kind='task_reset_end',steps=counter[0],state=state())
            env._physical_private_reset_finish=restore
        return finish
    return restore


def reset_fluid_pose_with_diagnostics(obj, original_reset):
    """Isolated reset-semantic experiment; never an endpoint state correction."""
    directory=os.environ.get('ROBOHARNESS_PHYSICAL_PRIVATE_RESET_TRACE')
    enabled=os.environ.get('ROBOHARNESS_PRIVATE_ZERO_FLUID_RESET_VELOCITY')=='1'
    before=capture_published_fluid_object(obj) if directory else None
    result=original_reset()
    if enabled:
        from pxr import Vt
        obj.point_instancer.GetVelocitiesAttr().Set(Vt.Vec3fArray(obj.init_particle_velocities))
    if directory:
        trace=Trace('fluid-reset')
        root=Path(directory);root.mkdir(parents=True,exist_ok=True,mode=0o700)
        trace.path=root/('fluid-reset-'+uuid.uuid4().hex+'.private.jsonl')
        trace.write(kind='fluid_apply_saved_pose',velocity_reset_enabled=enabled,
                    before=before,after=capture_published_fluid_object(obj))
    return result
