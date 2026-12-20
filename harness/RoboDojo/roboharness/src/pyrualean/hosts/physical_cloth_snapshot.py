"""Validated native-published cloth reconstruction; never model-visible.

Immediate USD equality alone is insufficient. Restore the independent cloth
with its original rest/spring state, then publish render inputs after the whole
scene has been restored.
The outer full-state/RGB gates and a native first-step test remain mandatory.
"""
import numpy as np
from .physical_snapshot import SnapshotUnsupported
from .physical_fluid_snapshot import PUBLICATION_FLAGS, _enabled, finite_vectors


def capture(env, body):
    import carb.settings
    from pxr import PhysxSchema, UsdGeom
    settings = carb.settings.get_settings()
    if not all(_enabled(settings.get(name)) for name in PUBLICATION_FLAGS):
        raise SnapshotUnsupported('cloth checkpoint requires native position and velocity publication')
    stage = env.scene_manager.stage
    system = stage.GetPrimAtPath(body.particle_system_path)
    if (system.HasAPI(PhysxSchema.PhysxParticleSmoothingAPI)
            and bool(PhysxSchema.PhysxParticleSmoothingAPI(system).GetParticleSmoothingEnabledAttr().Get())):
        raise SnapshotUnsupported('smoothed render points are not a cloth checkpoint')
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(body.mesh_prim_path))
    points = finite_vectors(mesh.GetPointsAttr().Get())
    velocities = finite_vectors(mesh.GetVelocitiesAttr().Get())
    if points.shape != velocities.shape:
        raise SnapshotUnsupported('cloth position/velocity topology differs')
    parameters = {}
    for attr in mesh.GetPrim().GetAttributes():
        name = attr.GetName()
        if (not name.startswith(('physxParticle:', 'physxAutoParticleCloth:'))
                or name == 'physxParticle:clothDataInputCrc'):
            continue  # Derived cooking CRC is not a solver parameter.
        value = attr.Get()
        parameters[name] = None if value is None else np.asarray(value).tolist()
    rest = finite_vectors(parameters.get('physxParticle:restPoints'))
    if rest.shape != points.shape:
        raise SnapshotUnsupported('cloth original rest geometry is unavailable')
    for name in ('springIndices', 'springStiffnesses', 'springDampings', 'springRestLengths'):
        value = parameters.get('physxParticle:'+name)
        if value is None or not np.asarray(value).size:
            raise SnapshotUnsupported('cloth cooked constraints are unavailable: '+name)
    return dict(positions=[points.tolist()], velocities=[velocities.tolist()],
                readback_mode='native_published_cloth_reinstantiation',
                mesh_path=body.mesh_prim_path,
                frame=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())).tolist(),
                parameters=parameters)


def validate(saved, current):
    from .physical_snapshot import validate_shapes
    validate_shapes(saved, current)
    if saved['mesh_path'] != current['mesh_path']:
        raise SnapshotUnsupported('cloth mesh binding differs')
    target_frame, current_frame = np.asarray(saved['frame']), np.asarray(current['frame'])
    # SDK world->local pose conversion introduces float32 roundoff even when
    # the same pose is written twice. This is below the original1e-4 full-state
    # gate and does not permit a different cloth scale/rotation.
    if (not np.allclose(target_frame[:3], current_frame[:3], rtol=0, atol=1e-7)
            or target_frame[3,3] != current_frame[3,3]):
        raise SnapshotUnsupported('cloth rotation or scale differs; no implicit conversion')
    if saved['parameters'] != current['parameters']:
        raise SnapshotUnsupported('cloth rest, spring or material parameters differ')
    finite_vectors(saved['positions'][0]); finite_vectors(saved['velocities'][0])


def restore(env, saved):
    import os
    from pxr import Usd, UsdGeom, Vt
    from omni.physx import get_physx_simulation_interface
    native=get_physx_simulation_interface()
    bodies=env.scene_manager._garment_objects[0]
    pending=[]
    for name,state in saved.items():
        validate(state,capture(env,bodies[name]))
        mesh=UsdGeom.Mesh(env.scene_manager.stage.GetPrimAtPath(state['mesh_path']))
        if not mesh.GetPrim().IsActive():
            raise SnapshotUnsupported('cloth mesh is not active before reconstruction')
        pending.append((mesh,state,bodies[name]))
    finish_trace=lambda:None
    if os.environ.get('ROBOHARNESS_PRIVATE_RENDER_AUDIT')=='1':
        from .physical_render_audit import begin_cloth_trace
        finish_trace=begin_cloth_trace(env,'activation_then_scene_render_publication')
    failure=None
    try:
        for mesh,_,_ in pending:mesh.GetPrim().SetActive(False)
        native.flush_changes()
        env.sim.sim.render()
        with Usd.EditContext(env.scene_manager.stage,env.scene_manager.stage.GetRootLayer()):
            for mesh,state,body in pending:
                from isaacsim.core.prims.impl.xform_prim import XFormPrim
                point=np.asarray(state['frame'])[3,:3]
                template=body.get_world_pose()[0]
                position=(template.new_tensor(point)if hasattr(template,'new_tensor')
                          else np.asarray(point,dtype=np.asarray(template).dtype))
                XFormPrim.set_world_poses(body._cloth_prim_view,positions=position.reshape(1,3),usd=True)
                mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(finite_vectors(state['positions'][0])))
                mesh.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(finite_vectors(state['velocities'][0])))
    except BaseException as exc:
        failure=exc
        raise
    finally:
        errors=[]
        for mesh,_,_ in pending:
            try:mesh.GetPrim().SetActive(True)
            except Exception as exc:errors.append(str(exc))
        try:native.flush_changes()
        except Exception as exc:errors.append(str(exc))
        try:env.sim.sim.render()
        except Exception as exc:errors.append(str(exc))
        finish_trace()
        if errors:
            message='cloth reactivation errors: '+'; '.join(errors)
            if failure is not None:failure.add_note(message)
            else:raise RuntimeError(message)
    return len(pending)


def refresh_render_inputs(env, saved, *, republish=True):
    """Materialize exact renderer inputs after ALL physical state writes.

    This operation never estimates geometry, changes topology/UV values,
    touches task progress or simulates. The outer original gates still apply.
    """
    import usdrt
    from pxr import UsdUtils
    stage=env.scene_manager.stage
    rtstage=usdrt.Usd.Stage.Attach(UsdUtils.StageCache.Get().GetId(stage).ToLongInt())
    count=0
    for state in saved.values():
        prim=rtstage.GetPrimAtPath(state['mesh_path'])
        if not prim:raise SnapshotUnsupported('cloth native render binding is unavailable')
        for name in ('faceVertexCounts','faceVertexIndices','primvars:st'):
            attr=prim.GetAttribute(name)
            if not attr or not attr.IsValid():continue
            value=attr.Get()
            if value is None:continue
            materialized=np.array(value,copy=True)
            if republish and not attr.Set(type(value)(materialized)):
                raise RuntimeError('cloth render input publication failed: '+name)
            count+=1
    return count
