"""Strict native published-particle checkpoint, never model-visible.

Eligibility is strict. USD authored points alone are NOT evidence of live state;
use is gated on PhysX publishing, non-smoothed coordinates,
Immediate consistency is validated; contact caches and future trajectories are not cloned.
"""
import numpy as np
from .physical_snapshot import SnapshotUnsupported, validate_shapes

PUBLICATION_FLAGS=('/physics/updateToUsd','/physics/updateParticlesToUsd','/physics/updateVelocitiesToUsd')


def _enabled(value):
    if isinstance(value,str):return value.lower() in ('true','1','yes','on')
    return value is True or value == 1


def require_mode(flags,smoothing_enabled):
    if not all(_enabled(flags.get(k)) for k in PUBLICATION_FLAGS):
        raise SnapshotUnsupported('fluid checkpoint requires native position and velocity publication')
    if smoothing_enabled:
        raise SnapshotUnsupported('smoothed render points are not a fluid checkpoint')
    return 'native_published_unsmoothed_readback'


def finite_vectors(value):
    result=np.asarray(value,dtype=np.float32)
    if result.ndim!=2 or result.shape[1]!=3 or not result.shape[0] or not np.isfinite(result).all():
        raise ValueError('fluid checkpoint requires finite nonempty Nx3 vectors')
    return result


def capture(env):
    try:
        import carb.settings
        from pxr import PhysxSchema,UsdGeom
    except ImportError as exc:
        raise SnapshotUnsupported('fluid particle native publication interface is unavailable') from exc
    settings=carb.settings.get_settings();flags={k:settings.get(k) for k in PUBLICATION_FLAGS}
    out={}
    for name,obj in env.scene_manager._fluid_objects[0].items():
        if not hasattr(obj, 'point_instancer') or not hasattr(obj, 'particle_system'):
            raise SnapshotUnsupported('fluid particle PointInstancer binding is unavailable')
        instancer=obj.point_instancer;prim=instancer.GetPrim()
        system=obj.particle_system.GetPrim()
        smoothing=(system.HasAPI(PhysxSchema.PhysxParticleSmoothingAPI) and
                   bool(PhysxSchema.PhysxParticleSmoothingAPI(system).GetParticleSmoothingEnabledAttr().Get()))
        mode=require_mode(flags,smoothing)
        positions=finite_vectors(instancer.GetPositionsAttr().Get())
        velocities=finite_vectors(instancer.GetVelocitiesAttr().Get())
        if positions.shape!=velocities.shape:raise ValueError('fluid particle position/velocity topology differs')
        frame=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim),dtype=float)
        if frame.shape!=(4,4) or not np.isfinite(frame).all():raise ValueError('invalid fluid coordinate frame')
        out[name]=dict(positions=positions.tolist(),velocities=velocities.tolist(),frame=frame.tolist(),
                      prim_path=str(prim.GetPath()),readback_mode=mode)
    from .physical_fluid_isosurface_snapshot import capture_mesh
    for name,obj in env.scene_manager._fluid_objects[0].items():
        out[name]['isosurface']=capture_mesh(env.scene_manager.stage,str(obj.particle_system.GetPrim().GetPath())+'/Isosurface')
    return out


def validate_restore(saved,current):
    from .physical_fluid_isosurface_snapshot import validate_pair
    if set(saved)!=set(current):raise ValueError('fluid checkpoint groups differ')
    for name in saved:
        validate_pair(saved[name]['isosurface'],current[name]['isosurface'])
    validate_shapes({n:{k:v for k,v in d.items() if k!='isosurface'} for n,d in saved.items()},
                    {n:{k:v for k,v in d.items() if k!='isosurface'} for n,d in current.items()})
    for name,data in saved.items():
        finite_vectors(data['positions']);finite_vectors(data['velocities'])
        if data['prim_path']!=current[name]['prim_path'] or data['readback_mode']!=current[name]['readback_mode']:
            raise ValueError('fluid checkpoint binding mismatch')
        if not np.array_equal(np.asarray(data['frame']),np.asarray(current[name]['frame'])):
            raise SnapshotUnsupported('fluid checkpoint coordinate frames differ; no implicit transform conversion')


def restore(env,saved):
    from pxr import Sdf,Usd,Vt
    current=capture(env);validate_restore(saved,current)
    from .physical_fluid_isosurface_snapshot import prepare_mesh,commit
    mesh_payload=[prepare_mesh(env.scene_manager.stage,data['isosurface']) for data in saved.values()]
    payload=[]
    for name,data in saved.items():
        instancer=env.scene_manager._fluid_objects[0][name].point_instancer
        payload.append((instancer.GetPositionsAttr(),instancer.GetVelocitiesAttr(),
                        Vt.Vec3fArray.FromNumpy(finite_vectors(data['positions'])),
                        Vt.Vec3fArray.FromNumpy(finite_vectors(data['velocities']))))
    # Restore all captured fluid kinematics together. Never write simulationPoints,
    # a documented read-only output, and never advance physics to fake an ACK.
    with Usd.EditContext(env.scene_manager.stage,env.scene_manager.stage.GetRootLayer()):
        with Sdf.ChangeBlock():
            for positions_attr,velocities_attr,positions,velocities in payload:
                positions_attr.Set(positions);velocities_attr.Set(velocities)
    commit(env.scene_manager.stage,mesh_payload)
