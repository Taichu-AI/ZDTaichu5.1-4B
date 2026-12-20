"""Opt-in infrastructure diagnostics; never included in a model observation."""
import json
import os
from pathlib import Path

import numpy as np


def begin_cloth_trace(env, method):
    """Private SDK topology notifications; diagnostics never certify state."""
    row=dict(method=method,events=[])
    env._physical_cloth_rebuild_diagnostics=row
    try:
        from pxr import UsdUtils
        from omni.physx import get_physx_interface,get_physx_simulation_interface
        stage=env.scene_manager.stage
        row['usd_stage_id']=UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        row['physx_attached_stage_id']=get_physx_simulation_interface().get_attached_stage()
        import carb.settings
        row['particle_authoring_enabled']=carb.settings.get_settings().get('/physics/enableParticleAuthoring')
        interface=get_physx_interface()
        def event(kind,*values):
            if len(row['events'])<500:row['events'].append(dict(kind=kind,values=[int(v)for v in values]))
        token=interface.subscribe_object_changed_notifications(
            lambda *a:event('created',*a),lambda *a:event('destroyed',*a),lambda:event('all_destroyed'),False)
    except Exception as exc:
        row['unavailable']=type(exc).__name__
        return lambda:None
    def finish():
        try:interface.unsubscribe_object_change_notifications(token)
        except Exception as exc:row['cleanup_error']=type(exc).__name__
    return finish


def image_pool_sizes():
    """Read existing image-plugin pools, without loading or resizing a plugin."""
    import ctypes
    pools = {}
    paths = {line.split(maxsplit=5)[-1] for line in Path('/proc/self/maps').read_text().splitlines()
             if line.endswith(('/libcarb.imaging.plugin.so', '/_omni_replicator_exrwriter.so'))}
    dl = ctypes.CDLL('libdl.so.2')
    dl.dlclose.argtypes = [ctypes.c_void_p]
    for path in sorted(paths):
        loaded = None
        try:
            loaded = ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_LAZY)
            query = getattr(loaded, '_ZN7Imf_3_217globalThreadCountEv')
            query.restype = ctypes.c_int
            pools[path] = query()
        except (OSError, AttributeError) as exc:
            pools[path] = dict(unavailable=type(exc).__name__)
        finally:
            if loaded is not None:dl.dlclose(loaded._handle)
    return pools


def capture(env):
    from pxr import UsdGeom
    from .physical_snapshot import plain

    cache = UsdGeom.XformCache()
    scene = env.scene_manager
    stage = scene.stage

    def rendered(path):
        prim = stage.GetPrimAtPath(path)
        row = dict(path=str(path), valid=bool(prim))
        if not prim:
            return row
        row['usd_world'] = np.asarray(cache.GetLocalToWorldTransform(prim)).tolist()
        row['xform_sources'] = {}
        for name in ('xformOp:translate', 'xformOp:orient', 'xformOp:transform'):
            attr = prim.GetAttribute(name)
            if attr:
                row['xform_sources'][name] = [dict(layer=p.layer.identifier, path=str(p.path))
                                             for p in attr.GetPropertyStack()]
        return row

    bodies = {}
    for name, body in scene._rigid_and_dynamic_objects[0].items():
        path = getattr(body, 'prim_path', None) or getattr(body, '_prim_path', None)
        row = rendered(path)
        pos, quat = body.get_world_pose()
        row['physics_position'], row['physics_orientation'] = plain(pos), plain(quat)
        bodies[name] = row
    cameras = {}
    manager = getattr(env, 'camera_manager', None)
    if manager is not None:
        for index, camera in enumerate(manager.cameras[0]):
            path = getattr(camera, 'prim_path', None) or getattr(camera, '_prim_path', None)
            cameras[manager.camera_names[0][index]] = rendered(path)
    cloth = {}
    for name, body in getattr(scene, '_garment_objects', [{}])[0].items():
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(body.mesh_prim_path))
        points, velocities = mesh.GetPointsAttr().Get(), mesh.GetVelocitiesAttr().Get()
        parameters = {}
        for attr in mesh.GetPrim().GetAttributes():
            if not attr.GetName().startswith(('physxParticle:', 'physxAutoParticleCloth:')):
                continue
            value = attr.Get()
            parameters[attr.GetName()] = (None if value is None else
                                          np.asarray(value).tolist())
        normals=mesh.GetNormalsAttr().Get()
        extent=mesh.GetExtentAttr().Get()
        realtime={}
        try:
            import usdrt
            from pxr import UsdUtils
            rtstage=usdrt.Usd.Stage.Attach(UsdUtils.StageCache.Get().GetId(stage).ToLongInt())
            rtprim=rtstage.GetPrimAtPath(body.mesh_prim_path)
            realtime['valid']=bool(rtprim)
            if rtprim:
                realtime['attribute_names']=[str(a.GetName())for a in rtprim.GetAttributes()]
                realtime['residency']={}
                for key in ('points','normals','faceVertexCounts','faceVertexIndices','primvars:st',
                            'xformOp:transform','omni:fabric:worldMatrix','omni:fabric:localMatrix',
                            '_worldExtent','extent'):
                    attr=rtprim.GetAttribute(key)
                    if attr and attr.IsValid():
                        residency=dict(cpu_valid_before=attr.IsCpuDataValid(),gpu_valid_before=attr.IsGpuDataValid())
                        realtime['residency'][key]=residency
                        value=attr.Get()
                        if (value is not None and key in ('points','normals') and residency['gpu_valid_before']
                                and os.environ.get('ROBOHARNESS_PRIVATE_RENDER_AUDIT_GPU_READBACK')=='1'):
                            # Read the actual GPU array without writing, invalidating
                            # a mirror or copying CPU values over a render buffer.
                            try:
                                import torch
                                from types import SimpleNamespace
                                proxy=SimpleNamespace(__cuda_array_interface__=value.__cuda_array_interface__)
                                tensor=torch.as_tensor(proxy)
                                realtime['gpu_'+key]=tensor.detach().cpu().numpy().tolist()
                                residency['actual_device']=str(tensor.device)
                            except Exception as exc:residency['gpu_read_error']=type(exc).__name__+': '+str(exc)
                        if value is not None and hasattr(value,'GetMin') and hasattr(value,'GetMax'):
                            array=np.asarray([value.GetMin(),value.GetMax()])
                        else:array=None if value is None else np.asarray(value)
                        if array is not None and array.dtype.kind=='O':
                            realtime[key]=dict(unsupported_type=type(value).__name__)
                            continue
                        if array is not None and array.dtype.kind in 'biufc' and not np.isfinite(array).all():
                            realtime[key]=dict(nonfinite_values=int((~np.isfinite(array)).sum()),shape=list(array.shape))
                        else:realtime[key]=None if array is None else array.tolist()
        except Exception as exc:realtime['unavailable']=repr(exc)
        cloth[name] = dict(path=body.mesh_prim_path,
                           realtime_render=realtime,
                           usd_normals=None if normals is None else np.asarray(normals).tolist(),
                           normals_interpolation=mesh.GetNormalsInterpolation(),
                           usd_extent=None if extent is None else np.asarray(extent).tolist(),
                           usd_points=None if points is None else np.asarray(points).tolist(),
                           usd_velocities=None if velocities is None else np.asarray(velocities).tolist(),
                           usd_world=np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim())).tolist(),
                           cloth_parameters=parameters,
                           provenance='USD published/authored values; live-state provenance is not certified')
    import carb.settings
    settings = carb.settings.get_settings()
    publication = {name:settings.get(name) for name in
                   ('/physics/updateToUsd', '/physics/updateParticlesToUsd', '/physics/updateVelocitiesToUsd')}
    try:pools=image_pool_sizes()
    except Exception as exc:pools=dict(unavailable=type(exc).__name__)
    return dict(schema='physical-private-render-audit-v1', pid=os.getpid(),
                physics_time=float(env.sim.sim.current_time), bodies=bodies, cameras=cameras,
                cloth=cloth, publication_settings=publication,image_pool_sizes=pools,
                cloth_rebuild_diagnostics=getattr(env,'_physical_cloth_rebuild_diagnostics',None))


def write(env, snapshot_path, operation):
    """Read-only audit beside the existing private checkpoint, with owner-only mode."""
    path = Path(str(snapshot_path)+f'.{operation}-{os.getpid()}.render.private.json')
    try:
        value = capture(env)
        if operation == 'failed_restore':
            from .physical_snapshot import capture as capture_physics
            value['failed_restore_checkpoint'] = capture_physics(env)
    except Exception as exc:
        value = dict(schema='physical-private-render-audit-v1', error=repr(exc))
    # Validate serialization before exposing the destination. An optional
    # diagnostic must never leave a truncated JSON receipt behind.
    try:payload=json.dumps(value,allow_nan=False)
    except (TypeError,ValueError)as exc:
        payload=json.dumps(dict(schema='physical-private-render-audit-v1',
            serialization_error=type(exc).__name__+': '+str(exc)))
    import tempfile
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix=path.name+'.',delete=False)as stream:
            temporary=Path(stream.name);os.fchmod(stream.fileno(),0o600)
            stream.write(payload)
        temporary.replace(path)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)
