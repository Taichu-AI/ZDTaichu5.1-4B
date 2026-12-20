"""Strict private native-owned derived-fluid-mesh checkpoint.

Call capture beside particle capture; prepare ALL particle and mesh payloads before
writing either. commit is one USD batch, with no physics/render/update calls.
The SDK may replace this derived mesh on a later physics step.
"""
import numpy as np

ARRAY_TYPES = {'points':'Vec3fArray','normals':'Vec3fArray','extent':'Vec3fArray',
               'faceVertexCounts':'IntArray','faceVertexIndices':'IntArray'}
SCALARS = ('orientation','subdivisionScheme','visibility','doubleSided')


def validate_mesh(data):
    if data.get('schema')!='physical-private-isosurface-v1':raise ValueError('isosurface schema mismatch')
    a=data['arrays'];p=np.asarray(a['points'],dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all():
        raise ValueError('invalid isosurface points')
    counts=np.asarray(a['faceVertexCounts']);indices=np.asarray(a['faceVertexIndices'])
    for v in (counts,indices):
        if v.ndim!=1 or v.dtype.kind not in 'iu':raise ValueError('invalid mesh topology dtype')
    if not len(counts) or np.any(counts<3) or int(counts.sum())!=len(indices):
        raise ValueError('invalid mesh face topology')
    if np.any(indices<0) or np.any(indices>=len(p)):raise ValueError('mesh index out of range')
    normals=a.get('normals');interp=data['normals_interpolation']
    if normals is not None:
        n=np.asarray(normals,dtype=float)
        expected={'vertex':len(p),'varying':len(p),'faceVarying':len(indices),'uniform':len(counts),'constant':1}.get(interp)
        if expected is None or n.shape!=(expected,3) or not np.isfinite(n).all():raise ValueError('invalid normals/interpolation')
    extent=a.get('extent')
    if extent is not None:
        e=np.asarray(extent,dtype=float)
        if e.shape!=(2,3) or not np.isfinite(e).all() or np.any(e[0]>e[1]):raise ValueError('invalid extent')
        if np.any(p.min(0)<e[0]-1e-6) or np.any(p.max(0)>e[1]+1e-6):raise ValueError('extent excludes mesh')
    frame=np.asarray(data['world_frame'],dtype=float)
    if frame.shape!=(4,4) or not np.isfinite(frame).all():raise ValueError('invalid mesh frame')
    for value in data['xform_values'].values():
        if not np.isfinite(np.asarray(value,dtype=float)).all():raise ValueError('invalid mesh xform')


def require_session_owner(stage,prim,names):
    session=stage.GetSessionLayer()
    for name in names:
        stack=prim.GetAttribute(name).GetPropertyStack()
        if not stack or stack[0].layer!=session:
            raise ValueError('derived mesh is not owned by the native session layer: '+name)
    return session


def capture_mesh(stage,path):
    from pxr import UsdGeom,UsdShade
    prim=stage.GetPrimAtPath(path)
    if not prim or prim.GetTypeName()!='Mesh' or not prim.IsActive():raise ValueError('missing active Isosurface Mesh')
    mesh=UsdGeom.Mesh(prim)
    def get(name):
        attr=prim.GetAttribute(name);return attr.Get() if attr else None
    arrays={}
    for name in ARRAY_TYPES:
        value=get(name);arrays[name]=None if value is None else np.asarray(value).tolist()
    order=get('xformOpOrder');order=[] if order is None else [str(x) for x in order]
    values={name:np.asarray(get(name)).tolist() for name in order if not name.startswith('!')}
    binding=prim.GetRelationship('material:binding')
    material,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    d=dict(schema='physical-private-isosurface-v1',path=str(path),type=prim.GetTypeName(),active=prim.IsActive(),arrays=arrays,
           scalars={name:get(name) for name in SCALARS},
           normals_interpolation=str(mesh.GetNormalsInterpolation()),xform_order=order,xform_values=values,
           world_frame=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).tolist(),
           direct_materials=[str(x) for x in binding.GetTargets()] if binding else [],
           effective_material=str(material.GetPath()) if material else None)
    require_session_owner(stage,prim,[n for n,v in arrays.items() if v is not None])
    validate_mesh(d);return d


def validate_pair(saved,current):
    validate_mesh(saved);validate_mesh(current)
    # Native surface topology changes with particle motion.
    for key in ('path','type','active','direct_materials','effective_material','xform_order'):
        if saved[key]!=current[key]:raise ValueError('isosurface binding mismatch: '+key)
    # Current supported layouts have identical mesh frames. Reject implicit
    # conversion or authoring a changed parent coordinate system.
    if saved['xform_values']!=current['xform_values'] or not np.array_equal(saved['world_frame'],current['world_frame']):
        raise ValueError('isosurface coordinate frame mismatch')
    if saved['scalars']!=current['scalars']:raise ValueError('isosurface render configuration mismatch')


def prepare_mesh(stage,saved):
    from pxr import Vt
    current=capture_mesh(stage,saved['path']);validate_pair(saved,current)
    prim=stage.GetPrimAtPath(saved['path']);writes=[]
    for name,type_name in ARRAY_TYPES.items():
        value=saved['arrays'][name]
        # Absence must match. Do not invent extent or a normals representation.
        if (value is None)!=(current['arrays'][name] is None):raise ValueError('isosurface attribute presence mismatch: '+name)
        if value is not None:
            dtype=np.float32 if type_name=='Vec3fArray' else np.int32
            writes.append((prim.GetAttribute(name),getattr(Vt,type_name).FromNumpy(np.asarray(value,dtype=dtype))))
    # USD normals interpolation is attribute metadata, not a custom attribute.
    return dict(writes=writes,normals_attr=prim.GetAttribute('normals'),interpolation=saved['normals_interpolation'],native_session_layer=require_session_owner(stage,prim,[n for n,v in saved['arrays'].items() if v is not None]))


def commit(stage,prepared):
    """Write already-validated meshes once. Never step/render or change bindings."""
    from pxr import Sdf,Usd
    session=stage.GetSessionLayer()
    if any(payload['native_session_layer']!=session for payload in prepared):raise ValueError('mesh write layer changed')
    with Usd.EditContext(stage,session):
        with Sdf.ChangeBlock():
            for payload in prepared:
                for attr,value in payload['writes']:
                    if not attr.Set(value):raise RuntimeError('isosurface USD write rejected')
                if payload['normals_attr'] and not payload['normals_attr'].SetMetadata('interpolation',payload['interpolation']):
                    raise RuntimeError('isosurface normals metadata write rejected')
