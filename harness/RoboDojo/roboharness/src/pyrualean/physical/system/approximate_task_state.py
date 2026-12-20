"""Opt-in pose-based restore validation. Private evidence; never task success.

Unknown history is not invented. Replay remains responsible for identical native
prefix, identity and budget. RGB and velocities are diagnostics, not gates.
"""
import math
import numpy as np

PROTOCOL = 'approximate-task-state-v1'


def tolerances(position_m=.02, orientation_deg=10., gripper_m=.005):
    values = dict(position_m=float(position_m), orientation_deg=float(orientation_deg), gripper_m=float(gripper_m))
    if any(not math.isfinite(v) or v <= 0 for v in values.values()):
        raise ValueError('restore tolerances must be finite and positive')
    return values


def quaternion_degrees(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != (4,) or b.shape != (4,) or not np.isfinite([a,b]).all() or min(np.linalg.norm(a),np.linalg.norm(b)) < 1e-9:
        raise ValueError('invalid orientation quaternion')
    return math.degrees(2 * math.acos(float(np.clip(abs(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))),0,1))))


def robot_comparison(saved, actual, limits):
    differences, failures = {}, []
    if saved.keys() != actual.keys():
        return dict(accepted=False, failures=['robot state keys differ'], differences={})
    for key, value in saved.items():
        try:
            a,b=np.asarray(value,float),np.asarray(actual[key],float)
            if a.shape != b.shape or not np.isfinite([a,b]).all():raise ValueError('shape/nonfinite')
            if key.endswith('_ee_pose'):
                pos=float(np.linalg.norm(a[:3]-b[:3]));angle=quaternion_degrees(a[3:7],b[3:7])
                differences[key]=dict(position_m=pos,orientation_deg=angle)
                ok=pos<=limits['position_m'] and angle<=limits['orientation_deg']
            else:
                delta=float(np.max(np.abs(a-b))) if a.size else 0.
                # Public ee_joint_state is normalized open/closed, not metres.
                bound=.1 if key.endswith('_ee_joint_state') else math.radians(limits['orientation_deg'])
                differences[key]=dict(max_abs=delta,limit=bound);ok=delta<=bound
            if not ok:failures.append(key)
        except (ValueError,TypeError):failures.append(key+': unavailable or invalid')
    return dict(accepted=not failures,failures=failures,differences=differences)


def compare(saved, actual, *, limits=None):
    """Compare complete recorded scene poses; input identity/history checked by caller.

    All rigid bodies are checked, so held objects displaced onto a table fail.
    Cloth/fluid use actual recorded point displacement, not pixels. No task
    progress is inferred from particle geometry.
    """
    limits=tolerances(**(limits or {}));diff={};fail=[]
    for key in ('schema','task'):
        if saved.get(key)!=actual.get(key):fail.append(key+' mismatch')
    for group in ('bodies','articulations'):
        left,right=saved.get(group,{}),actual.get(group,{})
        if left.keys()!=right.keys():fail.append(group+' identities differ');continue
        for name,a in left.items():
            try:
                b=right[name];pos=float(np.linalg.norm(np.asarray(a['position'])-np.asarray(b['position'])))
                if not math.isfinite(pos):raise ValueError('nonfinite position')
                ang=quaternion_degrees(a['orientation'],b['orientation'])
                diff[group+'/'+name]=dict(position_m=pos,orientation_deg=ang)
                if pos>limits['position_m'] or ang>limits['orientation_deg']:fail.append(group+'/'+name)
                if 'joint_positions' in a and not np.allclose(a['joint_positions'],b['joint_positions'],atol=math.radians(limits['orientation_deg']),rtol=0):fail.append(group+'/'+name+'/joints')
            except (ValueError,KeyError,TypeError):fail.append(group+'/'+name+': invalid pose')
    # A DynamicObject is an XForm container, not one rigid body. Check every
    # recorded live child and its replay-created graph binding, never root pose
    # alone. Reuse the same pose tolerances; velocities remain diagnostics.
    left, right = saved.get('dynamic', {}), actual.get('dynamic', {})
    if left.keys() != right.keys():fail.append('dynamic identities differ')
    for name, a in left.items():
        try:
            b = right[name]
            for key in ('readback_mode', 'root_path', 'graph_contract'):
                if a[key] != b[key]:fail.append('dynamic/'+name+'/'+key)
            children = a['rigid_children']
            if children.keys() != b['rigid_children'].keys():
                raise ValueError('dynamic rigid identities differ')
            pairs = [('root', a, b)] + [(rel, value, b['rigid_children'][rel])
                                        for rel, value in children.items()]
            if not children:raise ValueError('dynamic rigid state unavailable')
            for rel, x, y in pairs:
                pos = float(np.linalg.norm(np.asarray(x['position'])-np.asarray(y['position'])))
                ang = quaternion_degrees(x['orientation'], y['orientation'])
                if not math.isfinite(pos):raise ValueError('nonfinite position')
                key = 'dynamic/'+name+'/'+rel
                diff[key] = dict(position_m=pos, orientation_deg=ang)
                if pos > limits['position_m'] or ang > limits['orientation_deg']:fail.append(key)
        except (ValueError, KeyError, TypeError):fail.append('dynamic/'+name+': unavailable live state')
    if not saved.get('robots') or not actual.get('robots'):fail.append('robot snapshot unavailable')
    if len(saved.get('robots',[]))!=len(actual.get('robots',[])):fail.append('robot count mismatch')
    for i,(a,b) in enumerate(zip(saved.get('robots',[]),actual.get('robots',[]))):
        try:
            ar,br=np.asarray(a['root_state'],float).reshape(-1,13),np.asarray(b['root_state'],float).reshape(-1,13)
            if ar.shape!=br.shape or not np.isfinite([ar,br]).all():raise ValueError('robot root shapes/nonfinite differ')
            for j,(x,y) in enumerate(zip(ar,br)):
                pos=float(np.linalg.norm(x[:3]-y[:3]));ang=quaternion_degrees(x[3:7],y[3:7]);diff[f'robot/{i}/root/{j}']=dict(position_m=pos,orientation_deg=ang)
                if pos>limits['position_m'] or ang>limits['orientation_deg']:fail.append(f'robot/{i}/root/{j}')
            ap,bp=np.asarray(a['joint_pos'],float),np.asarray(b['joint_pos'],float)
            if ap.shape!=bp.shape or not np.isfinite([ap,bp]).all():raise ValueError('robot joints invalid')
            delta=np.abs(ap-bp);diff[f'robot/{i}/joints']=dict(max_abs=float(delta.max()))
            if np.any(delta[...,:-2]>math.radians(limits['orientation_deg'])) or np.any(delta[...,-2:]>limits['gripper_m']):fail.append(f'robot/{i}/joints_or_gripper')
        except (ValueError,KeyError,TypeError):fail.append(f'robot/{i}: invalid')
    # Published/native particle arrays have stable recorded identity and topology.
    for name,a in saved.get('fluid',{}).items():
        try:
            b=actual['fluid'][name]
            if a['prim_path']!=b['prim_path'] or a['readback_mode']!=b['readback_mode'] or not np.allclose(a['frame'],b['frame'],atol=1e-7,rtol=0):raise ValueError('particle binding/frame')
            x,y=np.asarray(a['positions'],float),np.asarray(b['positions'],float)
            if x.shape!=y.shape or not np.isfinite([x,y]).all():raise ValueError('particle topology/nonfinite')
            delta=float(np.linalg.norm(x-y,axis=-1).max());diff['fluid/'+name]=dict(max_point_displacement_m=delta)
            if delta>limits['position_m']:fail.append('fluid/'+name)
        except (KeyError,ValueError,TypeError):fail.append('fluid/'+name+': unavailable recorded points')
    if saved.get('fluid',{}).keys()!=actual.get('fluid',{}).keys():fail.append('fluid identities differ')
    left,right=saved.get('cloth',{}),actual.get('cloth',{})
    if left.keys()!=right.keys():fail.append('cloth identities differ')
    for name,a in left.items():
        try:
            x,y=np.asarray(a['positions'],float),np.asarray(right[name]['positions'],float)
            if x.shape!=y.shape or not np.isfinite([x,y]).all():raise ValueError('cloth topology/nonfinite')
            displacement=float(np.linalg.norm(x-y,axis=-1).max());diff['cloth/'+name]=dict(max_point_displacement_m=displacement)
            if displacement>limits['position_m']:fail.append('cloth/'+name)
        except (ValueError,KeyError,TypeError):fail.append('cloth/'+name+': unavailable live points')
    return dict(protocol=PROTOCOL,accepted=not fail,failures=fail,differences=diff,tolerances=limits,
                rgb_gate=False,velocity_gate=False,reason='recorded poses within tolerance' if not fail else 'task-state differences or unavailable evidence',
                limitation='Approximate pose agreement does not certify hidden contact caches or unknown native predicate history.')
