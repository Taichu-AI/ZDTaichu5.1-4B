"""Inspectable single-move continuation with object checks between bounded segments."""
import copy
import hashlib
import json
import math

from ..robodojo import gripper_angles
from .consumers import relation_closure
from .revision_continuity import semantics


def multiply(a, b):
    w,x,y,z=a; v,i,j,k=b
    return (w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
            w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v)


def quaternion(pitch, yaw, roll):
    p,y,r = (math.radians(v)/2 for v in (pitch,yaw+90,roll))
    return multiply(multiply((math.cos(y),0,0,math.sin(y)),
                             (math.cos(p),0,math.sin(p),0)),
                    (math.cos(r),math.sin(r),0,0))


def angle(a,b):
    dot=min(1.,abs(sum(x*y for x,y in zip(a,b))))
    return math.degrees(2*math.acos(dot))


def slerp(a,b,t):
    dot=sum(x*y for x,y in zip(a,b))
    if dot<0: b=tuple(-x for x in b); dot=-dot
    dot=min(1.,dot)
    if dot>.9995:
        q=tuple(x+t*(y-x) for x,y in zip(a,b)); n=math.sqrt(sum(x*x for x in q))
        return tuple(x/n for x in q)
    theta=math.acos(dot); den=math.sin(theta)
    return tuple((math.sin((1-t)*theta)*x+math.sin(t*theta)*y)/den for x,y in zip(a,b))


def describe(engine, description, binding):
    """Validate before any probe; description contains no executable arbitrary code."""
    if set(description)-{'move','maintain','max_translation_m','max_rotation_deg','max_segments'}:
        raise ValueError('unknown segmented continuation field')
    move=description.get('move',{})
    if set(move)-{'xyz','arm','gripper','pitch','yaw','roll','path'}:
        raise ValueError('single explicit move only')
    if move.get('arm') not in ('left','right') or move.get('gripper') not in (0,1) or move.get('path')!='line':
        raise ValueError('segmented carry requires one arm, CLOSE/KEEP and line path')
    if not isinstance(move.get('xyz'),(list,tuple)) or len(move['xyz'])!=3:
        raise ValueError('explicit xyz required')
    if any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v)
           for v in [*move['xyz'],*(move.get(k) for k in ('pitch','yaw','roll'))]):
        raise ValueError('finite xyz/pitch/yaw/roll required')
    maintain=description.get('maintain')
    if not isinstance(maintain,list) or not maintain or set(maintain)!=set(binding['relations']):
        raise ValueError('maintain must cover complete transport consumer; retire event-stage explicitly')
    checks=relation_closure(engine,maintain)
    for key,default,cap in [('max_translation_m',.02,.05),('max_rotation_deg',10,20),('max_segments',32,128)]:
        value=description.get(key,default)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<value<=cap:
            raise ValueError('invalid bounded move limit: '+key)
        if key=='max_segments' and int(value)!=value: raise ValueError('integer max_segments required')
    result=copy.deepcopy(description)
    result['maintain']=list(dict.fromkeys(maintain)); result['checks']=checks
    result['relation_semantics']=semantics(engine,checks)
    result['programs']={n:copy.deepcopy(engine._programs[n][-1]) for c in checks
                       for n in [*engine._relations[c]['measurements'],engine._relations[c]['check']]}
    result['sha256']=hashlib.sha256(json.dumps(description,sort_keys=True).encode()).hexdigest()
    return result


def run(engine, label, description, affects=None, archive=None):
    robot=engine._robot; move=description['move']; checks=description['checks']; arm=move['arm']
    names=list(dict.fromkeys(m for c in checks for m in engine._relations[c]['measurements']))
    # One initial capture; each segment's before remains diagnostic, checks use this anchor.
    observation=engine.capture(label+':transport_anchor')
    anchor={m:engine._run_measurement(m,observation) for m in names}
    result={'status':'unknown','target_reached':False,'task_success':None,
            'anchor_observation':observation,'anchor_measurements':anchor,'segments':[],
            'target':copy.deepcopy(move)}
    if archive is not None:
        archive['segmented_continuation']=result
    target=move['xyz']; qtarget=quaternion(move['pitch'],move['yaw'],move['roll'])
    dt_limit=description.get('max_translation_m',.02); dr_limit=description.get('max_rotation_deg',10)
    def pose():
        state=robot.state(); current=state.arm(arm)
        return state,current,list(current.tcp_pos),tuple(current.eef_quat)
    def residual(x,q):
        return math.dist(x,target),angle(q,qtarget)
    for index in range(int(description.get('max_segments',32))+1):
        state,current,xyz,q=pose(); dt,dr=residual(xyz,q)
        result['actual_pose']={'xyz':xyz,'quaternion':q}
        if dt<=.003 and dr<=2:
            result.update(target_reached=True,reason='target_reached' if result['segments'] else 'motion_already_at_target_relation_unassessed')
            if result['segments']: result['status']='supported'
            break
        if state.truncated or index==int(description.get('max_segments',32)):
            result['reason']='native_budget_or_segment_limit';break
        if not result['segments']:
            anchor_outcomes={c:engine._check_relation(c,anchor,anchor,None) for c in checks}
            if any(v['status']!='supported' for v in anchor_outcomes.values()):
                result.update(reason='transport_anchor_unproven',outcomes=anchor_outcomes)
                break
        count=max(1,math.ceil(dt/dt_limit-1e-10),math.ceil(dr/dr_limit-1e-10))
        nextxyz=[a+(b-a)/count for a,b in zip(xyz,target)]
        pyr=gripper_angles(slerp(q,qtarget,1/count))
        operation_id=f'op{len(engine._operations):05d}'
        try:
            operation=engine.execute(label+f':segment{index+1}',
                action=lambda args:robot.move_to(nextxyz,arm=arm,gripper=move['gripper'],
                    pitch=pyr[0],yaw=pyr[1],roll=pyr[2],path='line'),
                checks=checks,affects=affects,_check_anchor=anchor)
        except Exception as exc:
            if operation_id in engine._operations:
                result['segments'].append(operation_id)
            _,_,actual,qactual=pose()
            result.update(actual_pose={'xyz':actual,'quaternion':qactual},
                          reason='segment_execution_error',error=repr(exc))
            raise
        result['segments'].append(operation['id'])
        _,_,actual,qactual=pose(); result['actual_pose']={'xyz':actual,'quaternion':qactual}
        outcomes=operation['checks']; result['outcomes']=copy.deepcopy(outcomes)
        failed=[name for name in checks if outcomes[name]['status']!='supported']
        if failed:
            result.update(status='contradicted' if any(outcomes[n]['status']=='contradicted' for n in failed) else 'unknown',
                          reason='maintained_object_relation_unproven',blocked_by=failed);break
        newdt,newdr=residual(actual,qactual)
        if any(not c.get('ok',False) for c in operation['commands']) or max(newdt/dt_limit,newdr/dr_limit)>=max(dt/dt_limit,dr/dr_limit)-1e-6:
            result['reason']='command_failed_or_target_residual_not_improving';break
    return result
