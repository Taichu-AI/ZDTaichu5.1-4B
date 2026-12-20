"""Compact reported motion events; never infer object state or unresolved failure."""
from dataclasses import asdict,is_dataclass

def cell_command_events(records):
    """Summarize only the caller-supplied current tool/cell ledger slice.

    command_index refers to the actual raw ledger, not a physical workspace ID.
    Complete commands remain archived; the bounded reply may omit middle events.
    """
    limit = 8
    events=[]
    for original in records:
        r=asdict(original) if is_dataclass(original) else original
        if not r.get('stateful') or r.get('tool') not in ('move_pose','grip','home'):continue
        s=r.get('summary',{})
        if not (not r.get('ok',True) or r.get('error') or s.get('ik_error') or s.get('blocked') or s.get('truncated')):continue
        event={'command_index':r['index'],'tool':r['tool'],'parameters':r.get('kwargs',{}),'ok':r.get('ok',True)}
        if r.get('error'):event['error']=r['error']
        event['reported']={k:s[k] for k in ['ik_error','blocked','truncated','steps_used','dist_to_target_m','orientation_error_deg','final_xyz','opening','max_joint_error_rad'] if k in s}
        events.append(event)
    if not events:return None
    total=len(events)
    # Preserve first and last events; never imply omitted ones did not occur.
    if total>limit:
        first=limit//2;events=events[:first]+events[-(limit-first):]
    return {'scope':'events reported during this cell; may already be recovered; not object-state assessments','total':total,'omitted':total-len(events),'events':events}
