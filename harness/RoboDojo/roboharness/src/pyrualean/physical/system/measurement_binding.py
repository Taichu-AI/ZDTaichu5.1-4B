"""Explicit Actor identity -> measured geometry; selectors never create identity."""
import math
from numbers import Real
from .workspace import plain


POSITION_TOOLS = frozenset(('get_3d', 'get_3d_multiview', 'get_3d_da', 'get_3d_depth',
                            'back_project', 'back_project_multiview',
                            'back_project_da', 'back_project_depth'))
BOUND_TOOLS = POSITION_TOOLS | {'estimate_size'}


def validate_binding(owner, object_id, tool):
    if owner.role != 'actor' or getattr(owner, '_debug_branch', False):
        raise PermissionError('Only main Actor measurements may write objects; omit object_id for read-only measurement')
    if tool not in BOUND_TOOLS:
        raise ValueError('object_id is supported only for position measurements or estimate_size')
    if not isinstance(object_id, str) or not object_id.strip():
        raise ValueError('object_id must be one stable Actor-selected ID, not a selector/list')
    row = owner.store.data['objects'].get(object_id, {})
    if 'measurement_binding' not in row:
        raise ValueError('declare workspace.bind_object(object_id, reference=...) before measuring this identity')
    if owner._mode != 'action' or owner.pending is None:
        raise ValueError('bound measurement belongs inside execute')
    return row['measurement_binding']['reference']


def record_bound_measurement(owner, object_id, tool, result, evidence):
    reference = validate_binding(owner, object_id, tool)
    row = plain(result)
    if not isinstance(row, dict):
        raise ValueError('measurement does not identify one object/point')
    # Perception step is the recorded RGB/state index, not native action count.
    if row.get('step') is not None and row['step'] != owner.robo.state().step:
        raise ValueError('historical measurement cannot refresh current object geometry')
    if row.get('ambiguous') or row.get('identity_ambiguous') or len(row.get('candidates') or []) > 1:
        raise ValueError('ambiguous measurement cannot update one object; resolve instance identity first')
    if tool == 'estimate_size':
        size = [row.get(k) for k in ('length_m', 'width_m', 'height_m')]
        if not row.get('valid', row.get('found', False)) or any(
                isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v <= 0 for v in size):
            size = None
        owner.store.update_object(object_id, evidence_ids=[evidence], size=size)
        return
    if 'center_xyz' in row:
        meaning, xyz = 'object_center', row['center_xyz']
    elif 'xyz' in row:
        meaning, xyz = 'surface_point', row['xyz']
        if row.get('point_type') in ('tcp', 'object_center', 'grasp_target', 'placement_target'):
            raise ValueError('point measurement meaning conflicts with visible surface reference')
    else:
        raise ValueError('measurement has no supported position field')
    if reference != meaning:
        raise ValueError(f'measurement is {meaning}, but {object_id} is bound as {reference}; use a distinct point ID')
    if not row.get('valid', row.get('found', True)):
        xyz = None
    owner.store.update_object(object_id, evidence_ids=[evidence], xyz=xyz,
                              reference=reference, method=tool)
