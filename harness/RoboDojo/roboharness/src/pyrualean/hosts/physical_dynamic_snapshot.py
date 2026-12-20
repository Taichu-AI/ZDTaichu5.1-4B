"""Opt-in private state for source-bound conveyor XForm containers.

The container is not a rigid body: its descendants own the live PhysX poses
and velocities. Do not invent a container velocity or use authored USD velocity
as a substitute. Graph inputs are checked against the replay-created graph;
hidden contact caches and texture animation state are not cloned.
"""
import json
import os

import numpy as np

from .physical_snapshot import SnapshotUnsupported, plain

PROTOCOL = 'live-conveyor-rigid-tree-v1'
TASKS = frozenset({'match_and_pick_from_conveyor', 'pick_from_conveyor_by_image'})


def enabled(env, body):
    return (os.environ.get('ROBOHARNESS_DYNAMIC_SNAPSHOT_PROTOCOL') == PROTOCOL
            and env.task_name in TASKS and type(body).__name__ == 'DynamicObject'
            and getattr(body, 'category_name', None) == 'conveyor')


def discover(stage, root_path):
    """Read the composed hierarchy without adding physics APIs or changing USD."""
    from pxr import Usd, UsdPhysics
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        raise SnapshotUnsupported('dynamic container root is unavailable')
    rigid, nodes = [], []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdPhysics.Joint) or prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            raise SnapshotUnsupported('dynamic articulated/jointed hierarchy is not admitted')
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            if not UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get():
                raise SnapshotUnsupported('disabled dynamic rigid child is not admitted')
            rigid.append(str(prim.GetPath()))
        attr = prim.GetAttribute('node:type')
        if attr and attr.Get():
            nodes.append((str(prim.GetPath()), str(attr.Get())))
    if not rigid:
        raise SnapshotUnsupported('dynamic container has no live rigid descendants')
    allowed = {'omni.graph.action.OnPlaybackTick', 'omni.graph.core.ReadVariable',
               'isaacsim.core.nodes.OnPhysicsStep', 'isaacsim.asset.gen.conveyor.IsaacConveyor'}
    if not nodes or any(kind not in allowed for _, kind in nodes):
        raise SnapshotUnsupported('dynamic graph has unknown stateful node types')
    if sum(kind == 'isaacsim.asset.gen.conveyor.IsaacConveyor' for _, kind in nodes) != 1:
        raise SnapshotUnsupported('expected exactly one native conveyor graph')
    return sorted(rigid), sorted(nodes)


def _graph_contract(stage, root_path, nodes, rigid):
    import omni.graph.core as og
    records = {}
    physics_steps = {path for path, kind in nodes if kind == 'isaacsim.core.nodes.OnPhysicsStep'}
    for path, kind in nodes:
        rel = path[len(root_path):]
        entry = {'type': kind}
        if kind == 'isaacsim.asset.gen.conveyor.IsaacConveyor':
            prim = stage.GetPrimAtPath(path)
            targets = [str(p) for p in prim.GetRelationship('inputs:conveyorPrim').GetTargets()]
            if len(targets) != 1 or targets[0] not in rigid:
                raise SnapshotUnsupported('conveyor graph does not bind an admitted rigid child')
            entry['body'] = targets[0][len(root_path):]
            entry['inputs'] = {}
            for name in ('velocity', 'direction', 'curved', 'enabled',
                         'animateDirection', 'animateScale', 'animateTexture'):
                attr = og.Controller.attribute(path + '.inputs:' + name)
                value = og.Controller.get(attr) if attr and attr.is_valid() else None
                if name in ('velocity', 'direction') and value is None:
                    raise SnapshotUnsupported('conveyor live graph input unavailable: ' + name)
                entry['inputs'][name] = plain(value.item() if isinstance(value, np.generic) else value)
            for name in ('velocity', 'onStep', 'delta'):
                attr = prim.GetAttribute('inputs:' + name)
                entry[name + '_connections'] = sorted(str(p).replace(root_path, '.', 1)
                    for p in (attr.GetConnections() if attr else []))
            if entry['velocity_connections']:
                raise SnapshotUnsupported('mutable conveyor velocity driver is not admitted')
            matching_steps = [path for path in physics_steps
                if entry['onStep_connections'] == [path.replace(root_path, '.', 1) + '.outputs:step']
                and entry['delta_connections'] == [path.replace(root_path, '.', 1) + '.outputs:deltaSimulationTime']]
            if len(matching_steps) != 1:
                raise SnapshotUnsupported('conveyor physics-step driver is unavailable')
        records[rel] = entry
    # Surface velocity is a conveyor command, distinct from a body's rigid
    # velocity. Record its authored configuration and require replay to recreate
    # it; the live graph inputs above are the runtime command evidence. Neither
    # is substituted for the live PhysX get_velocities read below.
    configuration = {}
    for path in rigid:
        prim = stage.GetPrimAtPath(path)
        attrs = {}
        for attr in prim.GetAttributes():
            key = attr.GetName()
            if key == 'physics:kinematicEnabled' or key.startswith('physxSurfaceVelocity:'):
                value = attr.Get()
                if value is not None:
                    value = np.asarray(value)
                    attrs[key] = value.item() if value.ndim == 0 else value.tolist()
        configuration[path[len(root_path):]] = attrs
    records['rigid_configuration'] = configuration
    # A canonical string is metadata, not an array of numeric state values.
    return json.dumps(records, sort_keys=True, allow_nan=False, separators=(',', ':'))


def _bindings(env, body):
    root = str(body._prim_path)
    stage = env.scene_manager.stage
    paths, nodes = discover(stage, root)
    sim = getattr(body, 'physics_sim_view', None)
    if sim is None:
        raise SnapshotUnsupported('dynamic live physics simulation view unavailable')
    cached = getattr(body, '_physical_dynamic_snapshot_views', None)
    if cached is None or cached[0] is not sim or cached[1] != paths:
        views = {}
        for path in paths:
            view = sim.create_rigid_body_view(path)
            if (view is None or getattr(view, '_backend', view) is None
                    or view.count != 1 or list(view.prim_paths) != [path]):
                raise SnapshotUnsupported('dynamic child has no exact live rigid view: ' + path)
            views[path[len(root):]] = view
        cached = (sim, paths, views)
        body._physical_dynamic_snapshot_views = cached
    return root, cached[2], _graph_contract(stage, root, nodes, paths)


def _finite(value, shape):
    value = np.asarray(plain(value), dtype=float)
    if value.shape != shape or not np.isfinite(value).all():
        raise SnapshotUnsupported('invalid live dynamic state shape or nonfinite values')
    return value


def capture(env, body):
    root, views, graph = _bindings(env, body)
    position, orientation = body.get_world_pose()
    result = dict(readback_mode=PROTOCOL, root_path=root, graph_contract=graph,
                  position=_finite(position, (3,)).tolist(),
                  orientation=_finite(orientation, (4,)).tolist(), rigid_children={})
    if np.linalg.norm(result['orientation']) < 1e-9:
        raise SnapshotUnsupported('invalid dynamic root orientation')
    for rel, view in views.items():
        pose = _finite(view.get_transforms(), (1, 7))[0]
        velocity = _finite(view.get_velocities(), (1, 6))[0]
        if np.linalg.norm(pose[3:]) < 1e-9:
            raise SnapshotUnsupported('invalid live dynamic rigid orientation')
        result['rigid_children'][rel] = dict(position=pose[:3].tolist(),
            orientation=pose[[6, 3, 4, 5]].tolist(),
            linear_velocity=velocity[:3].tolist(), angular_velocity=velocity[3:].tolist())
    return result


def prepare_restore(env, body, saved):
    """Validate every binding and payload before the caller writes any state."""
    from .physical_snapshot import validate_shapes
    current = capture(env, body)
    validate_shapes(saved, current)
    # Root placement is scene construction, not a live rigid state. Rebuild/replay
    # must already have placed this same container before its children are copied.
    if (not np.allclose(saved['position'], current['position'], atol=1e-7, rtol=0)
            or min(np.linalg.norm(np.asarray(saved['orientation']) - current['orientation']),
                   np.linalg.norm(np.asarray(saved['orientation']) + current['orientation'])) > 1e-7):
        raise SnapshotUnsupported('dynamic root frame differs; refusing implicit USD teleport')
    _, views, _ = _bindings(env, body)
    payload = []
    for rel, state in saved['rigid_children'].items():
        view = views[rel]
        q = np.asarray(state['orientation'], dtype=float)
        if np.linalg.norm(q) < 1e-9:
            raise ValueError('invalid saved dynamic rigid orientation')
        pose = [*state['position'], *q[1:], q[0]]
        velocity = [*state['linear_velocity'], *state['angular_velocity']]
        template = view.get_transforms()
        if hasattr(template, 'new_tensor'):
            import torch
            indices = torch.zeros(1, dtype=torch.int32, device=template.device)
            pose, velocity = template.new_tensor([pose]), template.new_tensor([velocity])
        else:
            indices = np.zeros(1, dtype=np.uint32)
            pose, velocity = np.asarray([pose], dtype=np.float32), np.asarray([velocity], dtype=np.float32)
        payload.append((view, pose, velocity, indices))
    return payload


def commit_restore(payload):
    for view, pose, velocity, indices in payload:
        view.set_transforms(pose, indices)
        view.set_velocities(velocity, indices)
