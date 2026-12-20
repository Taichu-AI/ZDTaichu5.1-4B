"""Optional, read-only cuRobo v2 preview. No environment step or object truth access."""
import copy
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ...hosts import robodojo_kinematics as kin


JOINT_NAMES = [f'joint{i}' for i in range(1, 7)]
LIMITATIONS = [
    'Use robot.execute_plan(plan_id) for this path; move_to plans independently.',
    'Checks moving single-arm collision spheres, table and supplied estimated boxes; fixed base mount excluded.',
    'Finger geometry, the other arm, held objects and unmodelled obstacles are NOT checked.',
    'A found plan does not verify contact, grasp retention or native task success.',
    'No plan found is not proof of unreachability.',
]


def vector(value, size, label):
    out = np.asarray(value, dtype=float)
    if out.shape != (size,) or not np.isfinite(out).all():
        raise ValueError(f'{label} needs {size} finite numbers')
    return out


def base_transform(arm):
    if arm not in kin.BASES:
        raise ValueError('arm must be left or right')
    xyz, yaw = kin.BASES[arm]
    c, s = np.cos(yaw), np.sin(yaw)
    t = np.eye(4)
    t[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    t[:3, 3] = xyz
    return t


def link_goal(xyz, arm, pitch, yaw, roll):
    """World finger-pad target -> base-relative link6, including 0.145m TCP offset."""
    rot = kin.orientation(*vector([pitch, yaw, roll], 3, 'angles'))
    world = np.eye(4)
    world[:3, :3] = rot
    world[:3, 3] = vector(xyz, 3, 'world xyz') - rot[:, 0]*kin.TCP_OFFSET
    return np.linalg.inv(base_transform(arm)) @ world


def scene_boxes(arm, obstacles):
    """Convert known table + explicitly supplied world-axis RGB estimates to arm base."""
    inv = np.linalg.inv(base_transform(arm))
    quat = list(kin.quat_wxyz(inv[:3, :3]))
    boxes = {'known_table': dict(pose=[*list((inv @ [0, -.05, .74, 1])[:3]), *quat],
                                      dims=[1.4, 1.1, .05])}
    for box in obstacles:
        name = box['name']
        if not isinstance(name, str) or not name.strip() or name in boxes:
            raise ValueError('obstacle names must be nonempty and unique')
        center = vector(box['center_xyz'], 3, 'obstacle center')
        dims = vector(box['size_xyz'], 3, 'obstacle size')
        if np.any(dims <= 0):
            raise ValueError('estimated obstacle dimensions must be positive metres')
        boxes[name] = dict(pose=[*list((inv @ [*center, 1])[:3]), *quat], dims=dims.tolist())
    return {'cuboid': boxes}


def config_path():
    explicit = os.environ.get('ROBOHARNESS_CUROBO_CONFIG')
    if explicit:
        return Path(explicit).expanduser()
    repo = Path(__file__).resolve().parents[4]
    local = Path(os.environ.get('ROBOHARNESS_CONFIG', repo/'configs/robodojo.local.json'))
    overrides = json.loads(local.read_text()) if local.exists() else {}
    shared = Path(overrides.get('shared_root', repo.parent)).expanduser()
    assets = Path(overrides.get('assets', shared/'RPent/resources/robodojo/Assets')).expanduser()
    return assets/'Robots/x5/curobo.yml'


def prepare_config(source, destination):
    """Patch ONLY an episode-local URDF; shared original assets remain read-only."""
    import yaml

    source = Path(source).resolve()
    cfg = copy.deepcopy(yaml.safe_load(source.read_text())['robot_cfg'])
    k = cfg['kinematics']
    urdf = source.parent/'X5A.urdf'
    tree = ET.parse(urdf)
    for i, name in enumerate(JOINT_NAMES):
        limit = tree.find(f"./joint[@name='{name}']/limit")
        if limit is None:
            raise ValueError(f'X5 URDF lacks {name} limits')
        limit.set('lower', str(kin.JOINT_LIMITS[i][0]))
        limit.set('upper', str(kin.JOINT_LIMITS[i][1]))
    for mesh in tree.findall('.//mesh'):
        filename = mesh.get('filename', '')
        if filename and not Path(filename).is_absolute():
            mesh.set('filename', str(urdf.parent/filename))
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    patched = destination/'X5A-native-limits.urdf'
    tree.write(patched, encoding='utf-8', xml_declaration=True)
    k.update(urdf_path=str(patched), asset_root_path=str(urdf.parent))
    # Finger branches are not part of tool/collision links in this single-arm
    # model. cuRobo prunes them; locking absent branches raises KeyError.
    k.pop('lock_joints', None)
    # The fixed mounting sphere extends ~7mm below the tabletop. It is bolted
    # through that surface; treating it as a moving collision makes every IK fail.
    k['collision_link_names'] = [name for name in k.get('collision_link_names', []) if name != 'base_link']
    k.get('collision_spheres', {}).pop('base_link', None)
    cspace = k.get('cspace', {})
    names = cspace.get('joint_names', [])
    if names:
        indices = [names.index(name) for name in JOINT_NAMES]
        for key, value in list(cspace.items()):
            if isinstance(value, list) and len(value) == len(names):
                cspace[key] = [value[i] for i in indices]
        cspace['joint_names'] = list(JOINT_NAMES)
    return cfg


def planner_device(torch):
    """Map worker physical GPU to the CUDA ordinal visible in this process.

    DEVICE is an explicit logical-device override; GPU is the worker's physical
    index. SAM3 may restrict CUDA_VISIBLE_DEVICES before initializing torch.
    Never change process visibility after CUDA initialization.
    """
    requested = os.environ.get('ROBOHARNESS_CUROBO_DEVICE')
    physical = os.environ.get('ROBOHARNESS_CUROBO_GPU')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if requested is None:
        if physical is not None and visible is not None:
            devices = [item.strip() for item in visible.split(',') if item.strip()]
            if physical not in devices:
                raise RuntimeError(f'cuRobo physical GPU {physical} is not in CUDA_VISIBLE_DEVICES={visible!r}; '
                                   'set ROBOHARNESS_CUROBO_DEVICE to an explicit visible logical device')
            requested = f'cuda:{devices.index(physical)}'
        else:
            requested = f'cuda:{physical or "0"}'
    device = torch.device(requested)
    count = torch.cuda.device_count()
    index = device.index if device.index is not None else (torch.cuda.current_device() if device.type == 'cuda' else -1)
    if device.type != 'cuda' or index < 0 or index >= count:
        raise RuntimeError(f'cuRobo device {requested!r} invalid for {count} visible CUDA devices '
                           f'(CUDA_VISIBLE_DEVICES={visible!r}, worker GPU={physical!r})')
    return f'cuda:{index}'


class CuroboPreview:
    def __init__(self, robot, root):
        self.robot, self.root = robot, Path(root)
        self._planner = None
        self._scene_key = None
        self._last_status = None

    def _solve(self, q, goal, scene):
        # Heavy imports/initialization are lazy: importing the harness allocates no GPU.
        import torch
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose

        if not torch.cuda.is_available():
            raise RuntimeError('cuRobo requires a usable CUDA device')
        device_name = planner_device(torch)
        import warp as wp
        wp.init()
        try:
            warp_device = wp.get_device(device_name)
        except (RuntimeError, ValueError, IndexError) as exc:
            raise RuntimeError(f'cuRobo Warp backend has no usable {device_name}; '
                               'check Warp CUDA build against the NVIDIA driver') from exc
        if not warp_device.is_cuda:
            raise RuntimeError('cuRobo requires a CUDA-enabled Warp backend')
        device = DeviceCfg(device=device_name)
        config = config_path()
        key = json.dumps(dict(scene=scene, config=str(config), device=device_name), sort_keys=True)
        if self._planner is None or key != self._scene_key:
            cfg = MotionPlannerCfg.create(robot=prepare_config(config, self.root),
                scene_model=scene, device_cfg=device, use_cuda_graph=False,
                num_ik_seeds=16, num_trajopt_seeds=2)
            self._planner = MotionPlanner(cfg)
            self._scene_key = key
        tensor = lambda v: torch.tensor(v, device=device_name, dtype=torch.float32)
        pose = Pose(position=tensor([goal[:3, 3].tolist()]),
                    quaternion=tensor([kin.quat_wxyz(goal[:3, :3])]))
        result = self._planner.plan_pose(GoalToolPose.from_poses({'link6': pose}),
            JointState.from_position(tensor([q.tolist()]), joint_names=JOINT_NAMES), max_attempts=2)
        self._last_status = str(getattr(result, 'status', 'no_result'))
        if result is None or not bool(result.success.any().item()):
            return None
        selected = result.get_topk_seeds(1)
        if not bool(selected.success.all().item()):
            return None
        trajectory = selected.interpolated_trajectory
        if trajectory is None:
            trajectory = selected.js_solution
        if trajectory is None:
            raise RuntimeError('cuRobo returned success without a trajectory')
        positions = trajectory.position.detach().cpu().numpy()
        if positions.shape[-1] != 6:
            raise RuntimeError('unexpected cuRobo joint count')
        path = positions.reshape(-1, 6)
        if selected.interpolated_last_tstep is not None and selected.interpolated_trajectory is not None:
            last = int(selected.interpolated_last_tstep.reshape(-1)[0].item())
            path = path[:last]
        return path

    def check(self, xyz, *, arm='right', pitch=None, yaw=None, roll=None, obstacles=()):
        state = self.robot.state().arm(arm)
        angles = [old if new is None else new for old, new in
                  zip((state.pitch, state.yaw, state.roll), (pitch, yaw, roll))]
        q = vector(state.joints, 6, 'current joints')
        goal = link_goal(xyz, arm, *angles)
        scene = scene_boxes(arm, obstacles)
        output = dict(backend='curobo-v2', advisory_only=True, native_steps=0,
                      arm=arm, start_joints=q.tolist(), world_tcp=vector(xyz,3,'xyz').tolist(),
                      goal_link6_in_base=goal.tolist(), modelled_obstacles=list(scene['cuboid']),
                      limitations=LIMITATIONS)
        try:
            path = self._solve(q, goal, scene)
            if path is None:
                return dict(output, status='no_plan_found', planner_status=self._last_status)
            path = np.asarray(path, dtype=float)
            limits = np.array(kin.JOINT_LIMITS)
            if (path.ndim != 2 or path.shape[1] != 6 or len(path) < 1 or
                    not np.isfinite(path).all() or np.any(path < limits[:, 0] - 1e-4) or
                    np.any(path > limits[:, 1] + 1e-4)):
                raise RuntimeError('returned trajectory violates native joint limits')
            if np.max(abs(path[0] - q)) > .02:
                raise RuntimeError('returned trajectory does not begin at current joints')
            # Independent endpoint check catches tool-frame/TCP or joint-order mistakes.
            endpoint = kin.fk(arm, path[-1])
            target = base_transform(arm) @ goal
            position_error = float(np.linalg.norm(kin.tcp(endpoint) - np.asarray(xyz)))
            angle_error = float(np.arccos(np.clip((np.trace(endpoint[:3,:3].T @ target[:3,:3])-1)/2, -1, 1)))
            if position_error > .015 or angle_error > .1:
                raise RuntimeError('returned endpoint fails independent X5 FK/TCP check')
            if len(path) > 1 and np.max(abs(np.diff(path, axis=0))) > .15:
                raise RuntimeError('trajectory waypoint spacing exceeds native joint step')
            # The toolkit binds this validated path to a single-use plan ID.
            return dict(output, status='plan_found', waypoint_count=len(path),
                        joint_path=path.tolist(), position_error_m=position_error,
                        orientation_error_rad=angle_error)
        except (ImportError, OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
            return dict(output, status='unavailable', error=f'{type(exc).__name__}: {exc}')
