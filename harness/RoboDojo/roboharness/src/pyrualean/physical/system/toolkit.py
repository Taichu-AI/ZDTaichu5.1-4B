"""Evidence-aware programs, resumable visual checkpoints and on-demand debugging."""
import ast
import copy
import hashlib
import uuid
from dataclasses import dataclass
import contextlib
import io
import inspect
import json
import math
import os
import re
import time
import traceback

import numpy as np

from ...arms import ArmToolkit, ArmResult, _to_png, _trim
from ..._backend import EpisodeFinished
from ...sandbox import blocked_names
from ..perception import PerceptionTools
from .workspace import POSITION_REFERENCES, Workspace, StateView, plain
from .execution_feedback import execution_issue


class PhysicalTools:
    def __init__(self, owner):
        self._owner = owner
        self._tools = PerceptionTools(owner.robo)
        from .motion import CuroboPreview
        self._motion = CuroboPreview(owner.robo, owner.store.root/'motion')
        self._plans = {}

    def catalog(self):
        result = dict(self._tools.catalog(),
                    describe={'backend': 'public tool signature and result documentation'},
                    get_source={'backend': 'public function and saved-program implementation text',
                                'limitations': 'read-only source; no arbitrary modules, files or live private attributes'},
                    observe={'backend': 'capture current main RGB with evidence ID'},
                    frame={'backend': 'saved RGB by evidence ID; preserves source epoch'},
                    branch_frame={'backend': 'saved independent-branch RGB; never main-scene truth'},
                    show={'backend': 'display current RGB in this execute result'},
                    record_point={'backend': 'RGB + robot state capture',
                                  'limitations': 'records and continues; no automatic verification'},
                    preview_plan={'backend': 'calibrated current-RGB candidate finger overlay',
                                  'limitations': 'approximate wireframe; no depth/occlusion/contact prediction'},
                    check_motion={'backend': 'optional cuRobo v2 read-only preview',
                                  'limitations': 'single arm; execute_plan follows stored waypoints; no finger/held-object/other-arm checking'})

        if self._owner.role == 'actor' and not getattr(self._owner, '_debug_branch', False):
            result.pop('record_point', None)
        for name in ('check_motion', 'preview_plan'):
            result[name]['category'] = 'motion_precheck_and_preview'
        for name in ('describe', 'get_source', 'observe', 'frame', 'branch_frame', 'show', 'record_point'):
            if name in result:
                result[name]['category'] = 'images_and_calibration'
        return result

    def get_source(self, name, include_helpers=True):
        """Read implementation by public API name or saved program_id; no execution.

        Examples: tools.get_3d_depth, robot.move_to, workspace.update_object,
        or the exact program_id of a Debugger-published function. Returns source,
        signature and description; saved functions include preconditions. Selected
        depth interfaces also include the helper computations that implement them.
        Helper/private names in source are explanatory, not new callable APIs.
        Construct new functions with public tools/robot/workspace interfaces.
        """
        from .source import implementation
        return implementation(self._owner,
            {'tools': (type(self), PerceptionTools), 'robot': (Actions,), 'workspace': (StateView,)},
            name, include_helpers)

    def describe(self, name):
        """Read signatures/docs for tools, robot, workspace or programs; never execute.

        Examples: 'get_3d_depth', 'tools.get_3d_depth', 'robot.move_to',
        'workspace.update_object' and 'programs.<exact_program_id>'.
        Use get_source to read the implementation itself.
        """
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)?', name):
            raise ValueError('provide a public name, e.g. tools.get_3d_depth or robot.move_to')
        if '.' in name:
            prefix, local = name.split('.', 1)
            if prefix == 'tools':
                value = self.describe(local)
                return dict(value, name=name)
            # Share the public source resolver's namespace/role restrictions.
            # Return documentation only, never code, private state or an invocation.
            info = self.get_source(name, include_helpers=False)
            return {key: info[key] for key in ('name', 'signature', 'description', 'kind',
                                              'preconditions', 'program_id') if key in info}
        if name == 'record_point' and self._owner.role == 'actor' and not getattr(self._owner, '_debug_branch', False):
            raise ValueError('record_point is Debugger-only')
        method = getattr(type(self), name, None) or getattr(type(self._tools), name, None)
        if not callable(method):
            raise ValueError('unknown public tool: ' + name + '; use robot.NAME or workspace.NAME for other interfaces')
        signature = inspect.signature(method)
        signature = signature.replace(parameters=[p for p in signature.parameters.values() if p.name != 'self'])
        value = dict(name=name, signature=str(signature), description=inspect.getdoc(method) or '')
        if name == 'back_project' and getattr(self._tools, '_depth_mode', 'geometry') == 'da3_only':
            value.update(description='Disabled in DA3-only mode. Use back_project_da(row,col,camera) for direct RGB-pixel DA3 projection without SAM.',
                         result_type='disabled', fields=[], access='Use back_project_da; no native geometry fallback.')
            return value
        if name == 'get_3d' and getattr(self._tools, '_depth_mode', 'geometry') == 'da3_only':
            value.update(description=inspect.getdoc(type(self._tools).get_3d_da), result_type='dict',
                         fields=['found','valid','xyz','depth_m','point_type','source','camera','step','metric_scale_valid','scale_basis','reason'],
                         access='String-key indexing/get; inspect valid before using xyz; visible surface, not volume center.')
            return value
        if name in ('get_3d', 'back_project', 'get_3d_multiview', 'back_project_multiview'):
            from dataclasses import fields
            from ...robodojo_xpl_rgb import ObjectSight, SeenPoint
            kind = ObjectSight if name in ('get_3d', 'get_3d_multiview') else SeenPoint
            value.update(result_type=kind.__name__, fields=[f.name for f in fields(kind)],
                         result_description=(inspect.getdoc(kind) or "").replace("``locate``", "``get_3d``"),
                         access='Attributes or string-key indexing/get; unavailable geometry remains None.')
        if name in ('back_project_da', 'back_project_depth'):
            value.update(result_type='dict', fields=['valid','xyz','depth_m','pixel_rc','point_type','source','camera','step','segmentation_used','metric_scale_valid','scale_basis','reason'],
                         access='String-key indexing/get; no SAM or text selector; inspect valid before using xyz.')
        if name in ('get_3d_da', 'get_3d_depth'):
            value.update(result_type='dict', fields=['found','valid','xyz','depth_m','point_type','source','camera','step','metric_scale_valid','scale_basis','reason'],
                         access='String-key indexing/get; inspect valid before using xyz; visible surface, not volume center.')
        if name == 'get_3d':
            value['pixel_result_type'] = 'dict when pixel_rc is supplied; visible_surface_pixel xyz, not ObjectSight.center_xyz'
        if name == 'estimate_depth':
            value.update(result_type='dict', fields=['valid', 'depth_m', 'valid_mask', 'valid_fraction',
                'camera', 'step', 'shape', 'intrinsic_matrix', 'extrinsic_matrix',
                'source', 'depth_type', 'metric_scale_valid', 'reason'])
        if name == 'estimate_size':
            value.update(result_type='dict', fields=['found', 'valid', 'length_m', 'width_m', 'height_m',
                'top_z', 'long_axis_deg', 'grasp_yaw', 'views', 'camera', 'step', 'source', 'size_type', 'reason'])
        from .measurement_binding import BOUND_TOOLS
        if name in BOUND_TOOLS:
            value['signature'] = str(signature.replace(parameters=[*signature.parameters.values(),
                inspect.Parameter('object_id', inspect.Parameter.KEYWORD_ONLY, default=None)]))
            value['description'] += (' Optional object_id writes this measurement to a previously '
                'Actor-bound identity with matching reference; selectors do not establish identity. '
                'Main Actor only; omit object_id for read-only Debugger/branch measurements.')
        return value

    def check_motion(self, xyz, *, arm='right', pitch=None, yaw=None, roll=None, obstacles=None):
        """Find a candidate joint path without moving, using current robot state and RGB-estimated boxes.

        Use for uncertain approaches, constrained placement or large reorientation.
        A plan_found result supplies plan_id for preview_plan and execute_plan.
        This does not align the task object or check fingers/held objects/other arm.
        """
        obstacles = [] if obstacles is None else obstacles
        if not isinstance(obstacles, list):
            raise ValueError('obstacles must be a list of RGB-estimated boxes')
        sources = set(self._owner._inspection_sources)
        for box in obstacles:
            if not isinstance(box, dict):
                raise ValueError('obstacles need name, center_xyz, size_xyz and evidence_ids')
            self._owner.store.require_evidence(box.get('evidence_ids'), current=True)
            sources.update(box['evidence_ids'])
        result = self._motion.check(xyz, arm=arm, pitch=pitch, yaw=yaw, roll=roll, obstacles=obstacles)
        if result['status'] == 'plan_found':
            snapshot = plain(self._owner.robo.state())
            payload = dict(result=copy.deepcopy(result), epoch=self._owner.store.data['epoch'],
                           native_step=self._owner.robo._backend.env_steps(),
                           robot_state=snapshot, sources=sorted(sources),
                           objects=copy.deepcopy(self._owner.store.data['objects']))
            digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            plan_id = 'motion_' + uuid.uuid4().hex[:20]
            payload['digest'] = digest
            payload['used'] = False
            self._plans[plan_id] = payload
            directory = self._owner.store.root/'motion'
            directory.mkdir(parents=True, exist_ok=True)
            (directory/(plan_id+'.json')).write_text(json.dumps(payload, indent=2))
            result = dict(result, plan_id=plan_id, advisory_only=False,
                          execution='stored joint waypoints; native timing, not cuRobo timed replay')
        key = self._owner.store.evidence('motion_preview', result, sorted(sources))
        if self._owner._mode == 'action':
            self._owner.pending.setdefault('measurements', []).append(key)
        self._owner._inspection_sources.add(key)
        return dict(result, evidence_id=key)

    def _validate_plan(self, plan_id):
        plan = self._plans.get(plan_id)
        if plan is None or plan['used']:
            raise ValueError('unknown or already consumed plan; plan again')
        owner = self._owner
        if plan['epoch'] != owner.store.data['epoch'] or plan['native_step'] != owner.robo._backend.env_steps():
            raise ValueError('scene/robot epoch changed since planning; plan again')
        if owner.store.data['objects'] != plan['objects']:
            raise ValueError('workspace geometry/state changed since planning; plan again')
        if plain(owner.robo.state()) != plan['robot_state']:
            raise ValueError('robot state changed since planning; plan again')
        if plan['sources']:
            owner.store.require_evidence(plan['sources'], current=True)
        return plan

    def _consume_plan(self, plan_id):
        plan = self._validate_plan(plan_id)
        owner = self._owner
        plan['used'] = True
        owner.store.event('motion_plan_consumed', plan_id=plan_id, digest=plan['digest'])
        return copy.deepcopy(plan['result'])

    def branch_frame(self, evidence_id, image_name):
        """Read a saved diagnostic-branch image for analysis, never as main-scene truth."""
        from PIL import Image
        row = self._owner.store.read(evidence_id)
        if row['kind'] != 'branch_trial':
            raise ValueError('branch_frame needs a branch_trial evidence ID')
        path = row['value']['images'][image_name]
        self._owner._inspection_sources.add(evidence_id)
        return np.asarray(Image.open(self._owner.store.root/path)).copy()

    def preview_plan(self, plan_id, cameras=None):
        """Display unexecuted fingers, target TCP and path on current camera RGB.

        Compare candidate finger placement with visible object edges or openings;
        return to inspect the images before deciding whether to execute the plan.
        Uses current finger opening and camera poses. No held-object geometry,
        occlusion or contact prediction; a centred gripper does not align a pen tip.
        """
        from .preview import render_preview
        plan = self._validate_plan(plan_id)
        owner = self._owner
        cameras = list(owner.robo.CAMERAS) if cameras is None else cameras
        if not isinstance(cameras, list) or not cameras or any(c not in owner.robo.CAMERAS for c in cameras):
            raise ValueError('cameras must be a nonempty list of existing RGB camera names')
        source = owner.capture('current RGB for unexecuted plan '+plan_id, cameras=cameras)
        result = plan['result']
        opening = owner.robo.state().arm(result['arm']).gripper
        images, views, calibration, errors = {}, {}, {}, {}
        for camera in cameras:
            try:
                rgb = self.frame(source, camera)
                meta = owner.robo.camera_meta(camera)
                overlay, details = render_preview(rgb, meta, result['arm'], result['joint_path'], opening, plan_id)
                filename = f'motion/{plan_id}-{source}-{camera}.png'
                (owner.store.root/filename).write_bytes(_to_png(overlay))
                images[camera], views[camera], calibration[camera] = filename, details, meta
                owner._display(overlay)
            except (ValueError, KeyError, OSError) as exc:
                errors[camera] = f'{type(exc).__name__}: {exc}'
        value = dict(plan_id=plan_id, images=images, views=views, calibration=calibration,
            errors=errors, executed=False, evidence_type='synthetic_plan_overlay',
            source_rgb=source, gripper_opening=opening,
            limitations=['Approximate finger wireframe, not full robot mesh.',
                'Current camera only, including wrist cameras; no future-camera rendering.',
                'No occlusion/depth, object motion, contact or grasp-success prediction.'])
        key = owner.store.evidence('motion_visualization', value, [source])
        if owner._mode == 'action':
            owner.pending.setdefault('measurements', []).append(key)
        return dict(value, evidence_id=key)

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        value = getattr(self._tools, name)
        if not callable(value):
            return value
        def measured(*args, **kwargs):
            object_id = kwargs.pop('object_id', None)
            if object_id is not None:
                from .measurement_binding import validate_binding
                validate_binding(self._owner, object_id, name)
            result = value(*args, **kwargs)
            if self._owner._mode == 'action':
                historical = (name in ('image', 'camera_meta', 'inspect_crop', 'state') and
                    inspect.signature(value).bind(*args, **kwargs).arguments.get('step', -1) != -1)
                if name == 'image':
                    camera = kwargs.get('camera', args[0] if args else 'cam_head')
                    filename = f"m{len(self._owner.store.data['evidence'])+1:04d}-{camera}.png"
                    (self._owner.store.root/filename).write_bytes(_to_png(result))
                    key = self._owner.store.evidence('rgb', dict(label='in-program image',
                        images={camera: filename}, step=self._owner.robo._backend.env_steps(),
                        requested_step=kwargs.get('step', -1)))
                    if historical:
                        self._owner.store.data['evidence'][key]['epoch'] = -1
                        self._owner.store.flush()
                    self._owner._inspection_sources.add(key)
                # Keep provenance and small result metadata, not arrays in JSON.
                if name == 'estimate_depth':
                    # Keep dense maps available to program code, not duplicated
                    # as hundreds of thousands of JSON scalars in the workspace.
                    summary = {key: ({'shape': list(value.shape), 'dtype': str(value.dtype)}
                                    if isinstance(value, np.ndarray) else plain(value))
                               for key, value in result.items()}
                else:
                    summary = ({'shape': list(result.shape)} if hasattr(result, 'shape')
                               else plain(result))
                key = self._owner.store.evidence('measurement', dict(
                    tool=name, result=summary, step=self._owner.robo._backend.env_steps()),
                    sorted(self._owner._inspection_sources))
                if historical:
                    self._owner.store.data['evidence'][key]['epoch'] = -1
                    self._owner.store.flush()
                self._owner._inspection_sources.add(key)
                self._owner.pending.setdefault('measurements', []).append(key)
                if object_id is not None:
                    from .measurement_binding import record_bound_measurement
                    record_bound_measurement(self._owner, object_id, name, result, key)
            return result
        return measured

    def show(self, camera='cam_head'):
        """Append current RGB to this execute response without moving the robot."""
        self._owner._display(self.image(camera))

    def observe(self, label='program observation'):
        """Capture current RGB and return an evidence ID for frame()/workspace.note()."""
        key = self._owner.capture(label)
        self._owner._inspection_sources.add(key)
        return key

    def record_point(self, expected, label=None, cameras=None):
        if self._owner.role != 'debugger' and not getattr(self._owner, '_debug_branch', False):
            raise PermissionError('record_point is Debugger-only')
        """Record a frame/state without stopping. All points return in one tool result."""
        owner = self._owner
        if owner._mode != 'action' or owner.pending is None:
            raise ValueError('record_point belongs inside an act/probe function')
        if not isinstance(expected, str) or not expected.strip():
            raise ValueError('record_point needs an expected observable effect')
        key = owner.capture(label or expected, cameras=cameras)
        point = dict(index=len(owner.pending.setdefault('record_points', [])),
                     label=label or expected, expected=expected, evidence_id=key,
                     epoch=owner.store.data['epoch'], native_step=owner.robo._backend.env_steps(),
                     robot_state=plain(owner.robo.state()))
        owner.pending['record_points'].append(point)
        owner._inspection_sources.add(key)
        owner.store.event('record_point', operation=owner.pending['id'], point=point)
        return key

    def frame(self, evidence_id, camera='cam_head'):
        from PIL import Image
        row = self._owner.store.read(evidence_id)
        if self._owner._mode in ('inspect', 'action'):
            self._owner._inspection_sources.add(evidence_id)
        if row['kind'] != 'rgb':
            raise ValueError('frame requires an RGB evidence ID')
        return np.asarray(Image.open(self._owner.store.root / row['value']['images'][camera])).copy()


@dataclass(frozen=True)
class Checkpoint:
    expected: str
    review: str = 'actor'


class Actions:
    def __init__(self, owner, profile):
        self._owner, self._profile = owner, profile
        self._fault = False
        self._motion_requested = False
        self._checkpoint = None

    def _call(self, method, *args, **kwargs):
        if self._fault:
            raise RuntimeError('fragment already stopped by a controller fault')
        if self._checkpoint is not None:
            raise RuntimeError('use yield robot.checkpoint(...) to pause before further motion')
        if getattr(self._owner, '_readonly_main', False):
            raise PermissionError('Debugger measurements cannot move the paused main scene; use sandbox_trial')
        # A program may bind an object before its first motion. Resolve its
        # declared impact scope here, before any native/controller call.
        try:
            self._owner.store.validate_affected((self._owner.pending or {}).get('affected_objects'))
        except ValueError:
            self._fault = True
            raise
        self._motion_requested = True
        raw = self._owner.robo
        start = len(raw._ledger)
        try:
            result = getattr(raw, method)(*args, **kwargs)
        except BaseException:
            self._fault = True
            raise
        finally:
            # A later measurement/note in the SAME program must see the new epoch.
            if any(r.stateful for r in raw._ledger.records[start:]):
                affected = (self._owner.pending or {}).get('affected_objects')
                if self._fault or any(not r.ok or r.error or r.summary.get('blocked') or
                                      r.summary.get('ik_error') for r in raw._ledger.records[start:]):
                    # A failed execution no longer supports the proposed impact scope.
                    affected = None
                self._owner.store.advance_motion(affected)
                self._owner._inspection_sources = set()
        records = raw._ledger.records[start:]
        for row in records:
            summary = row.summary
            if not row.ok or row.error or summary.get('ik_error') or summary.get('blocked'):
                self._fault = True
                raise RuntimeError('controller rejected or blocked motion; fragment stopped: ' +
                                   json.dumps(plain(summary)))
        # The receipt is execution feedback, not an object-holding certificate.
        return plain(raw.physical.read(result)) if isinstance(result, str) else plain(result)

    def move_to(self, xyz, arm='right', gripper=0, pitch=None, yaw=None, roll=None, path='line'):
        """Move the TCP to world xyz in metres; pitch/yaw/roll are in degrees.

        None preserves the corresponding angle. gripper=0 keeps the opening,
        1 closes and -1 opens. Returns an execution receipt, not proof of a grasp
        or placement. Controller rejection/blockage stops the remaining fragment.
        """
        if self._profile == 'transit':
            return self._call('move_to', xyz, arm=arm, gripper=gripper,
                              pitch=pitch, yaw=yaw, roll=roll, path=path)
        state = self._owner.robo.state().arm(arm)
        start = np.asarray(state.tcp_pos, dtype=float)
        target = np.asarray(xyz, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError('finite world xyz required')
        angles = np.array([state.pitch, state.yaw, state.roll], dtype=float)
        dest = np.array([old if new is None else new for old, new in
                         zip(angles, (pitch, yaw, roll))], dtype=float)
        if not np.isfinite(dest).all():
            raise ValueError('finite angles required')
        delta = (dest - angles + 180) % 360 - 180
        count = max(1, math.ceil(np.linalg.norm(target-start)/.01), math.ceil(max(abs(delta))/5))
        result = None
        for index in range(1, count+1):
            t = index/count
            a = angles + delta*t
            result = self._call('move_to', (start+(target-start)*t).tolist(), arm=arm,
                                gripper=gripper, pitch=float(a[0]), yaw=float(a[1]),
                                roll=float(a[2]), path='line')
        return result

    def execute_plan(self, plan_id):
        """Execute the exact stored waypoint list, with KEEP; never replan from its goal."""
        if self._fault or self._checkpoint is not None:
            raise RuntimeError('fragment faulted or paused')
        plan = self._owner._globals['tools']._consume_plan(plan_id)
        return self._call('execute_joint_plan', arm=plan['arm'],
                          joint_path=plan['joint_path'], start_joints=plan['start_joints'],
                          plan_id=plan_id)

    def set_gripper(self, arm, gripper, opening=None):
        """Set the named arm's gripper: 1 closes, -1 opens, 0 keeps its state.

        opening optionally sets a normalized aperture. Returns a command receipt;
        closure alone does not establish that the intended object is held.
        """
        return self._call('set_gripper', arm, gripper, opening=opening)

    def home(self, arm='both'):
        """Move left, right or both arms toward their initial joint poses.

        Returns an execution receipt. Check held objects and clearance before
        homing; this command does not certify task completion or object support.
        """
        return self._call('home', arm)

    def checkpoint(self, expected, review='debugger'):
        """Yield this value to pause; display alone never pauses execution."""
        if not getattr(self._owner, '_debug_branch', False):
            raise PermissionError('checkpoints belong to the independent Debugger branch')
        if not isinstance(expected, str) or not expected.strip() or review not in ('actor', 'debugger'):
            raise ValueError('checkpoint needs an expected observation and actor/debugger review')
        self._checkpoint = Checkpoint(expected, review)
        return self._checkpoint


def spec(name, description, properties, required=None):
    return dict(name=name, description=description, input_schema=dict(type='object',
        properties=dict(properties), required=list(required) if required is not None else list(properties),
        additionalProperties=False))


S = {'type': 'string'}
IDS = {'type': 'array', 'items': S}
POSITION = {'type': 'object', 'properties': dict(
    xyz={'anyOf': [{'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3},
                   {'type': 'null'}]},
    frame={'type': 'string', 'enum': ['world']}, unit={'type': 'string', 'enum': ['m']},
    reference={'type': 'string', 'enum': list(POSITION_REFERENCES)}, method=S,
    uncertainty_m={'anyOf': [{'type': 'number', 'minimum': 0}, {'type': 'null'}]}),
    'required': ['xyz', 'reference', 'method'], 'additionalProperties': False}
ACT = dict(name=S, code=S, parameters={'type': 'object'}, expected=S, preconditions=S,
           evidence_ids=IDS, profile={'type': 'string', 'enum': ['fine', 'transit']},
           program_id=S, revision_of=S, change_reason=S, description=S,
           review={'type': 'string', 'enum': ['auto', 'debugger']},
           affected_objects={**IDS, 'description': 'Optional impact scope: registered objects; [] for no object impact; omit or ["*"] for unknown/all.'})


class PhysicalToolkit(ArmToolkit):
    def __init__(self, *args, **kwargs):
        branch_lifecycle = kwargs.pop('_branch_lifecycle', True)
        task_name = kwargs.pop('task_name', None)
        memory_root = kwargs.pop('task_memory_root', None)
        if task_name and memory_root is None:
            memory_root = os.environ.get('ROBOHARNESS_TASK_MEMORY_ROOT')
        super().__init__(*args, **kwargs)
        self.store = Workspace(self.workspace / 'physical', task_name=task_name, memory_root=memory_root)
        self.role = 'actor'
        from .branch import BranchTrials
        self.branches = BranchTrials(self)
        from .replay import enable_replay
        enable_replay(self.robo._backend.toolkit)
        self.pending = None
        from .debugging import DebugProblems
        self.debugging = DebugProblems(self)
        self._debug_parents = []
        self._inspection_sources = set()
        self.last_judgment = None
        self.require_model_annotations = False
        self._mode = 'idle'
        self._continuation = None
        self._globals.pop('robo', None)
        self._globals.update(tools=PhysicalTools(self), workspace=StateView(self.store, self))
        # Module imports and open() must not become a second control surface.
        self._globals['__builtins__'] = dict(self._builtins)
        self._globals['__builtins__'].pop('open', None)
        self._globals['__builtins__'].pop('getattr', None)
        self._globals['__builtins__'].pop('setattr', None)
        self.robo._system_guard = self._guard
        if branch_lifecycle:
            from .reuse import install_branch_reuse
            install_branch_reuse(self)

    def _guard(self):
        if self._mode != 'action':
            raise PermissionError('robot motion is available only inside an execute function')
        if self.role == 'debugger' and getattr(self.robo._backend.toolkit, 'branch_factory', None) and not getattr(self, '_debug_branch', False):
            raise PermissionError('Debugger cannot move the paused main scene; use sandbox_trial')

    def get_tools_spec(self):
        result = [spec('execute', 'Run a named Python function for measurement, computation and/or robot motion. '
                       'No need to classify the program. Actual commands determine whether an operation is recorded. '
                       'robot, tools and workspace are injected globals. Define def name(**task_parameters), without a robot parameter. Use program_id and empty code to reuse a saved function.',
                       ACT, required=['name', 'code', 'expected'])]
        if getattr(self, '_debug_branch', False):
            result += [spec('resume', 'Internal branch continuation.', dict(operation=S, evidence_ids=IDS, explanation=S))]
        if self.role == 'actor':
            result += [spec('complete', 'End after an evidence-based claim that the full task is complete. Not an official success verdict; no failure/give-up option.', dict(summary=S, evidence_ids=IDS, experience=S), required=['summary','evidence_ids'])]
            result += [spec('debug', 'Delegate a local physical-effect problem to Debugger, which owns diagnosis, candidate revision and independent testing. Actor handles global planning, normal operations and reuse of tested repairs, not repeated local physical trials. Ordinary Actor code/zero-step target corrections remain local. Before a high-risk action, supply name/code/expected/preconditions and optional parameters to rehearse that candidate independently; it is NOT executed in main.',
                            dict(operation=S, evidence_ids=IDS, reason=S, name=S, code=S, expected=S, preconditions=S, parameters={'type':'object'}), required=['reason'])]
        if self.role == 'debugger':
            result += [spec('reset', 'Discard the independent trial and its Python locals/continuation. Keep the same rehearsal/repair starting point, evidence, candidates and spent budget. Restoration is deferred until the next sandbox_trial; this returns no restored images.', dict(reason=S))]
            result += [spec('sandbox_resume', 'Continue the paused independent trial after reviewing checkpoint images. Does not move the main scene.', dict(explanation=S)),
                       spec('sandbox_trial', 'Test a candidate in an independent scene initialized by state copy or bounded native-command replay and RGB validation. Main stays paused. Up to 6 independent trials per starting scene, shared with sandbox_batch, 120 candidate steps each; replay uses the separately configured episode prefix limit reported by initialization. Debugger may use record_point or yield robot.checkpoint; use sandbox_resume to continue the same paused branch without replay. Return images, initialization method and candidate program ID.',
                            dict(name=S,code=S,parameters={'type':'object'},expected=S,preconditions=S)),
                       spec('sandbox_batch', 'Test several complete candidates independently from the same frozen handoff start; each spends one shared per-state trial. parallelism (1-10) controls workers, not candidate count; GPU admission may serialize them. Each candidate has separate workspace, initialization validation, receipt and requested images. No yield supported; use sandbox_trial/resume for checkpoints. Review the combined results and publish the exact chosen trial_evidence.',
                            dict(candidates={'type':'array','minItems':1,'maxItems':6,'items':{'type':'object','properties':dict(name=S,code=S,parameters={'type':'object'},expected=S,preconditions=S),'required':['name','code','parameters','expected','preconditions'],'additionalProperties':False}},parallelism={'type':'integer','minimum':1,'maximum':10})),
                       spec('publish_repair', 'After reviewing branch RGB, return tested candidate function and conditional experience to actor. This does not certify success in main environment.',
                            dict(trial_evidence=S,candidate=dict(type='string',description='Exact submitted sandbox_trial or sandbox_batch candidate name, not a program ID or trial label. Omit to publish the latest trial.'),experience=S,applicability=S,description=S), required=['experience','applicability'])]
            result += [spec('handoff', 'Return needs_replan only after actual physical testing supports that the current operation route cannot work: tried, ruled_out, remaining_obstacle and change_required are required. Actor then seeks a different overall task plan; do not ask it to tune the same local coordinates/angles. Uncertainty, partial progress, candidate code/IK errors or depleted resources do not establish route failure. Report initialization/service failure as infrastructure_blocked, or truly depleted shared trial/tool allowance as budget_exhausted, with remaining_obstacle. no_repair_needed is for a mistaken request needing no physical investigation. Publish a supported full repair with publish_repair instead. Same-problem reentry preserves history and spent quota.',
                            dict(reason=S, outcome={'type':'string','enum':['needs_replan','infrastructure_blocked','budget_exhausted','no_repair_needed']},
                                 tried=S, ruled_out=S, remaining_obstacle=S, change_required=S), required=['reason','outcome'])]
            if getattr(self.robo._backend.toolkit, 'branch_factory', None):
                result = [tool for tool in result if tool['name'] != 'resume']
        result = copy.deepcopy(result)
        for tool in result:
            automatic = {'debug': ('operation', 'evidence_ids'), 'resume': ('operation', 'evidence_ids'),
                         'execute': ('evidence_ids',), 'act': ('evidence_ids',), 'probe': ('evidence_ids',),
                         'complete': ('evidence_ids',), 'publish_repair': ('trial_evidence',)}.get(tool['name'], ())
            for key in automatic:
                tool['input_schema']['properties'].pop(key, None)
                if key in tool['input_schema']['required']:
                    tool['input_schema']['required'].remove(key)
            if tool['name'] in ('execute', 'act', 'probe'):
                tool['input_schema']['required'] = [k for k in tool['input_schema']['required']
                    if k not in ('profile', 'program_id', 'revision_of', 'change_reason', 'parameters')]
        return result

    def bind_context(self, name, args):
        """Bind internal IDs to actual current evidence, never ask the model to copy them."""
        args = dict(args)
        if name in ('execute', 'act', 'probe'):
            for key, default in dict(profile='transit', program_id='', revision_of='', change_reason='', parameters={}, preconditions='Check current scene before acting.').items():
                args.setdefault(key, default)
        if name in ('execute', 'act', 'probe', 'debug', 'resume', 'complete'):
            images = [key for key, row in self.store.data['evidence'].items()
                      if row['epoch'] == self.store.data['epoch'] and row['kind'] == 'rgb'
                      and row['value'].get('images') and not self.store.non_main_evidence(key)]
            if self.require_model_annotations or 'evidence_ids' not in args:
                args['evidence_ids'] = images[-1:]
        if name == 'debug':
            if args.get('code'):
                args.pop('operation', None)
            elif self.require_model_annotations or 'operation' not in args:
                args['operation'] = next(reversed(self.store.data['operations']), '')
        if name == 'resume' and (self.require_model_annotations or 'operation' not in args):
            args['operation'] = (self._continuation or {}).get('operation', '')
        if name == 'publish_repair' and not args.get('candidate') and (self.require_model_annotations or 'trial_evidence' not in args):
            trials = [key for key, row in self.store.data['evidence'].items()
                      if row['kind'] == 'branch_trial' and self.pending
                      and row['value'].get('main_operation') == self.pending['id']
                      and row['epoch'] == self.store.data['epoch']]
            if not trials:
                raise ValueError('no current sandbox trial to publish')
            args['trial_evidence'] = trials[-1]
        return args

    def review_observation(self, name, args, *, required=False):
        """Save public prose without converting free text or continuation into success."""
        observation = args.get('observation')
        if observation is None and not required:
            return None
        if not isinstance(observation, str) or not observation.strip():
            raise ValueError('Observation must be nonempty plain text')
        op = next(reversed(self.store.data['operations'].values()), None)
        review = dict(description=observation, role=self.role, action=name,
                      operation=op['id'] if op else None,
                      evidence_ids=args.get('evidence_ids', []), verdict=None)
        # Choosing debug explicitly reports a problem; other tools do not imply success.
        if name == 'debug':
            review['verdict'] = 'rehearsal_requested' if args.get('code') else 'debug_requested'
            if args.get('code'):
                review['operation'] = None  # A proposed action is not a verdict on its predecessor.
        self.store.event('observation_review', **review)
        return review

    def _validate(self, code, action=False, name=None):
        tree = ast.parse(code)
        if self.role == 'actor' and not getattr(self, '_debug_branch', False):
            if any(isinstance(n, (ast.Yield, ast.YieldFrom)) or
                   (isinstance(n, ast.Attribute) and n.attr in ('checkpoint', 'record_point'))
                   for n in ast.walk(tree)):
                raise ValueError('record_point and checkpoints are Debugger-only; Actor reviews the completed program in Observation')
        denied = blocked_names(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith('_'):
                denied.append(node.attr)
            if isinstance(node, ast.Name) and node.id in (
                {'robo', 'getattr', 'setattr'} if action else {'robot', 'robo', 'getattr', 'setattr'}):
                denied.append(node.id)
        if denied:
            raise PermissionError('unavailable capability: ' + ', '.join(sorted(set(denied))))
        if action:
            functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            if len(functions) != 1 or functions[0].name != name or not name.isidentifier() or name.startswith('_'):
                raise ValueError('define exactly the named action function')
            if any(not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)) for n in tree.body):
                raise ValueError('action source contains definitions/imports only; harness invokes the function')
            if any(isinstance(n, ast.Call) for default in functions[0].args.defaults for n in ast.walk(default)):
                raise ValueError('action default parameters must not execute code')
            if functions[0].decorator_list:
                raise ValueError('function must have no decorators')
        return tree

    def capture(self, label, cameras=None):
        images, errors = {}, {}
        cameras = self.robo.CAMERAS if cameras is None else cameras
        if (not isinstance(cameras, (list, tuple)) or not cameras or
                any(c not in self.robo.CAMERAS for c in cameras)):
            raise ValueError('select one or more of the robot RGB cameras')
        index = len(self.store.data['evidence'])+1
        for camera in dict.fromkeys(cameras):
            try:
                data = _to_png(self.robo.image(camera))
                name = f's{index:04d}-{camera}.png'
                (self.store.root/name).write_bytes(data)
                images[camera] = name
            except Exception as exc:
                errors[camera] = str(exc)
        return self.store.evidence('rgb', dict(label=label, images=images, errors=errors,
                                             step=self.robo._backend.env_steps()))

    def evidence_images(self, ids):
        result = []
        for key in ids:
            row = self.store.read(key)
            if row['kind'] == 'rgb':
                for camera, name in row['value']['images'].items():
                    result.append((key+'-'+camera, (self.store.root/name).read_bytes()))
        return result

    def operation_images(self, op, *, include_archived=False):
        """Return requested diagnostic frames; ordinary RGB stays archived.

        Like coding's on-demand image policy, movement or measurement alone
        does not request images. record_point/checkpoint explicitly do.
        """
        ids = ([op['before']] if include_archived else [])
        ids += [p['evidence_id'] for p in op.get('record_points', [])]
        if include_archived or op.get('continuation_status') == 'paused':
            ids.append(op['after'])
        return self.evidence_images(list(dict.fromkeys(ids)))

    def _run(self, code, namespace, action=None, continuation=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        error, value = None, None
        generator = None
        execution_end = None
        try:
            if getattr(self, '_batch_thread', False):
                # sys.stdout redirection is process-global and unsafe across
                # independent concurrent runners. Candidate print is local.
                builtins = dict(namespace['__builtins__'])
                original_print = builtins['print']
                def local_print(*values, **kwargs):
                    kwargs.setdefault('file', stdout)
                    return original_print(*values, **kwargs)
                builtins['print'] = local_print
                namespace['__builtins__'] = builtins
                output_scope = contextlib.nullcontext()
                error_scope = contextlib.nullcontext()
            else:
                output_scope = contextlib.redirect_stdout(stdout)
                error_scope = contextlib.redirect_stderr(stderr)
            with output_scope, error_scope:
                if continuation is None:
                    tree = ast.parse(code)
                    tail = tree.body.pop() if not action and tree.body and isinstance(tree.body[-1], ast.Expr) else None
                    exec(compile(tree, '<physical cell>', 'exec'), namespace)
                    if action:
                        fn = namespace[action['name']]
                        # Read-only compatibility for previously saved function versions.
                        positional = [namespace['robot']] if next(iter(inspect.signature(fn).parameters), None) == 'robot' else []
                        value = fn(*positional, **action['parameters'])
                    elif tail:
                        value = eval(compile(ast.Expression(tail.value), '<physical result>', 'eval'), namespace)
                else:
                    value = continuation
                if action and inspect.isgenerator(value):
                    generator = value
                    try:
                        yielded = next(generator)
                    except StopIteration as end:
                        value = end.value
                    else:
                        if not isinstance(yielded, Checkpoint) or yielded is not namespace['robot']._checkpoint:
                            raise ValueError('action generators may only yield robot.checkpoint(...)')
                        self._continuation = dict(generator=generator, namespace=namespace,
                                                  operation=self.pending['id'], epoch=self.store.data['epoch'])
                        self.pending['checkpoint'] = plain(yielded)
                        self.pending['continuation_status'] = 'paused'
                        self.pending['expected'] = yielded.expected
                        value = {'paused': True, 'checkpoint': plain(yielded)}
                if action and namespace['robot']._checkpoint and not self._continuation:
                    raise ValueError('checkpoint must be yielded to pause the program')
        except EpisodeFinished as exc:
            status = self.robo._backend.toolkit._primitives.env.get_status()
            step, limit = status.get('step'), status.get('step_limit')
            exhausted = isinstance(step, (int, float)) and isinstance(limit, (int, float)) and step >= limit
            cause = ('native_step_limit' if exhausted else 'native_environment_end')
            if exc.reason in ('timeout', 'cancelled'):
                clock = getattr(self, '_budget_clock', None)
                cause = (clock.reason() if clock else None) or str(exc.reason)
            execution_end = dict(cause=cause, native_step=step, native_step_limit=limit,
                remaining_code_executed=False,
                meaning='Execution stopped. Native environment end alone does not establish budget exhaustion or object-task success; inspect the images.')
            error = 'EpisodeFinished: '+cause
        except Exception:
            error = _trim(traceback.format_exc(), 4000)
        if error and generator is not None:
            namespace['robot']._fault = True
            try:
                generator.close()
            except BaseException:
                pass
        result = dict(stdout=_trim(stdout.getvalue()), stderr=_trim(stderr.getvalue()),
                      value=plain(value), exception=error)
        if execution_end is not None:
            result['execution_end'] = execution_end
        return result

    def _execute(self, args):
        """One public entry; preserve pending diagnosis/continuation for pure measurements."""
        pending, continuation, role = self.pending, self._continuation, self.role
        self._continuation = None
        self._readonly_main = role == 'debugger' and bool(getattr(self.robo._backend.toolkit, 'branch_factory', None))
        before = len(self.store.data['operations'])
        try:
            value, images = self._act(args, unified=True)
            if value.get('execution_kind') == 'measurement':
                self.pending, self._continuation, self.role = pending, continuation, role
            elif continuation is not None:
                new = self._continuation
                self._continuation = continuation
                self.discard_continuation('replaced by a new operation')
                self._continuation = new
            return value, images
        except BaseException:
            if len(self.store.data['operations']) == before:
                self.pending, self._continuation, self.role = pending, continuation, role
            raise
        finally:
            self._readonly_main = False

    def _inspect(self, args):
        self._validate(args['code'])
        before = self.capture('inspection')
        self._mode = 'inspect'
        self._inspection_sources = {before}
        try:
            output = self._run(args['code'], self._globals)
        finally:
            self._mode = 'idle'
        key = self.store.evidence('inspection', dict(purpose=args['purpose'], code=args['code'], **output), sorted(self._inspection_sources))
        (self.store.root / (key + '_inspection.py')).write_text(args['code'])
        self.store.event('inspection', role=self.role, evidence=key, capture=before)
        displayed, self._displayed = self._displayed, []
        images = [(f'display_{i}', _to_png(v)) for i,v in enumerate(displayed)]
        return dict(**output, evidence_id=key, observation_id=before), images

    def _act(self, args, diagnostic=False, unified=False):
        if diagnostic and (self.role != 'debugger' or not self.pending or args.get('revision_of') or args.get('program_id')):
            raise ValueError('probe needs a pending debugger operation and empty revision_of/program_id')
        if self.role == 'debugger' and not diagnostic and not unified and args.get('revision_of') != self.pending['program']:
            raise ValueError('debugger repairs must name the pending program in revision_of')
        expected = args['expected']
        parent_op = None
        if args.get('revision_of'):
            parents = [o for o in self.store.data['operations'].values() if o['program'] == args['revision_of']]
            if not parents:
                raise ValueError('repair parent needs an executed operation; otherwise define a new function')
            parent_op = parents[-1]
            expected = parent_op.get('function_expected', parent_op['expected'])
        repairing_probe = bool(self.role == 'debugger' and self.pending and
                               self.pending.get('kind') == 'probe' and not diagnostic)
        diagnostic_parent = (self.pending if diagnostic else
                             self._debug_parents[-1] if repairing_probe else None)
        self.store.require_evidence(args['evidence_ids'], current=True)
        affected = args.get('affected_objects')
        self.store.validate_affected(affected, registered=False)
        if affected is None or all(name == '*' or name in self.store.data['objects'] for name in affected):
            self.store.validate_affected(affected)
        if not args['expected'].strip() or not args['preconditions'].strip():
            raise ValueError('explicit expected effect and preconditions required')
        if args.get('review', 'auto') not in (None, 'auto', 'debugger'):
            raise ValueError('review must be auto or debugger')
        if args['profile'] not in ('fine', 'transit'):
            raise ValueError('unknown motion profile')
        key = args.get('program_id')
        if key:
            row = self.store.data['programs'][key]
            if args['code'] or args.get('revision_of') or row['status'] not in ('visually_verified', 'branch_tested_candidate', 'branch_supported_main_candidate', 'executed_unverified', 'diagnostic_completed'):
                suggestions = [note.get('reuse_arguments') for note in self.store.data['memory'].values()
                               if isinstance(note, dict) and note.get('source_program_id') == key
                               and note.get('reuse_arguments')]
                hint = ('; published replacement: '+json.dumps(suggestions[-1])) if suggestions else ''
                raise ValueError('reuse requires empty code/revision_of and an executed or branch-tested function; '
                                 f'selected {key} has status={row["status"]}; recheck preconditions'+hint)
            code, name = row['code'], row['name']
        else:
            code, name = args['code'], args['name']
            self._validate(code, action=True, name=name)
            if args.get('revision_of') and not args.get('change_reason', '').strip():
                raise ValueError('repair needs an evidence-based change_reason')
            key = self.store.program(name, code, args['preconditions'], args.get('revision_of',''), args.get('change_reason',''))
            if args.get('description'):
                self.store.data['programs'][key]['description'] = args['description']
        self._validate(code, action=True, name=name)
        # Reject bad parameter bindings before the robot moves.
        validation = {'__builtins__': self._globals['__builtins__'], 'np': np, 'math': math}
        exec(compile(ast.parse(code), '<action signature>', 'exec'), validation)
        signature = inspect.signature(validation[name])
        signature.bind(*([None] if next(iter(signature.parameters), None) == 'robot' else []), **args['parameters'])
        self.discard_continuation('replaced by a new action/repair')
        before = self.capture('before action')
        opid = f"a{len(self.store.data['operations'])+1:04d}"
        op = dict(id=opid, program=key, code=code, parameters=args['parameters'], expected=expected,
                  kind='probe' if diagnostic or repairing_probe else 'action',
                  diagnostic_for=diagnostic_parent['id'] if diagnostic_parent else None,
                  repair_of_operation=parent_op['id'] if parent_op else None,
                  proposed_expected=args['expected'],
                  preconditions=args['preconditions'], evidence_ids=args['evidence_ids'], before=before,
                  actor=self.role, reused=bool(args.get('program_id')), profile=args['profile'],
                  function_expected=expected, review=args.get('review') or 'auto', segment=1,
                  affected_objects=args.get('affected_objects'), record_points=[])
        self.store.data['operations'][opid] = op
        if diagnostic:
            self._debug_parents.append(diagnostic_parent)
        self.pending = op
        if not unified:
            self.store.event('action_started', operation=opid, program=key, role=self.role)
        action_api = Actions(self, args['profile'])
        namespace = {'__builtins__': self._globals['__builtins__'], '__name__': '__action__',
                     'robot': action_api, 'tools': self._globals['tools'],
                     'workspace': self._globals['workspace'], 'display': self._display,
                     'np': np, 'math': math}
        return self._execute_operation(op, namespace, unified=unified)

    def _execute_operation(self, op, namespace, generator=None, unified=False):
        start = len(self.robo._ledger)
        action_api = namespace['robot']
        self._inspection_sources = {op['before']}
        self._mode = 'action'
        try:
            output = self._run(op['code'], namespace,
                               dict(name=self.store.read(op['program'])['name'], parameters=op['parameters']),
                               continuation=generator)
            if not output['exception']:
                try:
                    self.store.validate_affected(op.get('affected_objects'))
                except ValueError as exc:
                    output['exception'] = str(exc)
            if action_api._fault and not output['exception']:
                output['exception'] = 'action function swallowed a controller fault; not verified'
        finally:
            self._mode = 'idle'
            op['after'] = self.capture('checkpoint' if self._continuation else 'after action')
            op['commands'] = [plain(r) for r in self.robo._ledger.records[start:] if r.stateful]
        issue = execution_issue(op['commands'])
        if issue:
            output['execution_issue'] = issue
        measurement_only = (not action_api._motion_requested and not op['commands'] and
                            not self._continuation and
                            (not output['exception'] or getattr(self, '_readonly_main', False)))
        if unified and measurement_only:
            # Measurement-only programs must not replace the latest physical action,
            # consume its debugging context, or certify its outcome.
            self.store.data['operations'].pop(op['id'])
            if not op['reused']:
                self.store.data['programs'][op['program']]['status'] = (
                    'diagnostic_failed' if output['exception'] else 'diagnostic_completed')
            key = self.store.evidence('inspection', dict(code=op['code'], program=op['program'],
                purpose=op['expected'], **output), sorted(self._inspection_sources))
            if any(self.store.read(source)['epoch'] != self.store.data['epoch']
                   for source in self._inspection_sources):
                # An aggregate containing historical data must not launder it into
                # current evidence. Fresh RGB can still be cited independently.
                self.store.data['evidence'][key]['epoch'] = -1
            self.store.event('measurement_finished', evidence=key, role=op['actor'])
            displayed, self._displayed = self._displayed, []
            images = self.operation_images(op) + [(f'display_{i}', _to_png(v)) for i,v in enumerate(displayed)]
            return dict(**output, execution_kind='measurement', evidence_id=key, program_id=op['program']), images
        if unified:
            self.store.event('action_started', operation=op['id'], program=op['program'], role=op['actor'])
        op['output'] = output
        op['complete'] = not bool(self._continuation or output['exception'])
        if op['complete']:
            self.store.data['programs'][op['program']]['status'] = 'executed_unverified'
        if output['exception']:
            self.discard_continuation('execution error')
            self.store.data['programs'][op['program']]['status'] = 'execution_failed'
        # Repairs and diagnostic experiments stay with the debugger; routine actor
        # execution has no mandatory second model invocation.
        trigger = ('debugger_execution' if op['actor'] == 'debugger' else
                   'requested_review' if op['review'] == 'debugger' or
                   op.get('checkpoint', {}).get('review') == 'debugger' else None)
        op['debug_trigger'] = trigger
        self.role = 'debugger' if trigger else 'actor'
        op['next_role'] = self.role
        if not trigger and not self._continuation:
            self.pending = None
        self.store.event('action_finished', operation=op['id'], next_role=self.role,
                         paused=bool(self._continuation), debug_trigger=trigger)
        displayed, self._displayed = self._displayed, []
        images = self.operation_images(op)
        images += [(f'display_{i}', _to_png(v)) for i, v in enumerate(displayed)]
        # Keep compact fault feedback before the potentially long operation
        # journal, so the model's bounded tool text does not hide the cause.
        return dict(**output, operation=op, execution_kind='operation'), images

    def discard_continuation(self, reason):
        saved, self._continuation = self._continuation, None
        if saved is None:
            return
        # A generator's finally blocks must not perform hidden robot motions on close.
        saved['namespace']['robot']._fault = True
        op = self.store.data['operations'][saved['operation']]
        op['continuation_status'] = 'discarded'
        prior_mode, self._mode = self._mode, 'idle'
        try:
            saved['generator'].close()
        except BaseException:
            pass
        finally:
            self._mode = prior_mode
        self.store.event('continuation_discarded', operation=op['id'], reason=reason)

    def _resume(self, args):
        if not getattr(self, '_debug_branch', False):
            raise PermissionError('Only an independent Debugger branch can resume a checkpoint')
        saved = self._continuation
        if not saved or args['operation'] != saved['operation']:
            raise ValueError('resume must name the currently paused operation')
        previous = self.store.data['operations'][saved['operation']]
        if previous.get('judgment', {}).get('status') in ('mismatch', 'unknown'):
            raise ValueError('unresolved checkpoint requires diagnosis/replanning, not resume')
        if saved['epoch'] != self.store.data['epoch']:
            raise ValueError('scene changed after checkpoint; replace the program instead of resuming')
        self.store.require_evidence(args['evidence_ids'], current=True)
        if not args['explanation'].strip():
            raise ValueError('explain the observed checkpoint result before resuming')
        if not any(int(e[1:]) >= int(previous['after'][1:]) for e in args['evidence_ids']):
            raise ValueError('resume needs post-checkpoint evidence')
        previous['checkpoint_acceptance'] = dict(assessed_by=self.role, **plain(args))
        previous['continuation_status'] = 'resumed'
        op = {k: previous[k] for k in ('program','code','parameters','preconditions','profile','review','function_expected','affected_objects')}
        op.update(id=f"a{len(self.store.data['operations'])+1:04d}", expected=previous['function_expected'],
                  proposed_expected=previous['function_expected'], evidence_ids=args['evidence_ids'],
                  before=self.capture('before continuation'), actor=self.role, kind=previous['kind'], reused=False,
                  diagnostic_for=previous.get('diagnostic_for'),
                  resumed_from=previous['id'], root_operation=previous.get('root_operation',previous['id']),
                  segment=previous['segment']+1, record_points=[])
        self._continuation = None
        saved['namespace']['robot']._checkpoint = None
        self.store.data['operations'][op['id']] = op
        self.pending = op
        self.store.event('action_resumed', operation=op['id'], resumed_from=previous['id'])
        return self._execute_operation(op, saved['namespace'], saved['generator'])

    def _debug(self, args):
        if any(args.get(key) for key in ('code', 'name', 'expected', 'preconditions', 'parameters')):
            return self._rehearse(args)
        op = self.store.data['operations'].get(args['operation'])
        if not op or not args['reason'].strip():
            raise ValueError('debug needs a saved operation and a concrete unresolved question')
        self.store.require_evidence(args['evidence_ids'], current=True)
        if self.store.read(op['after'])['epoch'] != self.store.data['epoch']:
            raise ValueError('operation is stale after later motion; diagnose the latest operation')
        self.pending, self.role = op, 'debugger'
        op['next_role'] = 'debugger'
        op.update(main_epoch=self.store.data['epoch'], main_native_step=self.robo._backend.env_steps())
        op['debug_request'] = plain(args)
        op['debug_trigger'] = 'actor_request'
        op['debug_request_observation'] = args.get('observation', '')
        problem = self.debugging.request(op)
        self.store.data['programs'][op['program']]['status'] = 'needs_repair'
        self.store.event('debug_requested', **plain(args))
        return dict(operation=op['id'], problem_id=problem['id'], reason=args['reason'],
                    owner='debugger', next_action='Debugger diagnoses, develops and tests the local repair.'), []

    def _rehearse(self, args):
        if not getattr(self.robo._backend.toolkit, 'branch_factory', None):
            raise ValueError('pre-action rehearsal requires an independent scene backend')
        if not all(isinstance(args.get(key), str) and args[key].strip()
                   for key in ('reason', 'name', 'code', 'expected', 'preconditions')):
            raise ValueError('rehearsal needs reason, name, code, expected and preconditions')
        if not isinstance(args.get('parameters', {}), dict):
            raise ValueError('rehearsal parameters must be an object')
        self._validate(args['code'], action=True, name=args['name'])
        self.store.require_evidence(args['evidence_ids'], current=True)
        self.branches.assert_budget()
        start = self.capture('pre-action rehearsal starting scene; candidate not executed')
        key = self.store.program(args['name'], args['code'], args['preconditions'],
                                 change_reason='unexecuted high-risk candidate submitted for rehearsal')
        self.store.data['programs'][key]['status'] = 'rehearsal_unexecuted'
        requests = self.store.data.setdefault('rehearsals', {})
        request = dict(id=f"r{len(requests)+1:04d}", kind='rehearsal', actor='actor',
                       program=key, name=args['name'], code=args['code'],
                       parameters=copy.deepcopy(args.get('parameters', {})),
                       expected=args['expected'], preconditions=args['preconditions'],
                       reason=args['reason'], before=start, after=start, not_executed=True,
                       main_epoch=self.store.data['epoch'], main_native_step=self.robo._backend.env_steps(),
                       next_role='debugger')
        requests[request['id']] = request
        self.pending, self.role = request, 'debugger'
        self.debugging.request(request)
        self.store.event('rehearsal_requested', request=request)
        return dict(request=request, candidate_executed_in_main=False), []

    def _judge(self, args, assessor='debugger', route=True):
        if self.role != 'debugger' or not self.pending:
            raise ValueError('no pending debug operation')
        if args['status'] not in ('matched','mismatch','unknown'):
            raise ValueError('invalid verdict')
        self.store.require_evidence(args['evidence_ids'])
        if any(self.store.non_main_evidence(e) for e in args['evidence_ids']):
            raise ValueError('branch/preview evidence cannot certify a main-scene operation')
        after = self.pending['after']
        def descends(key):
            return key == after or any(descends(p) for p in self.store.data['evidence'][key]['sources'])
        if not any(descends(e) for e in args['evidence_ids']):
            # Later RGB in the same epoch is also valid post-action evidence.
            if not any(self.store.data['evidence'][e]['epoch'] == self.store.data['epoch'] and
                       int(e[1:]) >= int(after[1:]) for e in args['evidence_ids']):
                raise ValueError('verdict must cite post-action evidence')
        if args['status'] == 'matched' and (self.pending['output']['exception'] or
                not self.store.read(after)['value']['images']):
            raise ValueError('execution error or missing after images cannot certify the function')
        updates = args.get('state_updates', [])
        if not isinstance(updates, list):
            raise ValueError('state_updates must be an array')
        if updates:
            # An older observation cannot refresh object state after an intervening probe.
            fresh = [e for e in args['evidence_ids'] if self.store.read(e)['epoch'] == self.store.data['epoch']]
            self.store.require_evidence(fresh, current=True)
        for update in updates:
            if not isinstance(update, dict) or not isinstance(update.get('name'), str) or not update['name'].strip() or not isinstance(update.get('state'), str) or not update['state'].strip() or update.get('certainty') not in ('observed','uncertain'):
                raise ValueError('each state update needs name, state and observed/uncertain certainty')
            if 'position' in update:
                # Validate the whole batch before changing any object or function.
                self.store.prepare_position(update['position'], fresh)
        for update in updates:
            position = {'position': update['position']} if 'position' in update else {}
            self.store.note(update['name'], dict(state=update['state'], certainty=update['certainty'],
                            assessed_by=assessor, operation=self.pending['id']), fresh, **position)
        args = dict(args, assessed_by=assessor)
        self.pending['judgment'] = plain(args)
        program = self.store.data['programs'][self.pending['program']]
        program['verifications'].append(dict(operation=self.pending['id'], **plain(args)))
        is_probe = self.pending.get('kind') == 'probe'
        # A later experiment may itself establish the goal; do not credit the old function alone.
        success_status = ('checkpoint_verified' if self.pending.get('checkpoint') else
                          'diagnostic_completed' if is_probe else
                          'supported_with_diagnostics' if self.pending.get('diagnostic_probes') else
                          'visually_verified')
        program['status'] = success_status if args['status']=='matched' else 'needs_repair'
        self.last_judgment = dict(operation=self.pending['id'], program=self.pending['program'], **plain(args))
        self.store.event('judgment', **self.last_judgment)
        if not route:
            return self.last_judgment, []
        if is_probe and self.pending.get('checkpoint'):
            # The probe's remaining code has not run. Keep its parent on the stack;
            # debugger can resume the probe after checking this intermediate effect.
            if args.get('handoff_reason'):
                self._handoff(args['handoff_reason'])
        elif is_probe:
            completed_probe = self.pending
            self.pending = self._debug_parents.pop()
            self.pending.setdefault('diagnostic_probes', []).append(completed_probe['id'])
            self.store.event('diagnostic_return', probe=completed_probe['id'], unresolved=self.pending['id'])
        elif args['status'] == 'matched':
            self.pending['next_role'] = 'actor'
            self.role, self.pending = 'actor', None
        elif args.get('handoff_reason'):
            self._handoff(args['handoff_reason'])
        return self.last_judgment, []

    def _handoff(self, reason, *, outcome=None, tried='', ruled_out='', remaining_obstacle='', change_required=''):
        if not self.pending:
            raise ValueError('no pending operation to hand off')
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('handoff needs a concrete reason; it leaves the operation unresolved')
        outcome = self.debugging.validate_return(dict(reason=reason, outcome=outcome,
            tried=tried, ruled_out=ruled_out, remaining_obstacle=remaining_obstacle,
            change_required=change_required))
        if self.pending.get('kind') == 'probe':
            probe = self.pending
            self.discard_continuation('diagnostic checkpoint handed off unresolved')
            self.pending = self._debug_parents.pop()
            self.pending.setdefault('diagnostic_probes', []).append(probe['id'])
        state = self.branches.state_key()
        used = self.branches.budgets.get(self.branches.budget_key(state), 0)
        problem = self.debugging.current()
        value = dict(unresolved=self.pending['id'], reason=reason, outcome=outcome,
                     problem_id=problem['id'], local_repair_supported=False,
                     tested_trial_evidence=self.debugging.physical_trial_evidence(),
                     tried=tried, ruled_out=ruled_out, remaining_obstacle=remaining_obstacle,
                     change_required=change_required, trials_used=used,
                     trials_remaining=max(0, self.branches.max_trials-used),
                     starting_epoch=state[0], starting_native_step=state[1],
                     next_action=('Continue normal task planning; no physical repair was requested by Debugger.'
                         if outcome == 'no_repair_needed' else
                         'The tested local route is blocked. Seek a different overall task plan '
                         'or operation sequence; do not take over local contact/pose parameter trials.'
                         if outcome == 'needs_replan' else
                         'This starting scene has no remaining trial/tool allowance. This is '
                         'not evidence of physical impossibility. Retain the findings and '
                         'consider another task route or reuse an already supported program; '
                         'do not immediately redelegate the unchanged scene expecting new trials.'
                         if outcome == 'budget_exhausted' else
                         'The investigation was interrupted by an infrastructure/resource limit, '
                         'not evidence that this operation is physically impossible. Preserve the '
                         'partial findings; use an available task route or resume when the blocker '
                         'is resolved. Same-problem history and spent quota remain preserved.'),
                     judgment=self.pending.get('judgment'),
                     diagnostic_probes=self.pending.get('diagnostic_probes', []))
        self.pending['returned_to_actor'] = True
        self.debugging.returned(value)
        self.last_handoff = value
        self.last_judgment = dict(operation=self.pending['id'], program=self.pending['program'],
                                  status='unresolved', explanation=reason)
        self.pending['next_role'] = 'actor'
        self.store.event('handoff', **value)
        self.role, self.pending = 'actor', None
        return value

    def execute_tool(self, name, args, *, decision=None):
        started, role = time.monotonic(), self.role
        has_reply_decision = decision is not None
        # Public prose accompanies the tool call; it is not part of its schema.
        # Old direct host calls remain readable without changing archived logs.
        args = dict(args)
        if decision is not None and role == 'actor':
            args.pop('observation', None)
            args.pop('reasoning', None)
            args.update({key: decision[key] for key in ('observation', 'reasoning') if key in decision})
        step = self.robo._backend.env_steps()
        images = []
        try:
            allowed = {t['name'] for t in self.get_tools_spec()}
            if not self.require_model_annotations:
                allowed.update(('inspect', 'act', 'probe'))  # private host/backward-log compatibility only
            if name not in allowed:
                raise ValueError(f'{name} not available to {role}')
            if self.max_turns is not None and len(self.turns) >= self.max_turns and name not in ('handoff',):
                self.turn_budget_exhausted = True
                raise ValueError('tool budget exhausted; only final verification/reporting remains')
            if self.require_model_annotations and role == 'actor' and 'reasoning' in args and (not isinstance(args['reasoning'], str) or not args['reasoning'].strip()):
                raise ValueError('Reasoning must contain a public next-step explanation')
            if 'previous_assessment' in args:
                raise ValueError('Use Observation instead of previous_assessment')
            args = self.bind_context(name, args)
            assessment = self.review_observation(name, args, required=(
                self.require_model_annotations and role == 'actor' and 'observation' in args))
            if name == 'complete':
                self.store.require_evidence(args['evidence_ids'], current=True)
                if not args['evidence_ids'] or not args['summary'].strip():
                    raise ValueError('completion needs current visual evidence and a summary')
                self.completion_claim = dict(summary=args['summary'], evidence_ids=args['evidence_ids'], official_success=None, experience=args.get('experience'))
                self.store.event('completion_claim', **self.completion_claim)
                value = dict(completion_claim=self.completion_claim)
            elif name == 'reset':
                value, images = self.branches.reset(args)
            elif name == 'sandbox_resume':
                value, images = self.branches.resume(args)
            elif name == 'sandbox_batch':
                from .batch import BatchTrials
                value, images = BatchTrials(self.branches).run(args)
            elif name == 'sandbox_trial':
                value, images = self.branches.trial(args)
            elif name == 'publish_repair':
                if args.get('description') is not None and (not isinstance(args['description'],str) or not args['description'].strip()):
                    raise ValueError('description must be nonempty text')
                value, images = self.branches.publish(args)
                if not value.get('error') and value.get('program_id'):
                    try:
                        self.store.publish_program(value['program_id'], args.get('description'),
                            persist=not getattr(self,'_debug_branch',False))
                        self.store.add_skill(args['experience'], value['evidence_ids'], 'lesson',
                            persist=not getattr(self,'_debug_branch',False))
                    except OSError as memory_error:
                        # Preserve the tested local publication if campaign storage fails.
                        value['task_memory_warning'] = type(memory_error).__name__
                        self.store.event('task_memory_warning',error=type(memory_error).__name__)
            elif name == 'execute':
                value, images = self._execute(args)
            elif name == 'inspect':
                value, images = self._inspect(args)
            elif name in ('execute', 'act', 'probe'):
                value, images = self._act(args, diagnostic=name == 'probe')
            elif name == 'handoff':
                value = self._handoff(args['reason'], outcome=args.get('outcome'),
                    **{key: args.get(key, '') for key in ('tried', 'ruled_out', 'remaining_obstacle', 'change_required')})
                self.branches.close('debugger handoff')
            elif name == 'resume':
                value, images = self._resume(args)
            elif name == 'debug':
                value, images = self._debug(args)
        except Exception as exc:
            value = dict(error=f'{type(exc).__name__}: {exc}')
        if 'assessment' in locals() and assessment is not None:
            value['observation_review'] = assessment
        decision = dict(observation=args.get('observation', ''), reasoning=args.get('reasoning', ''),
                        action=name)
        value = dict(value, role=role, next_role=self.role, decision=decision, physical_state=self.store.status())
        if images:
            value['images'] = [name for name,_ in images]
        index = len(self.turns)
        self.turns.append(dict(index=index, tool=name, role=role, next_role=self.role,
                              elapsed_s=round(time.monotonic()-started,3), ok=not(value.get('error') or value.get('exception')),
                              moved=self.robo._backend.env_steps()!=step,
                              env_steps=self.robo._backend.env_steps()-step, sandbox_flags=[]))
        logged_args = dict(args)
        if has_reply_decision:
            logged_args.pop('observation', None)
            logged_args.pop('reasoning', None)
        self.store.event('tool_result', turn=index, role=role, tool=name, arguments=logged_args, result=value)
        from .feedback import BranchArmResult
        if name in ('sandbox_trial', 'sandbox_resume', 'sandbox_batch'):
            branch_images = None
            key = value.get('evidence_id')
            if key in self.store.data['evidence']:
                saved = self.store.data['evidence'][key]['value'].get('images')
                if isinstance(saved, dict):
                    branch_images = list(saved)
            return BranchArmResult(value, [data for _,data in images], branch_image_keys=branch_images)
        return ArmResult(value, [data for _,data in images])
