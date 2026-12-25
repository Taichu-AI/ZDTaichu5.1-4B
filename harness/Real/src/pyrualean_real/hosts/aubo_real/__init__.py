"""LIBERO no-VLA backend for a single Aubo arm and one wrist RGB-D stream."""
import json
from pathlib import Path
from types import SimpleNamespace

from pyrualean._backend import EpisodeFinished, ToolError
from ..libero_adapter.observation import Frame, convert, state_envelope
from pyrualean.hosts.rpent_libero import Cell, dump_card as dump_card
from ..real_robot_common.paths import CONFIG_DIR, config_path, load_config
from .frames import Frames, opening, plan, result

DEFAULT_CONFIG = CONFIG_DIR / "aubo.yaml"


def _sight():
    from ..real_robot_common import sight as real_robot_sight

    return real_robot_sight


def add_cell_args(parser):
    parser.add_argument("--task", required=True, help="LIBERO task instruction")
    parser.add_argument("--suite", default="libero_object")
    parser.add_argument("--task-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)


def cell_from_args(args):
    return Cell(args.suite, args.task_index, args.seed, args.max_episode_steps,
                cuda_device=args.cuda_device)


def add_boot_args(parser):
    parser.add_argument("--aubo", action="store_true")
    parser.add_argument("--aubo-config", type=Path,
                        help="robot YAML; live default: scripts/configs/aubo.yaml")
    parser.add_argument("--sam3-endpoint")
    parser.add_argument("--execute", action="store_true", help="enable physical motion")


def boot_options(args):
    return dict(aubo=True, task_language=args.task, config=args.aubo_config,
                execute=args.execute, sam3_endpoint=args.sam3_endpoint)


def make_backend(toolkit):
    return toolkit


def boot(cell, out_dir, *, task_language, config=None, execute=False,
         sam3_endpoint=None, rpent_root=None, aubo=True, no_vla=True):
    if not no_vla:
        raise ValueError("Aubo requires no-vla")
    if config is None:
        config = DEFAULT_CONFIG
    cfg = load_config(config, robot="aubo") if config else {}
    for key in ("urdf_path", "meshes"):
        if cfg.get(key):
            cfg[key] = str(config_path(cfg[key]))
    if not cfg.get("workspace"):
        raise ValueError("live input requires --aubo-config with workspace")
    if execute:
        settings = cfg.get("frames")
        missing = [f"frames.{key}" for key in ("world_from_base", "tcp_from_eef")
                   if not isinstance(settings, dict) or settings.get(key) is None]
        if missing:
            raise ValueError(
                f"{config} 缺少 {', '.join(missing)}。请用 --config 指定含实测坐标变换的配置，"
                "或去掉 --execute 只做预检。"
            )
    frames = Frames(**cfg.get("frames", {}))
    sam = camera = hardware = None
    if sam3_endpoint:
        from ..sam3_http import Sam3Http
        sam = Sam3Http(sam3_endpoint)
    from ..real_robot_common.calibration import Calibration
    calibration = Calibration.from_mapping(cfg["calibration"], cameras=("hand_right",),
                                            parents={"hand_right": "right"})
    camera = calibration.camera("hand_right")
    if camera.parent != "right":
        raise ValueError("hand_right must be mounted on the TCP")
    from ..real_robot_common.environment import apply_sdk_paths
    apply_sdk_paths(cfg)
    from .hardware import Hardware
    hardware = Hardware(cfg, execute, cell.max_episode_steps)
    try:
        backend = Backend(Path(out_dir), task_language, cfg.get("object_names", []), frames,
                          hardware, camera, sam)
    except BaseException:
        if hardware:
            hardware.env.close()
        raise
    return backend, []


class Backend:
    def __init__(self, out, task, objects, frames, hardware, camera, sam):
        self.state = self
        self.out, self.task, self.objects = out, task, objects
        self.frames, self.hardware, self.camera, self.sam = frames, hardware, camera, sam
        self.records = []
        self.views = []
        self.cancelled = False
        self.out.mkdir(parents=True, exist_ok=True)
        audit = dict(cameras=dict(agentview="hand_right", wrist="hand_right"),
                     world_from_base=frames.world.tolist(), tcp_from_eef=frames.tool.tolist(),
                     execution_enabled=bool(hardware and hardware.env.execute))
        (out / "audit.json").write_text(json.dumps(audit, indent=2))
        self.capture()

    def capture(self):
        tcp, grip, rgb, depth = self.hardware.capture()
        if depth is None or self.camera.model != "pinhole":
            raise ValueError("aligned pinhole RGB-D required")
        self.record(tcp, grip, rgb, depth)

    def record(self, tcp, grip, rgb, depth, world=None):
        index = len(self.records)
        eef, transform, world = convert(tcp, depth, world, self.camera, self.frames)
        width = opening(grip)
        envelope = state_envelope(index, self.task, eef, width, objects=self.objects,
                                  truncated=self.episode_over())
        folder = self.out / "steps" / f"{index:04d}"
        view = Frame(folder, envelope, rgb, depth, world, self.camera, transform, sight=_sight)
        self.records.append(envelope)
        self.views.append(view)
        self.pose, self.width = eef, width

    def index(self, step):
        if step < -1 or step >= len(self.records):
            raise ToolError("step", "outside recorded history")
        return step

    def artifact_path(self, name, step=-1):
        files = self.views[self.index(step)].files
        if name not in files:
            raise ToolError("artifact", f"no recorded {name} at step {step}")
        return files[name]

    def artifact(self, name, step=-1):
        return self.artifact_path(name, step).read_bytes()

    def execute_tool(self, name, input_dict):
        if self.cancelled:
            raise EpisodeFinished("cancelled")
        step = self.index(input_dict.get("step", -1))
        if name == "view_env_state":
            return SimpleNamespace(result=self.records[step])
        if name in ("view_camera_meta", "segment", "back_project"):
            return self.views[step].query(name, input_dict, self.sam)
        if name not in ("move_to", "move_pose", "rotate_wrist", "rotate_pitch",
                        "set_gripper", "release"):
            raise ToolError(name, "unsupported primitive")
        if self.episode_over():
            raise EpisodeFinished("truncated")
        start, before = self.pose, self.width
        published = self.env_steps()
        try:
            grip, targets, path = plan(name, input_dict, start)
            commands = [self.frames.command(p) for p in path]
            intent = dict(tool=name, gripper_distance=grip, tcp=[p.tolist() for p in commands])
            with (self.out / "intents.jsonl").open("a") as stream:
                stream.write(json.dumps(intent, allow_nan=False) + "\n")
            used = 0
            if self.hardware:
                holds = input_dict.get("steps", input_dict.get("max_steps"))
                used = self.hardware.apply(commands, grip, holds)
                self.capture()
        except (ValueError, OSError, RuntimeError) as exc:
            if self.env_steps() != published:
                self.cancel()
            if isinstance(exc, ToolError):
                raise
            raise ToolError(name, str(exc)) from exc
        payload = result(name, input_dict, start, self.pose, targets, used, before, self.width)
        payload.update(terminated=False, truncated=self.episode_over())
        return dict(self.records[-1], log=dict(tool=name, result=payload))

    def solved(self):
        return False

    def env_steps(self):
        return self.hardware.env.published if self.hardware else 0

    def episode_over(self):
        return bool(self.hardware and self.env_steps() >= self.hardware.limit)

    def cancel(self):
        self.cancelled = True
        if self.hardware:
            self.hardware.env.cancel()

    def close(self):
        if self.hardware:
            self.hardware.env.close()
