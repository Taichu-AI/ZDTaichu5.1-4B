"""Evidence workspace for the event-level review, across all robot suites.

The event-level review uses measured simulator evidence:

  1. A per-turn file that carries the measured state and the primitive ledger,
     because milestone retention is judged from state, not from narration.
  2. Suite-agnostic gripper reading.  LIBERO reports a continuous
     `gripper_opening`; RoboTwin reports binary `left_gripper` / `right_gripper`.
     A reviewer told to read only `gripper_opening` silently loses every RoboTwin
     hold, which is what happened in the first version of this study.
  3. The episode outcome, deliberately included, because the critic runs after the
     episode ends.  The prompt tells the reviewer to use it as a calibration
     anchor and forbids producing a flat-then-jump curve.
"""

import base64
import io
import json
import math
from pathlib import Path

from PIL import Image

MAX_FRAME = 1024
JPEG_QUALITY = 88
TURN_TEXT_LIMIT = 6000
CALL_TEXT_LIMIT = 4000


def json_safe_evidence(value):
    """Keep non-finite tool values visible as text in strict JSON artifacts.

    Model-written Python can pass np.inf to a primitive. Its call ledger must
    remain reviewable even when that call fails. Do not replace these values
    with zero or apply this conversion to policy probabilities or rewards.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe_evidence(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_evidence(item) for item in value]
    return value


def _write_json(path, payload):
    path.write_text(
        json.dumps(
            json_safe_evidence(payload), ensure_ascii=False, allow_nan=False, indent=1
        )
        + "\n",
        encoding="utf-8",
    )


def _coerce_image(source):
    """Accept every frame representation the two callers actually produce.

    The agent loop hands over decoded PIL images; the offline evidence tooling
    hands over base64 strings.  Unconditionally calling b64decode on a PIL image
    crashes, which is exactly how the first training attempt failed, so the type
    is inspected instead of assumed.
    """
    if isinstance(source, Image.Image):
        return source.copy()
    if isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(source))
    if isinstance(source, str):
        return Image.open(io.BytesIO(base64.b64decode(source)))
    # Anything else is treated as a path.
    return Image.open(source)


def _save_frame(source, target, root):
    """Persist one frame as a bounded JPEG and return its workspace-relative path."""
    with _coerce_image(source) as image:
        image.thumbnail((MAX_FRAME, MAX_FRAME))
        target.parent.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(target, format="JPEG", quality=JPEG_QUALITY)
    return str(target.relative_to(root))


def _trim(value, limit):
    if isinstance(value, str):
        if len(value) <= limit:
            return value
        return value[:limit] + f" ...[trimmed {len(value) - limit} chars]"
    if isinstance(value, dict):
        return {key: _trim(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        return [_trim(item, limit) for item in value]
    return value


def gripper_fields(state):
    """The gripper signals this suite exposes, with their encoding.

    Mirrors examples.taichu.libero.robot_value expectations and the probe
    study: continuous width for LIBERO/RoboCasa, binary open/closed for RoboTwin.
    """
    if not isinstance(state, dict):
        return {}
    out = {}
    if isinstance(state.get("gripper_opening"), (int, float)):
        out["gripper_opening"] = dict(
            value=float(state["gripper_opening"]), kind="width"
        )
    for name in ("left_gripper", "right_gripper"):
        value = state.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = dict(value=float(value), kind="binary")
    return out


def build_evidence(episode_dir, task_dir, turns, episode, task_card=None):
    """Write the full evidence workspace and return its overview dict.

    `turns` is the list of policy requests already assembled by the agent loop:
    each has "turn", "calls" (name/arguments/result/images).  `episode` is the
    simulator verdict, `task_card` the scene card.
    """
    episode_dir = Path(episode_dir)
    task_dir = Path(task_dir)
    data = task_dir / "data"
    images = data / "images"
    images.mkdir(parents=True, exist_ok=True)
    (task_dir / "output").mkdir(parents=True, exist_ok=True)
    card = task_card or json.loads(
        (episode_dir / "card.json").read_text(encoding="utf-8")
    )

    initial_frames = {}
    for camera, source in (card.get("images") or {}).items():
        source = Path(source) if source else None
        if source is None or not source.is_file():
            continue
        initial_frames[camera] = _save_frame(
            source, images / f"initial-{camera}.jpg", task_dir
        )

    _write_json(
        data / "task.json",
        {
            "episode_id": episode_dir.name,
            "task_language": card.get("task_language"),
            "robot": card.get("robot"),
            "suite": card.get("suite"),
            "objects_in_scene": card.get("object_names") or [],
            "max_env_steps": card.get("max_env_steps"),
            "max_calls": card.get("max_calls"),
            "initial_eef_pos": card.get("eef_pos"),
            "initial_gripper_state": gripper_fields(
                {
                    "gripper_opening": card.get("gripper_opening"),
                }
            ),
            "scene_facts": card.get("facts") or {},
            "scoring": (
                "Success is the benchmark task predicate firing. A policy-reported "
                "finish(status=success) without the predicate is a false success. "
                "Running out of calls or simulator steps is a failure."
            ),
        },
    )

    turn_entries = []
    motion_frames = []
    for turn in turns:
        turn_id = turn["turn"]
        calls, step_total, moved_any = [], 0, False
        for index, call in enumerate(turn["calls"]):
            result = call.get("result") if isinstance(call.get("result"), dict) else {}
            frame_paths = []
            for position, frame in enumerate(call.get("images") or []):
                target = images / f"turn-{turn_id:04d}-{index}-{position}.jpg"
                frame_paths.append(_save_frame(frame, target, task_dir))
            steps = int(result.get("env_steps") or 0)
            moved = bool(result.get("moved") or steps > 0)
            step_total += steps
            moved_any = moved_any or moved
            if moved:
                motion_frames.extend(frame_paths)
            calls.append(
                {
                    "name": call.get("name"),
                    "code": _trim(
                        str((call.get("arguments") or {}).get("code", ""))
                        if isinstance(call.get("arguments"), dict)
                        else call.get("arguments"),
                        TURN_TEXT_LIMIT,
                    ),
                    "stdout": _trim(result.get("stdout", ""), CALL_TEXT_LIMIT),
                    "stderr": _trim(result.get("stderr", ""), 1500),
                    "exception": _trim(result.get("exception"), 1500),
                    "env_steps": steps,
                    "moved": moved,
                    "primitive_calls": _trim(result.get("primitive_calls") or [], 900),
                    "frames": frame_paths,
                }
            )
        state = turn.get("state") or {}
        record = {
            "turn": turn_id,
            "env_steps": step_total,
            "moved": moved_any,
            "state_after_turn": state,
            "gripper": gripper_fields(state),
            "task_progress": (
                state.get("task_progress")
                if isinstance(state, dict)
                and isinstance(state.get("task_progress"), dict)
                else {}
            ),
            "calls": calls,
            "frames": [frame for call in calls for frame in call["frames"]],
        }
        _write_json(data / f"turn-{turn_id:04d}.json", record)
        turn_entries.append(
            {
                "turn": turn_id,
                "file": f"data/turn-{turn_id:04d}.json",
                "env_steps": step_total,
                "moved": moved_any,
                "has_exception": any(bool(call.get("exception")) for call in calls),
                "gripper": record["gripper"],
                "task_progress": record["task_progress"],
                "state_after_turn": state,
                "frames": record["frames"],
            }
        )

    verdict = episode if isinstance(episode, dict) else {}
    finish = verdict.get("finish") if isinstance(verdict.get("finish"), dict) else None
    _write_json(
        data / "episode.json",
        {
            "episode_id": episode_dir.name,
            "n_turns": len(turn_entries),
            "total_env_steps": sum(t["env_steps"] for t in turn_entries),
            "outcome": {
                "environment_success": bool(verdict.get("environment_success")),
                "finish": finish,
                "reason": verdict.get("reason"),
            },
            "note": (
                "The episode outcome is given because the critic runs after the episode "
                "ends. Use it to calibrate the START and END of the curve, not as a "
                "substitute for reasoning: a curve that is flat and then jumps on the "
                "last turn gives the policy no gradient on any earlier decision."
            ),
        },
    )

    overview = {
        "episode_id": episode_dir.name,
        "task": card.get("task_language"),
        "robot": card.get("robot"),
        "n_turns": len(turn_entries),
        "outcome_available": True,
        "task_file": "data/task.json",
        "episode_file": "data/episode.json",
        "initial_frames": initial_frames,
        "motion_frames": motion_frames,
        "turns": turn_entries,
    }
    _write_json(data / "overview.json", overview)
    return overview
