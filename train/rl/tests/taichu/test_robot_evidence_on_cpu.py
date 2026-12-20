"""Regression tests for the evidence builder.

The frame tests exist because the first training run crashed with
  TypeError: argument should be a bytes-like object or ASCII string, not Image
The offline probe passes base64 strings while the agent loop passes decoded PIL
images; the builder assumed base64 unconditionally.  Both must work.
"""

import base64
import io
import json

import pytest
from PIL import Image

from examples.taichu.libero.robot_evidence import (
    _coerce_image,
    _save_frame,
    build_evidence,
    gripper_fields,
    json_safe_evidence,
)


def _png_bytes(size=(320, 240), color=(200, 40, 40)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("kind", ["pil", "bytes", "base64"])
def test_coerce_image_accepts_every_caller_format(kind):
    payload = _png_bytes()
    source = {
        "pil": lambda: Image.new("RGB", (320, 240), (200, 40, 40)),
        "bytes": lambda: payload,
        "base64": lambda: base64.b64encode(payload).decode("ascii"),
    }[kind]()
    image = _coerce_image(source)
    assert isinstance(image, Image.Image)
    assert image.size == (320, 240)


def test_save_frame_writes_a_jpeg_for_a_pil_image(tmp_path):
    # This is the exact case that crashed training.
    target = tmp_path / "frames" / "t0.jpg"
    relative = _save_frame(Image.new("RGB", (800, 600), (10, 20, 30)), target, tmp_path)
    assert target.is_file()
    assert relative == "frames/t0.jpg"
    with Image.open(target) as saved:
        assert saved.format == "JPEG"


def test_save_frame_downscales_oversized_frames(tmp_path):
    target = tmp_path / "big.jpg"
    _save_frame(Image.new("RGB", (4096, 3072), (0, 0, 0)), target, tmp_path)
    with Image.open(target) as saved:
        assert max(saved.size) <= 1024


@pytest.mark.parametrize(
    "state,expected_hold",
    [
        ({"gripper_opening": 0.043}, True),  # LIBERO/RoboCasa holding band
        ({"gripper_opening": 0.080}, False),  # open
        ({"gripper_opening": 0.001}, False),  # closed on nothing
        ({"left_gripper": 0.0, "right_gripper": 1.0}, True),  # RoboTwin closed
        ({"left_gripper": 1.0, "right_gripper": 1.0}, False),  # RoboTwin open
    ],
)
def test_gripper_fields_cover_every_suite_encoding(state, expected_hold):
    fields = gripper_fields(state)
    assert fields, "the suite exposes a gripper signal"
    holding = any(
        (info["kind"] == "width" and 0.018 <= info["value"] <= 0.070)
        or (info["kind"] == "binary" and info["value"] <= 0.5)
        for info in fields.values()
    )
    assert holding is expected_hold


def test_build_evidence_handles_pil_frames_and_records_the_outcome(tmp_path):
    episode_dir = tmp_path / "episode-x"
    card_dir = episode_dir / "card"
    card_dir.mkdir(parents=True)
    initial = card_dir / "agentview.png"
    Image.new("RGB", (64, 48), (1, 2, 3)).save(initial)
    card = {
        "task_language": "pick the block",
        "robot": "libero",
        "images": {"agentview": str(initial)},
        "object_names": [],
    }
    turns = [
        dict(
            turn=1,
            calls=[
                dict(
                    name="python",
                    arguments={"code": "pass"},
                    result={"stdout": "", "state": {"gripper_opening": 0.08}},
                    images=[Image.new("RGB", (64, 48), (5, 5, 5))],
                )
            ],
            state={"gripper_opening": 0.08},
        ),
    ]
    verdict = {
        "environment_success": True,
        "finish": {"status": "success"},
        "reason": "finished",
    }
    task = tmp_path / "task"
    overview = build_evidence(episode_dir, task, turns, verdict, card)
    assert overview["n_turns"] == 1
    assert overview["turns"][0]["gripper"]["gripper_opening"]["kind"] == "width"
    assert (task / "data" / "images").glob("turn-0001-0-0.jpg")
    outcome = json.loads((task / "data" / "episode.json").read_text())["outcome"]
    assert outcome["environment_success"] is True


def test_build_evidence_preserves_nonfinite_primitive_arguments_as_text(tmp_path):
    # Real failure: model code called region_center(z_min=-np.inf, z_max=-np.inf).
    calls = [
        {
            "name": "python",
            "arguments": {"code": "pass"},
            "result": {
                "primitive_calls": [
                    {
                        "tool": "back_project",
                        "kwargs": {
                            "z_min": -float("inf"),
                            "z_max": -float("inf"),
                            "other_bounds": (float("inf"), float("nan"), 0.9),
                        },
                        "ok": False,
                        "error": "too few valid pixels",
                    }
                ],
            },
        }
    ]
    task = tmp_path / "task"
    build_evidence(
        tmp_path / "episode",
        task,
        [{"turn": 1, "calls": calls, "state": {"eef_pos": [0.1, 0.2, 1.0]}}],
        {"environment_success": False},
        {"robot": "libero", "task_language": "pick the block"},
    )
    saved = json.loads((task / "data/turn-0001.json").read_text())
    primitive = saved["calls"][0]["primitive_calls"][0]
    assert primitive["kwargs"] == {
        "z_min": "-inf",
        "z_max": "-inf",
        "other_bounds": ["inf", "nan", 0.9],
    }
    assert primitive["ok"] is False
    assert primitive["error"] == "too few valid pixels"
    # The training-requests.json writer must also be able to persist these calls.
    json.dumps(json_safe_evidence(calls), allow_nan=False)
    assert calls[0]["result"]["primitive_calls"][0]["kwargs"]["z_min"] == -float("inf")
