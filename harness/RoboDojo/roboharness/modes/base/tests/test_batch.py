import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

spec = importlib.util.spec_from_file_location(
    "base_batch", Path(__file__).parents[1] / "batch.py"
)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


def test_cases_unique_and_nine_layouts():
    cases = [
        dict(task="stack_bowls", eval_seed=s, layout=l)
        for s in range(3)
        for l in range(3)
    ]
    assert len(batch.validate_cases(cases)) == 9
    with pytest.raises(ValueError, match="duplicate"):
        batch.validate_cases(cases + cases[:1])
    with pytest.raises(ValueError):
        batch.validate_cases([dict(task="../escape", eval_seed=0, layout=0)])


def test_native_verdict_not_worker_exit_certifies_success(tmp_path):
    assert batch.classify_result(tmp_path, 0)[0] == "infrastructure"
    result = dict(native_success=False, native_verified=True, score_eligible=True)
    batch.write_json(tmp_path / "result.json", result)
    assert batch.classify_result(tmp_path, 0)[0] == "failed"
    assert batch.classify_result(tmp_path, 2)[0] == "infrastructure"
    result.update(native_success=True, score_eligible=False)
    batch.write_json(tmp_path / "result.json", result)
    assert batch.classify_result(tmp_path, 0)[0] == "infrastructure"


def test_scheduler_uses_unique_cases_without_retries(tmp_path):
    args = SimpleNamespace(out=tmp_path / "batch", gpus=[0, 1])
    cases = batch.validate_cases(
        [dict(task="t", eval_seed=0, layout=l) for l in range(5)]
    )

    def fake(args, case, gpu, destination):
        code = (
            'import json, pathlib; p=pathlib.Path(__import__("sys").argv[1]); p.mkdir(); '
            'p.joinpath("result.json").write_text(json.dumps(dict(native_verified=True, '
            "native_success=False, score_eligible=True)))"
        )
        return [sys.executable, "-c", code, str(destination)]

    states = batch.run_batch(args, cases, fake)
    assert len(states) == 5
    assert all(s["state"] == "failed" for s in states.values())
    assert len(list((args.out / "workers").glob("*.json"))) == 5
    status = json.loads((args.out / "status.json").read_text())
    assert status["counts"]["failed"] == 5
    assert status["native_success_rate"] == 0
    for gpu in args.gpus:
        rows = sorted(
            (s for s in states.values() if s["gpu"] == gpu),
            key=lambda s: s["started_at"],
        )
        assert all(a["finished_at"] <= b["started_at"] for a, b in zip(rows, rows[1:]))


def test_infrastructure_pauses_slot_without_burning_queue(tmp_path):
    args = SimpleNamespace(out=tmp_path / "batch", gpus=[0])
    cases = batch.validate_cases(
        [dict(task="t", eval_seed=0, layout=l) for l in range(3)]
    )
    states = batch.run_batch(
        args, cases, lambda *unused: [sys.executable, "-c", "raise SystemExit(2)"]
    )
    assert [s["state"] for s in states.values()] == [
        "infrastructure",
        "queued",
        "queued",
    ]


def test_termination_requires_pid_identity(monkeypatch):
    signals = []
    process = SimpleNamespace(pid=123, poll=lambda: None, send_signal=signals.append)
    monkeypatch.setattr(batch, "process_ticks", lambda pid: "new_owner")
    assert not batch.terminate_owned(process, "old_owner")
    assert not signals
    assert batch.terminate_owned(process, "new_owner")
    assert signals == [batch.signal.SIGTERM]


def test_four_workers_share_gpu_without_repeating_cases(tmp_path):
    args = SimpleNamespace(out=tmp_path / "batch", gpus=[1], workers_per_gpu=4)
    cases = batch.validate_cases(
        [dict(task="t", eval_seed=0, layout=l) for l in range(9)]
    )

    def fake(args, case, gpu, destination):
        code = (
            'import json,pathlib,time; p=pathlib.Path(__import__("sys").argv[1]); '
            "p.mkdir(); time.sleep(.3); "
            'p.joinpath("result.json").write_text(json.dumps(dict(native_verified=True, '
            "native_success=False, score_eligible=True)))"
        )
        return [sys.executable, "-c", code, str(destination)]

    states = batch.run_batch(args, cases, fake)
    assert len(states) == 9 and all(s["state"] == "failed" for s in states.values())
    events = sorted(
        [(s["started_at"], 1) for s in states.values()]
        + [(s["finished_at"], -1) for s in states.values()]
    )
    active = peak = 0
    for _, change in events:
        active += change
        peak = max(peak, active)
    assert peak == 4
    assert len(json.loads((args.out / "status.json").read_text())["lanes"]) == 4


def test_shared_gpu_infrastructure_blocks_all_its_lanes(tmp_path):
    args = SimpleNamespace(out=tmp_path / "batch", gpus=[1], workers_per_gpu=4)
    cases = batch.validate_cases(
        [dict(task="t", eval_seed=0, layout=l) for l in range(20)]
    )
    states = batch.run_batch(
        args, cases, lambda *unused: [sys.executable, "-c", "raise SystemExit(2)"]
    )
    assert sum(s["state"] == "infrastructure" for s in states.values()) <= 4
    assert sum(s["state"] == "queued" for s in states.values()) >= 16
    assert all(
        lane["state"] == "paused_infrastructure"
        for lane in json.loads((args.out / "status.json").read_text())["lanes"].values()
    )


@pytest.mark.parametrize("phase", [None, "0", "12"])
def test_batch_accepts_zero_phase_and_keeps_call_limit(tmp_path, monkeypatch, phase):
    argv = [
        "batch",
        "--tasks",
        "t",
        "--gpus",
        "0",
        "--out",
        str(tmp_path / "out"),
        "--runtime",
        "r",
        "--machine-config",
        "m",
        "--model-config",
        "c",
        "--harness-root",
        "h",
        "--model",
        "x",
    ]
    if phase is not None:
        argv += ["--phase-seconds", phase]
    monkeypatch.setattr(sys, "argv", argv)

    def fake(args, cases):
        assert args.phase_seconds == (float(phase) if phase else 0)
        assert args.actor_calls == 100
        return {}

    monkeypatch.setattr(batch, "run_batch", fake)
    assert batch.main() == 0


def test_worker_command_forwards_actor_template(tmp_path):
    args = SimpleNamespace(
        runtime=Path("r"),
        machine_config=Path("m"),
        model_config=Path("c"),
        model="Claude-fable-5.2",
        harness_root=Path("h"),
        actor_calls=100,
        phase_seconds=0,
        reasoning_effort="low",
        api_protocol="chat_completions",
        actor_template="three-field-v1",
    )
    cmd = batch.worker_command(
        args, dict(task="t", layout=0, eval_seed=1), 3, tmp_path / "e"
    )
    assert cmd[cmd.index("--actor-template") + 1] == "three-field-v1"
    assert cmd[cmd.index("--gpu") + 1] == "3"


def test_gpu_pauses_only_after_consecutive_infrastructure(tmp_path):
    outcomes = iter(
        [
            "infrastructure",
            "failed",
            "infrastructure",
            "infrastructure",
            "success",
            "failed",
        ]
    )

    def factory(args, case, gpu, destination):
        state = next(outcomes)
        destination.mkdir(parents=True, exist_ok=True)
        result = dict(
            native_verified=True, score_eligible=True, native_success=state == "success"
        )
        if state == "infrastructure":
            result = dict(infrastructure_error="x")
        (destination / "result.json").write_text(json.dumps(result))
        return [sys.executable, "-c", "pass"]

    cases = batch.validate_cases(
        [dict(task="t", layout=i, eval_seed=0) for i in range(6)]
    )
    args = SimpleNamespace(
        out=tmp_path / "run", gpus=[0], workers_per_gpu=1, infrastructure_tolerance=2
    )
    states = batch.run_batch(args, cases, factory)
    seen = [states[c["id"]]["state"] for c in cases]
    assert seen[:4] == ["infrastructure", "failed", "infrastructure", "infrastructure"]
    assert seen[4:] == [
        "queued",
        "queued",
    ]  # paused after 2 in a row, nothing burned or retried


def test_infrastructure_retried_on_another_gpu_then_skipped(tmp_path):
    seen = []

    def factory(args, case, gpu, destination):
        seen.append((case["id"], gpu, destination.name))
        destination.mkdir(parents=True, exist_ok=True)
        broken = gpu == 0 or case["task"] == "always"
        result = (
            dict(infrastructure_error="crash")
            if broken
            else dict(native_verified=True, score_eligible=True, native_success=False)
        )
        (destination / "result.json").write_text(json.dumps(result))
        return [sys.executable, "-c", "pass"]

    cases = batch.validate_cases(
        [dict(task="ok", layout=i, eval_seed=0) for i in range(3)]
        + [dict(task="always", layout=0, eval_seed=0)]
    )
    args = SimpleNamespace(
        out=tmp_path / "run",
        gpus=[0, 1],
        workers_per_gpu=1,
        infrastructure_tolerance=99,
        infrastructure_retries=2,
    )
    states = batch.run_batch(args, cases, factory)
    for i in range(3):  # an infrastructure outcome on GPU0 is retried and lands on GPU1
        s = states[f"ok-seed0-layout{i}"]
        assert (
            s["state"] == "failed"
            and s["attempts"][-1]["gpu"] == 1
            and len(s["attempts"]) <= 2
        )
    always = states["always-seed0-layout0"]
    assert (
        always["state"] == "infrastructure" and len(always["attempts"]) == 3
    )  # 1 + 2 retries, then skipped
    dirs = [d for c, g, d in seen if c == "always-seed0-layout0"]
    assert dirs == [
        "always-seed0-layout0",
        "always-seed0-layout0-attempt2",
        "always-seed0-layout0-attempt3",
    ]
    status = json.loads((tmp_path / "run/status.json").read_text())
    assert status["counts"]["infrastructure"] == 1 and status["counts"]["queued"] == 0


def test_ordinary_failure_is_never_retried(tmp_path):
    calls = []

    def factory(args, case, gpu, destination):
        calls.append(case["id"])
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "result.json").write_text(
            json.dumps(
                dict(native_verified=True, score_eligible=True, native_success=False)
            )
        )
        return [sys.executable, "-c", "pass"]

    cases = batch.validate_cases([dict(task="t", layout=0, eval_seed=0)])
    states = batch.run_batch(
        SimpleNamespace(
            out=tmp_path / "r", gpus=[0], workers_per_gpu=1, infrastructure_retries=2
        ),
        cases,
        factory,
    )
    assert (
        calls == ["t-seed0-layout0"] and states["t-seed0-layout0"]["state"] == "failed"
    )


def test_serialized_gpu_startup_never_boots_two_on_one_gpu(tmp_path):
    import threading

    active = {}
    peak = {}
    guard = threading.Lock()
    script = tmp_path / "fake.py"
    script.write_text(
        "import json,sys,time,pathlib\nd=pathlib.Path(sys.argv[1]); d.mkdir(parents=True,exist_ok=True)\n"
        'time.sleep(0.6)\n(d/"model/actor").mkdir(parents=True); (d/"model/actor/001.request.json").write_text("{}")\n'
        'time.sleep(0.6)\n(d/"result.json").write_text(json.dumps(dict(native_verified=True,score_eligible=True,native_success=False)))\n'
    )
    starts = []

    def factory(args, case, gpu, destination):
        starts.append((gpu, time.monotonic()))
        return [sys.executable, str(script), str(destination)]

    import time

    cases = batch.validate_cases(
        [dict(task="t", layout=i, eval_seed=0) for i in range(4)]
    )
    args = SimpleNamespace(
        out=tmp_path / "run",
        gpus=[0],
        workers_per_gpu=4,
        serialize_gpu_startup=True,
        gpu_startup_timeout=30,
    )
    states = batch.run_batch(args, cases, factory)
    assert all(s["state"] == "failed" for s in states.values())
    times = sorted(t for g, t in starts)
    assert all(
        b - a >= 0.5 for a, b in zip(times, times[1:])
    )  # each start waited for the previous boot
