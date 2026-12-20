"""Compact LIBERO output must preserve training and replay inputs."""

import asyncio
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image


@pytest.mark.parametrize("abort", [False, True])
@pytest.mark.parametrize("low_space", [False, True])
def test_pooled_output_lifetime(tmp_path, monkeypatch, abort, low_space):
    pytest.importorskip("pyrualean")
    from examples.taichu.libero import sim_pool

    config = dict(robot="libero", python="/usr/bin/python3", compact_artifacts=True)
    pool = sim_pool.PersistentSimPool()
    worker = sim_pool.PersistentSimWorker(config, pool_log_dir=tmp_path)
    worker._directory = tempfile.TemporaryDirectory(dir=tmp_path)
    worker.alive = True
    pool.release(worker, config, healthy=True)
    monkeypatch.setattr(
        sim_pool.shutil,
        "disk_usage",
        lambda _: SimpleNamespace(free=0 if low_space else 2**40),
    )
    scratch = None

    def rpc(op, **params):
        nonlocal scratch
        if op == "start_episode":
            scratch = Path(params["output"])
            (scratch / "card").mkdir()
            image = scratch / "card" / "initial.png"
            Image.new("RGB", (6, 5), "blue").save(image)
            (scratch / "card.json").write_text(
                json.dumps(dict(images=dict(agentview=str(image))))
            )
            (scratch / "start-state.json").write_text('{"source":"start_bank"}')
            (scratch / "agentview.png").mkdir()
            return dict(output=str(scratch))
        if op == "execute":
            return dict(images=["encoded"], result={"state": {}})
        if op == "end_episode":
            (scratch / "states.json").write_text("[]")
        return dict(environment_success=True)

    worker.call = rpc
    session = sim_pool.PooledEpisodeProcess(config, output_root=tmp_path, pool=pool)
    root = Path(session.start()["output"])
    assert root == session.output and scratch != root and scratch.is_dir()
    assert (scratch.parent == root) == low_space
    assert session.execute("python", {})["images"] == ["encoded"]
    assert json.loads((root / "tool-calls.jsonl").read_text())["images"] == []
    if abort:
        (root / "episode-result.json").write_text('{"reason":"timeout"}')
    else:
        session.call("result")
    session.close(abort=abort)
    assert not scratch.exists() and not (root / "agentview.png").exists()
    assert (root / "start-state.json").exists()
    card = json.loads((root / "card.json").read_text())
    assert Path(card["images"]["agentview"]).is_file()
    result = json.loads((root / "episode-result.json").read_text())
    if abort:
        assert result == {"reason": "timeout"} and worker.closed
    else:
        assert result["environment_success"] and (root / "states.json").exists()
        assert pool.acquire(config, pool_log_dir=tmp_path) == (worker, True)
    worker.destroy()


@pytest.mark.parametrize("success", [True, False])
def test_compact_keeps_training_images_for_both_outcomes(
    tmp_path, monkeypatch, success
):
    pytest.importorskip("pyrualean")
    from examples.taichu.libero.agent_loop import RobotTrainingAgentLoop
    from examples.taichu.libero.robot_agent import RecordingClient, RobotLiberoAgentLoop

    async def generate(**kwargs):
        return SimpleNamespace(
            token_ids=[1], log_probs=[-0.1], extra_fields={}, stop_reason="completed"
        )

    async def completed(self, sampling_params, **kwargs):
        return SimpleNamespace(
            response_ids=[1, 1],
            extra_fields=dict(
                robot_output=str(tmp_path),
                robot_episode=dict(environment_success=success),
            ),
        )

    monkeypatch.setattr(RobotTrainingAgentLoop, "run", completed)
    agent = object.__new__(RobotLiberoAgentLoop)
    agent.compact_artifacts = True
    agent.episode_config = {}
    agent.value_critic = None
    agent.context_exhausted = False
    agent.image_cache = {}
    agent.tokenizer = SimpleNamespace(decode=lambda *args, **kwargs: "done")
    agent.current_agent_id = "request"
    agent._sessions = {"request": SimpleNamespace(output=tmp_path)}
    agent.server_manager = RecordingClient(SimpleNamespace(generate=generate), agent)
    image = Image.new("RGB", (7, 5), "red")
    agent.requests = []
    for i in range(2):
        agent.current_request = dict(request_index=i + 1, start=i, end=i + 1, calls=[])
        asyncio.run(
            agent.server_manager.generate(
                prompt_ids=[2], sampling_params={}, image_data=[image]
            )
        )
        agent.requests.append(agent.current_request)
    asyncio.run(agent.run({}))
    rows = json.loads((tmp_path / "training-requests.json").read_text())["requests"]
    assert rows[0]["image_paths"] == rows[1]["image_paths"]
    path = Path(rows[0]["image_paths"][0])
    assert path.stem == rows[0]["image_hashes"][0] == rows[1]["image_hashes"][0]
    assert list(tmp_path.glob("training-images/*.png")) == [path]
    with Image.open(path) as saved:
        assert saved.tobytes() == image.tobytes()


def test_review_cleanup_requires_completed_report(tmp_path):
    from examples.taichu.libero.value_pool import cleanup_review

    for name in ["task", "value-home-1", "value-home-2", "other"]:
        (tmp_path / name).mkdir()
    (tmp_path / "value-home-3").symlink_to(tmp_path / "other")
    cleanup_review(tmp_path)
    assert (tmp_path / "task").exists()
    (tmp_path / "value-report.json").write_text("{}")
    cleanup_review(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "other",
        "value-home-3",
        "value-report.json",
    ]


@pytest.mark.parametrize("compact", [False, True])
def test_async_critic_finishes_before_cleanup(tmp_path, monkeypatch, compact):
    from examples.taichu.libero import robot_critic, value_pool

    review = tmp_path / "dsh" / "job"
    task = review / "task"
    task.mkdir(parents=True)

    async def score(directory, **kwargs):
        assert Path(directory) == task and task.is_dir()
        (review / "value-report.json").write_text("{}")
        return {"values": [0.5]}

    monkeypatch.setattr(robot_critic, "review_episode", score)
    pending = dict(
        review_dir=str(review), config={}, indices=[1], compact_artifacts=compact
    )
    assert asyncio.run(value_pool.review_pending(pending)) == {"values": [0.5]}
    assert task.exists() == (not compact)
    assert (review / "value-report.json").exists()
