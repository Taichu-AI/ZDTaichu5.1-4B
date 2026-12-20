"""Exercise real external-process RSS protection without a simulator or GPU."""

import json
import subprocess
import sys
from types import SimpleNamespace

from examples.taichu.libero.memory_guard import CHECK_INTERVAL_S, guarded_execute


def test_over_limit_settles_cell_and_retires_worker(tmp_path):
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    worker = SimpleNamespace(process=process)
    latest = dict(
        environment_success=False, reward=0.0, terminal=False, calls=2, env_steps=5
    )
    session = SimpleNamespace(
        config={"python_memory_limit_gib": 0.000001},
        _worker=worker,
        _healthy=True,
        output=tmp_path,
        latest=latest,
        ready={},
    )

    def rpc():
        process.wait(timeout=5)
        raise RuntimeError("connection closed")

    try:
        reply = guarded_execute(session, "python", {"code": "bad allocation"}, rpc)
        assert CHECK_INTERVAL_S == 0.1
        assert reply["episode"]["terminal"]
        assert reply["episode"]["reason"] == "code_memory_limit"
        assert reply["episode"]["env_steps"] == 5
        assert not reply["episode"]["environment_state_confirmed"]
        assert (
            reply["result"]["memory_limit"]["rss_bytes"]
            > reply["result"]["memory_limit"]["limit_bytes"]
        )
        assert not session._healthy
        assert (
            json.loads((tmp_path / "memory-limit.json").read_text())["arguments"][
                "code"
            ]
            == "bad allocation"
        )
        assert len((tmp_path / "tool-calls.jsonl").read_text().splitlines()) == 1
        # A second tool call must neither reconnect nor execute the dangerous code again.
        assert guarded_execute(session, "python", {}, lambda: 1 / 0) is reply
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()


def test_normal_cell_and_disabled_guard(tmp_path):
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    session = SimpleNamespace(
        config={"python_memory_limit_gib": 1},
        _worker=SimpleNamespace(process=process),
        output=tmp_path,
    )
    try:
        assert guarded_execute(session, "python", {}, lambda: {"ok": True}) == {
            "ok": True
        }
        assert process.poll() is None
        assert not (tmp_path / "memory-limit.json").exists()
        session.config["python_memory_limit_gib"] = 0
        assert guarded_execute(session, "python", {}, lambda: 42) == 42
    finally:
        process.kill()
        process.wait()


def test_memory_receipt_is_code_cost_without_claiming_no_effect():
    from verl.trainer.ppo.robot_policy import code_label

    label = code_label(
        [
            dict(
                name="python",
                result=dict(
                    termination_reason="code_memory_limit",
                    memory_limit=dict(rss_bytes=200, limit_bytes=100),
                ),
            )
        ]
    )
    assert label == dict(category="memory_limit", cost=0.5, no_effect=False)


def test_pooled_session_returns_terminal_result_without_rpc_retry(tmp_path):
    from pyrualean.integrations.verl.session import EpisodeUnavailable

    from examples.taichu.libero.sim_pool import PooledEpisodeProcess

    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    released = []

    def rpc(*args, **kwargs):
        process.wait(timeout=5)
        raise EpisodeUnavailable("connection closed")

    worker = SimpleNamespace(
        process=process, call=rpc, episodes_served=0, log_path=None
    )
    pool = SimpleNamespace(
        release=lambda *args, **kwargs: released.append(kwargs["healthy"])
    )
    session = PooledEpisodeProcess(
        {"python_memory_limit_gib": 0.000001}, output_root=tmp_path, pool=pool
    )
    session.output = tmp_path
    session.ready = {
        "episode": dict(environment_success=False, reward=0.0, terminal=False)
    }
    session._worker = worker
    try:
        reply = session.execute("python", {"code": "huge_array()"})
        assert session.call("result") == reply["episode"]
        session.close()
        assert released == [False]
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
