"""LIBERO scene and transport faults must not contaminate the next episode."""

from types import SimpleNamespace

import pytest
from PIL import Image

from examples.taichu.libero.simulator import PooledWorkerHost


def test_check_new_scene_frames_only(tmp_path):
    host = PooledWorkerHost()
    tmp_path = tmp_path / "agentview.png"
    tmp_path.mkdir()
    host._camera_dir, host._next_frame = tmp_path, 0
    Image.new("RGB", (4, 4), (1, 1, 1)).save(tmp_path / "00.png")
    host._check_health()
    assert host._next_frame == 1
    Image.new("RGB", (4, 4)).save(tmp_path / "01.png")
    with pytest.raises(RuntimeError, match="black agentview"):
        host._check_health()


def test_only_native_transport_failure_or_dead_server_triggers_eviction(tmp_path):
    host = PooledWorkerHost()
    host._camera_dir, host._next_frame = tmp_path, 0
    error = "ToolError: move_to: env.step: HTTP request failed: Connection refused"
    result = dict(stdout=error, primitive_calls=[dict(ok=False, error="invalid pose")])
    host._check_health(dict(result=result, episode=dict(environment_success=False)))
    result["primitive_calls"][0]["error"] = error
    with pytest.raises(RuntimeError, match="transport failure"):
        host._check_health(dict(result=result))
    host.env_daemon = SimpleNamespace(_proc=SimpleNamespace(poll=lambda: 1))
    with pytest.raises(RuntimeError, match="env_server exited"):
        host._check_health()


@pytest.mark.parametrize("robot", ["libero", "robotwin"])
def test_stale_reset_replaced_once_then_healthy_replacement_reused(
    tmp_path, monkeypatch, robot
):
    from examples.taichu.libero import sim_pool

    class Worker:
        alive, closed, process, last_task_key, episodes_served, log_path = (
            True,
            False,
            None,
            None,
            0,
            None,
        )

        def __init__(self, *args, **kwargs):
            self.outputs = []

        def launch(self):
            pass

        def start_episode(self, config, output):
            self.outputs.append(output)
            if self is stale:
                raise sim_pool.EpisodeUnavailable("black agentview")
            return {}

        def end_episode(self, reason):
            self.episodes_served += 1

        def destroy(self):
            self.closed = True

    monkeypatch.setattr(sim_pool, "PersistentSimWorker", Worker)
    config = dict(robot=robot, python="/usr/bin/python3")
    pool = sim_pool.PersistentSimPool(max_idle=4, max_episodes_per_worker=32)
    other, stale = Worker(), Worker()
    pool.release(other, config, healthy=True)
    pool.release(stale, config, healthy=True)
    episode = sim_pool.PooledEpisodeProcess(config, output_root=tmp_path, pool=pool)
    episode.start()
    fresh = episode._worker
    assert stale.closed and fresh is not other
    assert fresh.outputs != stale.outputs
    episode.close()
    assert pool.acquire(config, pool_log_dir=tmp_path) == (fresh, True)
    pool.shutdown()


def test_robotwin_checks_head_camera_and_planner_transport(tmp_path):
    from examples.taichu.robotwin.simulator import RoboTwinPooledWorkerHost

    host = RoboTwinPooledWorkerHost()
    camera = tmp_path / "head_rgb.png"
    camera.mkdir()
    Image.new("RGB", (4, 4), "red").save(camera / "00.png")
    host._start_health_checks(tmp_path, "head_rgb.png")
    host.current_episode = SimpleNamespace(
        execute=lambda *args: dict(
            result={
                "primitive_calls": [
                    dict(
                        ok=False,
                        error="env.plan_arm_path: HTTP request failed: Connection refused",
                    ),
                ]
            }
        )
    )
    with pytest.raises(RuntimeError, match="RoboTwin simulator transport failure"):
        host.execute("python", {})
    Image.new("RGB", (4, 4)).save(camera / "01.png")
    with pytest.raises(RuntimeError, match="RoboTwin black head_rgb"):
        host._check_health()
