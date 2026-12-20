# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Between XPolicyLab's two calls and an environment a program steps.

XPolicyLab's evaluation client owns the simulator and asks a policy for actions: it sends an
observation (``update_obs``) and asks what to do (``get_action``).  A PyRUA-Lean episode is the
other way round: a program calls a tool, the tool steps the environment and reads what came
of it.  :class:`Bridge` turns one into the other.  The policy server answers ``get_action``
with the next native action a tool has asked for; the tool's ``step`` returns when the client
has taken it and sent the observation that followed.

A model thinks for minutes between two actions, far longer than the client waits for one
answer, so ``get_action`` never holds the client longer than ``poll_s``: when no tool has
stepped by then it answers :data:`WAIT`, and the adapter's ``deploy.py`` asks again.  An empty
answer means the program has finished.  ``deploy.py`` adds the episode's step count and limit
to each observation (``additional_info["pyrualean"]``) and reports the benchmark's verdict
when the episode is over (the protocol's ``trial_end``, which the server hands to
``on_trial_end``).

An older RoboDojo client's pictures run one observation behind its state (fixed upstream
in 6e3190f).  ``deploy.py`` says which client it is, and the bridge adds to each observation
the state its pictures show (``image_state``: the previous observation's for such a client),
which is what the tools take a wrist camera's pose from; where the client sends the cameras'
matrices, a late picture gets the matrix of the observation before as well.

:class:`PolicyModel` is the object XPolicyLab's policy server serves (its ``Model``);
:func:`serve` runs that server in this process.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from typing import Any

#: ``get_action``'s answer while the program is still thinking.
WAIT = [{"pyrualean": "wait"}]
#: The key ``deploy.py`` puts the episode's status under, in an observation's additional_info.
STATUS_KEY = "pyrualean"


class EpisodeOver(RuntimeError):
    """The evaluation client has ended the episode: no observation will follow."""


class NativeClientUnavailable(RuntimeError):
    """The native execution is unavailable or uncertain; not a task verdict."""


class Bridge:
    """One episode's meeting point of the evaluation client and the tools."""

    def __init__(self, poll_s: float = 20.0) -> None:
        self._cv = threading.Condition()
        self.poll_s = poll_s
        self._obs: dict[str, Any] | None = None
        self._serial = 0
        self._action: dict[str, Any] | None = None
        self._finished = False
        self._over: dict[str, Any] | None = None
        self._native_error: str | None = None
        self._native_progress: dict[str, Any] = {}
        self._status: dict[str, Any] = {}
        self._pictured: Any = None
        self.resets = 0

    # -- the evaluation client's side (the policy server calls these) -------------------------

    def reset(self) -> None:
        with self._cv:
            self.resets += 1
            self._cv.notify_all()

    def update_obs(self, obs: dict[str, Any]) -> None:
        with self._cv:
            info = (obs.get("additional_info") or {}).get(STATUS_KEY)
            if isinstance(info, dict):
                self._status = dict(info)
            # An older RoboDojo client hands out the frame rendered before the current
            # physics state: its pictures are of the robot as the previous observation's
            # state has it (a wrist camera's picture fits that end-effector pose to a
            # millimetre, and the current one only while the arm stands still).  deploy.py
            # says which client this is; a current one's pictures show the state they come with.
            state = obs.get("state")
            poses = {
                name: cam.get(key)
                for name, cam in (obs.get("vision") or {}).items()
                for key in ("extrinsic_matrix", "extrinsics_matrix")
                if isinstance(cam, dict) and cam.get(key) is not None
            }
            behind = int(self._status.get("pictures_behind") or 0)
            if behind >= 1 and self._pictured is not None:
                # ... and so are the camera poses it sends along (RoboDojo issue 38): a wrist
                # camera's depth image belongs with the pose of the observation before
                obs["image_state"], then = self._pictured
                for name, cam in (obs.get("vision") or {}).items():
                    if name in then and isinstance(cam, dict):
                        for key in ("extrinsic_matrix", "extrinsics_matrix"):
                            if cam.get(key) is not None:
                                cam[key] = then[name]
            else:
                obs["image_state"] = state
            self._pictured = (state, poses)
            self._obs = obs
            self._serial += 1
            self._cv.notify_all()

    def get_action(self) -> list[dict[str, Any]]:
        with self._cv:
            self._cv.wait_for(lambda: self._action is not None or self._finished, self.poll_s)
            if self._native_error is not None:
                return [{"pyrualean": "environment_unavailable"}]
            if self._action is not None:
                action, self._action = self._action, None
                self._cv.notify_all()
                return [action]
            return [] if self._finished else WAIT

    def episode_end(self, info: dict[str, Any] | None) -> None:
        with self._cv:
            self._over = dict(info or {})
            # A real final native verdict can arrive just after process exit.
            self._native_error = None
            path = getattr(self, 'outcome_path', None)
            if path is not None:
                path.write_text(json.dumps(self._over, indent=2, default=str)+'\n')
            self._cv.notify_all()

    # -- the tools' side ------------------------------------------------------------------------

    def first_obs(self, timeout_s: float, alive: Any = None) -> dict[str, Any]:
        """The first observation of the episode; ``alive()`` false means the client died."""

        deadline = time.monotonic() + timeout_s
        with self._cv:
            while self._obs is None:
                if self._over is not None:
                    raise EpisodeOver("the episode ended before it began")
                self.assert_live(alive)
                left = deadline - time.monotonic()
                if left <= 0:
                    diagnose = getattr(self, 'diagnose', None)
                    if diagnose:
                        with contextlib.suppress(Exception):
                            diagnose('first_observation_timeout', {'timeout_s': timeout_s})
                    raise TimeoutError(
                        f"no observation from the evaluation client in {timeout_s:.0f} s"
                    )
                self._cv.wait(min(left, 2.0))
            self.assert_live(alive)
            return self._obs

    def get_obs(self) -> dict[str, Any]:
        with self._cv:
            self.assert_live()
            if self._obs is None:
                raise RuntimeError("no observation yet")
            return self._obs

    def status(self) -> dict[str, Any]:
        with self._cv:
            status = dict(self._status)
            if self._over is not None:
                status["over"] = True
                # nothing more can be done: the budget is what has been spent
                status["step_limit"] = status.get("step", 0)
            if self._native_error is not None:
                status.update(unavailable=True, infrastructure_error=self._native_error)
            return status

    def assert_live(self, alive: Any = None) -> None:
        """Reject a dead client without converting process death to task failure."""
        with self._cv:
            live = alive() if self._native_error is None and self._over is None and alive is not None else True
            if self._native_error is None and self._over is None and not live:
                self._native_error = (
                    "the evaluation client exited without a native task verdict; "
                    "environment unavailable (infrastructure failure)"
                )
                self._action = None
                self._cv.notify_all()
            if self._native_error is not None:
                raise NativeClientUnavailable(self._native_error)

    def environment_error(self, error: dict[str, Any]) -> None:
        """Wake waiters even if a native exception prevents final-frame capture."""
        with self._cv:
            if self._over is not None:
                return  # A genuine native verdict survives later cleanup errors.
            self._native_error = (
                f"native infrastructure error in {error.get('phase', 'unknown')}: "
                f"{error.get('error_type', 'Error')}: {str(error.get('message', ''))[:1000]}"
            )
            self._action = None
            self._finished = True
            self._cv.notify_all()

    def native_progress(self, progress: dict[str, Any]) -> None:
        """A diagnostic heartbeat is never an observation or an action ACK."""
        with self._cv:
            self._native_progress = dict(progress)

    @property
    def over(self) -> dict[str, Any] | None:
        with self._cv:
            return None if self._over is None else dict(self._over)

    def step(self, action: dict[str, Any], timeout_s: float = 600.0, *, should_cancel: Any = None,
             alive: Any = None) -> dict[str, Any]:
        """Have the client take one native action; returns the observation that follows.

        Raises :class:`EpisodeOver` when the client ended the episode on that action (the task
        is solved, or the budget is spent) or had ended it before.
        """

        deadline = time.monotonic() + timeout_s
        with self._cv:
            self.assert_live(alive)
            if self._over is not None or self._finished:
                raise EpisodeOver("the episode is over")
            if should_cancel is not None and should_cancel():
                raise RuntimeError("bridge request cancelled")
            before = self._serial
            self._action = action
            self._cv.notify_all()
            while self._serial == before and self._over is None:
                self.assert_live(alive)
                if should_cancel is not None and should_cancel():
                    self._action = None
                    raise RuntimeError("bridge request cancelled")
                left = deadline - time.monotonic()
                if left <= 0:
                    consumed = self._action is None
                    diagnose = getattr(self, 'diagnose', None)
                    if diagnose:
                        with contextlib.suppress(Exception):
                            diagnose('command_ack_timeout', {
                                'command_consumed': consumed, 'timeout_s': timeout_s,
                                'operation': action.get('pyrualean', 'native_action')})
                    self._native_error = (
                        f"native command acknowledgement timed out after {timeout_s:g} s; "
                        f"command_consumed={consumed}; execution outcome is uncertain; "
                        "cached observation is invalid and the command must not be repeated automatically; "
                        f"last_native_phase={self._native_progress.get('phase', 'unknown')}; "
                        f"native_command_seq={self._native_progress.get('command_seq', 'unknown')}; "
                        f"native_step={self._native_progress.get('native_step', 'unknown')}"
                    )
                    self._action = None
                    self._finished = True
                    self._cv.notify_all()
                    raise NativeClientUnavailable(self._native_error)
                self._cv.wait(min(left, 2.0))
            self.assert_live(alive)
            if self._serial == before:
                raise EpisodeOver("the episode ended on this action")
            assert self._obs is not None
            return self._obs

    def finish(self) -> None:
        """The program has no more actions: the client judges the scene and ends the episode."""

        with self._cv:
            self._finished = True
            self._cv.notify_all()

    def abandon(self) -> None:
        """The client has left this episode (it reset): nothing more will come of it.

        A verdict the client has already reported stands.
        """

        with self._cv:
            self._finished = True
            if self._over is None:
                self._over = {"success": False, "abandoned": True}
            self._cv.notify_all()

    def verdict(self, timeout_s: float = 300.0, alive: Any = None) -> dict[str, Any] | None:
        """What the client reported at the end of the episode.

        ``None`` when nothing came in time or ``alive()`` turned false (the client died).
        """

        deadline = time.monotonic() + timeout_s
        with self._cv:
            while self._over is None:
                left = deadline - time.monotonic()
                if left <= 0 or (alive is not None and not alive()):
                    return None
                self._cv.wait(min(left, 2.0))
            return dict(self._over)


class BridgeEnv:
    """The environment :mod:`.robodojo_tools` steps, over a :class:`Bridge`."""

    def __init__(self, bridge: Bridge, alive: Any = None) -> None:
        self.bridge = bridge
        self.alive = alive  # false once the evaluation client's process has gone

    def get_obs(self) -> dict[str, Any]:
        self.assert_available()
        return self.bridge.get_obs()

    def assert_available(self) -> None:
        """Check without an action, render, or inspection of private scene state."""
        self.bridge.assert_live(self.alive)

    def get_status(self) -> dict[str, Any]:
        return self.bridge.status()

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        try:
            obs = self.bridge.step(action, alive=self.alive)
            done = False
        except EpisodeOver:
            obs, done = self.bridge.get_obs(), True
        return obs, 0.0, done, {"status": self.bridge.status()}

    def episode_over(self) -> bool:
        """The client has ended the episode and reported its verdict."""

        return self.bridge.over is not None

    def physical_control(self, command, path):
        if command not in ('snapshot', 'restore', 'refresh'):
            raise ValueError('unknown physical control command')
        import os
        import math
        import uuid
        timeout = float(os.environ.get('ROBOHARNESS_PHYSICAL_CONTROL_TIMEOUT_S', '60'))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('physical control timeout must be finite and positive')
        request_id = uuid.uuid4().hex
        obs = self.bridge.step({'pyrualean':command, 'path':str(path), 'request_id':request_id},
                               timeout_s=timeout, alive=self.alive)
        info = obs.get('additional_info')
        ack = info.get('physical_control') if isinstance(info, dict) else None
        ack = ack if isinstance(ack, dict) else {}
        if ack.get('request_id') != request_id or ack.get('operation') != command:
            # A control receipt for another request cannot certify a snapshot
            # or a restored scene. Retire this transport instead of retrying an
            # uncertain command on the same simulation.
            self.bridge.environment_error(dict(phase='physical_control_ack',
                error_type='ControlAcknowledgementMismatch',
                message='physical control acknowledgement does not match request/operation'))
            raise NativeClientUnavailable('physical control acknowledgement does not match request/operation')
        if not ack.get('ok'):
            if ack.get('unsupported'):
                from .physical_snapshot import SnapshotUnsupported
                raise SnapshotUnsupported(str(ack.get('error')))
            raise RuntimeError('physical branch control failed: '+str(ack.get('error', 'missing acknowledgement')))
        return ack

    def refresh_physical_observation(self):
        """A fixed render-only fence; no native action or private state export."""
        return self.physical_control('refresh', '')

    def conclude(self) -> None:
        self.bridge.finish()
        self.bridge.verdict(alive=self.alive)


class PolicyModel:
    """XPolicyLab's ``Model`` for a PyRUA-Lean episode: every call goes to a :class:`Bridge`."""

    def __init__(self, bridge: Bridge) -> None:
        self.bridge = bridge
        bridge._policy_model = self
        self.observation_router = None

    def reset(self) -> None:
        self.bridge.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        if self.observation_router is not None:
            self.observation_router.update_obs(obs)
        else:
            self.bridge.update_obs(obs)

    def get_action(self) -> list[dict[str, Any]]:
        return self.bridge.get_action()

    def environment_error(self, obs: dict[str, Any]) -> bool:
        self.bridge.environment_error(obs)
        return True

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        self.bridge.episode_end(result)
        return True

    def update_obs_batch(self, obs_list: Any) -> None:
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")

    def get_action_batch(self, env_idx_list: Any = None) -> Any:
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")


class Server:
    """XPolicyLab's websocket policy server, run in a thread of this process."""

    def __init__(self, model: Any, host: str, port: int) -> None:
        # XPolicyLab is importable once the host has put its checkout on sys.path
        from client_server.ws.model_server import PolicyServer, PolicyServerConfig

        self._loop = asyncio.new_event_loop()
        self._server = PolicyServer(model, PolicyServerConfig(host=host, port=int(port)))
        self._thread = threading.Thread(
            target=self._run, name="xpolicylab-policy-server", daemon=True
        )
        self.error: BaseException | None = None
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._server.serve_forever())
        except BaseException as exc:  # noqa: BLE001 - reported by the host
            self.error = exc

    def stop(self) -> None:
        if not self._thread.is_alive():
            return
        try:
            asyncio.run_coroutine_threadsafe(self._server.stop(), self._loop).result(timeout=10)
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=10)


def serve(bridge: Bridge, host: str, port: int) -> Server:
    """Serve ``bridge`` to an XPolicyLab evaluation client on ``host:port``."""

    return Server(PolicyModel(bridge), host, port)


__all__ = [
    "NativeClientUnavailable",
    "Bridge",
    "BridgeEnv",
    "EpisodeOver",
    "PolicyModel",
    "STATUS_KEY",
    "Server",
    "WAIT",
    "serve",
]
