"""The evaluation loop of the PyRUA_Lean adapter.

The policy is a program a language model writes while the episode runs: between two actions it
may think for minutes, and it decides itself when it has finished.  The loop is demo_policy's
with three differences, each because of that:

* ``get_action`` is asked again while it answers "wait" (the policy server never holds one
  request longer than a few seconds, so the client's request timeout stays what it is);
* an empty answer means the program has finished: the episode ends there and RoboDojo judges
  the scene as it stands;
* every observation carries the episode's step count and limit, which the program needs to
  budget its motions, and whether this client's pictures run an observation behind its state
  (``additional_info["pyrualean"]``); the benchmark's verdict is reported to the policy
  server once the episode is over (the protocol's ``trial_end``).

Nothing else is read from the environment: the observation is the one RoboDojo's client
builds, the actions are joint targets.
"""

from __future__ import annotations

from typing import Any
import json
import os
from pathlib import Path
from concurrent.futures import Future, wait
import math
import queue
import threading
import time


class NativeProgress(dict):
    """Native-only phase receipts, separate from observation and task verdict."""

    def __init__(self, env):
        super().__init__(phase='policy_reset', command_seq=0)
        self.env, self.sequence, self.last_write = env, 0, 0.0
        self.filename = os.environ.get('ROBOHARNESS_NATIVE_PROGRESS_FILE')
        self.publish()

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.publish()

    def publish(self):
        if not self.filename:
            return
        self.sequence += 1
        try:
            step = int(self.env.take_action_cnt[0])
        except (AttributeError, TypeError, ValueError, IndexError):
            step = None
        row = dict(self, schema='native-progress-v1', sequence=self.sequence,
                   session_id=os.environ.get('ROBOHARNESS_NATIVE_SESSION_ID'),
                   pid=os.getpid(), native_step=step, monotonic_at=time.monotonic(), at=time.time())
        try:
            path = Path(self.filename)
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(row)+'\n')
            temporary.replace(path)
            self.last_write = time.monotonic()
        except OSError:
            pass  # Diagnostics are not a prerequisite for physics or RGB.


class ActionReceiver:
    """One serialized RPC worker; only the native main thread may render."""

    def __init__(self, env, client, progress):
        self.env, self.client, self.progress = env, client, progress
        self.pending, self.closed = None, False
        self.requests = queue.Queue()
        self.period = float(os.environ.get('ROBOHARNESS_NATIVE_IDLE_RENDER_S', '1'))
        if not math.isfinite(self.period) or not .05 <= self.period <= 10:
            raise ValueError('idle render interval must be finite and in [0.05, 10]')
        self.worker = threading.Thread(target=self._run, name='physical-action-receive', daemon=True)
        self.worker.start()

    def _run(self):
        while True:
            future = self.requests.get()
            if future is None:
                return
            try:
                value = self.client.call(func_name='get_action')
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(value)

    @property
    def busy(self):
        return self.pending is not None and not self.pending.done()

    def receive(self):
        if self.closed or self.busy:
            raise RuntimeError('native action receiver is closed or already has an outstanding RPC')
        self.pending = Future()
        self.requests.put(self.pending)
        while not wait([self.pending], timeout=self.period).done:
            self.progress['phase'] = 'policy_wait_render'
            # Isaac Lab SimulationContext.render() disables playSimulations
            # around the app update. Do not use app.update()/sim.step() here.
            self.env.sim.sim.render()
            self.progress['phase'] = 'action_receive'
        return self.pending.result()

    def close(self):
        self.closed = True
        self.requests.put(None)
        self.worker.join(timeout=.1)


def _receive_action(env, client, progress):
    render = getattr(getattr(getattr(env, 'sim', None), 'sim', None), 'render', None)
    enabled = os.environ.get('ROBOHARNESS_NATIVE_FAILSAFE_IO') == '1'
    enabled = enabled and os.environ.get('ROBOHARNESS_NATIVE_IDLE_RENDER', '1') == '1'
    if not enabled or not callable(render):
        return client.call(func_name='get_action')
    receiver = getattr(env, '_physical_action_receiver', None)
    if receiver is None or receiver.closed:
        receiver = ActionReceiver(env, client, progress)
        env._physical_action_receiver = receiver
    return receiver.receive()


def _pictures_behind() -> int:
    """How many observations the client's pictures run behind its state.

    RoboDojo's client used to hand out the frame rendered before the current physics state:
    an observation's pictures showed the robot one observation earlier than its state did
    (RoboDojo issue 38).  Since ``env/camera_manager/capture/render_sync.py`` (commit 6e3190f)
    it renders the current state before it captures.  The policy pairs a picture with the
    state it shows, so it has to know which client this is.
    """

    try:
        from env.camera_manager.capture import render_sync  # noqa: F401 - RoboDojo's own
    except Exception:  # noqa: BLE001 - an older client, or not a RoboDojo client at all
        return 1
    return 0


def _status(task_env: Any, env_idx: int = 0) -> dict[str, Any]:
    info: dict[str, Any] = {"pictures_behind": _pictures_behind()}
    # RoboDojo's environment counts per environment; XPolicyLab's debug environment has one
    # counter and its own names
    taken = getattr(task_env, "take_action_cnt", None)
    try:
        info["step"] = int(taken[env_idx])
    except (TypeError, IndexError, ValueError):
        if isinstance(getattr(task_env, "episode_step", None), int):
            info["step"] = task_env.episode_step
    for name in ("step_lim", "episode_step_limit"):
        try:
            info["step_limit"] = int(getattr(task_env, name))
            break
        except (TypeError, ValueError, AttributeError):
            continue
    for name in ("task_name", "eval_seed"):
        value = getattr(task_env, name, None)
        if value is not None:
            info[name] = value
    seeds = getattr(task_env, "env_seeds", None)
    try:
        info["layout"] = int(seeds[env_idx])
    except (TypeError, IndexError, ValueError):
        pass
    return info


def _waiting(actions: Any) -> bool:
    return (
        isinstance(actions, (list, tuple))
        and len(actions) == 1
        and isinstance(actions[0], dict)
        and actions[0].get("pyrualean") == "wait"
    )


def _judge_as_it_stands(task_env: Any) -> None:
    """End an episode the program has finished: RoboDojo runs its final checks now."""

    if task_env.is_episode_end() or not hasattr(task_env, "success"):
        return  # over already, or an environment with nothing to judge (the debug one)
    running = (
        task_env.get_running_env_idx_list()
        if hasattr(task_env, "get_running_env_idx_list")
        else [0]
    )
    for env_idx in running:
        task_env.success[env_idx] = False
    task_env.is_episode_end()


def _report_environment_error(task_env, model_client, exc, phase):
    """Never render, record video or run reward checks on the error path."""
    try:
        native_step = int(task_env.take_action_cnt[0])
    except (AttributeError, TypeError, IndexError, ValueError):
        native_step = None
    row = dict(schema='native-execution-error-v1',
        session_id=os.environ.get('ROBOHARNESS_NATIVE_SESSION_ID'), pid=os.getpid(),
        phase=phase, error_type=type(exc).__name__, message=str(exc)[:1000],
        native_step=native_step, outcome_uncertain=True)
    filename = os.environ.get('ROBOHARNESS_NATIVE_ERROR_FILE')
    if filename:
        try:
            target = Path(filename)
            tmp = target.with_suffix('.tmp')
            tmp.write_text(json.dumps(row)+'\n')
            tmp.replace(target)
        except OSError as error:
            print(f'[PyRUA_Lean] error receipt persistence failed: {error}', flush=True)
    # The sidecar above is an independent fallback if this RPC cannot arrive.
    receiver = getattr(task_env, '_physical_action_receiver', None)
    if receiver is not None and receiver.busy:
        return  # Never interleave a notification with an outstanding WS call.
    try:
        model_client.call(func_name='environment_error', obs=row)
    except Exception as error:
        print(f'[PyRUA_Lean] infrastructure notification failed: {type(error).__name__}', flush=True)


def _send_verdict(task_env, model_client, *, strict=False):
    verdict = dict(_status(task_env))
    try:
        verdict['success'] = bool(task_env.success[0])
    except (TypeError, IndexError, AttributeError):
        verdict['success'] = False
    try:
        model_client.call(func_name='trial_end', obs=verdict)
    except Exception as exc:
        if strict:
            raise
        print(f'[PyRUA_Lean] the verdict did not reach the policy server: {exc}', flush=True)


def _eval_loop(TASK_ENV, model_client, progress):
    control_ack = None
    while True:
        progress['phase'] = 'native_end_check'
        if TASK_ENV.is_episode_end():
            break
        progress['phase'] = 'observation_render_and_capture'
        obs = TASK_ENV.get_obs()
        info = dict(obs.get("additional_info") or {})
        info["pyrualean"] = _status(TASK_ENV)
        if control_ack is not None:
            info['physical_control'] = control_ack
            control_ack = None
        obs["additional_info"] = info
        progress['phase'] = 'observation_send'
        model_client.call(func_name="update_obs", obs=obs)
        progress['phase'] = 'action_receive'
        actions = _receive_action(TASK_ENV, model_client, progress)
        while _waiting(actions):
            actions = _receive_action(TASK_ENV, model_client, progress)
        if not actions:
            break  # the program has finished
        for action in actions:
            progress['command_seq'] = progress.get('command_seq', 0)+1
            progress['phase'] = 'action_received'
            if action.get('pyrualean') == 'environment_unavailable':
                raise RuntimeError('harness retired an uncertain or failed native execution')
            if action.get('pyrualean') in ('snapshot', 'restore', 'refresh', 'branch_reset'):
                progress['phase'] = 'physical_control_'+action['pyrualean']
                from pyrualean.hosts.physical_snapshot import control
                # Send one observation per request. Sending an ACK here and
                # another ordinary observation at the loop top can overwrite
                # the ACK before the waiting bridge thread reads it.
                control_ack = control(TASK_ENV, action)
                control_ack = dict(control_ack, operation=action['pyrualean'],
                                   request_id=action.get('request_id'))
                if action.get('pyrualean') == 'branch_reset':
                    control_ack = dict(control_ack, request_id=action.get('request_id'),
                                       generation=action.get('generation'))
                    if not control_ack.get('ok'):
                        # A failed rebuild may have destroyed camera products.
                        # Acknowledge from the preceding frame and abort; do not
                        # read/render the half-destroyed scene.
                        failed_obs = dict(obs)
                        failed_info = dict(obs.get('additional_info') or {})
                        failed_info['physical_control'] = control_ack
                        failed_obs['additional_info'] = failed_info
                        model_client.call(func_name="update_obs", obs=failed_obs)
                        raise RuntimeError('branch reset failed; retire native scene')
                continue
            progress['phase'] = 'native_action_execute'
            TASK_ENV.take_action(action)
            progress['phase'] = 'native_end_check'
            if TASK_ENV.is_episode_end():
                break


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    if os.environ.get('ROBOHARNESS_NATIVE_FAILSAFE_IO') != '1':
        model_client.call(func_name='reset')
        try:
            _eval_loop(TASK_ENV, model_client, {})
        finally:
            _judge_as_it_stands(TASK_ENV)
            _send_verdict(TASK_ENV, model_client)
        return
    progress = NativeProgress(TASK_ENV)
    try:
        model_client.call(func_name='reset')
        _eval_loop(TASK_ENV, model_client, progress)
        progress['phase'] = 'final_native_check'
        _judge_as_it_stands(TASK_ENV)
        progress['phase'] = 'native_verdict_send'
        _send_verdict(TASK_ENV, model_client, strict=True)
    except BaseException as exc:
        # Native reward may have completed before a final render/recording
        # exception. Preserve that genuine verdict using existing flags only.
        try:
            ended = bool(TASK_ENV.end_flag[0])
        except (AttributeError, TypeError, IndexError):
            ended = False
        if ended:
            _send_verdict(TASK_ENV, model_client)
        _report_environment_error(TASK_ENV, model_client, exc, progress['phase'])
        raise
    finally:
        receiver = getattr(TASK_ENV, '_physical_action_receiver', None)
        if receiver is not None:
            receiver.close()


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    num_envs = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if num_envs > 1:
        raise RuntimeError(
            f"RoboDojo started {num_envs} environments; PyRUA_Lean drives one conversation per "
            "environment.  Keep eval_batch: false in deploy.yml."
        )
    eval_one_episode(TASK_ENV, model_client)
