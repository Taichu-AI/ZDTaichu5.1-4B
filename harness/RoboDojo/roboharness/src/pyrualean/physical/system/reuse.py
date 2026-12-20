"""Bounded, exclusive reuse of an independent native branch.

This module does not reset a simulator or relax replay/image gates. The host's
rebuild adapter must create a new Bridge/NativeToolkit generation. Callers must
still restore the frozen prefix and validate observations before execution.
"""
from dataclasses import dataclass
import threading


class ReuseCancelled(RuntimeError):
    """Stop the caller; cancellation must not trigger a fresh launch."""


@dataclass(frozen=True)
class BranchIdentity:
    task: str
    layout: int
    seed: int
    step_limit: int
    physical_gpu: str
    source_sha256: str

    def __post_init__(self):
        if not self.task or not self.physical_gpu or not self.source_sha256:
            raise ValueError('complete frozen branch identity required')
        if isinstance(self.step_limit, bool) or not isinstance(self.step_limit, int) or self.step_limit <= 0:
            raise ValueError('positive native step limit required')


@dataclass(frozen=True)
class Generation:
    toolkit: object
    bridge: object
    workspace: object
    journal: object
    ledger: object
    epoch: int
    native_pid: int
    app_id: int


class ReusableBranch:
    """A single branch lease; never share an active/paused candidate.

    ``rebuild(old, identity, epoch, cancelled)`` returns a completely new
    Generation after acknowledged step-zero native rebuild. ``dispose`` owns
    exact process-tree cleanup, including incomplete rebuilds. A failed attempt
    consumes its allowance and retires the process; the caller may boot fresh.
    No candidate budgets, main state, or FreshPool counters are changed here.
    """
    def __init__(self, identity, generation, rebuild, dispose):
        self.identity = identity
        self.generation = generation
        self._rebuild = rebuild
        self._dispose = dispose
        self._lock = threading.Lock()
        self._state = 'leased'
        self.rebuilds = 0
        self.retirement_reason = None
        self.cleanup_complete = False

    def release(self, *, reusable):
        with self._lock:
            if self._state != 'leased':
                raise RuntimeError('branch is not leased')
            if reusable:
                self._state = 'idle'
                return
            self._state = 'retired'
            self.retirement_reason = 'candidate cannot be reused'
        self._cleanup()

    def acquire(self, identity, cancelled=lambda: False):
        """Return a new generation, or None to request an independent fresh boot."""
        with self._lock:
            if self._state == 'leased' or self._state == 'rebuilding':
                raise RuntimeError('branch already claimed')
            if self._state == 'retired':
                return None
            was_cancelled = cancelled()
            if identity != self.identity or was_cancelled or self.rebuilds >= 2:
                self._state = 'retired'
                self.retirement_reason = 'identity mismatch, cancellation, or rebuild limit'
                retire = True
            else:
                self._state = 'rebuilding'
                self.rebuilds += 1
                old = self.generation
                retire = False
        if retire:
            self._cleanup()
            if was_cancelled:
                raise ReuseCancelled('cancelled before rebuild')
            return None
        try:
            new = self._rebuild(old, identity, old.epoch + 1, cancelled)
            if cancelled():
                raise RuntimeError('cancelled after rebuild')
            if new.epoch != old.epoch + 1 or (new.native_pid, new.app_id) != (old.native_pid, old.app_id):
                raise RuntimeError('native identity or generation mismatch')
            for name in ('toolkit', 'bridge', 'workspace', 'journal', 'ledger'):
                if getattr(new, name) is getattr(old, name) or getattr(new, name) is None:
                    raise RuntimeError('stale generation component: ' + name)
            with self._lock:
                if self._state != 'rebuilding':
                    raise RuntimeError('branch retired during rebuild')
                self.generation = new
                self._state = 'leased'
            return new
        except BaseException as exc:
            with self._lock:
                self._state = 'retired'
                self.retirement_reason = type(exc).__name__ + ': ' + str(exc)
            self._cleanup()
            # Cancellation/interrupt is never silently converted to a fresh launch.
            if isinstance(exc, (KeyboardInterrupt, SystemExit)) or cancelled():
                raise
            return None

    def close(self):
        with self._lock:
            if self._state == 'rebuilding':
                # Adapter sees cancellation via caller token; do not race scene teardown.
                raise RuntimeError('cancel and join rebuild before closing branch')
            self._state = 'retired'
            self.retirement_reason = self.retirement_reason or 'closed'
        return self._cleanup()

    def _cleanup(self):
        if not self.cleanup_complete:
            self.cleanup_complete = self._dispose() is True
        return self.cleanup_complete


class BridgeRotation:
    """PolicyModel.update_obs hook for an acknowledged reset boundary.

    Host registration must happen before sending branch_reset. The policy
    protocol serializes update_obs before its next get_action. Deliver the ACK
    to the old waiter, but route the next get_action to an empty new Bridge.
    Failed/missing/stale ACKs never rotate; the owner retires on timeout/error.
    """
    def __init__(self, model):
        self.model = model
        self._pending = None
        self._lock = threading.Lock()

    def arm(self, request_id, generation, identity):
        if not request_id:
            raise ValueError('unique reset request id required')
        with self._lock:
            if self._pending is not None:
                raise RuntimeError('reset already pending')
            self._pending = (request_id, generation, identity, self.model.bridge)

    def update_obs(self, obs):
        from ...hosts.xpolicylab_bridge import Bridge
        with self._lock:
            pending = self._pending
            if pending is None:
                self.model.bridge.update_obs(obs)
                return
            request_id, generation, identity, old = pending
            info = obs.get('additional_info') or {}
            ack = info.get('physical_control') or {}
            status = info.get('pyrualean') or {}
            if ack.get('request_id') != request_id or ack.get('generation') != generation:
                # Do not let unrelated observations acknowledge the old step waiter.
                return
            if (not ack.get('ok') or ack.get('operation') != 'branch_reset'
                    or status.get('step') != 0 or status.get('step_limit') != identity.step_limit
                    or status.get('task_name') != identity.task
                    or status.get('layout') != identity.layout
                    or status.get('eval_seed') != identity.seed):
                old.update_obs(obs)
                self._pending = None
                return
            new = Bridge(poll_s=old.poll_s)
            clean = dict(obs, additional_info=dict(info))
            clean['additional_info'].pop('physical_control', None)
            new.update_obs(clean)
            new._policy_model = self.model
            self.model.bridge = new
            self._pending = None
            old.update_obs(obs)


def rotating_policy_model(bridge):
    """Create an opt-in PolicyModel; ordinary hosts keep their original model."""
    from ...hosts.xpolicylab_bridge import PolicyModel

    class RotatingPolicy(PolicyModel):
        def __init__(self, bridge):
            super().__init__(bridge)
            self.rotation = BridgeRotation(self)

        def update_obs(self, obs):
            self.rotation.update_obs(obs)

    return RotatingPolicy(bridge)


def rebuild_native(child, daemons, identity, directory, epoch, cancelled=lambda: False,
                   timeout_s=120):
    """Host adapter for one explicit isolated hard rebuild (opt-in only).

    Return a NEW native toolkit and the receipt. PhysicalToolkit/robot ledger
    construction remains with BranchTrials, followed by its unchanged gates.
    A failure is fatal to this native process; the lease owner must dispose it.
    """
    import json
    import uuid
    from pathlib import Path
    from ...hosts.xpolicylab_robodojo import _toolkit
    old_env = child._primitives.env
    old = old_env.bridge
    model = getattr(old, '_policy_model', None)
    if model is None or model.bridge is not old:
        raise RuntimeError('native host does not expose the current policy bridge')
    if cancelled():
        raise ReuseCancelled('cancelled before native rebuild')
    status = old.status()
    if (status.get('task_name') != identity.task or status.get('layout') != identity.layout
            or status.get('eval_seed') != identity.seed or status.get('step_limit') != identity.step_limit):
        raise RuntimeError('frozen native identity mismatch')
    host = getattr(child, '_reuse_host', None)
    if host is None or host['identity'] != identity:
        raise RuntimeError('branch-only native reuse host was not explicitly registered')
    attempts = host.get('attempts', 0)
    if attempts >= 2:
        raise RuntimeError('two hard rebuilds exhausted')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    request = uuid.uuid4().hex
    spec = directory / 'reset-spec.private.json'
    spec.write_text(json.dumps(dict(task=identity.task, layout=identity.layout,
        eval_seed=identity.seed, method='hard_rebuild', native_step_limit=identity.step_limit)))
    spec.chmod(0o600)
    router = getattr(model, 'observation_router', None)
    if router is None:
        router = BridgeRotation(model)
        model.observation_router = router
    host['attempts'] = attempts + 1
    router.arm(request, epoch, identity)
    obs = old.step(dict(pyrualean='branch_reset', path=str(spec), request_id=request,
                        generation=epoch), timeout_s=timeout_s, should_cancel=cancelled)
    ack = (obs.get('additional_info') or {}).get('physical_control') or {}
    new = model.bridge
    if new is not old:
        for daemon in daemons:
            if getattr(daemon, 'bridge', None) is old:
                daemon.bridge = new
    if (not ack.get('ok') or ack.get('request_id') != request
            or ack.get('generation') != epoch or new is old
            or not ack.get('pid') or ack.get('pid') != ack.get('old_pid')
            or not ack.get('app_id') or ack.get('app_id') != ack.get('old_app_id')):
        raise RuntimeError('reset ACK/generation/native identity validation failed')
    # The reset waiter has returned and the next policy call uses the new bridge.
    # Stale frontends must now refuse commands, rather than queueing stale actions.
    old.abandon()
    if cancelled():
        raise ReuseCancelled('cancelled after native rebuild')
    new.outcome_path = directory / 'native-outcome.json'
    native = _toolkit(new, host['cell'], directory / 'native', True,
                      alive=old_env.alive, depth=host['depth'])
    native.branch_factory = child.branch_factory
    if hasattr(child, 'branch_prewarm_factory'):
        native.branch_prewarm_factory = child.branch_prewarm_factory
    native._reuse_host = host
    from .replay import enable_replay
    enable_replay(native)  # Must precede prefix replay, while native step is zero.
    return native, ack


class BranchReuseManager:
    """Opt-in single dirty cache: ready fresh, then idle rebuild, then cold wait.

    Native launch/trial budgets and the pool capacity remain with their owners.
    """
    def __init__(self, factory, *, rebuild=rebuild_native, stop=None, max_idle=1):
        if max_idle != 1:
            raise ValueError('initial branch reuse supports one idle process')
        self.factory, self.rebuild = factory, rebuild
        self.stop = stop or self._stop
        self._cv = threading.Condition()
        self._idle = []
        self._active = {}
        self._released = {}
        self._retired = []
        self._busy = 0
        self._closed = threading.Event()
        self.events = []

    @staticmethod
    def _stop(child, daemons):
        complete = True
        try:
            child.close()
        except Exception:
            complete = False
        for daemon in reversed(daemons):
            try:
                result = daemon.stop(grace_s=1) if daemon.__class__.__name__ == '_Client' else daemon.stop()
                if result is False:
                    complete = False
                proc = getattr(daemon, 'proc', None)
                if proc is not None and proc.poll() is None:
                    complete = False
                thread = getattr(daemon, '_thread', None)
                if thread is not None and thread.is_alive():
                    complete = False
            except Exception:
                # The wrapper may exit a moment before its own PGID children.
                # Wait for natural exit; never release a still-live permit.
                import time
                released = False
                if daemon.__class__.__name__ == 'GpuPermit':
                    deadline = time.monotonic() + 3
                    while time.monotonic() < deadline:
                        time.sleep(.05)
                        try:
                            released = daemon.stop() is not False
                            if released:
                                break
                        except Exception:
                            pass
                if not released:
                    complete = False
        return complete

    def _dispose(self, payload):
        complete = self.stop(*payload) is True
        if not complete:
            with self._cv:
                self._retired.append(payload)
        return complete

    def acquire(self, directory, *, should_cancel=None, prewarmed=None):
        cancelled = lambda: self._closed.is_set() or bool(should_cancel and should_cancel())
        with self._cv:
            if cancelled():
                raise ReuseCancelled('reuse manager closed or caller cancelled')
            self._busy += 1
        acquired = None
        def check_cancelled():
            if cancelled():
                raise ReuseCancelled('reuse caller cancelled')
        try:
            if prewarmed is not None:
                acquired = prewarmed.try_take_ready(check_cancelled)
            with self._cv:
                check_cancelled()
                payload = self._idle.pop() if acquired is None and self._idle else None
            if payload:
                child, daemons = payload
                identity = child._reuse_host['identity']
                epoch = child._reuse_host.get('attempts', 0) + 1
                try:
                    native, receipt = self.rebuild(child, daemons, identity, directory, epoch, cancelled)
                    acquired = (native, daemons)
                    self.events.append(dict(kind='rebuild', generation=epoch, receipt=receipt))
                except BaseException:
                    self._dispose(payload)
                    if cancelled():
                        raise ReuseCancelled('cancelled while rebuilding')
                    # A reset failure retires this process. Fresh remains subject
                    # to the caller's unchanged deadline/native permits.
                    import sys
                    if not isinstance(sys.exc_info()[1], Exception):
                        raise
                    self.events.append(dict(kind='rebuild_failed_retired'))
            if acquired is None:
                if cancelled():
                    raise ReuseCancelled('cancelled before fresh fallback')
                if prewarmed is not None:
                    from .prewarm import PoolUnavailable
                    # The real pool polls this callback while waiting; closing
                    # the manager cancels without expanding launch/time budgets.
                    try:
                        acquired = prewarmed.take(check_cancelled)
                    except PoolUnavailable:
                        pass
                if acquired is None:
                    acquired = self.factory(directory, should_cancel=cancelled)
            with self._cv:
                if cancelled():
                    raise ReuseCancelled('cancelled after acquisition')
                self._released.pop(id(acquired[0]), None)
                self._active[id(acquired[0])] = acquired
            return acquired
        except BaseException:
            if acquired is not None:
                self._dispose(acquired)
            raise
        finally:
            with self._cv:
                self._busy -= 1
                self._cv.notify_all()

    def release(self, child, daemons, *, reason, reusable):
        payload = (child, daemons)
        with self._cv:
            previous = self._released.get(id(child))
            if previous is not None and previous() is child:
                return True  # Duplicate release must not destroy a cached lease.
            active = self._active.get(id(child))
            if active is not None and active[0] is not child:
                raise RuntimeError('branch release identity mismatch')
            self._active.pop(id(child), None)
            import weakref
            try:
                self._released[id(child)] = weakref.ref(child)
            except TypeError:
                self._released[id(child)] = lambda: child
            registration = getattr(child, '_reuse_host', None)
            eligible = (reusable and not self._closed.is_set() and registration is not None
                        and registration.get('attempts', 2) < 2 and not self._idle)
            if eligible:
                self._idle.append(payload)
                self.events.append(dict(kind='retained_dirty', reason=reason))
                return True
        return self._dispose(payload)

    def close(self, timeout_s=45):
        import time
        self._closed.set()
        deadline = time.monotonic() + timeout_s
        with self._cv:
            while self._busy and time.monotonic() < deadline:
                self._cv.wait(min(.1, max(0, deadline-time.monotonic())))
            if self._busy:
                return False
            payloads = self._idle + list(self._active.values()) + self._retired
            self._idle, self._active, self._retired = [], {}, []
        complete = True
        for payload in payloads:
            complete = self._dispose(payload) and complete
        return complete


def install_branch_reuse(owner):
    """PhysicalToolkit opt-in hook; ordinary main/coding execution is unchanged."""
    import os
    if os.environ.get('ROBOHARNESS_BRANCH_REUSE') != '1':
        return None
    native = owner.robo._backend.toolkit
    factory = getattr(native, 'branch_factory', None)
    if factory is None:
        return None
    if getattr(owner, '_branch_reuse_manager', None) is not None:
        return owner._branch_reuse_manager
    manager = BranchReuseManager(factory)
    owner._branch_reuse_manager = manager
    owner._branch_acquire = manager.acquire
    owner._branch_release = manager.release
    return manager
