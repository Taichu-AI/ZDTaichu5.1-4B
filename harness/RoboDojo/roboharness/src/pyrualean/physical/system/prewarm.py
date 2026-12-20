"""Finite fresh native children, with checked ownership transfer and retirement."""
import threading
import time
from ...hosts.common import stop_all


class FreshChild:
    def __init__(self, factory, directory, *, cleanup=None, join_timeout_s=25):
        self.factory, self.directory = factory, directory
        self.cleanup = cleanup or (lambda payload: stop_all(*payload))
        self.join_timeout_s = join_timeout_s
        self.cleanup_error = None
        self.cancel = threading.Event()
        self.ready = threading.Event()
        self.lock = threading.RLock()
        self.payload = None
        self.error = None
        self.consumed = False
        self._cleanup_lock = threading.Lock()
        self._cleanup_thread = None
        self._cleanup_running = False
        self.stats = dict(kind='fresh_child_prewarm', started_at=time.monotonic(),
                          started_wall_at=time.time(), candidate_executed=False,
                          inference_models_loaded=False,
                          factory_detail='opaque factory; permit/first_obs phases are not measured here')
        self.thread = threading.Thread(target=self._boot, name='fresh-child-prewarm', daemon=True)
        self.thread.start()

    def _boot(self):
        try:
            with self.lock:
                self.stats.update(factory_entered_at=time.monotonic(),
                                  factory_entered_wall_at=time.time())
            payload = self.factory(self.directory, self.cancel.is_set)
            with self.lock:
                self.payload = payload
                self.stats.update(factory_returned_at=time.monotonic(),
                                  factory_returned_wall_at=time.time())
                self.stats['factory_s'] = self.stats['factory_returned_at']-self.stats['factory_entered_at']
                checked=time.monotonic()
                self._assert_healthy_locked()
                self.stats['ready_validation_s'] = time.monotonic()-checked
                self.stats['boot_s'] = time.monotonic()-self.stats['started_at']
        except BaseException as exc:
            with self.lock:
                if 'factory_returned_at' not in self.stats:
                    self.stats.update(factory_failed_at=time.monotonic(), factory_failed_wall_at=time.time())
                    self.stats['factory_s'] = self.stats['factory_failed_at']-self.stats['factory_entered_at']
                self._invalidate_locked(exc)
        finally:
            try:
                if self.cancel.is_set() or self.error:
                    self._cleanup_owned()
            finally:
                with self.lock:
                    self.stats.update(ready_at=time.monotonic(), ready_wall_at=time.time())
                    self.stats['to_ready_s'] = self.stats['ready_at']-self.stats['started_at']
                    self.stats['initial_ready_healthy'] = not self.error and not self.cancel.is_set()
                    self.ready.set()

    def _assert_healthy_locked(self):
        """Local process/bridge/cache reads only; never send a robot action/RPC.

        A living process cannot certify a future render/encoder or a responsive
        Kit event loop. Runtime transport checks still own post-transfer death.
        """
        env = self.payload[0]._primitives.env
        alive = getattr(env, 'alive', None)
        if alive is False or (callable(alive) and not alive()):
            raise RuntimeError('prewarm native client is no longer alive')
        bridge = getattr(env, 'bridge', None)
        assert_live = getattr(bridge, 'assert_live', None)
        if callable(assert_live):
            assert_live(alive if callable(alive) else None)
        status = env.get_status()
        if status.get('over') or status.get('unavailable') or status.get('infrastructure_error'):
            raise RuntimeError('prewarm native environment has ended or is unavailable')
        if status.get('step') != 0:
            raise RuntimeError('prewarm child is not at native step zero')
        self.stats.update(health_checked_at=time.monotonic(), health_checked_wall_at=time.time())
        self.stats['health_valid'] = True
        self.stats['health_checks'] = self.stats.get('health_checks', 0)+1

    def _invalidate_locked(self, exc):
        if self.error is None:
            self.error = repr(exc)
            self.stats.update(invalidated_at=time.monotonic(), invalidated_wall_at=time.time(),
                              error=self.error, health_valid=False)
        self.cancel.set()

    def check_health(self):
        """Retain an invalid payload for exact cleanup; never transfer it."""
        with self.lock:
            if not self.ready.is_set() or self.consumed or self.error or self.cancel.is_set() or self.payload is None:
                return False
            try:
                self._assert_healthy_locked()
            except Exception as exc:
                self._invalidate_locked(exc)
                return False
            return True

    def _cleanup_owned(self):
        # Boot's cancellation cleanup and the retirement worker may overlap.
        # Only one may own a payload, including across a failed cleanup retry.
        with self._cleanup_lock:
            with self.lock:
                payload, self.payload = self.payload, None
            if payload is None:
                return
            try:
                self.cleanup(payload)
            except BaseException as exc:
                with self.lock:
                    self.cleanup_error = repr(exc)
                    self.stats['cleanup_error'] = self.cleanup_error
                    self.payload = payload
            else:
                with self.lock:
                    self.cleanup_error = None
                    self.stats.update(cleanup_error=None, cleanup_completed_at=time.monotonic(),
                                      cleanup_completed_wall_at=time.time())

    def retire(self):
        """Start/retry cleanup without blocking pool claims behind native exit."""
        self.cancel.set()
        with self.lock:
            if self._cleanup_running or self.payload is None:
                return
            self._cleanup_running = True
            def cleanup():
                try:
                    self._cleanup_owned()
                finally:
                    with self.lock:self._cleanup_running = False
            thread = threading.Thread(target=cleanup, name='fresh-child-retire', daemon=True)
            self._cleanup_thread = thread
            try:thread.start()
            except Exception as exc:
                self._cleanup_running = False
                self._cleanup_thread = None
                self.cleanup_error = repr(exc)
                self.stats['cleanup_error'] = self.cleanup_error

    @property
    def cleanup_complete(self):
        with self.lock:
            return (not self.thread.is_alive() and not self._cleanup_running
                    and self.payload is None and self.cleanup_error is None)

    def snapshot(self):
        with self.lock:
            return dict(self.stats, error=self.error, cleanup_error=self.cleanup_error,
                        consumed=self.consumed)

    def try_take_ready(self, check_cancelled=lambda: None):
        """Atomically claim an already-ready healthy child, else return None.

        Never wait for boot. Closed/failed/claimed slots transfer no ownership;
        their existing close path retains responsibility for cleanup.
        """
        check_cancelled()
        if not self.ready.is_set():
            return None
        with self.lock:
            if self.cancel.is_set() or self.consumed or self.error or self.payload is None:
                return None
            check_cancelled()
            try:
                self._assert_healthy_locked()
            except Exception as exc:
                self._invalidate_locked(exc)
                self.retire()
                return None
            result, self.payload = self.payload, None
            self.consumed = True
            now=time.monotonic()
            self.stats.update(request_wait_s=0., consumed=True, claimed_at=now,
                              claimed_wall_at=time.time(), ready_age_s=now-self.stats['ready_at'])
            return result

    def take(self, check_cancelled):
        from ...hosts.startup_permit import demand
        from pathlib import Path
        with demand(Path(self.directory).parent):
            return self._take(check_cancelled)

    def _take(self, check_cancelled):
        started = time.monotonic()
        while not self.ready.wait(.1):
            check_cancelled()
        result = self.try_take_ready(check_cancelled)
        if result is not None:
            with self.lock:self.stats['request_wait_s'] = time.monotonic()-started
            return result
        with self.lock:
            if self.error:
                raise RuntimeError('fresh prewarm failed: '+self.error)
            raise RuntimeError('fresh prewarm is closed or already consumed')

    def close(self):
        deadline=time.monotonic()+self.join_timeout_s
        self.retire()
        self.thread.join(timeout=max(0,deadline-time.monotonic()))
        with self.lock:cleanup_thread=self._cleanup_thread
        if cleanup_thread is not None:
            cleanup_thread.join(timeout=max(0,deadline-time.monotonic()))
        with self.lock:
            self.stats['cleanup_thread_finished'] = self.cleanup_complete
            self.stats['cleanup_error'] = self.cleanup_error
            return self.snapshot()


def _stop_unused_fresh(payload):
    """Only unclaimed fresh children: short grace, preserving ordinary client90s."""
    from ...hosts.xpolicylab_robodojo import _Client
    toolkit, daemons = payload
    if not any(isinstance(daemon, _Client) for daemon in daemons):
        return stop_all(toolkit, daemons)  # generic/mock factories retain old protocol
    errors=[]
    try:toolkit.close()
    except Exception as exc:errors.append(repr(exc))
    for daemon in reversed(daemons):
        try:
            if isinstance(daemon, _Client):daemon.stop(grace_s=1)
            else:daemon.stop()
        except Exception as exc:errors.append(repr(exc))
    if errors:raise RuntimeError('fresh child cleanup incomplete: '+repr(errors))


class PoolUnavailable(RuntimeError):
    """All finitely admitted prewarm attempts failed or were consumed."""


class FreshPool:
    """Finite fresh-child pool; capacity and boot admission are independent.

    No policy-clock interaction occurs in this background manager. Only callers'
    actual take wait belongs in their branch_boot infrastructure scope.
    """
    def __init__(self, factory, directory, *, max_ready=1, max_starting=1,
                 max_prewarm_starts=3, replenish=False):
        from pathlib import Path
        for name, value, maximum in [('max_ready', max_ready, 5), ('max_starting', max_starting, 5),
                                     ('max_prewarm_starts', max_prewarm_starts, 32)]:
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                raise ValueError(name+' must be an integer from 1 through '+str(maximum))
        if not isinstance(replenish, bool):
            raise ValueError('replenish must be boolean')
        self.factory, self.directory = factory, Path(directory)
        self.max_ready, self.max_starting = max_ready, max_starting
        self.max_prewarm_starts, self.replenish = max_prewarm_starts, bool(replenish)
        self.target_starts = max_prewarm_starts if replenish else min(max_ready, max_prewarm_starts)
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.ready = threading.Event()  # first healthy child, or settled exhaustion
        self.slots = []
        self.claimed = set()
        self.failed = set()
        self.manager_error = None
        self._stats = dict(kind='fresh_child_pool', started_at=time.monotonic(),
                          started_wall_at=time.time(),
                          max_ready=max_ready, max_starting=max_starting,
                          max_prewarm_starts=max_prewarm_starts, replenish=bool(replenish),
                          launched=0, claims=0, slot_stats={})
        self.thread = threading.Thread(target=self._manage, name='fresh-pool-manager', daemon=True)
        self.thread.start()

    @property
    def stats(self):
        # Store.event serializes after releasing the pool lock. Never expose a
        # dictionary being concurrently changed by the replenishment monitor.
        from copy import deepcopy
        with self.lock:return deepcopy(self._stats)

    @property
    def consumed(self):
        with self.lock:
            return self.closed.is_set() or ((self.manager_error is not None or len(self.slots) >= self.target_starts) and
                all(i in self.claimed or i in self.failed for i in range(len(self.slots))))

    def _manage(self):
        while not self.closed.is_set():
            with self.lock:
                healthy = set()
                for i, slot in enumerate(self.slots):
                    if i in self.claimed or i in self.failed:
                        continue
                    if slot.ready.is_set():
                        if slot.check_health():healthy.add(i)
                        if slot.error:
                            slot.retire()
                            # Keep the capacity reservation while cleanup is
                            # still running/failed, including a live GPU permit.
                            if slot.cleanup_complete:
                                self.failed.add(i)
                healthy_ready = [s for i,s in enumerate(self.slots) if i in healthy]
                if healthy_ready or self.consumed:
                    self.ready.set()
                if healthy_ready and 'first_ready_s' not in self._stats:
                    self._stats['first_ready_s'] = time.monotonic()-self._stats['started_at']
                initial_count = min(self.max_ready, self.target_starts)
                if (len(self.slots) >= initial_count and all(s.ready.is_set() and not s.error
                        for s in self.slots[:initial_count]) and 'initial_all_ready_s' not in self._stats):
                    self._stats['initial_all_ready_s'] = time.monotonic()-self._stats['started_at']
                live = [s for i,s in enumerate(self.slots) if i not in self.claimed and i not in self.failed]
                starting = sum(not s.ready.is_set() for s in live)
                self._stats.update(ready_count=len(healthy_ready), starting_count=starting,
                    retiring_count=sum(bool(s.error) for s in live), failed_count=len(self.failed))
                # Reserve ready + starting against capacity, preventing late-boot overflow.
                while (len(self.slots) < self.target_starts and len(live) < self.max_ready
                       and starting < self.max_starting and not self.closed.is_set()):
                    i = len(self.slots)
                    try:
                        slot = FreshChild(self.factory, self.directory/('slot-%03d' % i),
                            cleanup=_stop_unused_fresh, join_timeout_s=40)
                    except BaseException as exc:
                        self.manager_error = repr(exc)
                        self._stats['manager_error'] = self.manager_error
                        self.ready.set()
                        return
                    self.slots.append(slot);live.append(slot);starting += 1
                    self._stats['launched'] = len(self.slots)
                self._stats['slot_stats'] = {str(i):s.snapshot() for i,s in enumerate(self.slots)}
                self._stats.update(observed_at=time.monotonic(), observed_wall_at=time.time())
            self.closed.wait(.02)

    def _claim_ready_locked(self, check_cancelled, started):
        for i, slot in enumerate(self.slots):
            if i in self.claimed or i in self.failed or not slot.ready.is_set():
                continue
            # Recheck immediately before transfer; a manager poll is not a lease.
            result = slot.try_take_ready(check_cancelled)
            if result is None:
                if slot.error:
                    slot.retire()
                continue
            self.claimed.add(i)
            self._stats['claims'] += 1
            child=slot.snapshot();claimed=child['claimed_at']
            entered=child['factory_entered_at'];returned=child['factory_returned_at']
            self._stats['last_claim'] = dict(slot=i, directory=str(slot.directory),
                request_started_at=started, claimed_at=claimed, claimed_wall_at=child['claimed_wall_at'],
                request_wait_s=claimed-started, child=child,
                wait_before_selected_factory_s=max(0,min(claimed,entered)-started),
                wait_overlapping_selected_factory_s=max(0,min(claimed,returned)-max(started,entered)),
                wait_after_selected_factory_s=max(0,claimed-max(started,returned)),
                selected_ready_age_s=child['ready_age_s'])
            self._stats['slot_stats'][str(i)]=child
            return result
        return None

    def try_take_ready(self, check_cancelled=lambda: None):
        """Atomically claim one healthy ready slot; starting is never ready."""
        started=time.monotonic()
        check_cancelled()
        with self.lock:
            if self.closed.is_set():
                return None
            return self._claim_ready_locked(check_cancelled,started)

    def take(self, check_cancelled):
        from ...hosts.startup_permit import demand
        with demand(self.directory):
            return self._take(check_cancelled)

    def _take(self, check_cancelled):
        started = time.monotonic()
        while True:
            check_cancelled()
            with self.lock:
                if self.closed.is_set():
                    raise PoolUnavailable('fresh pool is closed')
                result=self._claim_ready_locked(check_cancelled,started)
                if result is not None:
                    return result
                if self.consumed:
                    if self.manager_error:
                        raise PoolUnavailable('fresh pool admission failed: '+self.manager_error)
                    raise PoolUnavailable('finite fresh pool exhausted; '+repr(
                        [s.error for i,s in enumerate(self.slots) if i in self.failed]))
            self.closed.wait(.02)

    def close(self):
        self.closed.set()
        self.thread.join(timeout=2)
        with self.lock:
            slots = list(self.slots)
        results = [None] * len(slots)
        def cleanup(i, slot):
            results[i] = slot.close()
        workers = [threading.Thread(target=cleanup,args=(i,s),daemon=True,
                   name='fresh-pool-close-%d'%i) for i,s in enumerate(slots)]
        for t in workers:t.start()
        deadline = time.monotonic()+45
        for t in workers:t.join(timeout=max(0,deadline-time.monotonic()))
        with self.lock:
            return dict(self._stats, slots=results, claimed=sorted(self.claimed),
                failed=sorted(self.failed), cleanup_thread_finished=(not self.thread.is_alive()
                    and all(not t.is_alive() for t in workers)
                    and all(r and r['cleanup_thread_finished'] for r in results)))
