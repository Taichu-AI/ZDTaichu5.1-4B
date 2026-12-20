"""Physical time accounting, with optional episode deadlines."""
from collections import defaultdict
from contextlib import contextmanager
import math
import os
import threading
import time


def resolve_budget_mode(mode=None):
    value = mode or os.environ.get('ROBOHARNESS_PHYSICAL_BUDGET_MODE', 'unlimited')
    if value not in ('wall', 'active', 'unlimited'):
        raise ValueError('Physical budget mode must be wall, active or unlimited')
    return value


class PhysicalBudget:
    def __init__(self, policy_s, *, mode='wall', wall_s=None, now=time.monotonic):
        mode = resolve_budget_mode(mode)
        if mode == 'unlimited':
            self.policy_s = self.wall_s = None
        else:
            self.policy_s = float(policy_s)
            self.wall_s = float(wall_s if wall_s is not None else (policy_s if mode == 'wall' else 3 * policy_s))
            if not all(math.isfinite(v) and v > 0 for v in (self.policy_s, self.wall_s)):
                raise ValueError('Physical time limits must be finite and positive')
        self.mode, self.now = mode, now
        self.started = now()
        self._lock = threading.RLock()
        self._depth = 0
        self._infra_started = None
        self._infra_s = 0.0
        self.phases = defaultdict(float)

    def snapshot(self):
        with self._lock:
            elapsed = max(0.0, self.now() - self.started)
            infra = self._infra_s + (max(0.0, self.now() - self._infra_started) if self._depth else 0.0)
            charged = elapsed if self.mode == 'wall' else elapsed - infra
            return dict(mode=self.mode, policy_limit_s=self.policy_s, wall_limit_s=self.wall_s,
                        wall_s=elapsed, infrastructure_s=infra, policy_charged_s=max(0.0, charged),
                        infrastructure_phases_s=dict(self.phases), in_infrastructure=bool(self._depth))

    def reason(self):
        if self.mode == 'unlimited':
            return None
        value = self.snapshot()
        if value['wall_s'] >= self.wall_s:
            return 'wall_budget_exhausted'
        if value['policy_charged_s'] >= self.policy_s:
            return 'policy_budget_exhausted'
        return None

    def remaining(self):
        if self.mode == 'unlimited':
            return math.inf
        value = self.snapshot()
        wall = self.wall_s - value['wall_s']
        # Simulator setup can exceed the remaining active allowance, but never
        # the separate wall watchdog. Candidate execution leaves this scope.
        if self.mode == 'active' and value['in_infrastructure']:
            return wall
        return min(wall, self.policy_s - value['policy_charged_s'])

    @contextmanager
    def infrastructure(self, phase):
        with self._lock:
            start = self.now()
            if not self._depth:
                self._infra_started = start
            self._depth += 1
        try:
            yield
        finally:
            with self._lock:
                end = self.now()
                self.phases[phase] += max(0.0, end - start)
                self._depth -= 1
                if not self._depth:
                    self._infra_s += max(0.0, end - self._infra_started)
                    self._infra_started = None

    @contextmanager
    def guard(self, on_timeout):
        """Recheck the dynamic deadline when a tool enters/leaves setup phases."""
        if on_timeout is None or self.mode == 'unlimited':
            yield
            return
        stop = threading.Event()
        def watch():
            while not stop.is_set():
                remaining = self.remaining()
                if remaining <= 0:
                    on_timeout()
                    return
                stop.wait(min(0.1, remaining))
        thread = threading.Thread(target=watch, daemon=True, name='physical-deadline')
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=0.2)
