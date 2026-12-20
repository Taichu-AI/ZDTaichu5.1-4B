"""Worker-local simulator slots with a validation barrier across queued training."""

import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
from weakref import WeakKeyDictionary


class SimulatorAdmission:
    def __init__(self, capacity, *, validation_only=False):
        if capacity < 1:
            raise ValueError("Simulator capacity must be positive")
        self.capacity = capacity
        self.validation_only = validation_only
        self.active = 0
        self.validation_waiters = 0
        self.changed = asyncio.Condition()

    async def set_validation_priority(self, enabled):
        async with self.changed:
            self.validation_only = enabled
            self.changed.notify_all()

    @asynccontextmanager
    async def slot(self, *, validation=False):
        async with self.changed:
            self.validation_waiters += int(validation)
            try:
                await self.changed.wait_for(
                    lambda: self.active < self.capacity
                    and (
                        validation
                        or (not self.validation_only and not self.validation_waiters)
                    )
                )
                self.active += 1
                ticket = _initial_attempt.get()
                if validation and ticket is not None and ticket.admit():
                    self.validation_only = False
            finally:
                self.validation_waiters -= int(validation)
                self.changed.notify_all()
        try:
            yield
        finally:
            async with self.changed:
                self.active -= 1
                self.changed.notify_all()


_slots = WeakKeyDictionary()
_validation_modes = WeakKeyDictionary()
_rounds = WeakKeyDictionary()
_initial_attempt = ContextVar("initial_validation_attempt", default=None)


class ValidationRound:
    def __init__(self, remaining):
        self.remaining = remaining
        self.loop = asyncio.get_running_loop()


class AdmissionTicket:
    def __init__(self, round_state):
        self.round_state = round_state
        self.used = False

    def admit(self):
        if not self.used:
            self.used = True
            self.round_state.remaining -= 1
            loop = self.round_state.loop
            if not self.round_state.remaining and _rounds.get(loop) is self.round_state:
                _validation_modes[loop] = False
                return True
        return False


@asynccontextmanager
async def initial_validation_attempt(initial):
    loop = asyncio.get_running_loop()
    state = _rounds.get(loop)
    ticket = AdmissionTicket(state) if initial and state is not None else None
    token = _initial_attempt.set(ticket)
    try:
        yield
    finally:
        # An initial RPC can fail/cancel before reaching the simulator gate.
        # Resolve its reservation so healthy cases do not hold training forever.
        try:
            if ticket is not None and ticket.admit() and loop in _slots:
                await _slots[loop].set_validation_priority(False)
        finally:
            _initial_attempt.reset(token)


def simulator_slots(capacity):
    loop = asyncio.get_running_loop()
    if loop not in _slots:
        _slots[loop] = SimulatorAdmission(
            capacity, validation_only=_validation_modes.get(loop, False)
        )
    return _slots[loop]


async def set_validation_priority(enabled, expected_initial=None):
    loop = asyncio.get_running_loop()
    # A worker with no validation cases can keep using its spare slots.
    block_training = enabled and expected_initial != 0
    _validation_modes[loop] = block_training
    if enabled and expected_initial:
        _rounds[loop] = ValidationRound(expected_initial)
    else:
        _rounds.pop(loop, None)
    if loop in _slots:
        await _slots[loop].set_validation_priority(block_training)
