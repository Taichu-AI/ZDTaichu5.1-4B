"""Provider retry layer shared by every base protocol/template.

Retries a model request inside one Actor call (not charged to the call budget) when
the provider returns a status seen to be transient on the hosted endpoint: 429, 5xx,
and 400 (geinfer intermittently answers 400 to requests that succeed unchanged on
replay). Each attempt is logged by the wrapped transport under its own ordinal.
"""

import time


class RetryingTransport:
    RETRY_STATUSES = frozenset({400, 429, 500, 502, 503, 504})
    RETRIES = 2
    RETRY_WAIT_S = (15.0, 30.0)

    def __init__(self, inner, sleep=time.sleep):
        self.inner = inner
        self._sleep = sleep
        self.retries = 0

    def __getattr__(self, name):
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    def __setattr__(self, name, value):
        if name == "rollout_phase" and "inner" in self.__dict__:
            setattr(self.inner, name, value)
        object.__setattr__(self, name, value)

    def close(self):
        self.inner.close()

    def __call__(self, url, body, timeout):
        for attempt in range(self.RETRIES + 1):
            status, payload = self.inner(url, body, timeout)
            if status not in self.RETRY_STATUSES or attempt == self.RETRIES:
                return status, payload
            self.retries += 1
            self._sleep(self.RETRY_WAIT_S[min(attempt, len(self.RETRY_WAIT_S) - 1)])
