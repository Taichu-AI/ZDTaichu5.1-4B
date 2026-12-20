"""Explicit, durable request admission for a fixed robot rollout inventory.

Only opt-in campaigns use this ledger. A reservation is spent even if the client
dies; changing an output directory cannot authorize the same request again.
"""

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


class CallAdmissionDenied(RuntimeError):
    pass


class CallBudget:
    def __init__(self, path, identity):
        self.path, self.identity = Path(path), identity
        self.storage_read_retries = 0

    def read_state(self):
        # Some shared filesystem clients briefly return ENOENT when another
        # host atomically replaces an existing directory entry. Keep the same
        # global lock and retry only that read, never the model request or a
        # missing reservation. A genuinely missing ledger stays fail-closed.
        deadline = time.monotonic() + 10
        for attempt in range(41):
            try:
                return json.loads(self.path.read_text())
            except FileNotFoundError:
                if attempt == 40 or time.monotonic() >= deadline:
                    raise
                self.storage_read_retries += 1
                time.sleep(min(0.5, 0.05 * 2 ** min(attempt, 4)))

    @contextlib.contextmanager
    def locked(self):
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = self.read_state()
            yield state
            temporary = self.path.with_name(
                self.path.name + "." + uuid.uuid4().hex + ".tmp"
            )
            with temporary.open("w") as output:
                json.dump(state, output, ensure_ascii=False)
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(self.path)

    def reserve(self, phase, ordinal, model, role, body):
        phase_roles = {
            "actor": "actor",
            "judge": "judge",
            **{
                f"{route}-{attempt:02d}": "debugger"
                for route in ("repair", "recovery")
                for attempt in (1, 2)
            },
        }
        if phase_roles.get(phase) != role:
            raise CallAdmissionDenied("unknown request phase or role")
        fingerprint = hashlib.sha256(
            json.dumps(body, sort_keys=True).encode()
        ).hexdigest()
        key = hashlib.sha256(
            json.dumps([self.identity, phase, ordinal]).encode()
        ).hexdigest()
        with self.locked() as state:
            if self.identity not in state["identities"] or model != state["model"]:
                raise CallAdmissionDenied("request outside pinned inventory/model")
            records = state["records"]
            own = [r for r in records.values() if r["identity"] == self.identity]
            if key in records or any(
                r["phase"] == phase and r["fingerprint"] == fingerprint for r in own
            ):
                raise CallAdmissionDenied(
                    "request already reserved, attempted, or completed"
                )
            if len(records) >= state["max_requests"]:
                raise CallAdmissionDenied("campaign request cap reached")
            if len(own) >= state["per_identity_limit"]:
                raise CallAdmissionDenied("identity request cap reached")
            if sum(r["phase"] == phase for r in own) >= state["per_phase_limits"][role]:
                raise CallAdmissionDenied("phase request cap reached")
            records[key] = dict(
                identity=self.identity,
                phase=phase,
                ordinal=ordinal,
                model=model,
                role=role,
                fingerprint=fingerprint,
                status="reserved",
                reserved_at=time.time(),
                storage_read_retries=self.storage_read_retries,
            )
        return key

    def finish(self, key, *, http_status=None, error=None):
        with self.locked() as state:
            record = state["records"][key]
            if record["status"] != "reserved":
                raise CallAdmissionDenied("request already finalized")
            record.update(
                status="outcome_unknown" if error else "responded",
                http_status=http_status,
                error_type=error,
                ended_at=time.time(),
                storage_read_retries=self.storage_read_retries,
            )

    def lookup(self, key):
        with self.locked() as state:
            return dict(state["records"][key])


class BrokerBudget:
    """One authoritative budget host; shared files are not transaction storage.

    Only these small admission RPCs retry, with a stable nonce. The caller still
    sends a model request once. A process restart cannot reuse a reservation.
    """

    def __init__(self, url, token_file, identity):
        parsed = urllib.parse.urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or parsed.username
        ):
            raise CallAdmissionDenied("invalid admission broker URL")
        self.url, self.identity = url.rstrip("/"), identity
        self._token = Path(token_file).read_text().strip()
        if not self._token:
            raise CallAdmissionDenied("admission broker token missing")
        # Cluster admission traffic must not pass through inherited web proxies.
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def _rpc(self, endpoint, payload=None):
        encoded = json.dumps(payload).encode() if payload is not None else None
        headers = {
            "Authorization": "Bearer " + self._token,
            "Content-Type": "application/json",
        }
        for attempt in range(3):
            request = urllib.request.Request(
                self.url + endpoint, data=encoded, headers=headers
            )
            try:
                with self._open(request, timeout=10) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as error:
                if error.code not in (502, 503, 504) or attempt == 2:
                    raise CallAdmissionDenied(
                        "admission broker HTTP " + str(error.code)
                    ) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                if attempt == 2:
                    raise CallAdmissionDenied(
                        "admission broker transport outcome unresolved"
                    ) from None
            time.sleep(0.1 * (attempt + 1))

    def reserve(self, phase, ordinal, model, role, body):
        payload = dict(
            identity=self.identity,
            phase=phase,
            ordinal=ordinal,
            model=model,
            role=role,
            fingerprint=hashlib.sha256(
                json.dumps(body, sort_keys=True).encode()
            ).hexdigest(),
            nonce=uuid.uuid4().hex,
        )
        return self._rpc("/reserve", payload)["key"]

    def finish(self, key, *, http_status=None, error=None):
        self._rpc("/finish", dict(key=key, http_status=http_status, error=error))

    def lookup(self, key):
        return self._rpc("/record?key=" + urllib.parse.quote(key, safe=""))["record"]


def from_environment():
    path = os.environ.get("ROBOHARNESS_CALL_LEDGER")
    broker = os.environ.get("ROBOHARNESS_CALL_BROKER_URL")
    if not path and not broker:
        return None
    identity = os.environ.get("ROBOHARNESS_ROLLOUT_ID")
    if not identity:
        raise CallAdmissionDenied(
            "request ledger requires an explicit rollout identity"
        )
    if broker:
        token_file = os.environ.get("ROBOHARNESS_CALL_BROKER_TOKEN_FILE")
        if not token_file:
            raise CallAdmissionDenied(
                "admission broker requires a protected token file"
            )
        return BrokerBudget(broker, token_file, identity)
    return CallBudget(path, identity)
