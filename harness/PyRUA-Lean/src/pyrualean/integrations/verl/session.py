"""Local JSON IPC to an episode running in a separate simulator conda interpreter."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path


class EpisodeError(RuntimeError):
    """Environment/transport failure: do not turn this into a policy reward of zero."""


class EpisodeUnavailable(EpisodeError):
    """The simulator could not provide a usable episode or RPC response."""


class EpisodeProcess:
    def __init__(self, config: dict, *, output_root: str | Path):
        self.config = dict(config)
        self.output_root = Path(output_root).expanduser().resolve()
        self.process = None
        self.connection = None
        self.stream = None
        self.log = None
        self.ready = None
        self._directory = None
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._counter = 0
        self.closed = False

    def start(self) -> dict:
        try:
            with self._lifecycle_lock:
                listener = self._launch()
            deadline = time.monotonic() + float(self.config.get("startup_timeout_s", 180))
            try:
                while True:
                    if self.closed or self.process.poll() is not None:
                        raise EpisodeUnavailable(
                            f"Episode stopped at startup; inspect {self.output / 'worker.log'}"
                        )
                    if time.monotonic() >= deadline:
                        raise EpisodeUnavailable(
                            f"Episode startup timed out; inspect {self.output / 'worker.log'}"
                        )
                    try:
                        connection, _ = listener.accept()
                        break
                    except TimeoutError:
                        continue
                with self._lifecycle_lock:
                    if self.closed:
                        connection.close()
                        raise EpisodeError("Episode was cancelled at startup")
                    self.connection = connection
                    self.connection.settimeout(max(0.01, deadline - time.monotonic()))
                    self.stream = self.connection.makefile("rwb", buffering=0)
                self.ready = self._receive()
                self._write_process_record()
                return self.ready
            finally:
                listener.close()
        except OSError as error:
            self.close(abort=True)
            raise EpisodeUnavailable(f"Episode startup failed: {error}") from error
        except BaseException:
            self.close(abort=True)
            raise

    def _launch(self):
        if self.process is not None or self.closed:
            raise EpisodeError("An episode process cannot be started twice")
        python = Path(self.config["python"]).expanduser().resolve()
        if not python.is_file():
            raise EpisodeError(f"Simulator Python not found: {python}")
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.output = Path(tempfile.mkdtemp(prefix="episode-", dir=self.output_root))
        task_file = self.output / "episode-config.json"
        task_file.write_text(json.dumps(self.config, indent=2) + "\n")
        task_file.chmod(0o600)
        self._directory = tempfile.TemporaryDirectory(prefix="pyrualean-verl-")
        address = str(Path(self._directory.name) / "control.sock")
        environment = dict(os.environ)
        environment.update({str(k): str(v) for k, v in self.config.get("environment", {}).items()})
        # Do not import verl's dependencies into the simulator's interpreter.
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            environment[key] = str(self.config.get("cpu_threads", 2))
        self.log = (self.output / "worker.log").open("wb")
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.settimeout(0.2)
            listener.bind(address)
            listener.listen(1)
            self.process = subprocess.Popen(
                [
                    str(python),
                    "-u",
                    "-m",
                    "pyrualean.integrations.verl.worker",
                    "--connect",
                    address,
                    "--config",
                    str(task_file),
                ],
                stdin=subprocess.DEVNULL,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                env=environment,
                start_new_session=True,
            )
            return listener
        except BaseException:
            listener.close()
            raise

    def _receive(self):
        raw = self.stream.readline()
        if not raw:
            raise EpisodeUnavailable(
                f"Episode connection closed; inspect {self.output / 'worker.log'}"
            )
        try:
            response = json.loads(raw)
        except ValueError as error:
            raise EpisodeUnavailable(
                f"Invalid episode reply; inspect {self.output / 'worker.log'}"
            ) from error
        if not response.get("ok"):
            raise EpisodeUnavailable(
                f"{response.get('error')}; inspect {self.output / 'worker.log'}"
            )
        return response["data"]

    def call(self, operation: str, **parameters):
        with self._lock:
            if self.closed or self.stream is None:
                raise EpisodeError("Episode is not connected")
            self.connection.settimeout(float(self.config.get("call_timeout_s", 120)))
            self._counter += 1
            request = dict(id=self._counter, op=operation, **parameters)
            try:
                self.stream.write(json.dumps(request).encode() + b"\n")
                return self._receive()
            except (OSError, ValueError) as error:
                raise EpisodeUnavailable(f"Episode RPC failed: {error}") from error

    def execute(self, name: str, arguments: dict):
        return self.call("execute", name=name, arguments=arguments)

    def _signal(self, number):
        if self.process is not None:
            try:
                # This process group was created exclusively for this episode.
                os.killpg(self.process.pid, number)
            except ProcessLookupError:
                pass

    def _write_process_record(self):
        if self.process is not None:
            (self.output / "process.json").write_text(
                json.dumps(
                    dict(
                        pid=self.process.pid,
                        env_pids=(self.ready or {}).get("env_pids", []),
                        closed=self.closed,
                        exit_code=self.process.poll(),
                    ),
                    indent=2,
                )
                + "\n"
            )

    def close(self, *, abort=False):
        with self._lifecycle_lock:
            return self._close(abort=abort)

    def _close(self, *, abort=False):
        if self.closed:
            return
        result = None
        try:
            if not abort and self.stream is not None and self.process.poll() is None:
                result = self.call("close")
        finally:
            self.closed = True
            if self.connection is not None:
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            self._signal(signal.SIGTERM)
            if self.process is not None:
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._signal(signal.SIGKILL)
                    self.process.wait(timeout=5)
                # Reap any owned env child left after the worker exited.
                self._signal(signal.SIGKILL)
            for handle in (self.stream, self.connection, self.log):
                if handle is not None:
                    handle.close()
            if self._directory is not None:
                self._directory.cleanup()
            self._write_process_record()
        return result
