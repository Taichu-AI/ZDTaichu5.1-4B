"""Persistent warm simulator worker pool for LIBERO episodes.

Reuses long-lived simulator worker + env_server processes across episodes to
eliminate ~70s/episode cold Python/torch/MuJoCo/LIBERO boot overhead while
keeping every episode's workspace, toolkit, state trace, and MuJoCo scene
strictly isolated.
"""

from __future__ import annotations

import atexit
import itertools
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from contextlib import suppress
from io import BufferedRWPair
from pathlib import Path
from uuid import uuid4

from pyrualean.integrations.verl.session import EpisodeError, EpisodeUnavailable

logger = logging.getLogger(__name__)
_GPU_ASSIGNMENTS = itertools.count()


def _task_key_from_config(config: dict) -> tuple[str, str] | None:
    cell = config.get("cell") or {}
    suite = cell.get("suite")
    task = cell.get("task")
    if suite is None or task is None:
        return None
    return (str(suite), str(task))


def _pool_signature(config: dict) -> str:
    """Group persistent workers that share the same interpreter and static boot env."""
    sig = {
        "python": str(Path(config["python"]).expanduser().resolve()),
        "robot": config.get("robot", "libero"),
        # LIBERO selects its benchmark module at import time. Never reuse a
        # standard training worker for a held-out PRO validation episode.
        "libero_type": (config.get("cell") or {}).get("libero_type", "standard"),
        "worker_module": config.get(
            "sim_pool_worker_module", "examples.taichu.libero.simulator"
        ),
        "rpent_root": config.get("rpent_root"),
        "boot_options": config.get("boot_options", {}),
        "cpu_threads": int(config.get("cpu_threads", 2)),
        "environment": {
            str(k): str(v) for k, v in (config.get("environment") or {}).items()
        },
    }
    return json.dumps(sig, sort_keys=True, default=str)


class PersistentSimWorker:
    """One long-lived pooled-worker process serving multiple sequential episodes."""

    def __init__(self, config: dict, *, pool_log_dir: Path):
        self.base_config = dict(config)
        self.pool_log_dir = pool_log_dir
        self.worker_id = uuid4().hex[:10]
        self.process: subprocess.Popen | None = None
        self.connection: socket.socket | None = None
        self.stream: BufferedRWPair | None = None
        self.log = None
        self.log_path: Path | None = None
        self._directory: tempfile.TemporaryDirectory | None = None
        self._scratch: tempfile.TemporaryDirectory | None = None
        self._published: Path | None = None
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._counter = 0
        self.episodes_served = 0
        self.last_task_key: tuple[str, str] | None = None
        self.env_pids: list[int] = []
        self.alive = False
        self.closed = False

    def launch(self) -> None:
        with self._lifecycle_lock:
            if self.process is not None or self.closed:
                raise EpisodeError("PersistentSimWorker cannot be launched twice")
            python = Path(self.base_config["python"]).expanduser().resolve()
            if not python.is_file():
                raise EpisodeError(f"Simulator Python not found: {python}")
            self.pool_log_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = self.pool_log_dir / f"pool-worker-{self.worker_id}.log"
            self.log = self.log_path.open("wb")
            self._directory = tempfile.TemporaryDirectory(prefix="pyrualean-pool-")
            address = str(Path(self._directory.name) / "control.sock")
            environment = dict(os.environ)
            environment.update(
                {
                    str(k): str(v)
                    for k, v in (self.base_config.get("environment") or {}).items()
                }
            )
            if self.base_config.get("robot", "libero") == "libero":
                environment["LIBERO_TYPE"] = (self.base_config.get("cell") or {}).get(
                    "libero_type", "standard"
                )
                if environment["LIBERO_TYPE"] == "pro":
                    environment["LIBERO_CONFIG_PATH"] = environment[
                        "LIBERO_PRO_CONFIG_PATH"
                    ]
            if self.base_config.get("boot_options", {}).get("render_mode") == "gpu":
                prefix = str(self.base_config.get("robot", "libero")).upper()
                gpu_ids = [
                    int(x)
                    for x in environment.get(f"{prefix}_SIM_GPU_IDS", "0").split(",")
                ]
                # Spread persistent renderer slots across GPUs within each Ray worker.
                environment[f"{prefix}_SIM_GPU_DEVICE"] = str(
                    gpu_ids[(os.getpid() + next(_GPU_ASSIGNMENTS)) % len(gpu_ids)]
                )
            # Keep verl dependencies out of the simulator interpreter while making
            # examples.taichu.<robot>.simulator and pyrualean importable.
            import pyrualean

            verl_root = str(Path(__file__).resolve().parents[3])
            pyrua_src = str(Path(pyrualean.__file__).resolve().parents[1])
            environment["PYTHONPATH"] = os.pathsep.join((verl_root, pyrua_src))
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                environment[key] = str(self.base_config.get("cpu_threads", 2))
            worker_module = str(
                self.base_config.get(
                    "sim_pool_worker_module", "examples.taichu.libero.simulator"
                )
            )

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
                        worker_module,
                        "pooled-worker",
                        "--connect",
                        address,
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=self.log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    start_new_session=True,
                )
                deadline = time.monotonic() + float(
                    self.base_config.get("startup_timeout_s", 180)
                )
                while True:
                    if self.closed or self.process.poll() is not None:
                        raise EpisodeUnavailable(
                            f"Persistent simulator worker exited before connect; inspect {self.log_path}"
                        )
                    if time.monotonic() >= deadline:
                        raise EpisodeUnavailable(
                            f"Persistent simulator worker connect timed out; inspect {self.log_path}"
                        )
                    try:
                        connection, _ = listener.accept()
                        break
                    except TimeoutError:
                        continue
                self.connection = connection
                self.connection.settimeout(max(0.01, deadline - time.monotonic()))
                raw_stream = self.connection.makefile("rwb", buffering=0)
                self.stream = BufferedRWPair(raw_stream, raw_stream, 64 * 1024)
                handshake = self._receive()
                if not isinstance(handshake, dict) or not handshake.get("ready"):
                    raise EpisodeUnavailable(
                        f"Invalid persistent worker handshake: {handshake!r}; inspect {self.log_path}"
                    )
                self.alive = True
            except BaseException:
                self.destroy()
                raise
            finally:
                listener.close()

    def _receive(self):
        raw = self.stream.readline()
        if not raw:
            self.alive = False
            raise EpisodeUnavailable(
                f"Persistent simulator connection closed; inspect {self.log_path}"
            )
        try:
            response = json.loads(raw)
        except ValueError as error:
            self.alive = False
            raise EpisodeUnavailable(
                f"Invalid persistent simulator reply; inspect {self.log_path}"
            ) from error
        if not response.get("ok"):
            raise EpisodeUnavailable(
                f"{response.get('error')}; inspect {self.log_path}"
            )
        return response["data"]

    def call(self, operation: str, *, timeout_s: float | None = None, **parameters):
        with self._lock:
            if (
                self.closed
                or not self.alive
                or self.stream is None
                or self.connection is None
            ):
                raise EpisodeUnavailable("Persistent simulator worker is not connected")
            if self.process is not None and self.process.poll() is not None:
                self.alive = False
                raise EpisodeUnavailable(
                    f"Persistent simulator worker exited; inspect {self.log_path}"
                )
            self.connection.settimeout(
                float(
                    timeout_s
                    if timeout_s is not None
                    else self.base_config.get("call_timeout_s", 120)
                )
            )
            self._counter += 1
            request = dict(id=self._counter, op=operation, **parameters)
            try:
                self.stream.write(json.dumps(request).encode() + b"\n")
                self.stream.flush()
                return self._receive()
            except EpisodeUnavailable:
                raise
            except (OSError, ValueError) as error:
                self.alive = False
                raise EpisodeUnavailable(
                    f"Persistent simulator RPC failed: {error}"
                ) from error

    def start_episode(self, config: dict, output_dir: Path) -> dict:
        timeout = float(config.get("startup_timeout_s", 180))
        simulator_dir = output_dir
        if config.get("compact_artifacts") and config.get("robot") == "libero":
            # The worker and the simulator share the node and socket directory.
            # Leave headroom for Ray spilling on nodes with little local disk.
            parent = Path(self._directory.name)
            if shutil.disk_usage(parent).free < 32 * 1024**3:
                parent = output_dir
            self._scratch = tempfile.TemporaryDirectory(dir=parent, prefix="sim-")
            self._published = output_dir
            simulator_dir = Path(self._scratch.name)
            config = dict(config, pool_log_dir=str(self.pool_log_dir))
        ready = self.call(
            "start_episode", timeout_s=timeout, config=config, output=str(simulator_dir)
        )
        if self._scratch is not None:
            # Publish the identity and initial evidence even if a later tool times out.
            for name in (
                "start-state.json",
                "render.json",
                "prompt.txt",
                "guides.json",
            ):
                src = simulator_dir / name
                if src.is_file():
                    shutil.copy2(src, output_dir / name)
            guides = simulator_dir / "workspace" / "guides"
            if guides.is_dir():
                shutil.copytree(guides, output_dir / "workspace" / "guides")
            card = json.loads((simulator_dir / "card.json").read_text())
            shutil.copytree(simulator_dir / "card", output_dir / "card")
            for camera, source in card["images"].items():
                card["images"][camera] = str(
                    output_dir / Path(source).relative_to(simulator_dir)
                )
            (output_dir / "card.json").write_text(
                json.dumps(card, ensure_ascii=False) + "\n"
            )
            ready["output"] = str(output_dir)
        self.env_pids = list(ready.get("env_pids") or [])
        self.last_task_key = _task_key_from_config(config)
        return ready

    def end_episode(self, *, reason: str = "close") -> dict:
        result = self.call("end_episode", timeout_s=60.0, reason=reason)
        if self._scratch is not None:
            # Keep small diagnostics and video after the simulator has flushed them.
            for name in ("states.json", "run.log", "episode.mp4"):
                src = Path(self._scratch.name) / name
                if src.is_file() and not src.is_symlink():
                    shutil.copy2(src, self._published / name)
        self._cleanup_scratch()
        self.episodes_served += 1
        return result

    def _cleanup_scratch(self):
        if self._scratch is not None:
            self._scratch.cleanup()
            self._scratch = None
            self._published = None

    def _signal(self, number: int) -> None:
        if self.process is not None:
            try:
                os.killpg(self.process.pid, number)
            except ProcessLookupError:
                pass

    def destroy(self) -> None:
        with self._lifecycle_lock:
            if self.closed:
                return
            self.closed = True
            self.alive = False
            if self.connection is not None:
                with suppress(OSError):
                    self.connection.shutdown(socket.SHUT_RDWR)
            self._signal(signal.SIGTERM)
            if self.process is not None:
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._signal(signal.SIGKILL)
                    with suppress(subprocess.TimeoutExpired):
                        self.process.wait(timeout=5)
                self._signal(signal.SIGKILL)
            for handle in (self.stream, self.connection, self.log):
                if handle is not None:
                    with suppress(OSError):
                        handle.close()
            with suppress(OSError):
                self._cleanup_scratch()
            if self._directory is not None:
                with suppress(OSError):
                    self._directory.cleanup()


class PersistentSimPool:
    """Thread-safe pool of warm PersistentSimWorker instances per Ray worker."""

    def __init__(self, *, max_idle: int = 20, max_episodes_per_worker: int = 32):
        self.max_idle = max(1, int(max_idle))
        self.max_episodes_per_worker = max(1, int(max_episodes_per_worker))
        self._lock = threading.Lock()
        self._idle: dict[str, list[PersistentSimWorker]] = {}

    def acquire(
        self, config: dict, *, pool_log_dir: Path
    ) -> tuple[PersistentSimWorker, bool]:
        """Return ``(worker, reused)`` preferring an idle worker on the same (suite, task)."""
        sig = _pool_signature(config)
        target_task = _task_key_from_config(config)
        with self._lock:
            bucket = (
                [] if config.get("sim_pool_force_fresh") else self._idle.get(sig) or []
            )
            while bucket:
                match_idx = None
                if target_task is not None:
                    for i in range(len(bucket) - 1, -1, -1):
                        if bucket[i].last_task_key == target_task:
                            match_idx = i
                            break
                worker = bucket.pop(match_idx if match_idx is not None else -1)
                if (
                    worker.alive
                    and not worker.closed
                    and (worker.process is None or worker.process.poll() is None)
                ):
                    return worker, True
                worker.destroy()
        if config.get("sim_pool_require_reuse"):
            raise EpisodeUnavailable(
                "No healthy idle simulator available for warm validation retry"
            )
        worker = PersistentSimWorker(config, pool_log_dir=pool_log_dir)
        worker.launch()
        return worker, False

    def release(
        self, worker: PersistentSimWorker, config: dict, *, healthy: bool
    ) -> None:
        if (
            not healthy
            or not worker.alive
            or worker.closed
            or worker.episodes_served >= self.max_episodes_per_worker
            or (worker.process is not None and worker.process.poll() is not None)
        ):
            worker.destroy()
            return
        sig = _pool_signature(config)
        evicted = []
        with self._lock:
            # CUDA_VISIBLE_DEVICES creates a separate signature for each GPU.
            # Bound the entire pool, rather than retaining max_idle on every GPU.
            while sum(len(bucket) for bucket in self._idle.values()) >= self.max_idle:
                oldest_sig = next(key for key, bucket in self._idle.items() if bucket)
                evicted.append(self._idle[oldest_sig].pop(0))
                if not self._idle[oldest_sig]:
                    del self._idle[oldest_sig]
            self._idle.setdefault(sig, []).append(worker)
        for old_worker in evicted:
            old_worker.destroy()

    def shutdown(self) -> None:
        with self._lock:
            workers = [w for bucket in self._idle.values() for w in bucket]
            self._idle.clear()
        for worker in workers:
            with suppress(Exception):
                worker.destroy()


_GLOBAL_POOL_LOCK = threading.Lock()
_GLOBAL_POOL: PersistentSimPool | None = None


def get_global_sim_pool(
    *, max_idle: int = 20, max_episodes_per_worker: int = 32
) -> PersistentSimPool:
    global _GLOBAL_POOL
    with _GLOBAL_POOL_LOCK:
        if _GLOBAL_POOL is None:
            _GLOBAL_POOL = PersistentSimPool(
                max_idle=max_idle, max_episodes_per_worker=max_episodes_per_worker
            )
            atexit.register(_GLOBAL_POOL.shutdown)
        else:
            _GLOBAL_POOL.max_idle = max(_GLOBAL_POOL.max_idle, int(max_idle))
            _GLOBAL_POOL.max_episodes_per_worker = max(1, int(max_episodes_per_worker))
        return _GLOBAL_POOL


class PooledEpisodeProcess:
    """EpisodeProcess-compatible session backed by a warm PersistentSimPool."""

    def __init__(
        self,
        config: dict,
        *,
        output_root: str | Path,
        pool: PersistentSimPool | None = None,
        screen_images_fn=None,
    ):
        self.config = dict(config)
        self.output_root = Path(output_root).expanduser().resolve()
        self._pool = pool
        self._screen_images_fn = screen_images_fn
        self._worker: PersistentSimWorker | None = None
        self._healthy = True
        self.output: Path | None = None
        self.ready: dict | None = None
        self.closed = False
        self._lifecycle_lock = threading.RLock()

    def _get_pool(self) -> PersistentSimPool:
        if self._pool is not None:
            return self._pool
        max_idle = int(self.config.get("sim_pool_max_idle", 20))
        max_eps = int(self.config.get("sim_pool_max_episodes", 32))
        return get_global_sim_pool(max_idle=max_idle, max_episodes_per_worker=max_eps)

    def _write_process_record(self, worker: PersistentSimWorker | None = None) -> None:
        if self.output is None:
            return
        active = worker if worker is not None else self._worker
        pid = active.process.pid if (active and active.process is not None) else None
        exit_code = (
            active.process.poll() if (active and active.process is not None) else None
        )
        payload = {
            "pid": pid,
            "env_pids": (self.ready or {}).get("env_pids", []),
            "closed": self.closed,
            "exit_code": exit_code,
            "pooled": True,
            "episodes_served": active.episodes_served if active else None,
            "worker_log": str(active.log_path)
            if (active and active.log_path)
            else None,
        }
        with suppress(OSError):
            (self.output / "process.json").write_text(
                json.dumps(payload, indent=2) + "\n"
            )

    def start(self) -> dict:
        with self._lifecycle_lock:
            if self._worker is not None or self.closed:
                raise EpisodeError("A pooled episode process cannot be started twice")
        pool = self._get_pool()
        pool_log_dir = self.output_root / "_sim_pool_logs"
        # A failed reset may have written a partial scene. Never mix it into the retry.
        for attempt in range(2):
            self.output_root.mkdir(parents=True, exist_ok=True)
            self.output = Path(
                tempfile.mkdtemp(prefix="episode-", dir=self.output_root)
            )
            task_file = self.output / "episode-config.json"
            task_file.write_text(json.dumps(self.config, indent=2) + "\n")
            task_file.chmod(0o600)

            acquire_config = self.config
            if attempt and self.config.get("robot") in ("libero", "robotwin"):
                acquire_config = dict(
                    self.config, sim_pool_force_fresh=True, sim_pool_require_reuse=False
                )
            worker, reused = pool.acquire(acquire_config, pool_log_dir=pool_log_dir)
            with self._lifecycle_lock:
                if self.closed:
                    pool.release(worker, self.config, healthy=reused)
                    raise EpisodeError("Episode was cancelled at startup")
                self._worker = worker
                self._healthy = True
            try:
                self.ready = worker.start_episode(self.config, self.output)
                self._write_process_record()
                return self.ready
            except EpisodeUnavailable as error:
                self._healthy = False
                logger.warning("Simulator startup failed in %s: %s", self.output, error)
                with self._lifecycle_lock:
                    self._worker = None
                worker.destroy()
                if reused and attempt == 0:
                    logger.warning(
                        "Discarding stale pooled simulator worker after start error: %s",
                        error,
                    )
                    continue
                self.close(abort=True)
                raise
            except BaseException:
                self._healthy = False
                self.close(abort=True)
                raise
        raise EpisodeUnavailable(
            "Failed to acquire a healthy persistent simulator worker"
        )

    def call(self, operation: str, **parameters):
        terminal = getattr(self, "_memory_terminal_reply", None)
        if terminal is not None and operation == "result":
            return terminal["episode"]
        if self.closed or self._worker is None:
            raise EpisodeError("Episode is not connected")
        try:
            reply = self._worker.call(
                operation,
                timeout_s=float(self.config.get("call_timeout_s", 120)),
                **parameters,
            )
            if (
                self.config.get("compact_artifacts")
                and self.config.get("robot") == "libero"
            ):
                if operation == "result":
                    # Interrupted tools and memory-limit verdicts have their own writers.
                    (self.output / "episode-result.json").write_text(
                        json.dumps(reply, indent=2) + "\n"
                    )
                elif operation == "execute":
                    record = {
                        **parameters,
                        **reply,
                        "images": [],
                        "image_count": len(reply.get("images") or []),
                    }
                    with (self.output / "tool-calls.jsonl").open("a") as log:
                        log.write(json.dumps(record) + "\n")
            return reply
        except BaseException:
            self._healthy = False
            raise

    def execute(self, name: str, arguments: dict):
        from examples.taichu.libero.memory_guard import guarded_execute

        reply = guarded_execute(
            self,
            name,
            arguments,
            lambda: self.call("execute", name=name, arguments=arguments),
        )
        if self._screen_images_fn is not None:
            omitted = self._screen_images_fn(reply)
            if omitted:
                logger.warning(
                    "Robot tool image payloads omitted in %s: %s", self.output, omitted
                )
        return reply

    def close(self, *, abort: bool = False):
        with self._lifecycle_lock:
            if self.closed:
                return None
            self.closed = True
            worker = self._worker
            self._worker = None
            result = None
            healthy = self._healthy and not abort
            if worker is not None:
                if healthy:
                    try:
                        result = worker.end_episode(reason="close")
                    except BaseException as error:
                        logger.warning(
                            "Destroying pooled simulator worker after end_episode failure in %s: %s",
                            self.output,
                            error,
                        )
                        healthy = False
                self._get_pool().release(worker, self.config, healthy=healthy)
            self._write_process_record(worker=worker)
            return result
