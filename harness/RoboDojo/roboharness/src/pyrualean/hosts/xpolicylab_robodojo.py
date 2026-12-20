# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboDojo through its own evaluation client and XPolicyLab.

The host of ``--robot robodojo_xpl``.  RoboDojo's evaluation runs a policy as two processes
that talk XPolicyLab's websocket protocol: the evaluation client owns the simulator
(``src/eval_client/main.py``), builds the observation (three colour images and the robot's
state; a depth image and the camera matrices where its config switches them on, which this
host does for the client it starts) and counts the task's own action budget; a policy server
answers ``update_obs`` / ``get_action``.  This host is the policy server.  :func:`boot`

*   builds the directory the client runs from (:mod:`.robodojo_client_root`): RoboDojo's
    code and configuration copied, XPolicyLab's code and the adapter
    (``integrations/xpolicylab/PyRUA_Lean``) beside them, ``Assets`` linked;
*   serves a :class:`.xpolicylab_bridge.Bridge` with XPolicyLab's policy server, in a thread;
*   starts the evaluation client on one task and one layout (``scripts/eval_policy.sh``, the
    script RoboDojo's own CLI ends in), which connects to that server;
*   and returns a :class:`.robodojo_native.NativeToolkit` over the bridge once the first
    observation has arrived.

What the client decides stays the client's: when the task is solved it ends the episode at
once, and when the program has finished it judges the scene as it stands
(``backend.conclude()``).  ``Cell.seed`` is the layout; ``eval_seed`` (0, 1 or 2) picks which
of RoboDojo's three layout sets it is taken from.  The one layout is picked the way
XPolicyLab's ``scripts/run_robodojo_layout_range.sh`` picks layouts: a resume manifest that
leaves every other one out.

Needs: a RoboDojo checkout with its XPolicyLab submodule (``--source-root`` /
``ROBODOJO_SOURCE_ROOT``; ``Assets`` in it, or ``ROBODOJO_ASSETS_ROOT``), ``msgpack-numpy``
for both sides and ``websockets >= 13`` for the server.  ``ROBODOJO_XPL_SITE`` may name a
directory with ``common/`` (what both sides lack) and ``server/`` (what only the server may
see): the simulator's environment keeps the websockets it was built with.  Without a
checkout the tree ``rlinf-robodojo-runtime`` ships is used (an older client), with the
XPolicyLab checkout ``--xpolicylab-root`` / ``ROBODOJO_XPOLICYLAB_ROOT`` names.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import threading
from pathlib import Path
from typing import Any

from ..prompt import TaskCard
from ..robodojo import _arm_state
from . import robodojo_tools as tools
from .robodojo_native import CAMERAS, NativeBackend, NativeToolkit
from .rpent_robodojo import Cell, _fmt, _opening, add_cell_args, cell_from_args
from .xpolicylab_bridge import Bridge, BridgeEnv, serve

POLICY_NAME = "PyRUA_Lean"
#: The robot this host serves (the colour-only wrapper names its own).
ROBOT = "robodojo_xpl"
#: The adapter's files, relative to the repository root.
ADAPTER_DIR = Path("integrations") / "xpolicylab" / POLICY_NAME
EVAL_SEEDS = (0, 1, 2)
BOOT_TIMEOUT_S = 1500.0


def add_boot_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source-root",
        default=os.environ.get("ROBODOJO_SOURCE_ROOT"),
        help="RoboDojo checkout, XPolicyLab inside (default: what rlinf-robodojo-runtime ships)",
    )
    parser.add_argument(
        "--xpolicylab-root",
        default=os.environ.get("ROBODOJO_XPOLICYLAB_ROOT"),
        help="XPolicyLab checkout (default: the one inside the RoboDojo checkout)",
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=int(os.environ.get("ROBODOJO_EVAL_SEED", "0")),
        choices=EVAL_SEEDS,
        help="which of RoboDojo's three layout sets --seed (the layout) is taken from",
    )


def boot_options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "source_root": getattr(args, "source_root", None),
        "xpolicylab_root": getattr(args, "xpolicylab_root", None),
        "eval_seed": int(getattr(args, "eval_seed", 0) or 0),
    }


def _source_root(explicit: str | None) -> Path:
    explicit = explicit or os.environ.get("ROBODOJO_SOURCE_ROOT")
    if explicit:
        root = Path(explicit).expanduser().resolve()
    else:
        try:
            import robodojo_runtime  # type: ignore[import-not-found]
        except ImportError as exc:
            raise FileNotFoundError(
                "a RoboDojo checkout: pass --source-root or set ROBODOJO_SOURCE_ROOT"
            ) from exc
        root = Path(robodojo_runtime.__file__).resolve().parent / "_source"
    missing = [part for part in client_root().SOURCE_PARTS if not (root / part).exists()]
    if missing or not (root / "src" / "eval_client" / "main.py").is_file():
        raise FileNotFoundError(f"not a RoboDojo source tree with its evaluation client: {root}")
    return root


def _xpolicylab_root(explicit: str | None, source: Path | None = None) -> Path:
    value = explicit or os.environ.get("ROBODOJO_XPOLICYLAB_ROOT")
    if not value and source is not None and (source / "XPolicyLab" / "client_server").is_dir():
        value = str(source / "XPolicyLab")  # the submodule of a RoboDojo checkout
    if not value:
        raise FileNotFoundError(
            "an XPolicyLab checkout: the XPolicyLab directory of the RoboDojo checkout, "
            "--xpolicylab-root or ROBODOJO_XPOLICYLAB_ROOT"
        )
    root = Path(value).expanduser().resolve()
    if not (root / "client_server" / "ws" / "model_server.py").is_file():
        raise FileNotFoundError(f"not an XPolicyLab checkout: {root}")
    return root


def adapter_dir() -> Path:
    """This library's XPolicyLab adapter (``policy/PyRUA_Lean`` of a submission)."""

    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ADAPTER_DIR / "deploy.py").is_file():
            return parent / ADAPTER_DIR
    raise FileNotFoundError(f"{ADAPTER_DIR} not found above {here}")


def client_root() -> Any:
    """:mod:`.robodojo_client_root`: the one place that builds the client's directory."""

    from . import robodojo_client_root

    return robodojo_client_root


def with_depth(env_cfg: Path, suite: str) -> None:
    """Switch the depth image and the camera matrices on in a copy of RoboDojo's ``env_cfg``."""

    client_root().with_depth(env_cfg, suite)


def lay_out(
    bench: Path, source: Path, xpolicylab: Path, *, depth: bool = False, suite: str = "arx_x5"
) -> Path:
    """The directory the evaluation client runs from: RoboDojo's code and configuration
    copied from ``source``, XPolicyLab's code and the adapter in ``XPolicyLab/``, ``Assets``
    linked.  The client writes ``eval_result/`` into it.

    With ``depth`` the copy of ``env_cfg`` has the depth image and the camera matrices
    switched on; RoboDojo's tree is not touched.
    """

    return client_root().lay_out(
        bench,
        source,
        depth=depth,
        env_cfg_type=suite,
        xpolicylab=xpolicylab,
        policy_dir=adapter_dir(),
    )


def only_layout(
    bench: Path, cell: Cell, *, eval_seed: int, additional_info: str, run_id: str
) -> Path:
    """Have the client evaluate ``cell.seed`` and no other layout of the task.

    RoboDojo takes layouts from the front; its resume manifest can leave layouts out, which
    is how XPolicyLab's ``scripts/run_robodojo_layout_range.sh`` selects them.  This writes
    that manifest: nothing evaluated yet, every other layout abandoned.
    """

    import yaml

    cfg = yaml.safe_load((bench / "env_cfg" / f"{cell.suite}.yml").read_text(encoding="utf-8"))
    config_name = str(cfg.get("config_name") or cell.suite)
    layouts = bench / "Assets" / "Eval_Layout" / "RoboDojo" / config_name / str(eval_seed)
    pattern = re.compile(rf"{re.escape(cell.task)}_\d+\.json")
    count = (
        sum(1 for p in layouts.iterdir() if pattern.fullmatch(p.name)) if layouts.is_dir() else 0
    )
    if not 0 <= int(cell.seed) < count:
        raise ValueError(
            f"layout {cell.seed} of {cell.task}: {layouts} holds {count} (eval seed {eval_seed})"
        )
    result_dir = (
        bench / "eval_result" / "RoboDojo" / cell.task / POLICY_NAME / config_name
        / f"{eval_seed}_{additional_info}"
    )  # fmt: skip
    result_dir.mkdir(parents=True, exist_ok=True)
    manifest = result_dir / f"_resume_{run_id}.json"
    manifest.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "save_dir": str(result_dir / run_id),
                "task_name": cell.task,
                "policy_name": POLICY_NAME,
                "config_name": config_name,
                "eval_seed": int(eval_seed),
                "additional_info": additional_info,
                "success_nums": 0,
                "fail_nums": 0,
                "unstable_nums": 0,
                "total_score": 0.0,
                "completed_layout_ids": [],
                "abandoned_layout_ids": [i for i in range(count) if i != int(cell.seed)],
                "details": {},
                "restart_count": 0,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest


def _site() -> tuple[str | None, str | None]:
    root = os.environ.get("ROBODOJO_XPL_SITE")
    if not root:
        return None, None
    common, server = Path(root) / "common", Path(root) / "server"
    return (str(common) if common.is_dir() else None), (str(server) if server.is_dir() else None)


def _import_server(bench: Path) -> None:
    """Make XPolicyLab's policy server importable here, with a websockets it can run on."""

    common, server = _site()
    for entry in (str(bench / "XPolicyLab"), str(bench), common, server):
        if entry and entry not in sys.path:
            sys.path.insert(0, entry)
    loaded = sys.modules.get("websockets")
    if loaded is not None and int(str(getattr(loaded, "__version__", "0")).split(".")[0]) < 13:
        # the simulator's environment keeps an old websockets; nothing here has used it yet
        for name in [n for n in sys.modules if n == "websockets" or n.startswith("websockets.")]:
            del sys.modules[name]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _Client:
    """The evaluation client's process."""

    def __init__(self, proc: subprocess.Popen, bridge: Bridge, log: Any, *, session_id=None,
                 log_start_offset=0) -> None:
        self.proc, self.bridge, self.log = proc, bridge, log
        self.native_identity = None
        self.session_id = session_id
        self.progress_dir = None
        self._startup_log_offset = log_start_offset
        self._startup_log_partial = ''
        self._renderer_startup_errors = set()
        self._startup_allocation_errors = set()
        self._started_at = time.monotonic()
        self._diagnostics = {}
        self._diagnostic_lock = threading.Lock()
        self._diagnostic_capture_lock = threading.Lock()
        bridge.diagnose = self.diagnose
        try:
            self.work_dir = os.readlink(f'/proc/{proc.pid}/cwd')
        except OSError:
            self.work_dir = None

    def alive(self) -> bool:
        if (getattr(self.bridge, '_obs', None) is None
                and time.monotonic()-self._started_at >= float(
                    os.environ.get('ROBOHARNESS_NATIVE_DIAGNOSTIC_AFTER_S','180'))):
            with contextlib.suppress(Exception):
                self.diagnose('slow_startup', {'elapsed_s':time.monotonic()-self._started_at})
        if self._renderer_startup_failed():
            return False
        if self.progress_dir is not None:
            try:
                row = json.loads((Path(self.progress_dir.name)/'progress.json').read_text())
                if isinstance(row, dict) and row.get('schema') == 'native-progress-v1' and row.get('session_id') == self.session_id:
                    self.bridge.native_progress(row)
            except (OSError, ValueError, TypeError):
                pass
        if self.session_id is not None:
            try:
                row = json.loads((Path(self.log.name).parent/'native-error.json').read_text())
                if isinstance(row, dict) and row.get('schema') == 'native-execution-error-v1' and row.get('session_id') == self.session_id:
                    self.bridge.environment_error(row)
                    return False
            except (OSError, ValueError, TypeError):
                pass
        if self.proc.poll() is not None:
            return False
        # The bash launcher can remain alive during teardown after Isaac dies.
        # Adopt only a receipt in this boot directory for this exact group and
        # process generation; never infer death from another job's PID/log.
        if self.native_identity is None:
            try:
                receipt = json.loads((Path(self.log.name).parent/'native-thread-config.json').read_text())
                pid, ticks = int(receipt['pid']), str(receipt['start_ticks'])
                if receipt.get('process_group') == self.proc.pid:
                    self.native_identity = pid, ticks
                else:
                    stat = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
                    if stat[19] == ticks and int(stat[2]) == self.proc.pid:
                        self.native_identity = pid, ticks
            except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
                pass
        if self.native_identity is not None:
            pid, ticks = self.native_identity
            try:
                stat = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
                return stat[19] == ticks and stat[0] not in ('Z', 'X')
            except OSError:
                return False
        return True

    def diagnose(self, event, details=None, *, wait=False):
        """Capture once per failure phase without holding the bridge RPC lock."""
        from .native_diagnostics import capture
        with self._diagnostic_lock:
            thread=self._diagnostics.get(event)
            if thread is None:
                def capture_owned():
                    with self._diagnostic_capture_lock:
                        capture(self,event,details or {})
                thread=threading.Thread(target=capture_owned,
                                        name='native-private-diagnostic',daemon=True)
                self._diagnostics[event]=thread
                thread.start()
        if wait:
            thread.join(timeout=10)

    def released(self):
        if self.proc.poll() is None:
            return False
        for path in Path('/proc').iterdir():
            if not path.name.isdigit():
                continue
            try:
                row=path.joinpath('stat').read_text().rsplit(')',1)[1].split()
                if row[0] not in ('Z','X') and int(row[2]) == self.proc.pid:
                    return False
            except (OSError,IndexError,ValueError):
                pass
        return True

    def _renderer_startup_failed(self):
        """Fail a proven renderer startup error, not a live-but-silent SDK.

        Require either both GPU-foundation errors or an explicitly cancelled SDK
        task due to std::bad_alloc before any first observation. Do not classify
        generic warnings, historical prefixes or post-ready diagnostics as death.
        """
        if getattr(self.bridge, '_obs', None) is not None:
            return False
        try:
            with open(self.log.name, 'rb') as stream:
                stream.seek(self._startup_log_offset)
                chunk = stream.read(65536)
            self._startup_log_offset += len(chunk)
        except (OSError, AttributeError, TypeError):
            return False
        rows=(self._startup_log_partial+chunk.decode('utf-8',errors='replace')).split('\n')
        self._startup_log_partial=rows.pop()[-8192:]
        for line in rows:
            if '[previous crash]' in line:
                continue
            if '[Error] [omni.gpu_foundation_factory.plugin] Failed to create any GPU devices' in line:
                self._renderer_startup_errors.add('no_devices')
            if '[Error] [omni.kit.renderer.plugin] GPU Foundation is not initialized!' in line:
                self._renderer_startup_errors.add('not_initialized')
            if '[Fatal] [rtx.neuraylib.plugin] [API:MEMORY] Memory allocation failed.' in line:
                self._startup_allocation_errors.add('renderer_allocation')
            if ('[Error] [carb.tasking.plugin]' in line and
                    'threw unhandled exception (std::bad_alloc); canceling task' in line):
                self._startup_allocation_errors.add('cancelled_task')
        if self._startup_allocation_errors == {'renderer_allocation','cancelled_task'}:
            self.bridge.environment_error(dict(phase='native_renderer_startup',
                error_type='RendererAllocationFailure',
                message='Current native launch reported a fatal renderer memory allocation failure and cancelled an SDK task before its initial frame; no valid initial observation is available.'))
            return True
        if 'cancelled_task' in self._startup_allocation_errors:
            self.bridge.environment_error(dict(phase='native_sdk_startup',
                error_type='NativeStartupAllocationFailure',
                message='Current native launch cancelled an SDK task after std::bad_alloc before its initial frame; startup cannot be trusted. No command has been dispatched.'))
            return True
        if self._renderer_startup_errors != {'no_devices','not_initialized'}:
            return False
        self.bridge.environment_error(dict(phase='native_renderer_startup',
            error_type='RendererUnavailable',
            message='Current native launch could not create any GPU device and GPU Foundation is not initialized; no initial frame was received.'))
        return True

    def stop(self, grace_s=90) -> None:
        if getattr(self.bridge, '_native_error', None) is not None:
            with contextlib.suppress(Exception):
                self.diagnose('unavailable_transport_cleanup', wait=True)
            grace_s = min(grace_s, 1)
        if not self.alive():
            # A dead SDK cannot cooperate with an episode-end request. Retire
            # only this captured group promptly instead of granting it 90s.
            grace_s = min(grace_s, 1)
        self.bridge.finish()
        try:
            self.proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            for sig, wait in ((signal.SIGTERM, min(20, grace_s)), (signal.SIGKILL, 10)):
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(self.proc.pid, sig)
                try:
                    self.proc.wait(timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
        # A launcher can exit before its Isaac child, so wait() alone is insufficient.
        # Only reap this process group when a member still has our captured cwd.
        def owned_group_alive():
            if self.work_dir is None:
                return False
            for entry in Path('/proc').iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    if os.getpgid(int(entry.name)) == self.proc.pid and os.readlink(entry/'cwd') == self.work_dir:
                        return True
                except (OSError, ProcessLookupError):
                    pass
            return False
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not owned_group_alive():
                break
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.proc.pid, sig)
            time.sleep(.2)
        with contextlib.suppress(Exception):
            self.log.close()
        if self.progress_dir is not None:
            with contextlib.suppress(OSError):
                receipt = Path(self.progress_dir.name)/'progress.json'
                if receipt.exists():
                    shutil.copyfile(receipt, Path(self.log.name).parent/'native-progress-last.json')
            self.progress_dir.cleanup()
            self.progress_dir = None


def lacking(obs: dict[str, Any]) -> list[str]:
    """What robot ``robodojo_xpl`` reads and this observation does not hold."""

    head = (obs.get("vision") or {}).get("cam_head") or {}
    return [
        name
        for name, got in (
            ("a depth image", tools.depth_image(head) is not None),
            ("intrinsic_matrix", head.get("intrinsic_matrix") is not None),
            ("extrinsic_matrix", tools.extrinsic_of(head) is not None),
        )
        if not got
    ]


def _stop_failed_boot(daemons):
    """A failed startup has no running policy to finish cooperatively.

    Retire only its captured native group promptly, then release all other
    resources even if one cleanup fails. Return diagnostics, never hide or
    replace the original startup failure.
    """
    errors = []
    for daemon in reversed(daemons):
        try:
            result = daemon.stop(grace_s=1) if isinstance(daemon, _Client) else daemon.stop()
            if result is False:
                errors.append(dict(daemon=type(daemon).__name__, error_type='CleanupIncomplete'))
        except Exception as exc:
            errors.append(dict(daemon=type(daemon).__name__, error_type=type(exc).__name__))
    return errors


def _toolkit(
    bridge: Bridge, cell: Cell, out_dir: Path, env_only: bool, alive: Any = None, depth: bool = True
) -> NativeToolkit:
    """The robot's tools over ``bridge``; the verdict is the one the client reports."""

    if depth:
        lacks = lacking(bridge.get_obs())
        if lacks:
            raise RuntimeError(
                f"the evaluation client sends no {' / '.join(lacks)}: robot {ROBOT} reads them. "
                "Switch them on in the client's env_cfg (observation.vision depth or "
                "approximate_depth, intrinsic_matrix, extrinsic_matrix, and the "
                "distance_to_image_plane capture of its camera file), or run robot "
                "robodojo_xpl_rgb, which needs none of it."
            )
    sam3 = None
    if not env_only:
        from . import sam3_local

        sam3 = sam3_local.shared(cuda_device=cell.cuda_device)
    return NativeToolkit(
        BridgeEnv(bridge, alive),
        sam3,
        out_dir,
        verdict=lambda: bool((bridge.over or {}).get("success")),
        colour_only=not depth,
    )


def _boot_once(
    cell: Cell,
    out_dir: Path,
    *,
    rpent_root: str | None = None,  # noqa: ARG001 - the host interface; nothing of RPent's runs
    env_only: bool = False,
    source_root: str | None = None,
    xpolicylab_root: str | None = None,
    eval_seed: int = 0,
    boot_timeout_s: float = BOOT_TIMEOUT_S,
    bridge: Bridge | None = None,
    depth: bool = True,
    should_cancel=None,
    branch_reuse: bool = False,
    **_: Any,
) -> tuple[NativeToolkit, list[Any]]:
    """Start the policy server and RoboDojo's evaluation client; return ``(toolkit, daemons)``.

    ``env_only`` leaves SAM3 out (enough to dump a task card).  With ``bridge`` nothing is
    started: the evaluation client is already talking to a policy server that serves that
    bridge (XPolicyLab started both, and the adapter's ``model.py`` runs the episode).
    ``depth`` is what the robot reads: with it the client this host starts is configured to
    send the depth image and the camera matrices, and a client that does not send them is
    refused; without it nothing but the client's default observation is read.
    """

    reuse_source_sha = os.environ.get('ROBOHARNESS_BRANCH_REUSE_SOURCE_SHA256', '')
    if branch_reuse and (bridge is not None or not reuse_source_sha):
        raise ValueError('branch reuse requires an independent host and frozen source SHA')
    from .physical_snapshot import branch_rebuild_supported
    if branch_reuse and not branch_rebuild_supported(cell.task, cell.seed, eval_seed):
        raise ValueError('branch rebuild has no native validation for this task/layout/seed')
    if eval_seed not in EVAL_SEEDS:
        raise ValueError(f"eval_seed must be one of {EVAL_SEEDS}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if bridge is not None:
        bridge.first_obs(boot_timeout_s, alive=(lambda: not should_cancel()) if should_cancel is not None else None)
        return _toolkit(bridge, cell, out_dir, env_only, depth=depth), []
    boot_started = time.monotonic()
    boot_timing = dict(started_wall_at=time.time(), phases_s={}, ready=False)
    phase_started, phase_name = boot_started, 'layout_and_server'
    source = _source_root(source_root)
    xpolicylab = _xpolicylab_root(xpolicylab_root, source)
    bench = lay_out(out_dir / "bench", source, xpolicylab, depth=depth, suite=cell.suite)
    _import_server(bench)
    bridge = Bridge()
    bridge.outcome_path = out_dir / 'native-outcome.json'
    port = _free_port()
    server = serve(bridge, "127.0.0.1", port)
    daemons: list[Any] = [server]
    if os.environ.get('ROBOHARNESS_NATIVE_LOCAL_ROOT'):
        from .local_bench import LocalBenchCleanup
        # Cleanup runs after both the native client and policy server stop.
        daemons.insert(0, LocalBenchCleanup(bench))
    startup = None
    try:
        boot_timing['phases_s'][phase_name] = time.monotonic()-phase_started
        phase_started, phase_name = time.monotonic(), 'manifest_and_environment'
        common, site_server = _site()
        env = dict(os.environ)
        # This package is Physical; the independent coding launcher is unchanged.
        env.setdefault('ROBOHARNESS_NATIVE_FAILSAFE_IO', '1')
        native_session = None
        progress_dir = None
        if env.get('ROBOHARNESS_NATIVE_FAILSAFE_IO') == '1':
            from uuid import uuid4
            from tempfile import TemporaryDirectory
            native_session = uuid4().hex
            progress_dir = TemporaryDirectory(prefix='roboharness-native-progress-')
            env['ROBOHARNESS_NATIVE_SESSION_ID'] = native_session
            env['ROBOHARNESS_NATIVE_ERROR_FILE'] = str((out_dir/'native-error.json').resolve())
            env['ROBOHARNESS_NATIVE_PROGRESS_FILE'] = str(Path(progress_dir.name)/'progress.json')
            env['ROBOHARNESS_NATIVE_TRACE_FILE'] = str((out_dir/'native-python-trace.log').resolve())
        # Never inherit branch reset authority into an ordinary main process.
        env.pop('ROBOHARNESS_WARMRESET_BRANCH', None)
        if branch_reuse:
            env['ROBOHARNESS_WARMRESET_BRANCH'] = '1'
        # Physical opt-in: per-child renderer/physics mapping, no global env writes.
        if env.get('ROBOHARNESS_PHYSICAL_GPU_PERMIT_DIR'):
            import re
            physical_gpu = 0 if cell.cuda_device is None else int(cell.cuda_device)
            args = re.sub(r'--/renderer/activeGpu=\d+', '', env.get('LEAN_ROBODOJO_KIT_ARGS', ''))
            env['LEAN_ROBODOJO_KIT_ARGS'] = args + f' --/renderer/activeGpu={physical_gpu}'
            env['ROBOHARNESS_CUROBO_GPU'] = str(physical_gpu)
            if env.get('XDG_CACHE_HOME'):
                cache = Path(env['XDG_CACHE_HOME']).parent / f'gpu{physical_gpu}'
                cache.mkdir(parents=True, exist_ok=True)
                env['XDG_CACHE_HOME'] = str(cache)
        inherited = [
            p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != site_server
        ]
        env["PYTHONPATH"] = os.pathsep.join([p for p in (common, *inherited) if p])
        additional_info = "ckpt_name=pyrualean,action_type=joint"
        run_id = f"pyrualean-{cell.tag}-s{eval_seed}-{os.getpid()}-{int(time.time())}"
        only_layout(
            bench, cell, eval_seed=eval_seed, additional_info=additional_info, run_id=run_id
        )
        # ROBODOJO_ROOT: where a packaged runtime (rlinf-robodojo-runtime) looks for the code;
        # a checkout finds itself
        env.update(EVAL_NUM="1", ROBODOJO_ROOT=str(bench), ROBODOJO_RUN_ID=run_id)
        gpu = 0 if cell.cuda_device is None else int(cell.cuda_device)
        cmd = [
            "bash",
            "scripts/eval_policy.sh",
            "--root_dir", str(bench),
            "--task_name", cell.task,
            "--env_cfg_type", cell.suite,
            "--device_id", str(gpu),
            "--policy_name", POLICY_NAME,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--protocol", "ws",
            "--eval_batch", "false",
            "--additional_info", additional_info,
            "--seed", str(eval_seed),
        ]  # fmt: skip
        permit_dir = env.get('ROBOHARNESS_PHYSICAL_GPU_PERMIT_DIR')
        permit = None
        boot_timing['phases_s'][phase_name] = time.monotonic()-phase_started
        phase_started, phase_name = time.monotonic(), 'gpu_admission'
        if permit_dir:
            from .gpu_permit import GpuPermit
            permit = GpuPermit.acquire(permit_dir, gpu, out_dir, should_cancel=should_cancel,
                wait_s=float(env.get('ROBOHARNESS_PHYSICAL_GPU_PERMIT_WAIT_S', '30')),
                max_per_owner=int(env.get('ROBOHARNESS_PHYSICAL_MAX_NATIVE_PER_GPU', '2')))
            daemons.append(permit)
        boot_timing['phases_s'][phase_name] = time.monotonic()-phase_started
        phase_started, phase_name = time.monotonic(), 'host_startup_admission'
        startup_root = env.get('ROBOHARNESS_NATIVE_START_PERMIT_DIR')
        if startup_root:
            from .startup_permit import StartupPermit, startup_priority, pressure_limit
            startup = StartupPermit.acquire(startup_root, out_dir,
                maximum=int(env.get('ROBOHARNESS_NATIVE_MAX_STARTING_PER_HOST', '2')),
                wait_s=float(env.get('ROBOHARNESS_NATIVE_START_WAIT_S', '600')),
                should_cancel=should_cancel, priority=startup_priority(out_dir),
                priority_fn=lambda: startup_priority(out_dir), limit_fn=pressure_limit)
            env['ROBOHARNESS_NATIVE_START_PERMIT_HELD'] = str(out_dir.resolve())
        boot_timing['phases_s'][phase_name] = time.monotonic()-phase_started
        from .native_admission import check_launch
        check_launch(gpu, out_dir)
        phase_started, phase_name = time.monotonic(), 'process_launch'
        log = open(out_dir / "robodojo_eval_client.log", "ab")  # noqa: SIM115 - lives with the client
        log_start_offset = log.tell()
        proc = subprocess.Popen(  # noqa: S603 - RoboDojo's own script, fixed arguments
            cmd, cwd=bench, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        if permit is not None:
            permit.bind_process(proc)
        client = _Client(proc, bridge, log, session_id=native_session, log_start_offset=log_start_offset)
        client.progress_dir = progress_dir
        daemons.append(client)
        (out_dir / "host.json").write_text(
            json.dumps(
                {
                    "bench": str(bench),
                    "source": str(source),
                    "xpolicylab": str(xpolicylab),
                    "run_id": run_id,
                    "native_session_id": native_session,
                    "native_progress_file": (str(Path(progress_dir.name)/'progress.json') if progress_dir else None),
                    "port": port,
                    "eval_seed": eval_seed,
                    "layout": cell.seed,
                    "depth": depth,
                    "cmd": cmd,
                    "startup_admission": (dict(wait_s=startup.waited_s, slot=startup.slot)
                                          if startup is not None else None),
                },
                indent=1,
            )
            + "\n"
        )
        boot_timing['phases_s'][phase_name] = time.monotonic()-phase_started
        phase_started, phase_name = time.monotonic(), 'first_observation_wait'
        bridge.first_obs(boot_timeout_s, alive=lambda: client.alive() and server.error is None and not (should_cancel and should_cancel()))
        boot_timing['phases_s'][phase_name] = time.monotonic()-phase_started
        phase_started, phase_name = time.monotonic(), 'toolkit_setup'
        toolkit = _toolkit(bridge, cell, out_dir, env_only, alive=client.alive, depth=depth)
        if branch_reuse:
            from ..physical.system.reuse import BranchIdentity
            physical_gpu = 0 if cell.cuda_device is None else int(cell.cuda_device)
            physical_uuid = subprocess.check_output(
                ['nvidia-smi', '-i', str(physical_gpu), '--query-gpu=uuid', '--format=csv,noheader'],
                text=True, timeout=5).strip()
            status = toolkit._primitives.env.get_status()
            toolkit._reuse_host = dict(identity=BranchIdentity(cell.task, cell.seed, eval_seed,
                status.get('step_limit'), physical_uuid, reuse_source_sha), cell=cell, depth=depth, attempts=0)
        boot_timing['ready'] = True
    except BaseException:
        boot_timing['failed_phase'] = phase_name
        boot_timing['safe_to_retry_startup'] = (
            phase_name == 'first_observation_wait'
            and bridge._obs is None and bridge._action is None and bridge._serial == 0
            and bridge.over is None)
        for daemon in daemons:
            if isinstance(daemon, _Client):
                with contextlib.suppress(Exception):
                    daemon.diagnose('boot_failure', {'phase':phase_name}, wait=True)
        boot_timing['phases_s'][phase_name] = time.monotonic()-phase_started
        phase_started, phase_name = time.monotonic(), 'failed_boot_cleanup'
        boot_timing['cleanup_errors'] = _stop_failed_boot(daemons)
        boot_timing['owned_native_stopped'] = not boot_timing['cleanup_errors'] and all(
            daemon.released() for daemon in daemons if isinstance(daemon,_Client))
        raise
    finally:
        # Cold startup admission is released after first observation/setup, not
        # retained for the episode lifetime or confused with the GPU lease.
        if startup is not None:
            startup.stop()
        boot_timing['phases_s'][phase_name] = time.monotonic()-phase_started
        boot_timing.update(finished_wall_at=time.time(), total_s=time.monotonic()-boot_started)
        with contextlib.suppress(OSError):
            (out_dir/'boot-timing.json').write_text(json.dumps(boot_timing, indent=2)+'\n')
    reuse_children = (os.environ.get('ROBOHARNESS_BRANCH_REUSE') == '1'
                      and branch_rebuild_supported(cell.task, cell.seed, eval_seed))
    # Branch factory retains the same task/layout/seed/assets and an independent client.
    def branch_factory(branch_dir, *, should_cancel=None):
        return boot(cell, branch_dir, env_only=env_only, source_root=str(source),
                    xpolicylab_root=str(xpolicylab), eval_seed=eval_seed,
                    boot_timeout_s=boot_timeout_s, depth=depth, should_cancel=should_cancel,
                    branch_reuse=reuse_children)
    def branch_prewarm_factory(branch_dir, should_cancel, *, cuda_device=None):
        # No SAM/DA3 initialization while warming a never-executed episode.
        from dataclasses import replace
        branch_cell = cell if cuda_device is None else replace(cell, cuda_device=int(cuda_device))
        return boot(branch_cell, branch_dir, env_only=True, source_root=str(source),
                    xpolicylab_root=str(xpolicylab), eval_seed=eval_seed,
                    boot_timeout_s=boot_timeout_s, depth=depth, should_cancel=should_cancel,
                    branch_reuse=reuse_children)
    toolkit.branch_prewarm_factory = branch_prewarm_factory
    toolkit.branch_factory = branch_factory
    if branch_reuse:
        try:
            from ..physical.system.replay import enable_replay
            enable_replay(toolkit)
        except BaseException:
            _stop_failed_boot(daemons)
            raise
    return toolkit, daemons


def boot(cell, out_dir, **kwargs):
    """At most one fresh retry before ANY command/observation; never retry actions."""
    from .xpolicylab_bridge import NativeClientUnavailable
    attempts=int(os.environ.get('ROBOHARNESS_NATIVE_BOOT_ATTEMPTS','2'))
    if attempts not in (1,2):
        raise ValueError('native boot attempts must be1 or2')
    if kwargs.get('bridge') is not None:
        return _boot_once(cell,out_dir,**kwargs)
    directory=Path(out_dir);history=[]
    for index in range(attempts):
        try:
            result=_boot_once(cell,directory,**kwargs)
        except (TimeoutError,NativeClientUnavailable) as exc:
            try:
                timing=json.loads((directory/'boot-timing.json').read_text())
            except (OSError,ValueError):
                raise exc
            retry=(index+1<attempts and timing.get('safe_to_retry_startup') is True
                   and timing.get('owned_native_stopped') is True
                   and not (kwargs.get('should_cancel') and kwargs['should_cancel']()))
            history.append(dict(attempt=index+1,retry=retry,error_type=type(exc).__name__,
                                timing=timing))
            (directory/'startup-recovery.json').write_text(json.dumps(history,indent=2)+'\n')
            if not retry:
                raise
            archive=directory/'startup-attempts'/f'{index+1:03d}'
            archive.mkdir(parents=True,exist_ok=False)
            for name in ('robodojo_eval_client.log','boot-timing.json','host.json',
                         'native-thread-config.json','native-error.json','native-outcome.json',
                         'native-python-trace.log','native-trace-ready.json',
                         'native-resource-admission.json','native-progress-last.json',
                         'native-diagnostics','bench'):
                path=directory/name
                if path.exists():
                    path.rename(archive/name)
        else:
            if history:
                history.append(dict(attempt=index+1,ready=True))
                (directory/'startup-recovery.json').write_text(json.dumps(history,indent=2)+'\n')
            return result


def make_backend(toolkit: NativeToolkit) -> NativeBackend:
    return NativeBackend(toolkit)


def dump_card(toolkit: NativeToolkit, cell: Cell, out_dir: Path, robot: str = ROBOT) -> TaskCard:
    """Write ``card.json`` plus the step-0 images and return the card.

    The same card as RPent's host writes: both arms' initial grasp points, gripper angles and
    openings, and the task's own native-action budget.  Nothing privileged.
    """

    record = toolkit.state.records[0]
    raw = record["state"]
    card_dir = out_dir / "card"
    card_dir.mkdir(exist_ok=True)
    images: dict[str, str] = {}
    for camera in CAMERAS:
        source = toolkit.state.artifact_path(f"{camera}.png", step=0)
        if source.is_file():
            target = card_dir / f"{camera}.png"
            shutil.copyfile(source, target)
            images[camera] = str(target)
    facts: dict[str, Any] = {}
    for arm in ("left", "right"):
        start = _arm_state(raw, arm)
        facts[f"{arm} arm initial grasp point [x, y, z]"] = f"{_fmt(start.tcp_pos)} m"
        facts[f"{arm} gripper initial pitch / yaw / roll"] = (
            f"{round(start.pitch)} / {round(start.yaw)} / {round(start.roll)} deg"
        )
        opening = _opening(raw.get(f"{arm}_ee_joint_state"))
        facts[f"{arm} gripper opening"] = f"{opening:.2f} (1 = open, 0 = closed)"
    try:
        budget = int(toolkit._status().get("step_limit"))
    except (TypeError, ValueError):
        budget = cell.max_episode_steps
    facts["native action budget"] = f"{budget} (a motion call spends one or more)"
    card = TaskCard(
        suite=cell.suite,
        task=cell.task,
        seed=cell.seed,
        task_language=record["instruction"],
        object_names=[],
        images=images,
        max_env_steps=budget,
        robot=robot,
        facts=facts,
    )
    (out_dir / "card.json").write_text(card.to_json() + "\n", encoding="utf-8")
    return card


__all__ = [
    "Cell",
    "POLICY_NAME",
    "adapter_dir",
    "add_boot_args",
    "add_cell_args",
    "boot",
    "boot_options",
    "cell_from_args",
    "client_root",
    "dump_card",
    "lacking",
    "lay_out",
    "make_backend",
    "only_layout",
    "with_depth",
]
