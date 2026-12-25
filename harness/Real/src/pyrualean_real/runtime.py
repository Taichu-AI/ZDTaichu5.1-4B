"""Small live-task adapters around the official toolkit, MCP and model loop."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import importlib
import json
from pathlib import Path
import sys
import threading

from pyrualean import arms, openai_runtime, play
from pyrualean.robots import get_adapter

ACTIVE = ContextVar("real_episode", default=None)
EPISODE_LOCK = threading.RLock()
HOSTS = {
    "agilex": ("robotwin", "pyrualean_real.hosts.agilex_real"),
    "aubo": ("libero", "pyrualean_real.hosts.aubo_real"),
    "realman": ("libero", "pyrualean_real.hosts.realman_real"),
}


@dataclass
class Episode:
    machine: str
    execute: bool
    out: Path
    backend: object = None
    provider_error: str | None = None

    def report(self, text):
        message = f"[{self.machine}] {text}"
        print(message, file=sys.stderr, flush=True)
        self.out.mkdir(parents=True, exist_ok=True)
        with (self.out / "openai_stderr.txt").open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")


class LiveArmToolkit(arms.ArmToolkit):
    """Keep official execution and add host-only primitive-error diagnostics."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.real_episode = ACTIVE.get()

    def execute_tool(self, name, input_dict):
        before = len(self.robo._ledger)
        result = super().execute_tool(name, input_dict)
        records = self.robo._ledger.records[before:]
        errors = [f"#{record.index} {record.tool} {record.error}" for record in records if record.error]
        for key in ("error", "exception"):
            if result.result.get(key):
                message = str(result.result[key]).strip()
                if message and message not in errors:
                    errors.append(message)
        errors.extend(result.result.get("display_errors", []))
        diagnostics = dict(ok=not errors)
        if "cell" in result.result:
            diagnostics["cell"] = result.result["cell"]
        if errors:
            diagnostics["error"] = "\n".join(errors)
        if result.result.get("stderr"):
            diagnostics["stderr"] = result.result["stderr"]
        result.primitive_errors = errors
        result.diagnostics = diagnostics
        if self.turns:
            self.turns[-1].update(diagnostics)
        if self.real_episode and (errors or diagnostics.get("stderr")):
            self.real_episode.report(f"[{name}] {diagnostics.get('error') or diagnostics['stderr']}")
        return result


def run_openai_agent(prompt, images, toolkit, **options):
    """Use the official loop, preserving the Piper wire format and timeout stop."""
    episode = ACTIVE.get()
    report = options.pop("report_error", None) or (episode.report if episode else None)
    timeout_limit = options.pop("max_consecutive_timeouts", 2)
    if episode and episode.machine == "agilex":
        from .hosts.agilex_real.runtime import options as agilex_options
        options = agilex_options(episode.backend, options.get("base_url"), options)
    post = options.pop("transport", None) or openai_runtime.httpx_transport(options.get("api_key"))
    consecutive = 0

    def transport(url, body, timeout):
        nonlocal consecutive
        try:
            code, payload = post(url, body, timeout)
        except Exception as exc:
            code, payload = 0, f"{type(exc).__name__}: {exc}"
        timed_out = code in (408, 504) or (code == 0 and "timeout" in str(payload).lower())
        consecutive = consecutive + 1 if timed_out else 0
        if timeout_limit > 0 and consecutive >= timeout_limit and episode:
            episode.provider_error = f"{consecutive} consecutive model request timeouts"
            if report:
                report(episode.provider_error)
            episode.backend.cancel()
        return code, payload

    return openai_runtime.run_openai_agent(prompt, images, toolkit, transport=transport, **options)


@contextmanager
def live_extensions(episode, provider):
    """Scope host selection and diagnostics to one official play_episode call.

    Only Python objects in this process are temporarily rebound. No official
    source, package paths or files are rewritten, and every binding is restored.
    """
    with EPISODE_LOCK:
        adapter_name, module_name = HOSTS[episode.machine]
        adapter = replace(get_adapter(adapter_name), host=module_name)
        if episode.machine == "agilex":
            from .robotwin import RobotwinRobot
            adapter = replace(adapter, robot_cls=RobotwinRobot)
        host = importlib.import_module(module_name)
        mcp = importlib.import_module("pyrualean.mcp_server")
        original_boot, original_server = host.boot, mcp.ArmMcpServer

        def boot(*args, **kwargs):
            backend, daemons = original_boot(*args, **kwargs)
            episode.backend = backend
            return backend, daemons

        def server(*args, **kwargs):
            kwargs["annotations"] = dict(readOnlyHint=not episode.execute,
                                         destructiveHint=episode.execute,
                                         openWorldHint=episode.execute)
            return original_server(*args, **kwargs)

        def adapter_for(name):
            if name != adapter_name:
                raise ValueError(f"{episode.machine} requires adapter {adapter_name}")
            return adapter

        def model(*args, **kwargs):
            if episode.machine == "realman":
                kwargs.setdefault("report_error", episode.report)
            return provider(*args, **kwargs)

        bindings = [(play, "get_adapter", adapter_for), (play, "ArmToolkit", LiveArmToolkit),
                    (play, "run_openai_agent", model), (host, "boot", boot),
                    (mcp, "ArmMcpServer", server)]
        previous = [(module, key, getattr(module, key)) for module, key, _ in bindings]
        token = ACTIVE.set(episode)
        try:
            for module, key, value in bindings:
                setattr(module, key, value)
            yield
        finally:
            for module, key, value in reversed(previous):
                setattr(module, key, value)
            ACTIVE.reset(token)


def conclude_result(episode, result):
    backend = episode.backend
    if backend is not None and getattr(backend, "motion_error", None):
        result.update(status="error", reason="motion_aborted", error=backend.motion_error)
    elif episode.provider_error:
        result.update(status="planner_error", reason=episode.provider_error)
    elif backend is not None and getattr(backend, "previewed", False):
        result.update(status="preview", reason="preview")
    elif (result.get("error") or {}).get("type") == "KeyboardInterrupt":
        result.update(status="interrupted", reason="interrupted")
    if result.get("error"):
        error = result["error"]
        episode.report(error.get("message") or error.get("type") or str(error))
    result.setdefault("host", {})["real_machine"] = episode.machine
    (episode.out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result
