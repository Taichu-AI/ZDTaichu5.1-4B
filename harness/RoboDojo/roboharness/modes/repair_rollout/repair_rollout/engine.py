"""Post-rollout Judge and two independently restored Debugger continuation paths."""

import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import time
import signal
from contextlib import contextmanager
from pyrualean._backend import EpisodeFinished

from .contracts import Budget, accepted, branch_start, validate_diagnosis, write_json
from .infrastructure import trajectory_infrastructure
from .prompts import ACTOR, DEBUGGER, JUDGE, api_reference, operating_knowledge
from .efficiency import phase


def provider_request_timeout(role, remaining):
    # Judge consumes a whole recorded trajectory; never reissue an unknown reply.
    return min(remaining, 600 if role == "judge" else 180)


class PaidRequestOutcomeUnknown(RuntimeError):
    """Charged request has no reply; stop until exact engineering continuation."""


class ModelPhaseDeadline(TimeoutError):
    """No action was dispatched: the phase ended while waiting for a model."""


def transient_provider_error(exc):
    """Only request transport faults; never HTTP, tool, or semantic failures."""
    if isinstance(exc, ModelPhaseDeadline):
        return False
    return isinstance(exc, (TimeoutError, ConnectionError)) or type(exc).__name__ in {
        "ReadTimeout",
        "WriteTimeout",
        "ConnectTimeout",
        "PoolTimeout",
        "ConnectError",
        "ReadError",
        "WriteError",
        "RemoteProtocolError",
        "ConnectionResetError",
        "ConnectionAbortedError",
        "BrokenPipeError",
    }


def network_event(events, model, consecutive, *, exc=None):
    # Deliberately omit exception messages/provider payloads (may contain secrets).
    events.append(
        dict(
            request=getattr(model, "last_request_ordinal", model.calls),
            consecutive_errors=consecutive,
            event="request_error" if exc else "request_recovered",
            **({"error": type(exc).__name__} if exc else {}),
        )
    )


def phase_remaining(budget, started):
    return (
        math.inf
        if budget.phase_seconds == 0
        else budget.phase_seconds - (time.monotonic() - started)
    )


@contextmanager
def execution_deadline(seconds):
    """Apply an optional phase timer; native and request budgets remain separate."""
    if math.isinf(seconds):
        yield
        return

    def expired(*_):
        raise TimeoutError(
            "rollout phase time budget exhausted during Python execution"
        )

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def function(name, description, properties, required=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": dict(
                type="object",
                properties=properties,
                required=list(properties) if required is None else required,
                additionalProperties=False,
            ),
        },
    }


def image_message(text, paths):
    return {
        "role": "user",
        "content": [{"type": "text", "text": text}]
        + [
            {
                "type": "image_url",
                "image_url": {"url": "artifact:" + str(Path(path).resolve())},
            }
            for path in paths
        ],
    }


def materialize(messages, max_images=50):
    result = copy.deepcopy(messages)
    parts = [
        p
        for m in result
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if p.get("type") == "image_url"
    ]
    for index, part in enumerate(parts):
        if index < len(parts) - max_images:
            part.clear()
            part.update(
                type="text",
                text="[Older image omitted from this request; original retained on disk.]",
            )
        elif part["image_url"]["url"].startswith("artifact:"):
            data = Path(part["image_url"]["url"][9:]).read_bytes()
            part["image_url"]["url"] = (
                "data:image/png;base64," + base64.b64encode(data).decode()
            )
    return result


class Model:
    @property
    def calls(self):
        counter = getattr(self, "route_counter", None)
        return counter.spent if counter is not None else self._calls

    @calls.setter
    def calls(self, value):
        self._calls = value

    def __init__(self, transport_factory, model, budget, directory, effort="low"):
        self.transport_factory, self.model, self.budget = (
            transport_factory,
            model,
            budget,
        )
        self.directory = Path(directory)
        self.calls = 0
        self.usage = []
        self.effort = effort
        from .call_budget import from_environment

        self.call_budget = from_environment()

    def conversation(self, name):
        transport = self.transport_factory(self.directory / name)
        transport.rollout_phase = name
        return transport

    def request(self, transport, messages, tools, timeout, *, tool_choice="auto"):
        if self.calls >= self.budget.total_model_calls:
            raise RuntimeError("global model-call budget exhausted")
        with phase(
            self,
            "model_payload",
            route=getattr(transport, "rollout_phase", "unknown"),
            request=self.calls + 1,
        ):
            body = dict(
                model=getattr(transport, "model", self.model),
                messages=materialize(messages),
                tools=tools,
                tool_choice=tool_choice,
                reasoning_effort=self.effort,
                max_completion_tokens=8192,
            )
        reservation = None
        counter = getattr(self, "route_counter", None)
        request_ordinal = (
            counter.reserve(transport.rollout_phase, body)
            if counter is not None
            else self.calls + 1
        )
        self.last_request_ordinal = request_ordinal
        if self.call_budget is not None:
            with phase(self, "model_budget_admission", request=request_ordinal):
                reservation = self.call_budget.reserve(
                    transport.rollout_phase,
                    request_ordinal,
                    body["model"],
                    transport.role,
                    body,
                )
        self._calls = request_ordinal
        started = time.monotonic()
        request_timeout = provider_request_timeout(
            getattr(transport, "role", "unknown"), timeout
        )
        try:
            with phase(
                self,
                "model_transport",
                route=getattr(transport, "rollout_phase", "unknown"),
                request=request_ordinal,
            ):
                status, payload = transport(
                    "http://unused/v1/chat/completions", body, request_timeout
                )
        except Exception as exc:
            if reservation is not None:
                self.call_budget.finish(reservation, error=type(exc).__name__)
            if counter is not None:
                counter.finish(request_ordinal, "outcome_unknown")
            elapsed = time.monotonic() - started
            is_timeout = isinstance(exc, TimeoutError) or type(exc).__name__ in (
                "ReadTimeout",
                "TimeoutException",
            )
            phase_expired = is_timeout and timeout <= 180 and elapsed >= timeout
            self.usage.append(
                dict(
                    request=request_ordinal,
                    model=body["model"],
                    role=getattr(transport, "role", "unknown"),
                    elapsed_s=elapsed,
                    error=type(exc).__name__,
                    phase_deadline=phase_expired,
                )
            )
            write_json(self.directory / "usage.json", self.usage)
            if phase_expired:
                raise ModelPhaseDeadline(
                    "phase budget exhausted waiting for model; no action executed"
                ) from exc
            if reservation is not None:
                raise PaidRequestOutcomeUnknown(
                    "charged provider outcome unknown; no same-context retry; exact Actor continuation required"
                ) from exc
            raise
        with phase(self, "model_budget_receipt_and_log", request=request_ordinal):
            if reservation is not None:
                self.call_budget.finish(reservation, http_status=status)
            if counter is not None:
                counter.finish(request_ordinal, "responded")
            self.usage.append(
                dict(
                    request=request_ordinal,
                    model=body["model"],
                    role=getattr(transport, "role", "unknown"),
                    http_status=status,
                    elapsed_s=time.monotonic() - started,
                    usage=payload.get("usage"),
                )
            )
            write_json(self.directory / "usage.json", self.usage)
        if status != 200:
            # Log a status, not credentials or an unbounded provider error payload.
            raise RuntimeError("model HTTP status " + str(status))
        with phase(self, "model_response_parse", request=request_ordinal):
            reply = payload["choices"][0]["message"]
            return {
                k: v for k, v in reply.items() if k in ("role", "content", "tool_calls")
            }


def public_format(reply):
    body = reply.get("content") or ""
    return isinstance(body, str) and "Observation" in body and "Reasoning" in body


def rollout(
    session,
    model,
    name,
    calls,
    *,
    prefix=None,
    guidance=None,
    prior_trials=None,
    failure_images=None,
    skill_snapshot=None,
    require_public_format=True,
):
    root = session.root
    teacher_privileged = (
        name != "actor"
        and getattr(model, "debugger_evidence_protocol", "public") == "privileged-v1"
    )
    if teacher_privileged:
        from .debugger_privileged import current_evidence

        current_evidence(session.checkpoints[-1], str(session.card.task))
    skill_only = getattr(model, "skill_protocol", "legacy-v1") == "episode-start-v2"
    if skill_only:
        from .skill_only import actor_prompt, api_reference as skill_api_reference
    messages = (
        copy.deepcopy(prefix)
        if prefix is not None
        else [
            {
                "role": "system",
                "content": (actor_prompt() + "\n\n" + skill_api_reference())
                if skill_only
                else ACTOR + "\n\n" + api_reference(),
            },
            image_message(
                session.card.render()
                + "\nAvailable tools:\n"
                + json.dumps(session.kit._globals["tools"].catalog()),
                session.checkpoints[0]["images"].values(),
            ),
        ]
    )
    if skill_only and prefix is not None and not teacher_privileged:
        messages.append(
            dict(
                role="user",
                content="Current continuation interface: skill-only recovery v2. Historical messages are preserved evidence. "
                "Use the current API below; workspace supports only skill notes. Python functions/variables persist, and stored coordinates require re-observation.\n"
                + skill_api_reference()
                + "\nCurrent tool catalog: "
                + json.dumps(session.kit._globals["tools"].catalog()),
            )
        )
    if skill_snapshot is not None:
        from .skills import render_skill_context

        messages.append(dict(role="user", content=render_skill_context(skill_snapshot)))
        write_json(root / "skill-snapshot.json", skill_snapshot)
        write_json(
            root / "skill-injection.json",
            dict(
                protocol=getattr(model, "skill_protocol", "legacy-v1"),
                snapshot_sha256=skill_snapshot["sha256"],
                skill_ids=[row["id"] for row in skill_snapshot["entries"]],
                captured_at=skill_snapshot.get("captured_at"),
                injected_at=time.time(),
                message_index=len(messages) - 1,
            ),
        )
    train_start = len(messages)
    if teacher_privileged:
        messages.append(
            image_message(
                "Requested execution images.", session.checkpoints[0]["images"].values()
            )
        )
    elif guidance is not None:
        for label, paths in failure_images or []:
            messages.append(
                image_message(
                    "Original failed rollout, suspected decision "
                    + label
                    + ". Historical failure evidence; the reconstructed current scene is shown below.",
                    paths,
                )
            )
        for number, trial in enumerate(prior_trials or [], 1):
            if trial.get("final_images"):
                messages.append(
                    image_message(
                        f"Previous unsuccessful trial {number} LAST SAVED images at reported native step {trial.get('image_native_step')}. They may precede the terminal event. These are historical evidence, NOT the reconstructed current state. Its native outcome: "
                        + json.dumps(trial["result"]),
                        trial["final_images"],
                    )
                )
        budget_note = json.dumps(
            dict(
                native_step=session.checkpoints[0]["native_step"],
                native_step_limit=getattr(session.card, "max_env_steps", None),
            )
        )
        messages.append(
            image_message(
                DEBUGGER
                + "\n\n"
                + operating_knowledge()
                + "\nCurrent native action budget: "
                + budget_note
                + "\n\n"
                + guidance,
                session.checkpoints[0]["images"].values(),
            )
        )
    trajectory = dict(
        schema="repair-rollout-trajectory-v1",
        route=name,
        steps=[],
        messages=messages,
        training_start_message=train_start,
        checkpoint_message_ends=[len(messages)],
    )
    transport = model.conversation(name)
    if teacher_privileged:
        from .debugger_privileged import TeacherChannel

        transport = TeacherChannel(
            transport,
            root,
            session.card.task,
            dict(
                guidance=guidance,
                prior_trials=prior_trials,
                failure_images=failure_images,
            ),
        )
        trajectory.update(
            teacher_conditioned=True,
            evidence_protocol="privileged-v1",
            training_ready=False,
            training_export_requires="teacher_public_projection_dependency_review",
        )
    tools = [
        dict(
            type="function",
            function=dict(
                name=s["name"],
                description=s["description"],
                parameters=s["input_schema"],
            ),
        )
        for s in session.kit.get_tools_spec()
    ]
    if skill_snapshot is not None:
        tools.append(
            function(
                "list_skills",
                "Page through this phase frozen same-task experience index.",
                dict(offset=dict(type="integer", minimum=0)),
            )
        )
        tools.append(
            function(
                "read_skill",
                "Read a prior native-success example from this task, available before this rollout. Adapt and verify it; never blindly replay coordinates.",
                dict(skill_id=dict(type="string")),
            )
        )
    started = time.monotonic()
    consecutive_errors, pending_provider_error = 0, None
    network_events = trajectory["network_events"] = []
    try:
        for request in range(calls):
            remaining = phase_remaining(model.budget, started)
            if remaining <= 0:
                trajectory["termination"] = "phase_budget"
                break
            if session.native.episode_over():
                trajectory["termination"] = "native_episode_over"
                break
            if model.calls >= model.budget.total_model_calls:
                trajectory["termination"] = "global_model_budget"
                break
            try:
                request_messages = (
                    transport.messages(
                        messages, session.checkpoints[-1], len(trajectory["steps"]) + 1
                    )
                    if teacher_privileged
                    else messages
                )
                reply = model.request(transport, request_messages, tools, remaining)
                if teacher_privileged:
                    transport.target(reply)
            except ModelPhaseDeadline:
                trajectory["termination"] = "phase_budget_during_model_request"
                break
            except Exception as exc:
                if not transient_provider_error(exc):
                    raise
                consecutive_errors += 1
                pending_provider_error = exc
                network_event(network_events, model, consecutive_errors, exc=exc)
                write_json(root / "trajectory.json", trajectory)
                if consecutive_errors > 2:
                    raise
                continue  # consumes one role request and one global request
            if pending_provider_error is not None:
                network_event(network_events, model, consecutive_errors)
            consecutive_errors, pending_provider_error = 0, None
            messages.append(reply)
            action_calls = reply.get("tool_calls") or []
            if not action_calls and not require_public_format:
                trajectory["termination"] = "no_tool_call"
                break
            if len(action_calls) != 1 or (
                require_public_format and not public_format(reply)
            ):
                error = (
                    "Not executed: provide Observation and Reasoning in the reply body, and exactly one available tool call."
                    if require_public_format
                    else "Not executed: expected exactly one tool call."
                )
                for call in action_calls:
                    messages.append(
                        dict(role="tool", tool_call_id=call["id"], content=error)
                    )
                if require_public_format:
                    messages.append(
                        dict(
                            role="user",
                            content="Use Observation / Reasoning and one tool call in this reply.",
                        )
                    )
                write_json(root / "trajectory.json", trajectory)
                continue
            call = action_calls[0]
            fn = call["function"]
            if fn["name"] == "list_skills" and skill_snapshot is not None:
                try:
                    offset = json.loads(fn["arguments"])["offset"]
                    if type(offset) is not int or offset < 0:
                        raise ValueError("offset must be a nonnegative integer")
                    payload = dict(
                        entries=skill_snapshot["entries"][offset : offset + 30],
                        total=len(skill_snapshot["entries"]),
                    )
                except (KeyError, ValueError, TypeError) as exc:
                    payload = dict(error=str(exc))
                messages.append(
                    dict(
                        role="tool",
                        tool_call_id=call["id"],
                        content=json.dumps(payload),
                    )
                )
                write_json(root / "trajectory.json", trajectory)
                continue
            if fn["name"] == "read_skill" and skill_snapshot is not None:
                from .skills import read_skill

                try:
                    payload = read_skill(
                        model.skill_library,
                        skill_snapshot,
                        json.loads(fn["arguments"])["skill_id"],
                    )
                except (KeyError, ValueError, TypeError) as exc:
                    payload = dict(error=str(exc))
                messages.append(
                    dict(
                        role="tool",
                        tool_call_id=call["id"],
                        content=json.dumps(payload, ensure_ascii=False),
                    )
                )
                write_json(root / "trajectory.json", trajectory)
                continue
            try:
                args = json.loads(fn["arguments"])
                if not isinstance(args, dict):
                    raise ValueError("arguments must be an object")
                if fn["name"] == "python" and (
                    set(args) != {"code"} or not isinstance(args["code"], str)
                ):
                    raise ValueError("python accepts only a code string")
                if fn["name"] == "complete" and (
                    set(args) != {"summary"} or not isinstance(args["summary"], str)
                ):
                    raise ValueError("complete accepts only a summary string")
                if fn["name"] not in ("python", "complete"):
                    raise ValueError("unknown tool")
            except (ValueError, TypeError) as exc:
                messages.append(
                    dict(role="tool", tool_call_id=call["id"], content=str(exc))
                )
                continue
            assistant_index = len(messages) - 1
            with (
                phase(
                    model,
                    "tool_execution",
                    route=name,
                    decision=len(trajectory["steps"]) + 1,
                ),
                execution_deadline(phase_remaining(model.budget, started)),
            ):
                result = session.kit.execute_tool(fn["name"], args)
            messages.append(
                dict(
                    role="tool",
                    tool_call_id=call["id"],
                    content=json.dumps(result.result, ensure_ascii=False, default=str),
                )
            )
            tool_message_index = len(messages) - 1
            if fn["name"] == "complete":
                trajectory["completion_message"] = assistant_index
                trajectory["termination"] = "model_complete"
                break
            step = len(trajectory["steps"]) + 1
            paths = []
            for i, image in enumerate(result.images):
                path = root / "model-images" / f"{step:04d}-{i}.png"
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(image)
                paths.append(path)
            if paths:
                messages.append(image_message("Requested execution images.", paths))
            cp = session.capture_checkpoint()
            result.result.update(
                native_step=cp["native_step"],
                native_step_limit=getattr(session.card, "max_env_steps", None),
            )
            messages[tool_message_index]["content"] = json.dumps(
                result.result, ensure_ascii=False, default=str
            )
            trajectory["steps"].append(
                dict(
                    index=step,
                    assistant_message=assistant_index,
                    message_end=len(messages),
                    code=args["code"],
                    public_response=reply.get("content"),
                    result=result.result,
                    before=step - 1,
                    after=step,
                    native_step=cp["native_step"],
                )
            )
            trajectory["checkpoint_message_ends"].append(len(messages))
            write_json(root / "trajectory.json", trajectory)
            issues = trajectory_infrastructure(trajectory)
            if issues:
                trajectory["infrastructure_issues"] = issues
                trajectory["termination"] = "infrastructure_error"
                break
            if result.result.get("episode_finished"):
                trajectory["termination"] = (
                    "native_" + result.result["episode_finished"]
                )
                break
        if pending_provider_error is not None:
            raise pending_provider_error
        trajectory.setdefault("termination", "model_call_budget")
        trajectory["result"] = session.conclude()
        if trajectory.get("infrastructure_issues"):
            trajectory["result"]["infrastructure_error"] = (
                "Required backend unavailable; see infrastructure_issues"
            )
            trajectory["result"]["sample_eligible"] = False
    except (Exception, EpisodeFinished) as exc:
        trajectory["result"] = dict(
            native_success=None,
            native_verified=False,
            restore_verified=session.restore_receipt["verified"],
            infrastructure_error=type(exc).__name__ + ": " + str(exc),
        )
    finally:
        transport.close()
        trajectory["elapsed_s"] = time.monotonic() - started
        write_json(root / "trajectory.json", trajectory)
        if teacher_privileged:
            transport.finalize(root / "trajectory.json")
    return trajectory


def diagnose(session, trajectory, model, *, prior_feedback=None):
    from .judge_context import audit_context, audit_properties, validate_audit

    privileged = getattr(model, "judge_evidence_protocol", "legacy") == "privileged-v2"
    private_evidence = None
    private_diagnosis = None

    def save_judge(value):
        path = session.root.parent / "judge.json"
        write_json(path, value)
        if privileged:
            path.chmod(0o600)

    tools = [
        function(
            "inspect_steps",
            "Inspect actual before/after RGB and code/receipt for at most 3 recorded decisions.",
            dict(
                steps=dict(
                    type="array", items=dict(type="integer"), minItems=1, maxItems=3
                )
            ),
        ),
        function(
            "submit_diagnosis",
            "Submit a grounded causal hypothesis and both restart boundaries.",
            dict(
                repair_before_step=dict(type="integer"),
                recovery_after_step=dict(type="integer"),
                **audit_properties(),
                evidence_steps=dict(type="array", items=dict(type="integer")),
                **{
                    k: dict(type="string")
                    for k in (
                        "cause",
                        "evidence",
                        "repair_goal",
                        "verification",
                        "recovery_plan",
                        "recoverable",
                        "final_failure",
                        "causal_chain",
                        "later_correction_check",
                        "counterevidence",
                        "confidence",
                        "repair_reason",
                        "repair_state",
                        "recovery_reason",
                        "recovery_state",
                    )
                },
            ),
        ),
        function(
            "inconclusive",
            "The available evidence cannot support an actionable diagnosis.",
            dict(reason=dict(type="string")),
        ),
    ]
    if privileged:
        tools[1] = function(
            "submit_diagnosis",
            "Identify the consequential unresolved error, cite recorded facts, and independently choose repair/recovery boundaries.",
            dict(
                repair_before_step=dict(type="integer"),
                recovery_after_step=dict(type="integer"),
                evidence_steps=dict(type="array", items=dict(type="integer")),
                causal_evidence_refs=dict(
                    type="array", items=dict(type="string"), minItems=1
                ),
                **{
                    k: dict(type="string")
                    for k in (
                        "cause",
                        "later_correction_check",
                        "repair_reason",
                        "recovery_reason",
                    )
                },
                confidence=dict(type="string", enum=["high", "medium"]),
                recoverable=dict(type="string", enum=["yes", "uncertain", "no"]),
            ),
        )
    if model.budget.judge_calls == 1:
        tools = [tool for tool in tools if tool["function"]["name"] != "inspect_steps"]
    summary = [
        dict(
            index=s["index"],
            code=s["code"],
            response=s["public_response"],
            result=s["result"],
            native_step=s["native_step"],
        )
        for s in trajectory["steps"]
    ]
    messages = [
        dict(role="system", content=JUDGE),
        dict(
            role="user",
            content=session.card.render()
            + "\nRecorded boundary/budget audit:\n"
            + json.dumps(audit_context(session, trajectory), ensure_ascii=False)
            + "\nNative outcome:\n"
            + json.dumps(trajectory["result"])
            + "\nRecorded trajectory:\n"
            + json.dumps(summary, ensure_ascii=False),
        ),
    ]
    if privileged:
        from .judge_privileged import (
            recorded_evidence,
            JUDGE_V2_INSTRUCTION,
            effective_judge_system,
        )

        messages[0]["content"] = effective_judge_system(JUDGE, "privileged-v2")
        native = trajectory.get("result", {}).get("native_outcome") or {}
        identity = dict(
            task=str(session.card.task),
            layout=native.get("layout"),
            eval_seed=native.get("eval_seed"),
        )
        private_evidence = recorded_evidence(session.checkpoints, trajectory, identity)
        messages.append(
            dict(
                role="user",
                content=JUDGE_V2_INSTRUCTION
                + "\n"
                + json.dumps(private_evidence, ensure_ascii=False),
            )
        )
    elif getattr(model, "judge_condition_feedback", False):
        from .judge_feedback import judge_feedback

        messages.append(
            dict(
                role="user",
                content="Private native condition feedback for Judge only. "
                "These are measured predicate results, not causal labels. Unknown is not failure. "
                "Use the complete action/image chronology to locate a supported unresolved mistake.\n"
                + json.dumps(judge_feedback(session.checkpoints), ensure_ascii=False),
            )
        )
    from .judge_visuals import overview, preserve_overview

    for label, paths in overview(
        session.checkpoints, session.root.parent / "judge-overview"
    ):
        messages.append(image_message(label, paths))
    base_end = len(messages)
    if prior_feedback:
        messages.append(
            dict(
                role="user",
                content="Completed previous attempts on this SAME source Actor follow. These are alternative continuations, not steps in the original trajectory. Use their outcomes to reassess your diagnosis/restart boundary. If a late repair consumed the remaining native budget while an earlier dropped object remained unresolved, consider an earlier unresolved error. Do not mistake a local patch for original whole-task completion. Infrastructure-only attempts are excluded.\n"
                + json.dumps(prior_feedback, ensure_ascii=False),
            )
        )
        for trial in prior_feedback:
            if trial.get("final_images"):
                messages.append(
                    image_message(
                        "Historical last saved images of previous "
                        + trial["route"]
                        + " attempt at reported native step "
                        + str(trial.get("last_recorded_native_step"))
                        + "; NOT the original restart state. They may precede the terminal event.",
                        trial["final_images"],
                    )
                )
    transport = model.conversation("judge")
    private_log_root = None
    if privileged:
        from .judge_privileged import private_transport_directory

        try:
            private_log_root = private_transport_directory(transport)
        except Exception:
            transport.close()
            raise
    diagnosis = dict(status="inconclusive", reason="Judge call budget exhausted")
    inspected = set(
        range(1, len(summary) + 1)
    )  # All boundary images supplied up front.
    started = time.monotonic()
    consecutive_errors, pending_provider_error = 0, None
    network_events = []
    try:
        for _ in range(model.budget.judge_calls):
            remaining = phase_remaining(model.budget, started)
            if remaining <= 0:
                diagnosis = dict(
                    status="inconclusive", reason="Judge time budget exhausted"
                )
                break
            if model.calls >= model.budget.total_model_calls:
                break
            try:
                reply = model.request(
                    transport,
                    preserve_overview(messages, base_end),
                    tools,
                    remaining,
                    tool_choice="required",
                )
            except Exception as exc:
                if not transient_provider_error(exc):
                    raise
                consecutive_errors += 1
                pending_provider_error = exc
                network_event(network_events, model, consecutive_errors, exc=exc)
                save_judge(
                    dict(
                        diagnosis=private_diagnosis or diagnosis,
                        messages=messages,
                        network_events=network_events,
                        audience="judge_only" if privileged else "legacy",
                    )
                )
                if consecutive_errors > 2:
                    raise
                continue
            if pending_provider_error is not None:
                network_event(network_events, model, consecutive_errors)
            consecutive_errors, pending_provider_error = 0, None
            messages.append(reply)
            if not reply.get("tool_calls"):
                messages.append(
                    dict(
                        role="user",
                        content="You are a READ-ONLY post-episode Judge, not the robot Actor. No action code is executed here. Call inspect_steps, submit_diagnosis, or inconclusive now.",
                    )
                )
                continue
            for call in reply.get("tool_calls") or []:
                try:
                    args = json.loads(call["function"]["arguments"])
                    name = call["function"]["name"]
                    if name == "submit_diagnosis":
                        if not set(args.get("evidence_steps", [])).issubset(inspected):
                            raise ValueError(
                                "evidence_steps must reference supplied recorded decisions."
                            )
                        if (
                            "repair_before_step" not in args
                            or "recovery_after_step" not in args
                        ):
                            raise ValueError(
                                "Select independent repair_before_step and recovery_after_step fields."
                            )
                        if privileged:
                            from .judge_privileged import (
                                validate_private_diagnosis,
                                public_execution_record,
                            )

                            private_diagnosis = validate_private_diagnosis(
                                args, trajectory, private_evidence
                            )
                            diagnosis = public_execution_record(
                                private_diagnosis, private_evidence
                            )
                        else:
                            validate_audit(args)
                            diagnosis = validate_diagnosis(args, trajectory)
                            diagnosis["judge_audit_version"] = 1
                        messages.append(
                            dict(
                                role="tool",
                                tool_call_id=call["id"],
                                content="Diagnosis recorded as an unverified hypothesis.",
                            )
                        )
                        return diagnosis
                    if name == "inconclusive":
                        diagnosis = dict(status="inconclusive", reason=args["reason"])
                        if privileged:
                            private_diagnosis = dict(diagnosis, audience="judge_only")
                            diagnosis = dict(
                                status="inconclusive",
                                judge_evidence_protocol="privileged-v2",
                                reason="Private Judge found insufficient evidence; see restricted Judge artifact.",
                            )
                        return diagnosis
                    if name != "inspect_steps" or not 1 <= len(args["steps"]) <= 3:
                        raise ValueError("unknown tool or invalid step list")
                    parts = []
                    for n in args["steps"]:
                        if type(n) is not int or not 1 <= n <= len(summary):
                            raise ValueError("unknown recorded decision")
                        for boundary, index in [("before", n - 1), ("after", n)]:
                            parts.append(
                                image_message(
                                    f"Step {n} {boundary}; native step {session.checkpoints[index]['native_step']}",
                                    session.checkpoints[index]["images"].values(),
                                )
                            )
                    messages.append(
                        dict(
                            role="tool",
                            tool_call_id=call["id"],
                            content=json.dumps(
                                [summary[n - 1] for n in args["steps"]],
                                ensure_ascii=False,
                            ),
                        )
                    )
                    messages.extend(parts)
                    inspected.update(args["steps"])
                except (KeyError, ValueError, TypeError) as exc:
                    messages.append(
                        dict(
                            role="tool",
                            tool_call_id=call["id"],
                            content="Invalid diagnosis/tool request: " + str(exc),
                        )
                    )
        if pending_provider_error is not None:
            raise pending_provider_error
    except Exception as exc:
        diagnosis = dict(
            status="infrastructure_error", reason=type(exc).__name__ + ": " + str(exc)
        )
    finally:
        transport.close()
        if private_log_root is not None:
            from .judge_privileged import seal_private_logs

            seal_private_logs(private_log_root)
        save_judge(
            dict(
                diagnosis=private_diagnosis or diagnosis,
                messages=messages,
                network_events=network_events,
                audience="judge_only" if privileged else "legacy",
            )
        )
    return diagnosis


def export_dataset(directory, original, branches):
    """Keep privileged/Judge records out of ordinary actor supervision by default.

    Guided continuations retain their advisory prompt and are explicitly labelled
    teacher-conditioned. Their labels must not be silently called autonomous data.
    """
    directory = Path(directory)
    samples = []
    source_issues = trajectory_infrastructure(original)
    candidates = (
        [("actor", original)]
        if not source_issues and accepted(original["result"])
        else []
    )
    candidates += [
        (b["route"], b["trajectory"])
        for b in branches
        if not source_issues
        and b.get("trajectory")
        and not trajectory_infrastructure(b["trajectory"])
        and accepted(b["trajectory"]["result"])
    ]
    for route, trajectory in candidates:
        start = trajectory["training_start_message"]
        valid_targets = {
            s["assistant_message"]
            for s in trajectory["steps"]
            if not s["result"].get("exception")
        }
        if "completion_message" in trajectory:
            valid_targets.add(trajectory["completion_message"])
        weights = [
            int(m["role"] == "assistant" and i >= start and i in valid_targets)
            for i, m in enumerate(trajectory["messages"])
        ]
        samples.append(
            dict(
                schema="repair-rollout-sft-v1",
                route=route,
                messages=trajectory["messages"],
                message_loss_weights=weights,
                teacher_conditioned=route != "actor",
                native_verified=True,
                original_failed_prefix_retained=route == "recovery",
                original_failed_prefix_supervised=False,
                validation_scope="whole_task_native_success",
                stepwise_correctness_verified=False,
                step_assistant_messages={
                    str(s["index"]): s["assistant_message"] for s in trajectory["steps"]
                },
                split_group=original.get(
                    "source_actor", str(directory.resolve() / "actor")
                ),
                source_sha256=hashlib.sha256(
                    json.dumps(trajectory, sort_keys=True, ensure_ascii=False).encode()
                ).hexdigest(),
            )
        )
        from .training_masks import annotate_sample

        samples[-1] = annotate_sample(samples[-1], trajectory)
    with (directory / "sft.jsonl").open("x") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    write_json(
        directory / "dataset-summary.json",
        dict(
            verified_samples=len(samples),
            routes=[s["route"] for s in samples],
            training_run=False,
            training_ready_samples=sum(s["training_ready"] for s in samples),
            review_required=True,
            note="Unreviewed candidates are not training-ready. message_loss_weights must be consumed by the training adapter; do not concatenate all assistant messages as positive labels",
        ),
    )
    return len(samples)


def repair_guidance(original, diagnosis, route, prior, *, include_advice=False):
    """A causal hypothesis must not silently become mechanical ground truth."""
    if diagnosis.get("judge_evidence_protocol") == "privileged-v2":
        from .judge_privileged import public_guidance

        return public_guidance(original, diagnosis, route)
    selected = (
        diagnosis.get("repair_before_step", diagnosis["error_step"])
        if route == "repair"
        else diagnosis.get("recovery_after_step", diagnosis["recover_after_step"])
    )
    step = original["steps"][selected - 1]
    value = dict(
        route=route,
        selected_step=selected,
        suspected_error_step=diagnosis["error_step"],
        boundary_reason=diagnosis.get(
            "repair_reason" if route == "repair" else "recovery_reason"
        ),
        boundary_state=diagnosis.get(
            "repair_state" if route == "repair" else "recovery_state"
        ),
        recover_after_step=diagnosis["recover_after_step"],
        evidence_steps=diagnosis["evidence_steps"],
        recorded_failed_decision=dict(
            code=step["code"],
            receipt=step["result"],
            actor_claim=step["public_response"],
            native_step=step["native_step"],
        ),
        original_native_outcome=original["result"],
        previous_trials=prior,
        judge_causal_hypothesis={
            key: diagnosis.get(key)
            for key in (
                "final_failure",
                "cause",
                "causal_chain",
                "later_correction_check",
                "counterevidence",
                "confidence",
            )
        },
        judge_planning_hypothesis={
            key: diagnosis.get(key)
            for key in (
                "candidate_comparison",
                "counterfactual_test",
                "remaining_work",
                "budget_feasibility",
                "repair_feasibility",
                "recovery_feasibility",
            )
        },
        instruction="Inspect the actual failed decision and its before/after images. Diagnose and revise from execution evidence. Complete the original whole task. The selected boundary is a hypothesis, not proof of a mechanical cause.",
    )
    if include_advice:
        value["unverified_judge_advice"] = diagnosis
    return value


def run_campaign(
    directory,
    session_factory,
    model,
    *,
    archived_actor=None,
    prior_feedback=None,
    prepared_diagnosis=None,
):
    if prepared_diagnosis is not None:
        if archived_actor is None:
            raise ValueError("prepared diagnosis requires its original Actor archive")
        if prepared_diagnosis.get("status") == "unverified_diagnosis":
            prepared_diagnosis = validate_diagnosis(
                prepared_diagnosis, archived_actor.trajectory
            )
        elif prepared_diagnosis.get("status") != "inconclusive":
            raise ValueError("unresolved prepared diagnosis")
    root = Path(directory)
    sessions = []
    branches = []
    warm = None
    result = dict(status="running", original=None, diagnosis=None, branches=branches)
    library = getattr(model, "skill_library", None)
    manifest = json.loads((root / "manifest.json").read_text()) if library else {}

    def skill_snapshot(actor_phase=False):
        if getattr(model, "skill_protocol", "legacy-v1") == "episode-start-v2":
            if library is None:
                return None
            from .skills import snapshot_skills

            return snapshot_skills(
                library,
                manifest["task"],
                eval_seed=manifest["eval_seed"],
                protocol="episode-start-v2",
            )
        if getattr(model, "campaign_skill_snapshot", None) is not None:
            return copy.deepcopy(model.campaign_skill_snapshot)
        if actor_phase and getattr(model, "actor_skill_snapshot", None) is not None:
            return copy.deepcopy(model.actor_skill_snapshot)
        if library is None:
            return None
        from .skills import snapshot_skills

        return snapshot_skills(library, manifest["task"])

    def publish(trajectory, directory):
        if (
            library is not None
            and accepted(trajectory["result"])
            and not trajectory_infrastructure(trajectory)
            and not trajectory_infrastructure(original)
        ):
            from .skills import publish_success

            publish_success(
                library,
                manifest["task"],
                directory,
                manifest,
                lineage_dirs=[getattr(actor, "source", root / "actor")]
                if directory != getattr(actor, "source", root / "actor")
                else [],
            )

    try:
        actor_snapshot = (
            skill_snapshot(actor_phase=True) if archived_actor is None else None
        )
        actor = (
            archived_actor
            if archived_actor is not None
            else session_factory(root / "actor")
        )
        sessions.append(actor)
        original = (
            actor.trajectory
            if archived_actor is not None
            else rollout(
                actor,
                model,
                "actor",
                model.budget.actor_calls,
                skill_snapshot=actor_snapshot,
            )
        )
        actor.close()  # Archived checkpoints suffice; do not hold a second native GPU process.
        result["original"] = original["result"]
        source_issues = trajectory_infrastructure(original)
        if source_issues:
            write_json(
                root / "infrastructure-quarantine.json",
                dict(
                    issues=source_issues,
                    sample_eligible=False,
                    original_artifacts_modified=False,
                ),
            )
            result["sample_eligible"] = False
        elif (
            not getattr(model, "actor_only", False)
            or getattr(model, "skill_protocol", "legacy-v1") == "episode-start-v2"
        ):
            publish(original, getattr(actor, "source", root / "actor"))
        write_json(root / "progress.json", result)
        # No Judge on successes or incomplete/infra-failed rollouts.
        if (
            not getattr(model, "actor_only", False)
            and not source_issues
            and original["result"].get("native_verified")
            and not original["result"]["native_success"]
            and original["steps"]
        ):
            diagnosis = (
                copy.deepcopy(prepared_diagnosis)
                if prepared_diagnosis is not None
                else diagnose(actor, original, model, prior_feedback=prior_feedback)
            )
            result["diagnosis"] = diagnosis
            if diagnosis["status"] == "unverified_diagnosis":
                for route in getattr(model, "routes", ("repair", "recovery")):
                    boundary = branch_start(diagnosis, route)
                    from .checkpoint import restart_unavailable

                    journal = getattr(
                        getattr(actor, "native", None), "_physical_replay", None
                    )
                    unavailable = (
                        restart_unavailable(actor.checkpoints[boundary], journal)
                        if journal is not None
                        else None
                    )
                    if unavailable:
                        branches.append(
                            dict(
                                route=route,
                                attempt=0,
                                boundary=boundary,
                                status="skipped_unavailable_boundary",
                                reason=unavailable,
                                result=dict(
                                    native_success=None,
                                    native_verified=False,
                                    restore_verified=False,
                                    attempted=False,
                                ),
                            )
                        )
                        write_json(root / "progress.json", result)
                        continue
                    end = original["checkpoint_message_ends"][boundary]
                    prefix = original["messages"][:end]
                    prior = []
                    for attempt in range(1, model.budget.attempts_per_path + 1):
                        name = f"{route}-{attempt:02d}"
                        branch = dict(route=route, attempt=attempt, boundary=boundary)
                        branches.append(branch)
                        try:
                            options = dict(parent=actor, checkpoint=boundary)
                            if (
                                route == "recovery"
                                and attempt == 1
                                and warm is not None
                            ):
                                options["prewarmed"] = warm
                            child_snapshot = skill_snapshot()
                            child = session_factory(root / name, **options)
                            sessions.append(child)
                            if (
                                route == "repair"
                                and attempt == 1
                                and getattr(model, "prewarm_factory", None)
                            ):
                                recovery_boundary = branch_start(diagnosis, "recovery")
                                if (
                                    journal is not None
                                    and restart_unavailable(
                                        actor.checkpoints[recovery_boundary], journal
                                    )
                                    is None
                                ):
                                    warm = model.prewarm_factory(root / "recovery-01")
                            guidance = json.dumps(
                                repair_guidance(
                                    original,
                                    diagnosis,
                                    route,
                                    prior,
                                    include_advice=getattr(
                                        model, "include_judge_advice", False
                                    ),
                                ),
                                ensure_ascii=False,
                            )
                            selected = (
                                diagnosis["repair_before_step"]
                                if route == "repair"
                                else diagnosis["recovery_after_step"]
                            )
                            failure_images = [
                                (
                                    f"{selected} {label}",
                                    list(actor.checkpoints[index]["images"].values()),
                                )
                                for label, index in [
                                    ("before", selected - 1),
                                    ("after", selected),
                                ]
                            ]
                            trajectory = rollout(
                                child,
                                model,
                                name,
                                model.budget.debugger_calls,
                                prefix=prefix,
                                guidance=guidance,
                                prior_trials=prior,
                                failure_images=failure_images,
                                skill_snapshot=child_snapshot,
                            )
                            branch["trajectory"] = trajectory
                            branch["result"] = trajectory["result"]
                            child.close()
                            if trajectory_infrastructure(trajectory):
                                break
                            publish(trajectory, root / name)
                            prior.append(
                                dict(
                                    result=trajectory["result"],
                                    steps=trajectory["steps"],
                                    final_images=list(
                                        child.checkpoints[-1]["images"].values()
                                    ),
                                    image_native_step=child.checkpoints[-1][
                                        "native_step"
                                    ],
                                )
                            )
                            if accepted(trajectory["result"]):
                                break
                        except (Exception, EpisodeFinished) as exc:
                            branch["result"] = dict(
                                native_success=None,
                                native_verified=False,
                                restore_verified=False,
                                infrastructure_error=type(exc).__name__
                                + ": "
                                + str(exc),
                            )
                            # The same un-restorable boundary is not a failed manipulation.
                            break
                        finally:
                            write_json(root / "progress.json", result)
        from .completion import campaign_completion

        result.update(
            campaign_completion(source_issues, result.get("diagnosis"), branches)
        )
        result.update(
            model_calls=model.calls,
            verified_samples=export_dataset(root, original, branches),
        )
    except (KeyboardInterrupt, SystemExit) as exc:
        result.update(
            status="interrupted", error=type(exc).__name__, model_calls=model.calls
        )
        raise
    except (Exception, EpisodeFinished) as exc:
        result.update(
            status="infrastructure_error",
            error=type(exc).__name__ + ": " + str(exc),
            model_calls=model.calls,
        )
        raise
    finally:
        cleanup_errors = []
        try:
            for session in reversed(sessions):
                try:
                    session.close()
                except BaseException as exc:
                    cleanup_errors.append(type(exc).__name__)
            if warm is not None:
                try:
                    warm.close()
                except BaseException as exc:
                    cleanup_errors.append(type(exc).__name__)
            if cleanup_errors:
                result.update(
                    status="infrastructure_error",
                    cleanup_unresolved=True,
                    cleanup_error_types=cleanup_errors,
                )
                raise RuntimeError("campaign resource cleanup unresolved")
        finally:
            write_json(root / "result.json", result)
    return result
