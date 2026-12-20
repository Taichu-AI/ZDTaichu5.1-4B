"""Evaluate one trained model using the recovery Actor's unassisted harness."""

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time


TEMPLATES = (
    "original",
    "no-public-format-v1",
    "original-persist-v1",
    "claude-public-v1",
    "three-field-v1",
    "three-field-v2",
    "fable-checklist-v1",
)
CONDITIONS = {
    "original": "base-original",
    "original-persist-v1": "base-original-persist-v1",
    "claude-public-v1": "base-claude-public-v1",
    "no-public-format-v1": "base-no-public-format-v1",
    "three-field-v1": "base-three-field-v1",
    "three-field-v2": "base-three-field-v2",
    "fable-checklist-v1": "base-fable-checklist-v1",
}
OUTPUTS = {
    "original": "Observation/Reasoning/python(code)",
    "original-persist-v1": "Observation/Reasoning/python(code)",
    "claude-public-v1": "Observation/Reasoning/python(code)",
    "no-public-format-v1": "python(code) or complete(summary) with optional public text",
    "three-field-v1": "python(observation,reasoning,code)/complete(observation,reasoning,summary)",
    "three-field-v2": "python(observation,reasoning,code)/complete(observation,reasoning,summary); English public fields",
    "fable-checklist-v1": "Observation/Reasoning/python(code)",
}


def actor_system_prompt(actor, api, template="original"):
    if template == "no-public-format-v1":
        from repair_rollout.prompts import ACTOR_NO_PUBLIC_FORMAT

        return ACTOR_NO_PUBLIC_FORMAT + "\n\n" + api
    if template in ("three-field-v1", "three-field-v2"):
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        from three_field import system_prompt

        return system_prompt(actor, api, template)
    prompt = actor + "\n\n" + api
    if template == "original-persist-v1":
        prompt += (
            "\n\n"
            + (Path(__file__).parent / "templates/original-persist-v1.txt").read_text()
        )
    elif template == "claude-public-v1":
        prompt += (
            "\n\n"
            + (Path(__file__).parent / "templates/claude-public-v1.txt").read_text()
        )
    elif template == "fable-checklist-v1":
        prompt += (
            "\n\n"
            + (Path(__file__).parent / "templates/fable-checklist-v1.txt").read_text()
        )
    elif template != "original":
        raise ValueError("unknown Actor template: " + template)
    return prompt


def run_base(
    root, session_factory, model, *, system_prompt=None, require_public_format=True
):
    """One original Actor only; no Judge, skills, import or continuation branches."""
    from repair_rollout.contracts import write_json
    from repair_rollout.engine import rollout, image_message
    from repair_rollout.infrastructure import trajectory_infrastructure

    root = Path(root)
    session = None
    result = dict(
        mode="base",
        status="running",
        original=None,
        score_eligible=False,
        native_success=None,
        native_verified=False,
        model_calls=0,
    )
    write_json(root / "result.json", result)
    try:
        session = session_factory(root / "actor")
        options = {}
        if system_prompt is not None:
            options["prefix"] = [
                dict(role="system", content=system_prompt),
                image_message(
                    session.card.render()
                    + "\nAvailable tools:\n"
                    + json.dumps(session.kit._globals["tools"].catalog()),
                    session.checkpoints[0]["images"].values(),
                ),
            ]
        trajectory = rollout(
            session,
            model,
            "actor",
            model.budget.actor_calls,
            require_public_format=require_public_format,
            **options,
        )
        verdict = trajectory["result"]
        issues = trajectory_infrastructure(trajectory)
        eligible = (
            verdict.get("native_verified") is True
            and type(verdict.get("native_success")) is bool
            and not issues
        )
        result.update(
            original=verdict,
            score_eligible=eligible,
            native_success=verdict.get("native_success"),
            native_verified=verdict.get("native_verified", False),
            infrastructure_issues=issues,
            status="completed" if eligible else "infrastructure_error",
        )
    except (Exception, KeyboardInterrupt) as exc:
        result.update(
            status="infrastructure_error",
            infrastructure_error=type(exc).__name__ + ": " + str(exc),
        )
    finally:
        if session is not None:
            try:
                session.close()
                cleanup_path = session.root / "cleanup.json"
                if cleanup_path.exists():
                    cleanup = json.loads(cleanup_path.read_text())
                    if cleanup.get("errors"):
                        result.update(
                            status="infrastructure_error",
                            score_eligible=False,
                            cleanup_error=cleanup["errors"],
                        )
            except Exception as exc:
                result.update(
                    status="infrastructure_error",
                    score_eligible=False,
                    cleanup_error=type(exc).__name__ + ": " + str(exc),
                )
        result.update(model_calls=model.calls, finished_at=time.time())
        write_json(root / "result.json", result)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "machine-config", "model-config", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--harness-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "repair_rollout",
    )
    p.add_argument(
        "--model", required=True, help="Exact model name exposed by the model server"
    )
    p.add_argument(
        "--api-protocol",
        choices=("chat_completions", "responses"),
        default="chat_completions",
    )
    p.add_argument(
        "--actor-template",
        choices=TEMPLATES,
        default="original",
        help="original keeps the baseline prompt; claude-public-v1 appends the Claude public-text template; "
        "three-field-v1/v2 move Observation/Reasoning into required tool arguments (v2: English). "
        "no-public-format-v1 makes public text optional.",
    )
    p.add_argument("--task", required=True)
    p.add_argument("--layout", type=int, required=True)
    p.add_argument("--eval-seed", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--actor-calls", type=int, default=100)
    p.add_argument(
        "--phase-seconds",
        type=float,
        default=0,
        help="Wall-clock phase limit in seconds; 0 disables it (native/action and Actor-call budgets still apply)",
    )
    p.add_argument("--reasoning-effort", default="low")
    return p


def source_hashes(root):
    root = Path(root)
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
        if "__pycache__" not in path.parts
    }


def main():
    p = parser()
    args = p.parse_args()
    if args.out.exists():
        p.error("output already exists; choose a new episode directory")
    if args.actor_calls <= 0 or args.phase_seconds < 0:
        p.error("actor_calls must be positive and phase_seconds nonnegative")
    if args.layout < 0 or args.gpu < 0:
        p.error("layout and gpu must be nonnegative")
    harness = args.harness_root.resolve()
    if not (harness / "repair_rollout/engine.py").is_file():
        p.error("harness-root must contain the recovery Actor implementation")
    sys.path.insert(0, str(harness))
    from repair_rollout.contracts import Budget, write_json

    # Only actor/total budgets are consumed; repair-only defaults cannot be reached.
    budget = Budget(
        actor_calls=args.actor_calls,
        total_model_calls=args.actor_calls,
        phase_seconds=args.phase_seconds,
    )
    provider = json.loads(args.model_config.read_text())
    spec = importlib.util.spec_from_file_location(
        "_base_shared_configuration", harness / "run.py"
    )
    configuration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(configuration)
    cfg = configuration.configure(args)
    from repair_rollout.engine import Model
    from repair_rollout.prompts import ACTOR, api_reference
    from repair_rollout.session import Session
    from pyrualean.hosts.rpent_robodojo import Cell

    system_prompt = actor_system_prompt(ACTOR, api_reference(), args.actor_template)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "actor-system-prompt.txt").write_text(system_prompt)
    ticks = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
    write_json(
        args.out / "manifest.json",
        dict(
            mode="base",
            protocol="base-actor-evaluation-v1",
            task=args.task,
            layout=args.layout,
            eval_seed=args.eval_seed,
            gpu=args.gpu,
            model=args.model,
            api_protocol=args.api_protocol,
            reasoning_effort=args.reasoning_effort,
            actor_template=args.actor_template,
            evaluation_condition=CONDITIONS[args.actor_template],
            budget=dict(
                actor_calls=args.actor_calls,
                total_model_calls=args.actor_calls,
                phase_seconds=args.phase_seconds,
            ),
            tools="PhysicalTools/Actions/StateView",
            output=OUTPUTS[args.actor_template],
            actor_prompt_sha256=hashlib.sha256(system_prompt.encode()).hexdigest(),
            runtime_manifest_sha256=hashlib.sha256(
                (args.runtime / "source-manifest.json").read_bytes()
            ).hexdigest(),
            harness_root=str(harness),
            harness_sources=source_hashes(harness),
            base_sources=source_hashes(Path(__file__).parent),
            preflight=cfg["_preflight"],
            native_manifest_sha256=hashlib.sha256(
                Path(cfg["native_manifest"]).read_bytes()
            ).hexdigest()
            if cfg.get("native_manifest")
            else None,
            judge_enabled=False,
            debugger_enabled=False,
            skills_enabled=False,
            hostname=socket.gethostname(),
            pid=os.getpid(),
            start_ticks=ticks,
            started_at=time.time(),
            original_evaluation_results_modified=False,
        ),
    )

    def interrupted(*_):
        raise KeyboardInterrupt("base evaluation interrupted")

    signal.signal(signal.SIGTERM, interrupted)

    def transport(directory):
        if args.api_protocol == "responses":
            from responses_transport import BaseResponsesTransport

            chat = BaseResponsesTransport(
                directory, provider, args.model, args.reasoning_effort
            )
        else:
            from transport import BaseChatTransport

            chat = BaseChatTransport(directory, provider, args.model, role="actor")
        from retry import RetryingTransport

        chat = RetryingTransport(chat)
        if args.actor_template.startswith("three-field"):
            from three_field import ThreeFieldTransport

            return ThreeFieldTransport(chat)
        return chat

    model = Model(
        transport, args.model, budget, args.out / "model", args.reasoning_effort
    )
    cell = Cell("arx_x5", args.task, args.layout, cuda_device=args.gpu)
    boot = dict(
        source_root=cfg["native_source"],
        xpolicylab_root=cfg["xpolicylab_root"],
        eval_seed=args.eval_seed,
    )
    session_options = {}
    if "capture_private_snapshots" in inspect.signature(Session).parameters:
        session_options["capture_private_snapshots"] = False
    result = run_base(
        args.out,
        lambda directory: Session(directory, cell, boot, **session_options),
        model,
        system_prompt=system_prompt if args.actor_template != "original" else None,
        require_public_format=args.actor_template != "no-public-format-v1",
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("status", "native_success", "score_eligible", "model_calls")
            }
        )
    )
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
