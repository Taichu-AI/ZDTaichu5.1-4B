"""Run event-level post-request value reviews through DeepSeek Harness.

Reports are consumed by the Robot post-state GAE adapter. One isolated DSH
process reviews each episode, with validation, retries and explicit fallback.
"""

import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path

from examples.taichu.libero.dsh_config import _credential, _patch_config
from examples.taichu.libero.robot_value import curve_diagnostics, validate

HERE = Path(__file__).resolve().parent
PROMPT_FILE = HERE / "robot_value.md"
PLUGIN_FILE = HERE / "robot_value.mjs"
DSH_MODEL = "deepseek-flash"


def patch_config(endpoint, reasoning_effort, request_timeout, session_id=None):
    """Headless DSH with file reads plus the review submission tool."""
    base = _patch_config(endpoint, reasoning_effort, request_timeout)
    provider = next(entry for entry in base if entry.get("id") == "llm-pi-ai")[
        "config"
    ]["providers"]["local"]
    # Null omits the effort and can inherit gateway thinking.
    # Responses accepts an explicit "none" to disable it for every review call.
    provider["api"] = "openai-responses"
    provider["models"][0]["reasoningEfforts"]["off"] = "none"
    if session_id is not None:
        provider["headers"] = {"X-Session-ID": str(session_id)}
    out = []
    for entry in base:
        if entry.get("id") == "tool-fs":
            # reads only; submission is the plugin tool below, which writes with a
            # direct write instead of a staged cross-directory rename (EXDEV-safe
            # when the review runs inside a nested sandbox).
            out.append(
                {
                    "id": "tool-fs",
                    "name": "@deepseek-ai/dsh-tool-fs",
                    "config": {
                        "read": True,
                        "readImage": True,
                        "write": False,
                        "edit": False,
                        "applyPatch": False,
                    },
                }
            )
            continue
        if entry.get("insert"):
            out.append(
                {
                    "insert": [{"id": "value-evidence", "name": str(PLUGIN_FILE)}],
                }
            )
            continue
        out.append(entry)
    out.append(
        {"id": "headless-runner", "inject": ["headlessStartup", "valueEvidence"]}
    )
    return out


def _local_api_key(credential_file=None):
    """pi-ai requires a non-empty key even for the keyless local gateway.

    Try the real credential, otherwise use a placeholder for a keyless gateway.
    """
    try:
        return _credential(credential_file)
    except ValueError:
        return "not-required"


async def review_episode(
    task_dir,
    *,
    episode_id,
    n_turns,
    endpoint,
    dsh_bin,
    timeout=1800,
    request_timeout=300,
    max_reads=200,
    reasoning_effort="off",
    attempts=3,
    log_dir=None,
    credential_file=None,
    session_id=None,
    **unused,
):
    # **unused keeps a config key that the coordinator owns (pool size, node bin
    # dir, ...) from crashing a review.
    """Run one review and return the validated report (never raises on bad review)."""
    task = Path(task_dir).resolve()
    output = task / "output"
    output.mkdir(parents=True, exist_ok=True)
    log_dir = (Path(log_dir) if log_dir else task.parent).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    # dsh resolves --patch against the child cwd, so this must be absolute.
    patch = log_dir / "value.patch.json"
    patch.write_text(
        json.dumps(
            patch_config(
                endpoint,
                reasoning_effort,
                request_timeout,
                session_id=session_id or episode_id,
            )
        )
    )
    prompt = PROMPT_FILE.read_text(encoding="utf-8")
    overview = json.loads((task / "data" / "overview.json").read_text(encoding="utf-8"))
    task_text = (
        prompt
        + "\n## Episode index\n"
        + json.dumps(overview, ensure_ascii=False)
        + f"\n\nReturn exactly {n_turns} turn values, turns 1..{n_turns}. "
        + f"Episode id: {episode_id}\n"
    )

    started = time.monotonic()
    errors, report = [], None
    for attempt in range(1, attempts + 1):
        events_path = log_dir / f"value-{attempt}.ndjson"
        audit_path = log_dir / f"value-audit-{attempt}.jsonl"
        audit_path.write_text("")
        (output / "result.json").unlink(missing_ok=True)
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("DSH_")
        }
        env.update(
            DSH_HOME=str(log_dir / f"value-home-{attempt}"),
            DSH_TELEMETRY_MODE="DISABLED",
            LOCAL_API_KEY=_local_api_key(credential_file),
            VALUE_DSH_AUDIT=str(audit_path),
            VALUE_DSH_MAX_READS=str(max_reads),
            VALUE_DSH_PYTHON=sys.executable,
            NO_PROXY="*",
            no_proxy="*",
        )
        proc = None
        try:
            with (
                events_path.open("wb") as out,
                (log_dir / f"value-{attempt}.stderr").open("wb") as err,
            ):
                proc = await asyncio.create_subprocess_exec(
                    dsh_bin,
                    "--profile",
                    "headless",
                    "--patch",
                    str(patch),
                    "--permission-mode",
                    "workspace-write",
                    "--approval-policy",
                    "never",
                    "--json",
                    "-",
                    stdin=asyncio.subprocess.PIPE,
                    stdout=out,
                    stderr=err,
                    env=env,
                    cwd=str(task),
                    start_new_session=True,
                )
                retry_text = (
                    "\n\nThe previous review was rejected: "
                    + errors[-1]["error"]
                    + "\nCorrect that contract violation using the evidence. "
                    "If submit_values rejects the review, fix it and resubmit in this session."
                    if errors
                    else ""
                )
                await asyncio.wait_for(
                    proc.communicate((task_text + retry_text).encode()), timeout=timeout
                )
            if proc.returncode:
                raise RuntimeError(f"DSH exited {proc.returncode}")
            events = [
                json.loads(line)
                for line in events_path.read_text().splitlines()
                if line.startswith("{")
            ]
            finals = [event for event in events if event.get("type") == "final"]
            if (
                len(finals) != 1
                or (finals[0].get("reason") or {}).get("kind") != "completed"
            ):
                raise ValueError("DSH needs exactly one completed final event")
            audit_rows = [
                json.loads(line)
                for line in audit_path.read_text().splitlines()
                if line.strip()
            ]
            viewed = {row["image"] for row in audit_rows if "image" in row}
            if not any(row.get("loaded") for row in audit_rows):
                raise ValueError("evidence plugin never loaded")
            result_path = output / "result.json"
            if result_path.is_file():
                raw = result_path.read_text(encoding="utf-8")
                source = "tool"
            else:
                text = (finals[0].get("text") or "").strip()
                raw = (
                    text.removeprefix("```json").removeprefix("```").removesuffix("```")
                )
                source = "final_message"
            parsed = validate(json.loads(raw), episode_id, n_turns, viewed)
            report = dict(
                episode_id=episode_id,
                values=parsed["values"],
                events=parsed["events"],
                retained=parsed["retained"],
                milestones=parsed["milestones"],
                images_opened=sorted(viewed),
                result_source=source,
                zero_fallback=False,
                attempts=attempt,
                errors=errors,
                curve=curve_diagnostics(parsed["values"]),
                wall_s=time.monotonic() - started,
            )
            (log_dir / "value-report.json").write_text(
                json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            return report
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            RuntimeError,
            TimeoutError,
        ) as error:
            errors.append(
                dict(attempt=attempt, error=f"{type(error).__name__}: {error}")
            )
        finally:
            if proc is not None and proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()

    report = dict(
        episode_id=episode_id,
        values=[0.0] * n_turns,
        events=[],
        retained=[],
        milestones=[],
        images_opened=[],
        result_source=None,
        zero_fallback=True,
        attempts=attempts,
        errors=errors,
        curve=curve_diagnostics([0.0] * n_turns),
        wall_s=time.monotonic() - started,
    )
    (log_dir / "value-report.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


async def finalize_group_async(group):
    from examples.taichu.libero.value_pool import review_slots

    meta = group.non_tensor_batch
    pending = meta.pop("robot_value_pending")
    configured = next(
        (p["config"].get("pool_max_concurrent", 32) for p in pending if p), 32
    )
    sem = review_slots(configured)

    async def one(i, item):
        from examples.taichu.libero.value_pool import review_pending

        joined = time.monotonic()
        if "score_ref" in item:
            # Submitted as soon as this episode finished. Join only here, so
            # simulation slots and completed group rollout slots remain free.
            scored = await item["score_ref"]
            report, queue_s = scored["report"], scored["queue_s"]
        else:
            queued = time.time()
            async with sem:
                queue_s = time.time() - queued
                report = await review_pending(item)
        meta["robot_values"][i] = report["values"]
        meta["robot_value_fallback"][i] = int(report["zero_fallback"])
        meta["robot_value_queue_s"][i] = queue_s
        meta["robot_value_review_s"][i] = report["wall_s"]
        if "robot_value_join_wait_s" in meta:
            meta["robot_value_join_wait_s"][i] = time.monotonic() - joined
        group.meta_info["metrics"][i]["compute_score"] = queue_s + report["wall_s"]

    await asyncio.gather(*(one(i, item) for i, item in enumerate(pending) if item))
