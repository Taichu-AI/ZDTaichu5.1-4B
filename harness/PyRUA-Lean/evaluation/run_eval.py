#!/usr/bin/env python3
"""Portable multi-benchmark evaluation runner for PyRUA-Lean.

Runs fixed benchmark manifests (LIBERO-PRO, RoboCasa365, RoboTwin 2.0)
locally using ``pyrualean play`` and aggregates results with
``pyrualean.evaluation.metrics``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlparse

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
MANIFEST_DIR = EVAL_DIR / "manifests"
SRC_ROOT = REPO_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pyrualean.evaluation.metrics import load_episode_result, summarize  # noqa: E402

INFRA_STATUSES = frozenset({"boot_error", "killed", "error", "planner_error"})
DEFAULT_MANIFESTS = {
    "libero-pro": MANIFEST_DIR / "libero-pro.jsonl",
    "robocasa": MANIFEST_DIR / "robocasa.jsonl",
    "robotwin": MANIFEST_DIR / "robotwin.jsonl",
    "all": MANIFEST_DIR / "all.jsonl",
}
BENCHMARK_TO_ROBOT = {
    "libero-pro": "libero",
    "libero": "libero",
    "robocasa": "robocasa",
    "robotwin": "robotwin",
}


def load_manifest(path: Path) -> list[dict[str, Any]]:
    """Load and validate a JSONL benchmark manifest."""

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        row_id = str(row["id"])
        if row_id in seen:
            raise ValueError(f"{path}:{lineno}: duplicate row id {row_id!r}")
        seen.add(row_id)
        robot = BENCHMARK_TO_ROBOT.get(str(row.get("benchmark", "")))
        if robot is None:
            raise ValueError(f"{path}:{lineno}: unsupported benchmark {row.get('benchmark')!r}")
        rows.append(row)
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    return rows


def select_smoke_rows(rows: list[dict[str, Any]], limit: int = 4) -> list[dict[str, Any]]:
    """Pick up to ``limit`` representative rows across benchmarks/suites."""

    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for row in rows:
        key = (str(row["benchmark"]), str(row["suite"]), str(row["task"]))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        selected.append(row)
        if len(selected) == limit:
            break
    return selected


def build_extra_body(
    raw_extra_body: str,
    *,
    temperature: float,
    think: str,
    thinking_token_budget: int,
) -> dict[str, Any]:
    """Merge temperature and thinking options into the OpenAI request extra body."""

    body = json.loads(raw_extra_body)
    if not isinstance(body, dict):
        raise ValueError("--openai-extra-body must be a JSON object")
    if not math.isfinite(temperature) or not 0.0 <= temperature <= 2.0:
        raise ValueError("--temperature must be a finite number between 0 and 2")
    body["temperature"] = temperature
    if think not in ("auto", "true", "false"):
        raise ValueError("--think must be auto, true, or false")
    template_kwargs = body.get("chat_template_kwargs")
    if think != "auto":
        if template_kwargs is None:
            template_kwargs = {}
        if not isinstance(template_kwargs, dict):
            raise ValueError("chat_template_kwargs in --openai-extra-body must be a JSON object")
        template_kwargs["enable_thinking"] = think == "true"
        body["chat_template_kwargs"] = template_kwargs
    if isinstance(template_kwargs, dict) and template_kwargs.get("enable_thinking") is False:
        body.pop("thinking_token_budget", None)
    elif thinking_token_budget > 0:
        body["thinking_token_budget"] = int(thinking_token_budget)
    elif thinking_token_budget < 0:
        raise ValueError("--thinking-token-budget must be non-negative")
    return body


def parse_gpus(spec: str) -> list[int]:
    """Parse a comma-separated GPU list such as ``0,1,2,3``."""

    parts = [part.strip() for part in spec.split(",") if part.strip()]
    if not parts:
        raise ValueError("--gpus must contain at least one integer GPU index")
    gpus = [int(part) for part in parts]
    if any(gpu < 0 for gpu in gpus):
        raise ValueError("--gpus indices must be non-negative")
    return gpus


def row_max_turns(
    row: dict[str, Any],
    *,
    max_turns: int,
    robocasa_composite_max_turns: int,
    smoke: bool,
) -> int:
    """Resolve the per-episode decision budget for ``row``."""

    if smoke:
        return min(max_turns, 8)
    if row.get("paper_group") == "robocasa_composite" or row.get("paper_llm_call_budget") == 100:
        return robocasa_composite_max_turns
    return max_turns


def is_valid_completed_result(result_path: Path) -> bool:
    """True when ``result_path`` has a non-infrastructure episode outcome."""

    if not result_path.is_file():
        return False
    try:
        data = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(data.get("environment_success"), bool)
        and data.get("status") not in INFRA_STATUSES
    )


def resolve_python_for_robot(args: argparse.Namespace, robot: str) -> str:
    """Select the Python interpreter configured for ``robot``."""

    override = getattr(args, f"{robot}_python", None)
    if override:
        return override
    return args.python or sys.executable


def resolve_base_url_for_robot(args: argparse.Namespace, robot: str) -> str:
    """Select the OpenAI-compatible base URL for ``robot``."""

    override = getattr(args, f"{robot}_base_url", None)
    return override or args.base_url


def build_play_command(
    row: dict[str, Any],
    *,
    python_bin: str,
    episode_dir: Path,
    cuda_device: int,
    base_url: str,
    extra_body: dict[str, Any],
    args: argparse.Namespace,
) -> list[str]:
    """Construct the ``pyrualean play`` command for one manifest row."""

    robot = BENCHMARK_TO_ROBOT[str(row["benchmark"])]
    turns = row_max_turns(
        row,
        max_turns=args.max_turns,
        robocasa_composite_max_turns=args.robocasa_composite_max_turns,
        smoke=args.smoke,
    )
    budget_s = 300 if args.smoke else args.budget_s
    cmd = [
        python_bin,
        "-m",
        "pyrualean",
        "play",
        "--robot",
        robot,
        "--arm",
        "cells",
        "--runtime",
        "openai",
        "--task",
        str(row["task"]),
        "--suite",
        str(row["suite"]),
        "--seed",
        str(row["seed"]),
        "--cuda-device",
        str(cuda_device),
        "--model",
        args.model,
        "--base-url",
        base_url,
        "--api-key-env",
        args.api_key_env,
        "--max-turns",
        str(turns),
        "--budget-s",
        str(budget_s),
        "--images",
        "on-demand",
        "--feedback",
        "pure",
        "--primitives",
        args.primitives,
        "--image-max-side",
        "0",
        "--openai-tool-choice",
        "auto",
        "--openai-temperature",
        str(args.temperature),
        "--openai-max-tokens",
        str(args.max_tokens),
        "--openai-nudges",
        str(args.nudges),
        "--openai-timeout-s",
        str(args.openai_timeout_s),
        "--openai-extra-body",
        json.dumps(extra_body, ensure_ascii=False),
        "--out",
        str(episode_dir),
    ]
    if robot in ("libero", "robotwin"):
        cmd.append("--guides")
    if robot == "libero":
        cmd += ["--libero-type", "pro"]
        sam3_ep = args.sam3_endpoint or os.environ.get("LIBERO_SAM3_ENDPOINT")
        if sam3_ep:
            cmd += ["--sam3-endpoint", sam3_ep]
    vla_ep = getattr(args, f"{robot}_vla_endpoint", None) or args.vla_endpoint
    if vla_ep and args.primitives == "full":
        cmd += ["--vla-endpoint", vla_ep]
    if args.rpent_root:
        cmd += ["--rpent-root", str(args.rpent_root)]
    return cmd


def build_subprocess_env(
    robot: str,
    *,
    base_url: str,
    args: argparse.Namespace,
) -> dict[str, str]:
    """Build the clean subprocess environment for running one episode."""

    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_ROOT)
    env["PYRUALEAN_OPENAI_TIMEOUT_S"] = str(args.openai_timeout_s)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    parsed = urlparse(base_url)
    hosts = [h for h in (parsed.hostname, "127.0.0.1", "localhost", "::1") if h]
    existing_no_proxy = env.get("NO_PROXY", "")
    merged = ",".join([*hosts, *([existing_no_proxy] if existing_no_proxy else [])])
    env["NO_PROXY"] = merged
    env["no_proxy"] = merged
    if robot in ("libero", "robocasa"):
        env.setdefault("MUJOCO_GL", "egl")
        env.setdefault("PYOPENGL_PLATFORM", "egl")
    if robot == "libero":
        env["LIBERO_TYPE"] = "pro"
    elif robot == "robocasa":
        env.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        env.setdefault("RLDX_MAX_CHUNKS", "40")
        env.setdefault("RLDX_SETTLE_PATIENCE", "999")
        env.setdefault("RLDX_ACTION_STEPS_PER_CHUNK", "8")
        env.pop("RLDX_RESET_SEED", None)
        env.pop("RLDX_ALLOW_RESET", None)
    return env


def summarize_manifest_run(rows: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    """Compute manifest-aligned coverage and per-group success rates."""

    episodes_dir = output_dir / "episodes"
    group_rows: dict[str, list[dict[str, Any]]] = {}
    all_metrics = []
    valid_metrics = []
    statuses: Counter[str] = Counter()
    missing = 0
    infra_errors = 0
    timeouts = 0

    for row in rows:
        group = str(row.get("paper_group") or row["benchmark"])
        group_rows.setdefault(group, []).append(row)
        result_file = episodes_dir / str(row["id"]) / "result.json"
        if not result_file.is_file():
            missing += 1
            continue
        data = json.loads(result_file.read_text(encoding="utf-8"))
        status = str(data.get("status", "unknown"))
        statuses[status] += 1
        metric = load_episode_result(result_file)
        all_metrics.append(metric)
        if status in INFRA_STATUSES or not isinstance(data.get("environment_success"), bool):
            infra_errors += 1
        else:
            valid_metrics.append(metric)
            if status == "timeout":
                timeouts += 1

    groups_summary: dict[str, Any] = {}
    for group, items in sorted(group_rows.items()):
        g_valid = 0
        g_success = 0
        g_infra = 0
        g_missing = 0
        for item in items:
            rf = episodes_dir / str(item["id"]) / "result.json"
            if not rf.is_file():
                g_missing += 1
                continue
            data = json.loads(rf.read_text(encoding="utf-8"))
            st = str(data.get("status", "unknown"))
            if st in INFRA_STATUSES or not isinstance(data.get("environment_success"), bool):
                g_infra += 1
            else:
                g_valid += 1
                if data["environment_success"]:
                    g_success += 1
        groups_summary[group] = {
            "manifest_total": len(items),
            "valid_outcomes": g_valid,
            "successes": g_success,
            "infra_errors": g_infra,
            "missing": g_missing,
            "sr_over_manifest": g_success / len(items) if items else None,
            "sr_over_valid": g_success / g_valid if g_valid else None,
        }

    total = len(rows)
    total_success = sum(1 for m in valid_metrics if m.environment_success)
    return {
        "total_manifest_rows": total,
        "valid_outcomes": len(valid_metrics),
        "successes": total_success,
        "infra_errors": infra_errors,
        "timeouts": timeouts,
        "missing": missing,
        "sr_over_manifest": total_success / total if total else None,
        "sr_over_valid": total_success / len(valid_metrics) if valid_metrics else None,
        "statuses": dict(statuses),
        "groups": groups_summary,
        "valid_episode_metrics": summarize(valid_metrics) if valid_metrics else None,
        "all_recorded_metrics": summarize(all_metrics) if all_metrics else None,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        choices=tuple(DEFAULT_MANIFESTS),
        default="all",
        help="Preset manifest to evaluate (default: all, 700 instances)",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Explicit JSONL manifest path")
    parser.add_argument("--model", required=True, help="Served model name for --runtime openai")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible /v1 endpoint",
    )
    parser.add_argument("--libero-base-url", default=None, help="Optional LIBERO-specific base URL")
    parser.add_argument("--robocasa-base-url", default=None, help="Optional RoboCasa-specific base URL")
    parser.add_argument("--robotwin-base-url", default=None, help="Optional RoboTwin-specific base URL")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding API key")
    parser.add_argument(
        "--primitives",
        choices=("full", "no-vla"),
        default="full",
        help="Primitive set: full (with VLA) or no-vla (simulator/SAM3 only)",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--workers", type=int, default=1, help="Parallel episode workers (default: 1)")
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU IDs assigned round-robin")
    parser.add_argument("--max-turns", type=int, default=100, help="Max code cells per episode")
    parser.add_argument(
        "--robocasa-composite-max-turns",
        type=int,
        default=200,
        help="Max code cells for RoboCasa composite tasks (default: 200)",
    )
    parser.add_argument("--budget-s", type=int, default=14400, help="Wall-clock budget per episode")
    parser.add_argument("--max-tokens", type=int, default=40960, help="Max output tokens per turn")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0..2)")
    parser.add_argument(
        "--think",
        choices=("auto", "true", "false"),
        default="auto",
        help="Set chat_template_kwargs.enable_thinking",
    )
    parser.add_argument(
        "--thinking-token-budget",
        type=int,
        default=32768,
        help="Top-level thinking_token_budget (0 omits)",
    )
    parser.add_argument("--nudges", type=int, default=2, help="Empty-reply nudges before stopping")
    parser.add_argument("--openai-timeout-s", type=float, default=3600.0, help="Per-request timeout")
    parser.add_argument("--openai-extra-body", default="{}", help="Raw JSON object merged into request")
    parser.add_argument("--vla-endpoint", default=None, help="Optional shared VLA endpoint host:port")
    parser.add_argument("--libero-vla-endpoint", default=None)
    parser.add_argument("--robocasa-vla-endpoint", default=None)
    parser.add_argument("--robotwin-vla-endpoint", default=None)
    parser.add_argument("--sam3-endpoint", default=None, help="Optional shared LIBERO SAM3 endpoint")
    parser.add_argument("--rpent-root", type=Path, default=None, help="Optional RPent checkout path")
    parser.add_argument("--python", default=None, help="Python executable with PyRUA-Lean/RPent")
    parser.add_argument("--libero-python", default=None, help="Python executable for LIBERO episodes")
    parser.add_argument("--robocasa-python", default=None, help="Python executable for RoboCasa episodes")
    parser.add_argument("--robotwin-python", default=None, help="Python executable for RoboTwin episodes")
    parser.add_argument("--plan", action="store_true", help="Print plan and exit without running")
    parser.add_argument("--smoke", action="store_true", help="Run up to 4 short episodes (300s, 8 turns)")
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Re-run rows even if a valid result.json already exists",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Recompute summary.json from an existing output directory without running episodes",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    gpus = parse_gpus(args.gpus)
    manifest_path = (args.manifest or DEFAULT_MANIFESTS[args.benchmark]).expanduser().resolve()
    rows = load_manifest(manifest_path)
    if args.smoke:
        rows = select_smoke_rows(rows)

    extra_body = build_extra_body(
        args.openai_extra_body,
        temperature=args.temperature,
        think=args.think,
        thinking_token_budget=args.thinking_token_budget,
    )

    if args.output_dir is None:
        slug = re.sub(r"[^\w.-]+", "-", args.model).strip(".-") or "model"
        stamp = time.strftime("%Y%m%d-%H%M%S")
        suffix = f"{args.benchmark}-{args.primitives}" + ("-smoke" if args.smoke else "")
        output_dir = (REPO_ROOT / "runs" / "evaluation" / f"{slug}-{stamp}-{suffix}").resolve()
    else:
        output_dir = args.output_dir.expanduser().resolve()

    if args.summarize_only:
        summary = summarize_manifest_run(rows, output_dir)
        summary_path = output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    group_counts = Counter(str(r.get("paper_group") or r["benchmark"]) for r in rows)
    plan_info = {
        "manifest": str(manifest_path),
        "rows": len(rows),
        "groups": dict(sorted(group_counts.items())),
        "output_dir": str(output_dir),
        "model": args.model,
        "base_url": args.base_url,
        "primitives": args.primitives,
        "workers": args.workers,
        "gpus": gpus,
        "smoke": args.smoke,
        "max_turns": 8 if args.smoke else args.max_turns,
        "robocasa_composite_max_turns": 8 if args.smoke else args.robocasa_composite_max_turns,
        "budget_s": 300 if args.smoke else args.budget_s,
        "max_tokens": args.max_tokens,
        "openai_extra_body": extra_body,
    }
    if args.plan:
        print(json.dumps(plan_info, indent=2, ensure_ascii=False))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run-config.json").write_text(
        json.dumps(plan_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    episodes_dir = output_dir / "episodes"
    episodes_dir.mkdir(exist_ok=True)

    pending: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        ep_dir = episodes_dir / str(row["id"])
        if not args.no_skip_existing and is_valid_completed_result(ep_dir / "result.json"):
            skipped += 1
        else:
            pending.append(row)

    print(
        f"[eval] total={len(rows)} pending={len(pending)} skipped={skipped} "
        f"workers={args.workers} gpus={gpus} output={output_dir}",
        flush=True,
    )

    def run_one(index: int, row: dict[str, Any]) -> tuple[str, int]:
        robot = BENCHMARK_TO_ROBOT[str(row["benchmark"])]
        ep_dir = episodes_dir / str(row["id"])
        cuda_device = gpus[index % len(gpus)]
        python_bin = resolve_python_for_robot(args, robot)
        base_url = resolve_base_url_for_robot(args, robot)
        cmd = build_play_command(
            row,
            python_bin=python_bin,
            episode_dir=ep_dir,
            cuda_device=cuda_device,
            base_url=base_url,
            extra_body=extra_body,
            args=args,
        )
        env = build_subprocess_env(robot, base_url=base_url, args=args)
        log_path = ep_dir / "runner.log"
        ep_dir.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        return str(row["id"]), proc.returncode

    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, idx, row): row for idx, row in enumerate(pending)}
        done = 0
        for future in as_completed(futures):
            done += 1
            row_id, code = future.result()
            if code != 0:
                failures += 1
            print(f"[eval] ({done}/{len(pending)}) {row_id} exit={code}", flush=True)

    summary = summarize_manifest_run(rows, output_dir)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[eval] Summary written to {summary_path}", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
