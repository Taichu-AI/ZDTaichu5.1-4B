#!/usr/bin/env python3
"""Portable RoboHarness + RoboDojo evaluation launcher (single-machine)."""

from __future__ import annotations

from argparse import ArgumentParser
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import urllib.request

HERE = Path(__file__).resolve().parent
DEFAULT_ROBOHARNESS = HERE / "roboharness"
FULL_CASES = HERE / "manifests/robodojo-2100-seed2.json"
FULL_CASES_SHA256 = "67ff31693381cb463f7c289b5ac51a3bdbaa5789f588d4052956d668c78b2981"
SUBSET_210_JSONL = HERE / "manifests/robodojo-210-seed2.jsonl"
ACTOR_TEMPLATE = "no-public-format-v1"
MAX_WORKERS_PER_GPU = 8


def read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path: str | Path, value: object) -> None:
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def require_path(env: dict[str, str], var_name: str, *, is_dir: bool = False) -> Path:
    raw = env.get(var_name, "").strip()
    if not raw:
        raise ValueError(f"Missing required environment variable: {var_name}")
    path = Path(raw).expanduser().resolve()
    if is_dir and not path.is_dir():
        raise ValueError(f"{var_name} directory does not exist: {path}")
    if not is_dir and not path.exists():
        raise ValueError(f"{var_name} path does not exist: {path}")
    return path


def batch_status(root: Path) -> dict:
    status = read(root / "batch/status.json")
    plan_path = root / "plan.json"
    parent = read(plan_path).get("resume_from") if plan_path.is_file() else None
    if parent:
        cases = {**batch_status(Path(parent))["cases"], **status["cases"]}
        counts = dict.fromkeys(status["counts"], 0)
        for result in cases.values():
            counts[result["state"]] += 1
        valid = counts["success"] + counts["failed"]
        status.update(
            cases=cases,
            counts=counts,
            native_success_rate=counts["success"] / valid if valid else None,
        )
    return status


def resume_cases(parent: Path, plan: dict, selection: dict, eligible: list[dict]) -> tuple[list[dict], dict]:
    previous = read(parent / "plan.json")
    if previous.get("actor_template") != plan["actor_template"]:
        raise ValueError("Resume requires the original actor_template")
    for key, value in plan["settings"].items():
        if key not in ("base_url", "gpus", "workers_per_gpu") and previous["settings"].get(key) != value:
            raise ValueError(f"Resume requires the original setting {key}")
    if read(parent / "cases.metadata.json") != selection:
        raise ValueError("Resume requires the same frozen case selection")
    status = batch_status(parent)
    if status["counts"]["running"] or any(
        lane["state"] in ("running", "starting", "available") for lane in status["lanes"].values()
    ):
        raise ValueError("Finish or stop the parent batch before resuming")
    if status["cases"].keys() != {case["id"] for case in eligible}:
        raise ValueError("Resume requires the same eligible cases")
    remaining = [
        case
        for case in eligible
        if status["cases"][case["id"]]["state"] in ("queued", "infrastructure")
    ]
    if not remaining:
        raise ValueError("No queued or infrastructure cases to resume")
    remaining.sort(key=lambda case: (case["layout"], case["task"]))
    return remaining, status["counts"]


def load_selection(assets: Path, case_count: str) -> dict:
    if case_count == "210":
        rows = [
            json.loads(line)
            for line in SUBSET_210_JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cases = []
        for row in rows:
            rel = Path("Eval_Layout/RoboDojo/arx_x5/2") / row["layout_file"]
            layout_path = assets / rel
            actual = digest(layout_path)
            if actual != row["layout_sha256"]:
                raise ValueError(
                    f"Layout SHA256 mismatch for {row['id']} ({layout_path}): "
                    f"got {actual}, expected {row['layout_sha256']}. "
                    "Ensure ROBODOJO_ASSETS_PATH uses the pinned RoboDojo Assets revision "
                    "(35efbc7dedfdbeeb6e95fb749bd885d73d483e41, before 2026-12-01)."
                )
            cases.append(
                {
                    "id": f"{row['task']}-seed2-layout{row['layout']}",
                    "task": row["task"],
                    "eval_seed": int(row["seed"]),
                    "layout": int(row["layout"]),
                    "layout_asset": str(rel),
                    "layout_sha256": row["layout_sha256"],
                }
            )
        return {"name": "robodojo-seed2-210-v1", "eval_seed": 2, "cases": cases}

    if case_count != "2100":
        raise ValueError("ROBOHARNESS_CASE_COUNT must be 210 or 2100")

    manifest = FULL_CASES.read_bytes()
    if hashlib.sha256(manifest).hexdigest() != FULL_CASES_SHA256:
        raise ValueError(f"Frozen RoboHarness seed2 2100 manifest changed: {FULL_CASES}")
    selection = json.loads(manifest)
    for case in selection["cases"]:
        layout_path = assets / case["layout_asset"]
        actual = digest(layout_path)
        if actual != case["layout_sha256"]:
            raise ValueError(
                f"Layout SHA256 mismatch for {case['id']} ({layout_path}): "
                f"got {actual}, expected {case['layout_sha256']}. "
                "Ensure ROBODOJO_ASSETS_PATH uses the pinned RoboDojo Assets revision "
                "(35efbc7dedfdbeeb6e95fb749bd885d73d483e41, before 2026-12-01)."
            )
    return selection


def settings() -> dict:
    env = os.environ
    gpus = [int(value) for value in env.get("ROBOHARNESS_GPUS", "0").split(",") if value.strip()]
    workers = int(env.get("ROBOHARNESS_WORKERS_PER_GPU", "1"))
    actor_calls = int(env.get("ROBOHARNESS_ACTOR_CALLS", "200"))
    max_tokens = int(env.get("ROBOHARNESS_MAX_TOKENS", "16384"))
    temperature = float(env.get("ROBOHARNESS_TEMPERATURE", "0"))
    think = json.loads(env.get("ROBOHARNESS_THINK", "false"))
    if (
        not gpus
        or min(gpus) < 0
        or len(set(gpus)) != len(gpus)
        or min(actor_calls, max_tokens) < 1
        or not math.isfinite(temperature)
        or temperature < 0
        or type(think) is not bool
    ):
        raise ValueError("Invalid RoboHarness GPU or model settings")
    if not 1 <= workers <= MAX_WORKERS_PER_GPU:
        raise ValueError(f"ROBOHARNESS_WORKERS_PER_GPU must be between 1 and {MAX_WORKERS_PER_GPU}")
    raw_budget = env.get("TAICHU_THINKING_TOKEN_BUDGET", "32768")
    thinking_token_budget = None
    if think and raw_budget not in ("", "0"):
        if not re.fullmatch(r"[1-9][0-9]*", raw_budget):
            raise ValueError("TAICHU_THINKING_TOKEN_BUDGET must be a positive integer, 0, or empty")
        thinking_token_budget = int(raw_budget)
    return dict(
        gpus=gpus,
        workers_per_gpu=workers,
        actor_calls=actor_calls,
        max_tokens=max_tokens,
        temperature=temperature,
        enable_thinking=think,
        thinking_token_budget=thinking_token_budget,
        base_url=env.get("ROBOHARNESS_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/"),
        model=env.get("ROBOHARNESS_MODEL", "taichu"),
    )


def model_metadata(base_url: str, model: str) -> dict:
    headers = {}
    if os.environ.get("ROBOHARNESS_MODEL_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["ROBOHARNESS_MODEL_API_KEY"]
    request = urllib.request.Request(base_url.rstrip("/") + "/models", headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=15) as response:
        models = json.load(response)
    matches = [item for item in models["data"] if item["id"] == model]
    if len(matches) != 1:
        raise ValueError(f"Model {model!r} is not uniquely exposed by {base_url}")
    return matches[0]


def model_provider(config: dict) -> dict:
    provider: dict = dict(
        base_url=config["base_url"],
        sampling=dict(temperature=config["temperature"], max_tokens=config["max_tokens"]),
        chat_template_kwargs=dict(enable_thinking=config["enable_thinking"]),
    )
    if config["thinking_token_budget"] is not None:
        provider["thinking_token_budget"] = config["thinking_token_budget"]
    if os.environ.get("ROBOHARNESS_MODEL_API_KEY", "").strip():
        provider["api_key_env"] = "ROBOHARNESS_MODEL_API_KEY"
    return provider


def validate_model_transport(base: Path, provider: dict, model: str) -> dict:
    module = load_module("eval_base_transport", base / "transport.py")
    with tempfile.TemporaryDirectory(prefix="roboharness-transport-check-") as directory:
        transport = module.BaseChatTransport(directory, provider, model)
        transport.close()
    return dict(
        passed=True,
        authentication="environment" if provider.get("api_key_env") else "none",
        inference_called=False,
    )


def build_machine_config() -> dict[str, str]:
    env = os.environ
    assets = require_path(env, "ROBODOJO_ASSETS_PATH", is_dir=True)
    native_source = require_path(env, "ROBODOJO_NATIVE_SOURCE", is_dir=True)
    xpolicylab_root = (
        Path(env["ROBODOJO_XPOLICYLAB_ROOT"]).expanduser().resolve()
        if env.get("ROBODOJO_XPOLICYLAB_ROOT")
        else native_source / "XPolicyLab"
    )
    if not xpolicylab_root.is_dir():
        raise ValueError(f"XPolicyLab directory does not exist: {xpolicylab_root}")
    sam3_ckpt = require_path(env, "SAM3_CHECKPOINT_PATH")
    da3_config = require_path(env, "ROBOHARNESS_DA3_CONFIG")
    xpl_site = (
        Path(env["ROBOHARNESS_XPL_SITE"]).expanduser().resolve()
        if env.get("ROBOHARNESS_XPL_SITE")
        else xpolicylab_root
    )
    system_libs = (
        Path(env["ROBOHARNESS_SYSTEM_LIBS"]).expanduser().resolve()
        if env.get("ROBOHARNESS_SYSTEM_LIBS")
        else Path("/usr/lib/x86_64-linux-gnu")
    )
    cfg = {
        "python": sys.executable,
        "assets": str(assets),
        "sam3_checkpoint": str(sam3_ckpt),
        "native_source": str(native_source),
        "xpolicylab_root": str(xpolicylab_root),
        "xpl_site": str(xpl_site),
        "system_libs": str(system_libs),
        "da3_config": str(da3_config),
    }
    if env.get("ROBODOJO_NATIVE_MANIFEST"):
        cfg["native_manifest"] = str(Path(env["ROBODOJO_NATIVE_MANIFEST"]).expanduser().resolve())
    return cfg


def runtime_environment() -> dict[str, str]:
    env = os.environ
    sim = require_path(env, "ROBOHARNESS_SIMULATION_PYTHON")
    site = sim.parent.parent / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    if not site.is_dir():
        candidates = sorted((sim.parent.parent / "lib").glob("python*/site-packages"))
        if not candidates:
            raise ValueError(f"Cannot locate site-packages under {sim.parent.parent}")
        site = candidates[0]
    experience = (
        Path(env["ROBOHARNESS_SIMULATION_EXPERIENCE"]).expanduser().resolve()
        if env.get("ROBOHARNESS_SIMULATION_EXPERIENCE")
        else site / "isaacsim/apps/isaacsim.exp.base.python.kit"
    )
    if not experience.is_file():
        raise ValueError(f"Missing Isaac Sim experience kit: {experience}")

    sim_pythonpath_parts = [str(site)]
    if env.get("ROBOHARNESS_SIMULATION_PYTHONPATH"):
        sim_pythonpath_parts = env["ROBOHARNESS_SIMULATION_PYTHONPATH"].split(os.pathsep)
    elif env.get("ROBOHARNESS_EXTRAS_DIR"):
        extras = Path(env["ROBOHARNESS_EXTRAS_DIR"]).expanduser().resolve()
        lab = extras / "isaaclab3/source"
        modules = sorted(p for p in lab.glob("isaaclab*") if (p / p.name).is_dir())
        curobo = extras / "simulation-curobo"
        sim_pythonpath_parts = [str(p) for p in [curobo, *modules, site] if p.is_dir()]

    result = {
        "ROBOHARNESS_PYTHON": sys.executable,
        "ROBOHARNESS_SIMULATION_PYTHON": str(sim),
        "ROBOHARNESS_SIMULATION_EXPERIENCE": str(experience),
        "ROBOHARNESS_SIMULATION_PYTHONPATH": os.pathsep.join(sim_pythonpath_parts),
        "VK_ICD_FILENAMES": env.get("VK_ICD_FILENAMES", "/etc/vulkan/icd.d/nvidia_icd.json"),
        "__EGL_VENDOR_LIBRARY_FILENAMES": env.get(
            "__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
        ),
        "ROBODOJO_RUNTIME_PROTOCOL": env.get("ROBODOJO_RUNTIME_PROTOCOL", "isaacsim6-v1"),
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if env.get("ROBODOJO_PATH_REMAP"):
        result["ROBODOJO_PATH_REMAP"] = env["ROBODOJO_PATH_REMAP"]
    if env.get("ROBOHARNESS_EXTRAS_DIR"):
        extras = Path(env["ROBOHARNESS_EXTRAS_DIR"]).expanduser().resolve()
        extra_paths = [str(extras / sub) for sub in ("policy-extra", "policy-deps") if (extras / sub).is_dir()]
        if extra_paths:
            existing_pp = env.get("PYTHONPATH", "")
            result["PYTHONPATH"] = os.pathsep.join(extra_paths + ([existing_pp] if existing_pp else []))
    return result


def device_resources(gpus: list[int]) -> dict[int, dict[str, object]]:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=20,
    )
    devices: dict[int, dict[str, object]] = {}
    for line in output.splitlines():
        index, uuid, used = (field.strip() for field in line.split(","))
        if int(index) in gpus:
            devices[int(index)] = dict(uuid=uuid, used_mib=int(used))
    if set(devices) != set(gpus):
        raise ValueError(f"Requested GPUs {gpus} are outside visible devices: {sorted(devices)}")
    return devices


def resolve_da3_overrides(machine: dict[str, str]) -> dict:
    env = os.environ
    da3 = read(Path(machine["da3_config"]))
    mapping = {
        "python": "ROBOHARNESS_DA3_PYTHON",
        "source": "ROBOHARNESS_DA3_SOURCE",
        "checkpoint": "ROBOHARNESS_DA3_CHECKPOINT",
        "model_config": "ROBOHARNESS_DA3_MODEL_CONFIG",
    }
    for key, var_name in mapping.items():
        if env.get(var_name):
            da3[key] = str(Path(env[var_name]).expanduser().resolve())
    return da3


def ensure_ffmpeg_link(root: Path) -> None:
    ffmpeg_bin = os.environ.get("ROBOHARNESS_FFMPEG_BIN")
    if not ffmpeg_bin:
        import imageio_ffmpeg

        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    target = root / "runtime/bin/ffmpeg"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(Path(ffmpeg_bin).expanduser().resolve())


def build_snapshot(repo: Path, root: Path) -> None:
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".git", "tests")
    for name in ("src", "scripts", "integrations"):
        shutil.copytree(repo / name, root / "runtime" / name, ignore=ignore)
    for source, target in [("base", "base"), ("repair_rollout", "repair_rollout")]:
        shutil.copytree(repo / "modes" / source, root / target, ignore=ignore)
    binaries = root / "runtime/bin"
    binaries.mkdir(parents=True, exist_ok=True)
    (binaries / "python").symlink_to("../scripts/lean_sim_python.sh")
    ensure_ffmpeg_link(root)
    files = {
        str(path.relative_to(root / "runtime")): digest(path)
        for path in (root / "runtime").rglob("*")
        if path.is_file()
    }
    write(root / "runtime/source-manifest.json", dict(source=str(repo), files=files))
    launcher = load_module(
        "eval_launcher_contract",
        root / "repair_rollout/repair_rollout/launcher_contract.py",
    )
    launcher.validate_launcher(root / "runtime", sys.executable)


def batch_command(root: Path, config: dict, action: str) -> list[str]:
    return [
        sys.executable,
        "-B",
        str(root / "base/batch.py"),
        "--runtime",
        str(root / "runtime"),
        "--harness-root",
        str(root / "repair_rollout"),
        "--machine-config",
        str(root / "machine.json"),
        "--model-config",
        str(root / "model.json"),
        "--model",
        config["model"],
        "--api-protocol",
        "chat_completions",
        "--actor-template",
        ACTOR_TEMPLATE,
        "--cases",
        str(root / "cases.json"),
        "--gpus",
        ",".join(map(str, config["gpus"])),
        "--workers-per-gpu",
        str(config["workers_per_gpu"]),
        "--allocation-dir",
        str(root / "allocations"),
        "--serialize-gpu-startup",
        "--actor-calls",
        str(1 if action == "smoke" else config["actor_calls"]),
        "--phase-seconds",
        "0",
        "--infrastructure-retries",
        "0",
        "--infrastructure-tolerance",
        "3",
        "--out",
        str(root / "batch"),
    ]


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "check", "smoke", "launch", "status"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output.expanduser().resolve()
    if args.action == "status":
        status = batch_status(root)
        print(json.dumps({key: status[key] for key in ("counts", "native_success_rate", "lanes")}, indent=2))
        return 0

    config = settings()
    if args.action == "smoke":
        config.update(gpus=config["gpus"][:1], workers_per_gpu=1)

    repo = Path(os.environ.get("ROBOHARNESS_REPO", str(DEFAULT_ROBOHARNESS))).expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"RoboHarness directory does not exist: {repo}")
    assets = require_path(os.environ, "ROBODOJO_ASSETS_PATH", is_dir=True)
    selection = load_selection(assets, os.environ.get("ROBOHARNESS_CASE_COUNT", "210"))
    dispatch = selection["cases"]
    if args.action == "smoke":
        selection_id = os.environ.get("ROBOHARNESS_SMOKE_CASE")
        dispatch = [case for case in dispatch if case["id"] == selection_id] if selection_id else dispatch[:1]
        if not dispatch:
            raise ValueError(f"Smoke case is not found: {selection_id}")

    plan = dict(
        source=str(repo),
        selection=selection["name"],
        reference=len(selection["cases"]),
        dispatch=len(dispatch),
        settings=config,
        output=str(root),
        actor_template=ACTOR_TEMPLATE,
    )
    resume_from = os.environ.get("ROBOHARNESS_RESUME_FROM")
    if resume_from:
        if args.action == "smoke":
            raise ValueError("ROBOHARNESS_RESUME_FROM applies to launch, not smoke")
        parent = Path(resume_from).expanduser().resolve(strict=True)
        dispatch, counts = resume_cases(parent, plan, selection, selection["cases"])
        plan.update(resume_from=str(parent), dispatch=len(dispatch), prior_counts=counts)
    if args.action == "smoke":
        plan["smoke_case"] = dispatch[0]["id"]
    print(json.dumps(plan, indent=2), flush=True)
    if args.action == "plan":
        return 0

    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env = runtime_environment()
    os.environ.update(env)
    machine = build_machine_config()
    da3 = resolve_da3_overrides(machine)
    provider = model_provider(config)

    with tempfile.TemporaryDirectory(prefix="roboharness-check-") as scratch:
        da3_check_path = Path(scratch) / "da3.json"
        machine_check = dict(machine, da3_config=str(da3_check_path))
        write(da3_check_path, da3)
        infrastructure = load_module(
            "eval_infrastructure",
            repo / "modes/repair_rollout/repair_rollout/infrastructure.py",
        )
        proof = {"dependencies": infrastructure.preflight_config(machine_check)}
    proof["model_transport"] = validate_model_transport(
        repo / "modes/base", provider, config["model"]
    )
    metadata = model_metadata(config["base_url"], config["model"])
    devices = device_resources(config["gpus"])
    print(f"Preflight passed. Model: {metadata.get('id')}", flush=True)
    if args.action == "check":
        return 0

    locks = []
    for device in sorted(devices.values(), key=lambda item: str(item["uuid"])):
        lock_path = Path(tempfile.gettempdir()) / f"roboharness-{os.getuid()}-{device['uuid']}.lock"
        lock = lock_path.open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)

    root.mkdir(parents=True, exist_ok=False)
    build_snapshot(repo, root)

    local_root = Path(tempfile.mkdtemp(prefix="roboharness-run-"))
    native_local_root = local_root / "native"
    native_local_root.mkdir(mode=0o700)
    machine["native_local_root"] = str(native_local_root)
    machine["gpu_permit_dir"] = str(local_root / "gpu-permits")
    machine["startup_permit_dir"] = str(local_root / "startup-permits")
    machine["da3_config"] = str(root / "da3.json")
    write(root / "da3.json", da3)
    write(root / "machine.json", machine)
    write(root / "model.json", provider)
    write(root / "cases.metadata.json", selection)
    write(
        root / "cases.json",
        [{key: case[key] for key in ("task", "layout", "eval_seed")} for case in dispatch],
    )
    allocations = root / "allocations"
    allocations.mkdir()
    for gpu, device in devices.items():
        write(
            allocations / f"gpu{gpu}.json",
            dict(
                schema="shared-native-allocation-v1",
                admitted=True,
                host=socket.gethostname(),
                physical_gpu=gpu,
                gpu_uuid=device["uuid"],
                native_capacity=max(4, config["workers_per_gpu"]),
                allocation_id=str(root),
            ),
        )
    env.update(
        {
            name: str(local_root / folder)
            for name, folder in {
                "TMPDIR": "tmp",
                "XDG_CACHE_HOME": "cache",
                "CUDA_CACHE_PATH": "cuda-cache",
                "WARP_CACHE_PATH": "warp",
                "ROBOHARNESS_NATIVE_KIT_ROOT": "kit",
                "ROBOHARNESS_NATIVE_RESOURCE_ROOT": "resources",
                "ROBOHARNESS_NATIVE_START_QUEUE_ROOT": "start-queue",
            }.items()
        }
    )
    for name in ("TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "WARP_CACHE_PATH"):
        Path(env[name]).mkdir()
    env.update(
        ROBOHARNESS_PHYSICAL_MAX_NATIVE_PER_GPU=str(config["workers_per_gpu"]),
        ROBOHARNESS_NATIVE_MAX_STARTING_PER_HOST=str(min(4, len(devices))),
        ROBOHARNESS_NATIVE_START_WAIT_S="0",
    )
    command = batch_command(root, config, args.action)
    plan.update(execution_host=socket.gethostname(), devices=devices, model_metadata=metadata, preflight=proof, command=command)
    write(root / "plan.json", plan)
    for lock in locks:
        os.set_inheritable(lock.fileno(), True)
    os.execvpe(command[0], command, {**os.environ, **env})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"RoboHarness: {error}", file=sys.stderr)
        raise SystemExit(2)
