"""Native-only CPU/video resource settings; leaves policy and physics unchanged."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def isolate_kit_paths(argv, environ, *, pid, start_ticks):
    """Opt-in process-local Kit state; never clear shared SDK caches."""
    root = environ.get("ROBOHARNESS_NATIVE_KIT_ROOT")
    if not root:
        return list(argv), None
    root = Path(root)
    if not root.is_absolute():
        raise ValueError("ROBOHARNESS_NATIVE_KIT_ROOT must be absolute")
    result = list(argv)
    index = result.index("--kit_args") + 1
    flags = shlex.split(result[index])
    if any(
        flag == "--portable-root" or flag.startswith("--portable-root=")
        for flag in flags
    ):
        raise ValueError("explicit portable root conflicts with process isolation")
    directory = root / socket.gethostname() / f"{pid}-{start_ticks}"
    directory.mkdir(parents=True, exist_ok=False)
    flags += ["--portable-root", str(directory)]
    result[index] = shlex.join(flags)
    return result, str(directory)


def configure_args(argv, count):
    if not 1 <= count <= 32:
        raise ValueError("native CPU worker count must be between 1 and 32")
    result = list(argv)
    flags = (
        f"--/plugins/carb.tasking.plugin/threadCount={count} "
        f"--/plugins/omni.tbb.globalcontrol/maxThreadCount={count} "
        "--/app/hangDetector/enabled=false"
    )
    if "--kit_args" in result:
        index = result.index("--kit_args") + 1
        if index == len(result):
            raise ValueError("--kit_args requires a value")
        value = re.sub(
            r"--/plugins/(?:carb\.tasking\.plugin/threadCount|"
            r"omni\.tbb\.globalcontrol/maxThreadCount)=\d+",
            "",
            result[index],
        )
        value = re.sub(r"--/app/hangDetector/enabled=(?:true|false|0|1)", "", value)
        result[index] = value + " " + flags
    else:
        result += ["--kit_args", flags]
    return result


def image_pool_library(cache):
    """Build a caller-scoped limiter once, serialized across native launches."""
    source = ROOT / "scripts/native_tools/image_thread_limit.c"
    identity = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    cache = Path(cache) / socket.gethostname()
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / f"image-thread-limit-{identity}.so"
    with (cache / "build.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.is_file():
            compiler = shutil.which("gcc")
            if compiler is None:
                raise RuntimeError(
                    "gcc is required to build the native image worker limiter"
                )
            descriptor, name = tempfile.mkstemp(
                prefix="image-limit-", suffix=".so", dir=cache
            )
            os.close(descriptor)
            temporary = Path(name)
            try:
                subprocess.run(
                    [
                        compiler,
                        "-shared",
                        "-fPIC",
                        "-O2",
                        str(source),
                        "-o",
                        str(temporary),
                        "-ldl",
                    ],
                    check=True,
                    capture_output=True,
                    timeout=60,
                )
                os.replace(temporary, library)
            finally:
                temporary.unlink(missing_ok=True)
    return library


def configure_environment(environ, library, count):
    env = dict(environ)
    for key in (
        "PXR_WORK_THREAD_LIMIT",
        "OMP_NUM_THREADS",
        "KMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[key] = str(count)
    prior = env.get("LD_PRELOAD", "").split()
    env["LD_PRELOAD"] = " ".join(
        [str(library), *[p for p in prior if p != str(library)]]
    )
    tools = ROOT / "scripts/native_tools"
    search = os.pathsep.join(
        p for p in env.get("PATH", "").split(os.pathsep) if p != str(tools)
    )
    real = shutil.which("ffmpeg", path=search)
    if not real:
        raise RuntimeError("native ffmpeg executable unavailable")
    env["ROBOHARNESS_NATIVE_FFMPEG_REAL"] = real
    env["PATH"] = str(tools) + os.pathsep + search
    return env


def main():
    count = int(os.environ.get("ROBOHARNESS_NATIVE_WORKER_THREADS", "8"))
    argv = configure_args(sys.argv[1:], count)
    cache = os.environ.get(
        "ROBOHARNESS_NATIVE_RESOURCE_ROOT", ROOT / ".runtime/native-tools"
    )
    library = image_pool_library(cache)
    env = configure_environment(os.environ, library, count)
    start_ticks = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
    argv, kit_root = isolate_kit_paths(
        argv, env, pid=os.getpid(), start_ticks=start_ticks
    )
    receipt = dict(
        at=time.time(),
        pid=os.getpid(),
        start_ticks=start_ticks,
        process_group=os.getpgrp(),
        cpu_worker_limit=count,
        kit_worker_flags=argv[argv.index("--kit_args") + 1],
        image_pool_limiter=str(library),
        image_pool_limit=count,
        kit_ui_hang_detector=False,
        native_ffmpeg=env["ROBOHARNESS_NATIVE_FFMPEG_REAL"],
        kit_portable_root=kit_root,
        video_encoder_threads=int(env.get("ROBOHARNESS_VIDEO_THREADS", "1")),
        video_filter_threads=int(env.get("ROBOHARNESS_VIDEO_THREADS", "1")),
        physics_parameters_changed=False,
    )
    (Path.cwd().parent / "native-thread-config.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    os.execve(
        sys.executable,
        [sys.executable, str(ROOT / "scripts/lean_sim_bootstrap.py"), *argv],
        env,
    )


if __name__ == "__main__":
    main()
