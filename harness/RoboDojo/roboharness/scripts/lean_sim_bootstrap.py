"""Run the native evaluator under its own process; no scoring or policy patches."""

import os
from pathlib import Path
import runpy
import sys
import json
import faulthandler
import signal

# Install before any SDK imports so a stuck extension startup is diagnosable.
# Signal only this generation after the matching ready receipt exists.
if os.environ.get("ROBOHARNESS_NATIVE_TRACE_FILE"):
    trace_path = Path(os.environ["ROBOHARNESS_NATIVE_TRACE_FILE"])
    _native_trace_stream = os.fdopen(
        os.open(trace_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "w"
    )
    faulthandler.enable(file=_native_trace_stream, all_threads=True)
    faulthandler.register(signal.SIGUSR2, file=_native_trace_stream, all_threads=True)
    ticks = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
    (trace_path.parent / "native-trace-ready.json").write_text(
        json.dumps(dict(pid=os.getpid(), start_ticks=ticks, process_group=os.getpgrp()))
        + "\n"
    )


if sys.argv[1] == "-u":
    sys.argv.pop(1)
script = Path(sys.argv[1]).resolve()
sys.argv = sys.argv[1:]
sys.path.insert(0, str(script.parents[2]))
gpu = int(sys.argv[sys.argv.index("--device_id") + 1])
# Kit enumerates physical Vulkan devices independently of CUDA visibility.
# Preserve physical ordinals for the simulator and explicitly select its GPU.
os.environ.pop("CUDA_VISIBLE_DEVICES", None)
os.environ["LEAN_SIM_GPU"] = str(gpu)
sys.argv.extend(["--device", f"cuda:{gpu}"])
os.environ["ROBODOJO_MAX_BASH_RETRIES"] = "0"
runpy.run_path(str(script), run_name="__main__")
