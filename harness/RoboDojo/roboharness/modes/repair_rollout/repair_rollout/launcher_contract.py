"""CPU-only admission of the frozen native Python shim."""

import os
from pathlib import Path
import shutil
import stat


def validate_launcher(runtime, interpreter, manifest=None):
    root = Path(runtime).resolve()
    shim = root / "bin/python"
    target = root / "scripts/lean_sim_python.sh"
    if (
        not shim.is_symlink()
        or not shim.exists()
        or shim.resolve() != target.resolve()
        or not shim.resolve().is_relative_to(root)
    ):
        raise ValueError("frozen python shim must be an in-runtime launcher symlink")
    if not os.access(shim, os.X_OK):
        raise ValueError("frozen python launcher is not executable")
    for rel, expected in (manifest or {}).get("modes", {}).items():
        if stat.S_IMODE((root / rel).stat().st_mode) != int(expected, 8):
            raise ValueError("frozen dependency mode changed: " + rel)
    search = (
        str(root / "bin")
        + os.pathsep
        + str(Path(interpreter).parent)
        + os.pathsep
        + os.environ.get("PATH", "")
    )
    selected = shutil.which("python", path=search)
    if (
        selected is None
        or Path(selected).absolute() != shim.absolute()
        or Path(selected).resolve() != target.resolve()
    ):
        raise ValueError("PATH does not select the frozen python launcher")
    return dict(
        shim=str(shim),
        resolved=str(shim.resolve()),
        selected=selected,
        executable=True,
        target_mode=oct(stat.S_IMODE(target.stat().st_mode)),
    )
