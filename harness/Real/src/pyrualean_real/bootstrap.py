"""Locate the official checkout without writing into it or shadowing its package."""
import os
from pathlib import Path
import sys

REAL_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = Path(os.environ.get("PYRUALEAN_OFFICIAL_ROOT", REAL_ROOT.parent / "PyRUA-Lean")).expanduser().resolve()


def configure():
    sys.dont_write_bytecode = True
    source = OFFICIAL_ROOT / "src"
    package = source / "pyrualean"
    for filename in ("__init__.py", "play.py", "arms.py", "openai_runtime.py", "robots.py"):
        if not (package / filename).is_file():
            raise ImportError(f"Missing official PyRUA-Lean file: {package / filename}")
    existing = sys.modules.get("pyrualean")
    if existing is not None and Path(existing.__file__).resolve().parent != package:
        raise ImportError(f"pyrualean was already imported from {existing.__file__}; expected {package}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    return OFFICIAL_ROOT
