"""Resolve robot assets from this checkout or its installed data directory."""
import sysconfig
from pathlib import Path

RESOURCE_ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = RESOURCE_ROOT / "scripts/configs"
if not CONFIG_DIR.is_dir():
    RESOURCE_ROOT = Path(sysconfig.get_path("data")) / "share/pyrualean-real"
    CONFIG_DIR = RESOURCE_ROOT / "scripts/configs"


def config_path(value):
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    candidate = RESOURCE_ROOT / path
    workspace_candidate = RESOURCE_ROOT.parents[1] / path
    if not candidate.exists() and workspace_candidate.exists():
        return workspace_candidate
    return candidate


def load_config(path, *, robot=None):
    """Read a robot YAML mapping and reject configurations for another robot."""
    import yaml

    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot read robot config {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: robot config must be a mapping")
    if robot is not None and data.get("robot", robot) != robot:
        raise ValueError(f"{path}: expected {robot} config, got {data.get('robot')!r}")
    return data
