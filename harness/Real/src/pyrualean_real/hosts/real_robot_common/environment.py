"""Resolve configured deployment paths without importing robot SDKs or ROS."""
import argparse
import os
from pathlib import Path
import sys

from .paths import config_path, load_config


def _path(value):
    if not isinstance(value, str) or not value or any(c in value for c in "\n\r\0"):
        raise ValueError("environment paths must be nonempty single-line strings")
    return str(config_path(value))


def _paths(value):
    if not isinstance(value, list):
        raise ValueError("environment path lists must be YAML lists")
    return [_path(item) for item in value]


def environment_paths(cfg):
    env = cfg.get("environment", {})
    if not isinstance(env, dict):
        raise ValueError("environment must be a mapping")
    sdk = env.get("sdk_python_dirs", {})
    if not isinstance(sdk, dict):
        raise ValueError("environment.sdk_python_dirs must be a mapping")
    sdk_paths = [_path(value) for value in sdk.values() if value is not None]
    setups = ([_path(env["ros_setup"])] if env.get("ros_setup") else [])
    setups += _paths(env.get("workspace_setups", []))
    return env, list(dict.fromkeys(sdk_paths)), setups


def apply_sdk_paths(cfg):
    """Make explicit SDK directories available to direct Python host callers.

    The task launchers load ROS setup scripts before starting Python. Shared
    libraries are supplied by the selected Python environment or system loader.
    """
    _, sdk_paths, _ = environment_paths(cfg)
    for path in reversed(sdk_paths):
        if path not in sys.path:
            sys.path.insert(0, path)


def shell_settings(cfg, robot, *, setup=True):
    """Return fixed-order lines, read as Bash array entries without eval."""
    env, sdk_paths, setups = environment_paths(cfg)
    python = os.environ.get(f"{robot.upper()}_PYTHON") or env.get("python") or sys.executable
    # A configured interpreter is a file path, not a shell command.
    python = _path(python)
    return [python, os.pathsep.join(sdk_paths),
            *(setups if setup else [])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--robot", choices=("agilex", "aubo", "realman"), required=True)
    parser.add_argument("--no-setup", action="store_true", help="show interpreter settings for --help")
    args = parser.parse_args()
    try:
        cfg = load_config(args.config, robot=args.robot)
        print("\n".join(shell_settings(cfg, args.robot, setup=not args.no_setup)))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
