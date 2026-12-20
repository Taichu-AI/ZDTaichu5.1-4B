"""Native episode identities shared by difficulty sampling and success replay."""

import json
from pathlib import Path


def case_key(robot, cell):
    robot = str(robot)
    task = str(cell["task"]) if robot == "robotwin" else int(cell["task"])
    return robot, str(cell["suite"]), task, int(cell["seed"])


def episode_identity(root, config=None):
    root = Path(root)
    if config is None:
        config = json.loads((root / "episode-config.json").read_text())
    robot = config.get("robot", "libero")
    if robot == "robotwin":
        # RoboTwin resets by (suite, task name, seed), without a LIBERO start bank.
        path = root / "episode-config.json"
        return case_key(robot, config["cell"]), None, path.stat().st_mtime_ns
    path = root / "start-state.json"
    state = json.loads(path.read_text())
    if state.get("source") != "start_bank":
        raise ValueError("Not a training start-bank episode")
    return case_key(robot, state), state.get("sha256"), path.stat().st_mtime_ns
