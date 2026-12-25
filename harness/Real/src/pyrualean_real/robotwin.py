"""Physical motion-failure details layered over the official RoboTwin API."""
from dataclasses import asdict, dataclass

from pyrualean.robotwin import Move, RobotwinRobot as OfficialRobotwinRobot

DIAGNOSTIC_KEYS = ("error_type", "hint", "suggestion", "failed_waypoint", "total_waypoints",
                   "joint", "jump_deg", "max_jump_deg")


@dataclass(frozen=True)
class FailedMove(Move):
    error_type: str
    hint: str
    suggestion: str
    failed_waypoint: int | None = None
    total_waypoints: int | None = None
    joint: int | None = None
    jump_deg: float | None = None
    max_jump_deg: float | None = None


class RobotwinRobot(OfficialRobotwinRobot):
    SUMMARY_KEYS = OfficialRobotwinRobot.SUMMARY_KEYS + DIAGNOSTIC_KEYS

    def _move(self, arm, target, payload):
        result = super()._move(arm, target, payload)
        if not result.planned and payload.get("error_type"):
            return FailedMove(**asdict(result), error_type=payload["error_type"],
                hint=payload.get("hint", ""), suggestion=payload.get("suggestion", ""),
                **{key: payload.get(key) for key in DIAGNOSTIC_KEYS[3:]})
        return result
