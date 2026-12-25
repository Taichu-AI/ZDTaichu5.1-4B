"""Rig settings for live task observation and motion."""
from ..real_robot_common.paths import CONFIG_DIR

CALIBRATION = CONFIG_DIR / "agilex.yaml"

# Fraction of PyRUA's joint speed at the native 100 Hz command rate.
ARM_SPEED_SCALE = 0.3

# Minimum number of streamed joint samples for a nonzero move (~0.4 s at 100 Hz).
MIN_MOVE_SAMPLES = 40

# Synchronized RGB-D exposures per task observation (1 or 5).
DEPTH_FRAMES = 5
