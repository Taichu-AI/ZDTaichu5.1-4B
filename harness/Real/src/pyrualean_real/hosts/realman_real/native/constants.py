"""Robot interface constants retained from the bundled reference driver."""

ROBOT = "realMan"
ARMS = ("right",)
CAMERAS = ("hand_right",)
CAMERA_PNG = {camera: f"{camera}.png" for camera in CAMERAS}
GRIPPER_STROKE_M = 0.098
