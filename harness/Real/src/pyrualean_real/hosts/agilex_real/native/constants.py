"""Robot interface constants retained from the bundled reference driver."""

ROBOT = "agilex_aloha"
ARMS = ("left", "right")
CAMERAS = ("hand_left", "hand_right", "head")
CAMERA_PNG = {camera: f"{camera}.png" for camera in CAMERAS}
GRIPPER_STROKE_M = 0.08
