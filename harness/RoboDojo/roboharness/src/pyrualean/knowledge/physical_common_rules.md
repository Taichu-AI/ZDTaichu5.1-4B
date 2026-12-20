## General rules

Control the robot through RGB images, camera calibration, robot proprioception and public tool results. Do not request or read simulator object ground truth, true depth images or other unexposed internal state. Geometry returned by RGB tools is estimated, not simulator truth.

Follow the task card and episode budgets. Native environment evaluation determines success; a model completion claim or successful tool execution is not itself task success.
