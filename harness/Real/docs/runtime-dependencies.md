# Runtime Dependencies for Real-Robot Tasks

On-site paths for the three real robots are stored in `scripts/configs/agilex.yaml`, `scripts/configs/aubo.yaml`, and `scripts/configs/realman.yaml`, respectively. The configurations only record locations for Python, ROS, workspaces, SDKs, and model assets; this page documents software dependencies and how to prepare the environment, and does not install dependencies automatically.

## Common Python Environment

| Module | Purpose |
| --- | --- |
| `numpy`, `scipy` | Numerical computing, coordinate transformations, and trajectory processing |
| `PIL` (Pillow), `yaml` (PyYAML), `cv2` (OpenCV) | Image, configuration, and visual geometry processing |
| `httpx` | OpenAI-compatible model API and task service requests |
| `mcp`, `pydantic`, `uvicorn` | Task tool services; the project uses MCP 1.x, and Pydantic must import properly |

## Per-Robot Dependencies

| Robot | ROS and Message Packages | SDKs, Kinematics, and Model Assets |
| --- | --- | --- |
| AgileX ALOHA | ROS Noetic, `rospy`, `sensor_msgs`, with existing Piper control and camera nodes | Piper FK/IK is built in; no external PyRUA-Lean source repository is required |
| Aubo C5 | ROS 2 Humble, `rclpy`, `sensor_msgs`, `message_filters`, `data_msgs`, gripper and camera nodes | `pyaubo_sdk`, Pinocchio; calibrated URDF and its referenced mesh/package assets |
| RealMan RM65-B | ROS 2 Humble, `rclpy`, `sensor_msgs`, `std_msgs`, `message_filters`, `data_msgs`, `rm_ros_interfaces`, robot, gripper, and camera nodes | `rm65b_cascade` binary kinematics SDK |

`environment.ros_setup` and `environment.workspace_setups` point to the `setup.bash` files of the main ROS environment and compiled workspaces, which the launch scripts source in order. On-site paths carried over in the configurations must be verified on the corresponding real robot.

## Python Packages and Shared Library Search Paths

Standard Python dependencies should be installed in the environment of the selected task interpreter. To temporarily use another package directory, set `PYTHONPATH` before launching a task; additional `.so` libraries required by vendor SDKs are provided by that Python environment, the system dynamic library search path, or `LD_LIBRARY_PATH` set before launch. The launch scripts preserve these externally supplied variables.

Import directories for specific SDKs can be specified in `environment.sdk_python_dirs`: use `pyaubo_sdk` and `pinocchio` for Aubo, and `rm65b_cascade` for RealMan. Enter the parent directory from which the module can be imported; leave it as `null` when the SDK is already installed into the selected Python environment. The ABI of the SDK, Python, and related shared libraries must match. Calling the Python backend directly also loads these SDK import directories, but the ROS and shared library environment should be prepared before starting Python.

For Aubo, `urdf_path` points to the calibrated URDF file, or to a directory containing the default C5_39 model; `meshes` points to the actual `meshes` directory. The loader uses its parent directory to resolve `package://aubo_description/...` references, so a flat `description/meshes` layout is supported. The current calibrated model and meshes are located in `src/pyrualean_real/hosts/aubo_real/description/`. RealMan's `rm65b_cascade` must also be provided separately; its installation location can be specified in YAML, or inherited from the `REALMAN_CASCADE_LIB` / `RM65B_CASCADE_LIB` environment variables.

## Segmentation Service

A SAM3 HTTP service is required when using segmentation features.
