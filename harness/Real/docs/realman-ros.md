# RealMan RM65 ROS2 Setup

## Requirements

- Ubuntu 22.04
- ROS 2 Humble
- RealMan RM65 dual-arm project (`realman_dual_6D`)
- RM65 cascade library (`Dual_RM65/rm65b_cascade/lib`)

## 1. Download the ROS 2 Packages

```bash
mkdir -p ~/realman_dual_6D/ros2_ws/src
cd ~/realman_dual_6D/ros2_ws/src

git clone -b humble https://github.com/RealManRobot/ros2_rm_robot.git
```

Skip cloning if the workspace already contains the required packages.

## 2. Install Dependencies

Run the official installation scripts after reviewing their contents. Skip ROS 2 and MoveIt 2 installation if already installed.

```bash
cd ~/realman_dual_6D/ros2_ws/src/ros2_rm_robot/rm_install/scripts
sudo bash ros2_install.sh
sudo bash moveit2_install.sh

cd ../../rm_driver/lib
sudo bash lib_install.sh
```

## 3. Build the Workspace

Build the message interfaces first, then the remaining packages.

```bash
source /opt/ros/humble/setup.bash
cd ~/realman_dual_6D/ros2_ws

colcon build --packages-select rm_ros_interfaces
source install/setup.bash
colcon build
```

## 4. Configure the Runtime Environment

Run these commands in each new terminal before starting the program:

```bash
source ~/realman_dual_6D/ros2_ws/install/setup.bash
export REALMAN_CASCADE_LIB=~/realman_dual_6D/Dual_RM65/rm65b_cascade/lib
```

The cascade library is a separate project-specific dependency. Make sure it is available at the specified path.

## 5. Verify the Installation

```bash
ros2 pkg prefix rm_driver
ros2 pkg prefix rm_ros_interfaces
test -d "$REALMAN_CASCADE_LIB" && echo "Cascade library found"
```

Before connecting to hardware, verify the robot IP addresses, controller compatibility, and safe operating conditions.

## References

- [RealMan ROS 2 Humble Motion Control Demo](https://develop.realman-robotics.com/robot/demo/ros2/humblecontrolArmMove/)
- [RealMan ROS 2 Repository — Humble](https://github.com/RealManRobot/ros2_rm_robot/tree/humble)
