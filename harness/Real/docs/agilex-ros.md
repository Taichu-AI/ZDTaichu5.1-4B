# AgileX ALOHA ROS1 Setup

## Requirements

- Ubuntu 20.04
- ROS Noetic (ROS 1)
- Python 3.8
- AgileX PiPER-based ALOHA / Cobot Magic

The factory Modular ALOHA environment uses `piper_sdk==0.3.0`. ROS Noetic is end-of-life; retain a compatible legacy environment.

## Installation Scope

| Component | Policy Inference | Teleoperation | Data Collection |
|---|---|---|---|
| ROS Noetic, PiPER driver, follower-arm CAN | Required | Required | Required |
| Leader-arm CAN and leader/follower configuration | Not required | Required | Required for teleoperation demonstrations |
| Camera drivers | Required for vision-based policies | Only if visual feedback is needed | Required for image recording |
| Data recorder (factory or public) | Not required | Not required for teleoperation alone | Required |

**Teleoperation-only:** configure the leader arms and leader/follower connections. The ROS and PiPER driver installation itself is shared with policy inference.

## 1. Install ROS and Dependencies (Required for All Modes)

Skip this step if the factory system image is already installed.

Install ROS Noetic Desktop Full following the [ROS installation guide](http://wiki.ros.org/noetic/Installation/Ubuntu).

```bash
source /opt/ros/noetic/setup.bash

sudo apt update
sudo apt install -y git python3-pip python3-catkin-tools python3-rosdep \
  can-utils ethtool iproute2
```

## 2. Set Up the PiPER Driver (Required for All Modes)

### Factory ALOHA (Recommended)

Use the vendor-provided workspace and preserve its SDK version and hardware configuration.

```bash
cd ~/cobot_magic/Piper_ros_private-ros-noetic
source /opt/ros/noetic/setup.bash
source devel/setup.bash
```

If rebuilding the supplied source is required:

```bash
catkin_make
source devel/setup.bash
```

The private workspace is supplied with the robot/system image. Obtain the matching package from AgileX if it is missing.

### Public PiPER Driver (Alternative)

For a clean installation of the generic arm driver:

```bash
mkdir -p ~/aloha_ws/src
cd ~/aloha_ws/src
git clone -b noetic https://github.com/agilexrobotics/piper_ros.git

pip3 install --user python-can piper_sdk

cd ~/aloha_ws
catkin_make -DCATKIN_WHITELIST_PACKAGES="piper_msgs;piper"
source devel/setup.bash
```

Use a firmware-compatible SDK version. The public driver does not replace the factory ALOHA leader/follower launch configuration, which is needed for leader-arm teleoperation and demonstration collection.

## 3. Configure CAN Interfaces (Required for All Modes)

- **Policy inference:** configure only the follower-arm CAN interfaces and any other hardware used by the policy.
- **Teleoperation only:** additionally configure the leader-arm interfaces if separately connected, and preserve the leader/follower CAN wiring. This is also required when recording leader-arm demonstrations.

For the factory workspace:

```bash
cd ~/cobot_magic/Piper_ros_private-ros-noetic
bash find_all_can_port.sh
bash can_multi_activate.sh
ip -details link show type can
```

Retain the factory USB port assignments. If hardware has changed, update the CAN activation script with the actual USB addresses and use the configured 1 Mbps bitrate for the arm interfaces. Some releases name the script `can_muti_activate.sh`.

For the public driver, use its documented `can_activate.sh` workflow for each adapter.

## 4. Set Up Cameras (Vision / Data Collection Only)

Required for vision-based policy inference and image recording; optional for joint-only teleoperation. This is not a teleoperation-only dependency.

For the factory Dabai camera workspace:

```bash
cd ~/cobot_magic/camera_ws
source devel/setup.bash
roslaunch astra_camera multi_camera.launch
```

If rebuilding is required, run `catkin_make` in the camera workspace before sourcing it.

For a fresh installation, use the [Orbbec ROS 1 camera driver](https://github.com/orbbec/ros_astra_camera) or the camera-specific ROS 1 driver. Configure serial numbers and namespaces for the front and wrist cameras.

## 5. Install Data Tools (Data Collection Only)

Skip this section for policy inference or teleoperation without recording.

Factory ALOHA includes its own `collect_data` project; if available, no additional recorder installation is needed. Otherwise, install the optional public ROS 1 ARIO data tools:

```bash
source /opt/ros/noetic/setup.bash

sudo apt install -y libeigen3-dev libpcl-dev libopencv-dev \
  libjsoncpp-dev libboost-timer-dev ros-noetic-cv-bridge \
  ros-noetic-pcl-conversions

mkdir -p ~/aloha_data_ws/src
cd ~/aloha_data_ws/src
git clone -b master https://github.com/agilexrobotics/data_msgs.git
git clone -b master https://github.com/agilexrobotics/data_tools.git

cd ~/aloha_data_ws
catkin_make -DCATKIN_WHITELIST_PACKAGES="data_msgs"
source devel/setup.bash
catkin_make -DCATKIN_WHITELIST_PACKAGES=""
source devel/setup.bash
```

Verify the collector's ALOHA topic configuration before recording.

## 6. Configure the Runtime Environment (Required for All Modes)

Run in a new terminal before starting the factory arm program:

```bash
source /opt/ros/noetic/setup.bash
source ~/cobot_magic/Piper_ros_private-ros-noetic/devel/setup.bash
```

For the public driver, source `~/aloha_ws/devel/setup.bash` instead.

Start `roscore` in a separate terminal.

### Teleoperation / Demonstration Collection Only

On the factory system, use the documented read-only launch to monitor the leader/follower arms after checking CAN mappings and hardware safety. This launch is not required for follower-only policy inference:

```bash
roslaunch piper start_ms_piper.launch mode:=0 auto_enable:=false
```

Verify the published topics:

```bash
rostopic list
```

For teleoperation data collection, expected arm topics include `/master/joint_left`, `/master/joint_right`, `/puppet/joint_left`, and `/puppet/joint_right`.

### Policy Inference Only

Use the factory follower-arm control configuration (documented as `mode:=1`) rather than the leader/follower read-only launch. Verify that the control inputs, arm state topics, and camera topics required by the policy are available before enabling motion.

## References

- [Modular ALOHA User Manual — Software Operation](https://www.scengrobotics.com/downloads/modular-aloha/Modular-Aloha-User-Manual.pdf#page=11)
- [AgileX PiPER ROS Noetic Driver](https://github.com/agilexrobotics/piper_ros/tree/noetic)
- [AgileX Data Tools — ROS 1](https://github.com/agilexrobotics/data_tools/tree/master)
