# Pika ROS2 Software Setup

## Requirements

- Ubuntu 22.04
- ROS 2 Humble

## 1. Install ROS 2 Humble

Skip this step if ROS 2 Humble is already installed.

```bash
cd ~
wget http://fishros.com/install -O fishros
# Verify the script before running it.
. fishros
```

## 2. Clone the Repositories

```bash
cd ~
git clone https://github.com/agilexrobotics/pika_ros.git
cd pika_ros
git checkout ros2
git submodule update --init --recursive

cd ~/pika_ros/src/PikaAnyArm/agx_arm
git clone https://github.com/agilexrobotics/agx_arm_ros.git
cd agx_arm_ros/src/agx_arm_description
git clone -b flattened https://github.com/agilexrobotics/agx_arm_urdf.git
```

## 3. Install Dependencies

System dependencies:

```bash
sudo apt update
sudo apt install -y libjsoncpp-dev libpcap-dev python3-pcl \
  build-essential zlib1g-dev libx11-dev libusb-1.0-0-dev \
  freeglut3-dev liblapacke-dev libopenblas-dev libatlas-base-dev \
  cmake git libssl-dev pkg-config libgtk-3-dev libglfw3-dev \
  libgl1-mesa-dev libglu1-mesa-dev g++ python3-pip libopenvr-dev \
  ros-humble-diagnostic-updater cutecom

sudo add-apt-repository ppa:ubuntu-toolchain-r/test -y
sudo apt update
sudo apt install -y gcc-13 g++-13 libstdc++6 libcurl4-openssl-dev
```

Python SDK and dependencies:

```bash
cd ~
git clone https://github.com/agilexrobotics/pyAgxArm.git
cd pyAgxArm
pip3 install .
pip3 install "opencv-python<5" "numpy<2"
```

- `pyAgxArm`: Python SDK for robotic arms and grippers.
- `PikaAnyArm`: ROS 2 teleoperation package included as a submodule.

## 4. Configure USB Rules

```bash
cd ~/pika_ros
sudo cp scripts/81-vive.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger
```

Reconnect the wireless receiver if it is already plugged in.

## 5. Install the RealSense SDK

Extract both archives into the home directory, outside the ROS workspace.

```bash
cd ~
unzip ~/pika_ros/source/librealsense-2.55.1.zip
unzip ~/pika_ros/source/curl-7.75.0.zip
```

In `~/librealsense-2.55.1/CMake/external_libcurl.cmake`, replace the original curl path (`/home/agilex/pika_ros/source/curl-7.75.0`) with the actual absolute path on your machine, e.g. `/home/<username>/curl-7.75.0`.

Build and install:

```bash
cd ~/librealsense-2.55.1
mkdir -p build
cd build
cmake ..
sudo make install
```

Open a new terminal and verify the installation:

```bash
realsense-viewer
```

## 6. Extract Prebuilt Files

```bash
cd ~/pika_ros
unzip source/install.zip -d .
chmod -R u+rwx install/
```

> Owner-only permissions are used instead of the original guide's `chmod 777 -R install/`.

## 7. Configure the Environment

```bash
echo 'source ~/pika_ros/install/setup.bash' >> ~/.bashrc
source /opt/ros/humble/setup.bash
```

## 8. Build the Workspace

```bash
cd ~/pika_ros
colcon build
source install/setup.bash
```

Expected workspace structure:

```text
pika_ros/
├── img/
├── install/
├── README.md
├── scripts/
├── source/
├── build/
├── log/
└── src/
```

## Reference

[AgileX Pika ROS2 User Manual — Software Setup](https://agilexsupport.yuque.com/staff-hso6mo/peoot3/zozsdvvgvgha4zgd#ejutJ)
