#!/bin/bash
set -e

# Source the main ROS 2 environment
source /opt/ros/jazzy/setup.bash

# Define paths
BUILD_WS="/tmp/build_ws"
SRC_DIR="/home/sim/ros2_ws/src/mini_bot_pkg"

# 1. Fix URIs in woodland.sdf
# We use the mounted source directory directly for reliability
echo "Fixing URIs in woodland.sdf..."
INSTALL_PREFIX="${BUILD_WS}/install/mini_bot_pkg/share/mini_bot_pkg"
python3 ${SRC_DIR}/modify_sdf.py --install-prefix ${INSTALL_PREFIX} --woodland-sdf ${SRC_DIR}/worlds/woodland.sdf

# 2. Source or Build the workspace
# We force a clean build of the package if it's not using symlinks
if [ ! -d "${BUILD_WS}/install/mini_bot_pkg" ]; then
    echo "Performing clean build with --symlink-install..."
    mkdir -p ${BUILD_WS}
    cd ${BUILD_WS}
    colcon build --symlink-install --paths ${SRC_DIR}
    source ${BUILD_WS}/install/local_setup.bash
else
    echo "Sourcing existing workspace at ${BUILD_WS}"
    source ${BUILD_WS}/install/local_setup.bash
fi

# 3. Export Gazebo resource paths
# Point to the worlds directory so Gazebo finds the models
export GZ_SIM_RESOURCE_PATH=${GZ_SIM_RESOURCE_PATH}:${SRC_DIR}/worlds/:${SRC_DIR}/worlds/meshes/

# Execute the launch file
echo "Launching woodland.launch.py..."
ros2 launch mini_bot_pkg woodland.launch.py
