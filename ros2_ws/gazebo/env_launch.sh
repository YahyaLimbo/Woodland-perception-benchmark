cat << 'EOF' > ~/ros2_ws/env_launch.sh
#!/bin/bash

# --- 1. Force Hardware Ownership ---
# This ensures 'ubuntu' has permission to use the Arc hardware
sudo chown ubuntu:ubuntu /dev/dri/renderD128 /dev/dri/card1 2>/dev/null

# --- 2. Intel GPU & Driver Path ---
export MESA_LOADER_DRIVER_NAME=iris
export GALLIUM_DRIVER=iris
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/dri:$LD_LIBRARY_PATH

# --- 3. Gazebo Hardware Bypass (EGL) ---
# This tells Gazebo: "Don't use the VNC display for rendering, use the GPU directly"
export GZ_SIM_RENDER_ENGINE_DEVICE_INDEX=0
export GZ_RENDERING_ENGINE_GUESS=ogre

# --- 4. ROS 2 & Workspace Setup ---
source /opt/ros/jazzy/setup.bash
WORKSPACE_DIR="/home/ubuntu/ros2_ws"
cd $WORKSPACE_DIR

# Build if package isn't recognized
if [ ! -d "install/mini_bot_pkg" ]; then
    echo "Building package..."
    colcon build --symlink-install --packages-select mini_bot_pkg
fi
source install/setup.bash

# --- 5. Launch ---
echo "--- LAUNCHING WOODLAND WITH INTEL ARC (EGL) ---"
ros2 launch mini_bot_pkg woodland.launch.py extra_gz_args:="--render-engine ogre"
EOF

chmod +x ~/ros2_ws/env_launch.sh
