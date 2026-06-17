FROM osrf/ros:jazzy-desktop

ENV DEBIAN_FRONTEND=noninteractive

# Mesa + Vulkan
RUN apt update && apt install -y \
    mesa-utils \
    vulkan-tools \
    libgl1-mesa-dri \
    libegl-mesa0 \
    libvulkan1 \
    intel-opencl-icd \
    mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*

# Add official Gazebo apt repo for Harmonic packages
RUN apt update && apt install -y wget lsb-release gnupg && \
    wget https://packages.osrfoundation.org/gazebo.gpg -O /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg && \
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" > /etc/apt/sources.list.d/gazebo-stable.list && \
    rm -rf /var/lib/apt/lists/*

# ROS Gazebo + full Gazebo Harmonic (includes rendering plugin)
RUN apt update && apt install -y \
    ros-jazzy-ros-gz \
    ros-jazzy-ros-gz-sim \
    gz-harmonic \
    && rm -rf /var/lib/apt/lists/*

# Create sim user + GPU groups
RUN groupadd -g 992 -f render && \
    useradd -m -s /bin/bash sim && \
    usermod -aG video,render sim

# Runtime dir for Mesa/Vulkan
RUN mkdir -p /tmp/runtime-sim && \
    chown sim:sim /tmp/runtime-sim && \
    chmod 700 /tmp/runtime-sim

RUN echo "/opt/ros/jazzy/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_math_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_cmake_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/rviz_ogre_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_utils_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_gui_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_sim_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_fuel_tools_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_ogre_next_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_rendering_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_msgs_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_dartsim_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_tools_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_common_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_sensors_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_transport_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/sdformat_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_plugin_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/opt/ros/jazzy/opt/gz_physics_vendor/lib" >> /etc/ld.so.conf.d/gz-libs.conf && \
    echo "/usr/lib/x86_64-linux-gnu/gz-sim-8/plugins" >> /etc/ld.so.conf.d/gz-libs.conf && \
    ldconfig

# Set Gazebo plugin paths to find both vendor and native Harmonic plugins
ENV GZ_SIM_SYSTEM_PLUGIN_PATH=/opt/ros/jazzy/opt/gz_sim_vendor/lib/gz-sim-8/plugins:/usr/lib/x86_64-linux-gnu/gz-sim-8/plugins

# Switch to the non-root user
USER sim
WORKDIR /home/sim

# Default command
CMD ["/bin/bash"]

