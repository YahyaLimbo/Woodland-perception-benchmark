#!/bin/bash
# =============================================================
# YOLO Detection Inference — Host Side
# =============================================================
# Run this ON THE HOST while Gazebo runs inside Docker.
# Since Docker uses network_mode: host, ROS topics are shared.
# We force UDP transport (no shared memory) to ensure data
# flows between Docker container and host processes.
#
# Usage:
#   1. Start Gazebo in Docker:  docker exec -it gazebo_jazzy ./run_simulation2.sh
#   2. Run this on the host:    ./run_yolo_inference.sh
#
# Topics published:
#   /plant_detection/visualization  — annotated image with boxes + masks
#   /plant_detection/detections     — JSON with inference time + detections
# =============================================================

set -e

# Source ROS 2
source /opt/ros/jazzy/setup.bash

# Force FastRTPS to use UDP only (disable shared memory)
# This is required for host ↔ Docker container communication
export FASTRTPS_DEFAULT_PROFILES_FILE=/tmp/fastrtps_no_shm.xml

# Create the FastRTPS config if it doesn't exist
if [ ! -f /tmp/fastrtps_no_shm.xml ]; then
    cat > /tmp/fastrtps_no_shm.xml << 'EOF'
<?xml version="1.0" encoding="UTF-8" ?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
    <transport_descriptors>
        <transport_descriptor>
            <transport_id>udp_transport</transport_id>
            <type>UDPv4</type>
        </transport_descriptor>
    </transport_descriptors>
    <participant profile_name="participant_profile" is_default_profile="true">
        <rtps>
            <userTransports>
                <transport_id>udp_transport</transport_id>
            </userTransports>
            <useBuiltinTransports>false</useBuiltinTransports>
        </rtps>
    </participant>
</profiles>
EOF
    echo "Created FastRTPS config at /tmp/fastrtps_no_shm.xml"
fi

# Get the directory of this script
PROJECT_ROOT=$(cd "$(dirname "$0")"; pwd)

echo "============================================================="
echo "  YOLO Detection Inference (YOLOv8m)"
echo "============================================================="
echo "  Model: ${PROJECT_ROOT}/runs/detect/runs/detect/plant_detect_m_20260221_205222/weights/best.pt"
echo "  Device: auto (GPU if available)"
echo "  Subscribing to: /camera/image_raw"
echo "  Publishing to:  /plant_detection/detections"
echo "                  /plant_detection/visualization"
echo "  Transport: UDP only (no shared memory)"
echo "============================================================="
echo ""

# Run the YOLO inference node directly with Python
python3 ${PROJECT_ROOT}/scripts/inference_node.py --ros-args -p image_topic:=/camera/image_raw

