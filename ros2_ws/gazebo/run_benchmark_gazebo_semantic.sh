#!/bin/bash
# =============================================================
# Gazebo Semantic Segmentation Benchmark — Host Side
# =============================================================
# Run this ON THE HOST alongside run_semantic_inference.sh
# while Gazebo runs inside Docker.
#
# Usage:
#   Terminal 1 (Docker):  docker exec -it gazebo_jazzy ./run_simulation2.sh
#   Terminal 2 (Host):    ./run_semantic_inference.sh
#   Terminal 3 (Host):    ./run_benchmark_gazebo_semantic.sh --name gazebo_woodland_semantic --duration 60
# =============================================================

set -e

# Source ROS 2
source /opt/ros/jazzy/setup.bash

# Force FastRTPS to use UDP only (disable shared memory)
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
echo "  Gazebo Semantic Segmentation Benchmark (ROS 2 Node)"
echo "============================================================="
echo "  Subscribing to: /clock, /semantic_segmentation/detections"
echo "  Transport: UDP only (no shared memory)"
echo "============================================================="
echo ""

# Pass all arguments through
python3 ${PROJECT_ROOT}/scripts/benchmark_gazebo_semantic_node.py "$@"
