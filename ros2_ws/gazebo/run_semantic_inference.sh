#!/bin/bash
# =============================================================
# Semantic Segmentation Inference — Host Side
# =============================================================
# Run this ON THE HOST while Gazebo runs inside Docker.
# Since Docker uses network_mode: host, ROS topics are shared.
# We force UDP transport (no shared memory) to ensure data
# flows between Docker container and host processes.
#
# Usage:
#   1. Start Gazebo in Docker:  docker exec -it gazebo_jazzy ./run_simulation.sh
#   2. Run this on the host:    ./run_semantic_inference.sh
#
# Topics published:
#   /semantic_segmentation/visualization  — colored overlay
#   /semantic_segmentation/prediction     — class ID mask (8-bit)
#   /semantic_segmentation/detections     — JSON with per-class pixel counts
# =============================================================

set -e

# Source ROS 2
source /opt/ros/jazzy/setup.bash

# Force FastRTPS to use UDP only (disable shared memory)
# This is required for host ↔ Docker container communication
export FASTRTPS_DEFAULT_PROFILES_FILE=/tmp/fastrtps_no_shm.xml

# Get the directory of this script
PROJECT_ROOT=$(cd "$(dirname "$0")"; pwd)

echo "============================================================="
echo "  Semantic Segmentation Inference (Detectron2 Semantic FPN)"
echo "============================================================="
echo "  Model: ${PROJECT_ROOT}/runs/detectron2/semantic_fpn/model_final.pth"
echo "  Device: cuda:0"
echo "  Subscribing to: /camera/image_raw"
echo "  Publishing to:  /semantic_segmentation/visualization"
echo "  Transport: UDP only (no shared memory)"
echo "============================================================="
echo ""

# Run the semantic segmentation node directly with Python
python3 ${PROJECT_ROOT}/scripts/semantic_node.py
