#!/bin/bash
# =============================================================
# Semantic Segmentation Inference — Isaac Sim (Host Side)
# =============================================================
# Run this while Isaac Sim is running with ROS 2 bridge.
#
# Uses the retrained Semantic FPN model on Isaac Sim dataset.
# Subscribes to /camera_raw (Isaac Sim camera topic).
#
# Usage:
#   1. Start Isaac Sim with ROS 2 bridge and RTF publisher
#   2. Run this: ./run_semantic_inference_isaac.sh
# =============================================================

set -e

# Source ROS 2
source /opt/ros/jazzy/setup.bash

# Get the directory of this script
PROJECT_ROOT=$(cd "$(dirname "$0")"; pwd)

echo "============================================================="
echo "  Semantic FPN Inference — Isaac Sim"
echo "============================================================="
echo "  Model: ${PROJECT_ROOT}/models/IsaacSim/semantic_fpn_v2/model_final.pth"
echo "  Device: cuda:0"
echo "  Subscribing to: /camera_raw"
echo "  Publishing to:  /semantic_segmentation/*"
echo "============================================================="
echo ""

python3 ${PROJECT_ROOT}/scripts/semantic_node_isaac.py \
    --ros-args \
    -p model_path:="${PROJECT_ROOT}/models/IsaacSim/semantic_fpn_v2/model_final.pth" \
    -p image_topic:="/camera_raw"
