#!/bin/bash
# =============================================================
# YOLOv8 Plant Detection — Isaac Sim
# =============================================================
# This script runs the YOLOv8-seg inference node with:
#  - Isaac Sim specific model
#  - Best Effort QoS for Isaac Sim compatibility
#  - Camera topic: /camera_raw
# =============================================================

# Source ROS 2 Jazzy
source /opt/ros/jazzy/setup.bash

# Absolute paths
PROJECT_ROOT="/media/yahya/SEAGATE/N1140313_FYP_files"
PYTHON_NODE="${PROJECT_ROOT}/ros2_ws/IsaacSim/scripts/yolo_inference_node.py"
MODEL_PATH="${PROJECT_ROOT}/models/Yolov8/Isaac SIm/weights/best.pt"

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    exit 1
fi

echo "============================================================="
echo "  Starting YOLOv8 Plant Detection — Isaac Sim"
echo "============================================================="
echo "  Node:  $PYTHON_NODE"
echo "  Model: $MODEL_PATH"
echo "  Topic: /camera_raw"
echo "  QoS:   BestEffort"
echo "============================================================="

# Execute node
python3 "$PYTHON_NODE" --ros-args \
    -p image_topic:="/camera_raw" \
    -p model_path:="$MODEL_PATH"
