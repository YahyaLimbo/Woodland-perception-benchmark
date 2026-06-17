#!/bin/bash
# =============================================================
# Semantic Segmentation Inference — Isaac Sim (12-Class)
# =============================================================
# This script runs the Detectron2 inference node with:
#  - 12-class Isaac Sim taxonomy
#  - Corrected image topic (/camera_raw)
#  - Enabled post-processing (Sky Fix + Smoothing)
#  - Best Effort QoS for Isaac Sim compatibility
# =============================================================

# Source ROS 2 Jazzy
source /opt/ros/jazzy/setup.bash

# Absolute paths to ensure it runs from anywhere
PROJECT_ROOT="/media/yahya/SEAGATE/N1140313_FYP_files"
PYTHON_NODE="${PROJECT_ROOT}/ros2_ws/IsaacSim/scripts/semantic_node_isaac.py"
MODEL_PATH="${PROJECT_ROOT}/realitygap/models/isaac_fpn_12class/model_final.pth"

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    exit 1
fi

echo "============================================================="
echo "  Starting Semantic Segmentation — Isaac Sim (12-Class)"
echo "============================================================="
echo "  Node:  $PYTHON_NODE"
echo "  Model: $MODEL_PATH"
echo "  Topic: /camera_raw"
echo "  Flags: fix_sky=True, smooth=True, QoS=BestEffort"
echo "============================================================="

# Execute node
python3 "$PYTHON_NODE" --ros-args \
    -p image_topic:="/camera_raw" \
    -p model_path:="$MODEL_PATH" \
    -p fix_sky:=True \
    -p smooth_predictions:=True
