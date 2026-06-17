#!/bin/bash
# =============================================================
# Semantic Segmentation — Isaac Sim (6-Class 3000-Image Model)
# =============================================================
# Taxonomy: ground, canopy, trunk, vegetation, sky, obstacle
# =============================================================

source /opt/ros/jazzy/setup.bash

PROJECT_ROOT="/media/yahya/SEAGATE/N1140313_FYP_files"
PYTHON_NODE="${PROJECT_ROOT}/ros2_ws/IsaacSim/scripts/semantic_node_6class.py"
# Pointing explicitly to the 3k merged model
MODEL_PATH="${PROJECT_ROOT}/models/IsaacSim/semantic_fpn_6class_3k_merged/model_final.pth"

if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    exit 1
fi

echo "============================================================="
echo "  Starting 6-Class Semantic Segmentation (3000-Image Model)"
echo "============================================================="
echo "  Model: $MODEL_PATH"
echo "  Topic: /camera_raw"
echo "============================================================="

python3 "$PYTHON_NODE" --ros-args \
    -p image_topic:="/camera_raw" \
    -p model_path:="$MODEL_PATH"
