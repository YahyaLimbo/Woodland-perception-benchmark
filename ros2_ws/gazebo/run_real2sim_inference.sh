#!/bin/bash
# =============================================================
# Real2Sim Inference — Run real-trained models in Gazebo
# =============================================================
# Runs 6-class Semantic FPN models (Freiburg / Goose / Rellis)
# trained on real-world data, live in the Gazebo simulation.
#
# Usage:
#   ./run_real2sim_inference.sh freiburg
#   ./run_real2sim_inference.sh goose
#   ./run_real2sim_inference.sh rellis
#   ./run_real2sim_inference.sh freiburg_sam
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

# Model base directory
MODEL_BASE="${PROJECT_ROOT}/benchmark/models/real2sim"

# Select model based on argument
DATASET="${1:-freiburg}"

case "$DATASET" in
    freiburg)
        MODEL_PATH="${MODEL_BASE}/freiburg_6class_semantic_fpn/model_final.pth"
        NUM_CLASSES=6
        DESC="Freiburg Forest 6-class Semantic FPN"
        ;;
    goose)
        MODEL_PATH="${MODEL_BASE}/goose_6class_semantic_fpn/model_final.pth"
        NUM_CLASSES=6
        DESC="GOOSE 6-class Semantic FPN"
        ;;
    rellis)
        MODEL_PATH="${MODEL_BASE}/rellis_sam200_6class_semantic_fpn/model_final.pth"
        NUM_CLASSES=6
        DESC="Rellis-3D SAM 6-class Semantic FPN"
        ;;
    freiburg_sam)
        MODEL_PATH="${MODEL_BASE}/freiburg_sam_6class_semantic_fpn/model_final.pth"
        NUM_CLASSES=6
        DESC="Freiburg Forest SAM 6-class Semantic FPN"
        ;;
    freiburg_4class)
        MODEL_PATH="${MODEL_BASE}/freiburg_semantic_fpn/model_final.pth"
        NUM_CLASSES=4
        DESC="Freiburg Forest 4-class Semantic FPN"
        ;;
    goose_4class)
        MODEL_PATH="${MODEL_BASE}/goose_semantic_fpn/model_final.pth"
        NUM_CLASSES=4
        DESC="GOOSE 4-class Semantic FPN"
        ;;
    rellis_4class)
        MODEL_PATH="${MODEL_BASE}/rellis_semantic_fpn/model_final.pth"
        NUM_CLASSES=4
        DESC="Rellis-3D 4-class Semantic FPN"
        ;;
    *)
        echo "Unknown dataset: $DATASET"
        echo "Available: freiburg, goose, rellis, freiburg_sam, freiburg_4class, goose_4class, rellis_4class"
        exit 1
        ;;
esac

# Check model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    exit 1
fi

echo "============================================================="
echo "  Real2Sim Inference: $DESC"
echo "============================================================="
echo "  Model:       $MODEL_PATH"
echo "  Classes:     $NUM_CLASSES"
echo "  Device:      cuda:0"
echo "  Subscribing: /camera/image_raw"
echo "  Publishing:  /semantic_segmentation/visualization"
echo "               /semantic_segmentation/detections"
echo "  Transport:   UDP only (no shared memory)"
echo "============================================================="
echo ""

# Run the coarse semantic node with parameters
python3 ${PROJECT_ROOT}/scripts/coarse_semantic_node.py \
    --ros-args \
    -p model_path:="$MODEL_PATH" \
    -p num_classes:=$NUM_CLASSES \
    -p device:="cuda:0"
