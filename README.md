# Woodland-perception-benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20725717.svg)](https://doi.org/10.5281/zenodo.20725717)
![ROS2](https://img.shields.io/badge/ROS2-Jazzy-blue)
![Gazebo](https://img.shields.io/badge/Gazebo-Harmonic-orange)
![Isaac Sim](https://img.shields.io/badge/NVIDIA-Isaac%20Sim-76b900)
![Python](https://img.shields.io/badge/Python-3.12-yellow)

This is a high-fidelity synthetic woodland environment, built in both **Gazebo (ROS 2 Jazzy / Harmonic)** and **NVIDIA Isaac Sim**, for generating training data and benchmarking deep learning perception models (plant detection using bounding boxes and semantic segmentation) on a simulated ground robot. The project also benchmarks **sim-to-real transfer** by running models trained on real-world forest datasets directly inside the simulator.

This repository accompanies a Final Year Project (FYP) on synthetic data generation for robotic perception in natural/woodland environments.

## Demo
### Side-by-Side Comparison
![Simulation Comparison](attachments/1_to_1.png)

### Semantic segmentation Demo
![Isaac Sim Simulation](attachments/Isaac_Sim.gif)


## Overview

The project recreates a vegetated, rocky woodland terrain populated with multiple plant species (eucalyptus, pine, lavender, gorse/ulex, tree heather, shrubs) and rocks, using photorealistic assets in two parallel simulators:

- **Gazebo Harmonic** (with ROS 2 Jazzy) — for robotics integration, sensor bridging, and RViz visualization.
- **NVIDIA Isaac Sim** — for high-fidelity rendering and synthetic data generation with ROS2 Jazzy via Omniverse extension.

A simulated ground robot, equipped with an RGB camera, depth camera, IMU, and laser scan lidar, drives through the world (autonomously or teleoperate via python script) to collect labeled image data, which is used to train object detection (YOLOv8) and semantic segmentation (Detectron2) models. Trained models are then run as live ROS 2 inference nodes on the camera feed, and separately benchmarked for **sim-to-real transferability** on real forest datasets (Freiburg Forest, GOOSE, Rellis-3D).

## Key Features

- **Woodland world** with 11 plant/rock asset types, available in both Gazebo (`.sdf`/`.dae`) and Isaac Sim (`.usd`/`.usdc`) formats.
- **mini_bot platform** — differential-drive robot with camera, depth camera, IMU, and lidar, described via URDF.
- **Manual and autonomous navigation** — WASD teleop, plus `random`, `waypoint`, and `coverage` autonomous navigation modes for automated data collection.
- **Automated dataset collection** — synchronized RGB, depth, segmentation mask, and IMU logging via `data_collector.py`.
- **Two perception model families**:
  - **YOLOv8** for plant detection/instance segmentation.
  - **Detectron2 Semantic FPN** for pixel-wise semantic segmentation (12-class fine-grained species taxonomy and a 6-class coarse taxonomy for sim-to-real work).
- **Sim-to-real benchmarking** — runs semantic segmentation models trained on real-world forest datasets (Freiburg Forest, GOOSE, Rellis-3D) live inside the simulator.
- **Live ROS 2 inference nodes** publishing detection/segmentation results and visualizations as topics, consumable from inside or outside the Docker container.

## Dataset & Trained Models (Zenodo)

The benchmark dataset and trained model weights used in this project are archived on Zenodo:

**[High-fidelity Benchmark for Deep Learning Vision Algorithms](https://doi.org/10.5281/zenodo.20725717)**
DOI: `10.5281/zenodo.20725717` · Licensed under **CC BY 4.0**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20725717.svg)](https://doi.org/10.5281/zenodo.20725717)

The archive contains the trained model checkpoints and benchmark assets referenced by the inference and benchmarking scripts in this repo. Download it from Zenodo and place the extracted contents under the relevant `runs/` or `models/` paths expected by the scripts (e.g. `ros2_ws/gazebo/runs/...`) before running inference or benchmarking.

## Getting Started

### Prerequisites

- Ubuntu 24.04 (tested with ROS 2 **Jazzy** / Gazebo **Harmonic**)
- Docker (recommended for Gazebo — see [`Dockerfile`](ros2_ws/gazebo/Dockerfile))
- NVIDIA GPU + drivers (for model training/inference and for Isaac Sim)
- Python 3.12, with `ultralytics` (YOLOv8) and `detectron2` for training/inference

### Gazebo Setup (Docker)

The Gazebo workflow is containerized for reproducibility:

```bash
cd ros2_ws/gazebo

# Build and start the container (mounts this directory as a ROS 2 package)
docker compose build
docker compose up -d

# Enter the container
docker exec -it gazebo_jazzy bash
```

Inside the container, the workspace is mounted at `/home/sim/ros2_ws/src/mini_bot_pkg`.

### Isaac Sim Setup

1. Install NVIDIA Isaac Sim following the [official instructions](https://docs.isaacsim.omniverse.nvidia.com/).
2. Open the world from `worlds/IsaacSim/woodland.usd` (or the modular stages in `worlds/IsaacSim/configuration/`).
3. Use the helper scripts in `ros2_ws/IsaacSim/scripts/` from the Isaac Sim **Script Editor**, e.g.:
   ```python
   exec(open("/path/to/ros2_ws/IsaacSim/scripts/run.py").read())
   ```
   to drive the robot, set up the ROS 2 camera publisher, or run diagnostics.

## Usage

### Launch the Woodland World

From inside the Docker container:

```bash
cd /home/sim/ros2_ws/src/mini_bot_pkg
./run_simulation.sh
```

This fixes mesh resource paths, builds the `mini_bot_pkg` ROS 2 package if needed, and launches Gazebo with RViz and the ROS↔Gazebo bridge via `woodland.launch.py`.

### Collect Training Data

You can collect synchronized training datasets (RGB images, depth, and pixel-wise semantic masks) by running autonomous navigation scripts:

```bash
ros2 launch mini_bot_pkg data_collection.launch.py \
  nav_mode:=waypoint \
  output_dir:=dataset \
  capture_interval:=0.5 \
  headless:=false
```

Key arguments:

| Argument | Description | Default |
|---|---|---|
| `nav_mode` | `random`, `waypoint`, or `coverage` autonomous navigation | `waypoint` |
| `output_dir` | Directory to save captured RGB/depth/segmentation/IMU data | `dataset` |
| `capture_interval` | Seconds between captures | `0.5` |
| `rgb_only` | Skip segmentation-dependent capture | `false` |
| `headless` | Run Gazebo without GUI (faster data collection) | `false` |
| `world` | World file to load (e.g. `woodland`) | `woodland` |

### Train Models

To retrain the perception networks on your collected datasets, use the provided training pipelines under `ros2_ws/gazebo/training/`:

#### 1. YOLOv8 Instance Segmentation
```bash
# Inside your python environment
yolo segment train data=data.yaml model=yolov8m-seg.pt epochs=100 imgsz=640 batch=8 device=0
```

#### 2. Detectron2 Semantic FPN
```bash
# Train the 12-class semantic segmentor
python3 ros2_ws/gazebo/training/train_semantic.py --mode train

# Train the 6-class domain-adapted segmentor
python3 ros2_ws/gazebo/training/train_detectron2.py --mode train
```

### Run Inference

Run live inference nodes to consume simulation camera feeds and publish semantic segmented outputs.

#### On Gazebo (ROS 2)
Activate your local python environment on the host and launch:

```bash
# 6-Class Semantic Segmentor (optimized for Sim-to-Real)
bash ros2_ws/gazebo/run_semantic_6class_gazebo.sh

# 12-Class Semantic Segmentor
bash ros2_ws/gazebo/run_semantic_inference.sh

# YOLOv8 Plant Detector
bash ros2_ws/gazebo/run_yolo_inference.sh
```

#### On NVIDIA Isaac Sim
With Isaac Sim playing, run the following in your terminal:

```bash
# 6-Class Semantic Segmentor
bash ros2_ws/IsaacSim/scripts/run_semantic_6class_isaac.sh

# 12-Class Semantic Segmentor
bash ros2_ws/IsaacSim/scripts/run_semantic_inference.sh
```

### Sim-to-Real Benchmarking

To test the generalization capabilities of models trained on real forests inside the simulator, run the real2sim inference suite:

```bash
# Run Freiburg Forest model in Gazebo
./run_real2sim_inference.sh freiburg

# Run GOOSE dataset model in Gazebo
./run_real2sim_inference.sh goose

# Run Rellis-3D dataset model in Gazebo
./run_real2sim_inference.sh rellis
```

Benchmark metrics (mIoU, pixel accuracy) are recorded to the `runs/` directory automatically.

## Results

Quantitative comparisons between the Gazebo and NVIDIA Isaac Sim pipelines are saved as reports under the `benchmark/` subdirectory. 

* The models demonstrate robust **sim-to-real transfer** when trained with Domain Adaptation (CycleGAN transformation) combined with heavy visual augmentations, reducing the reality gap substantially.
* Detailed charts and mIoU ablation metrics are generated via:
  ```bash
  python3 scripts/compute_benchmark_metrics.pdey
  ```

## Citation

If you use **Woodland-Sim** or the benchmark datasets in your research, please cite the project as follows:

```bibtex
@software{woodland-perception-benchmark 2026,
  author       = {Yahya},
  title        = {Woodland-Sim: A Synthetic Woodland Environment for Robotic Perception Benchmarking},
  month        = jun,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.20725717},
  url          = {https://doi.org/10.5281/zenodo.20725717}
}
```

