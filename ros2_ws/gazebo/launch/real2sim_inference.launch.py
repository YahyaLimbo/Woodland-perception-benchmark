"""
Real2Sim Inference Launch File.

Launches Gazebo simulation with real-trained models for live Real2Sim
testing with optional metrics collection (dual 4/6-class evaluation).

Usage:
  ros2 launch mini_bot_pkg real2sim_inference.launch.py model_type:=freiburg_semantic
  ros2 launch mini_bot_pkg real2sim_inference.launch.py model_type:=rellis_semantic
  ros2 launch mini_bot_pkg real2sim_inference.launch.py model_type:=rellis_yolo

model_type options:
  freiburg_semantic  — Freiburg-trained Semantic FPN (4 coarse classes)
  goose_semantic     — Goose-trained Semantic FPN (4 coarse classes)
  rellis_semantic    — Rellis-3D-trained Semantic FPN (4 coarse classes)
  freiburg_yolo      — Freiburg-trained YOLOv8 detection (3 coarse classes)
  goose_yolo         — Goose-trained YOLOv8 detection (3 coarse classes)
  rellis_yolo        — Rellis-3D-trained YOLOv8 detection (3 coarse classes)
"""

import os
from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess,
                            RegisterEventHandler, TimerAction, OpaqueFunction)
from launch.event_handlers import OnProcessStart
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


# Model paths (matching benchmark/config.py MODELS dict)
launch_dir = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(launch_dir)
BENCHMARK_ROOT = os.path.join(PROJECT_ROOT, "benchmark")

MODEL_CONFIGS = {
    "freiburg_semantic": {
        "type": "semantic",
        "model_path": os.path.join(
            BENCHMARK_ROOT, "models/real2sim/freiburg_semantic_fpn/model_final.pth"),
        "node_executable": "coarse_semantic_node.py",
        "node_name": "semantic_segmentation",
    },
    "goose_semantic": {
        "type": "semantic",
        "model_path": os.path.join(
            BENCHMARK_ROOT, "models/real2sim/goose_semantic_fpn/model_final.pth"),
        "node_executable": "coarse_semantic_node.py",
        "node_name": "semantic_segmentation",
    },
    "freiburg_yolo": {
        "type": "yolo",
        "model_path": os.path.join(
            BENCHMARK_ROOT, "models/real2sim/freiburg_yolo_20260307_021527/weights/best.pt"),
        "node_executable": "coarse_inference_node.py",
        "node_name": "plant_detection",
    },
    "goose_yolo": {
        "type": "yolo",
        "model_path": os.path.join(
            BENCHMARK_ROOT, "models/real2sim/goose_yolo_20260307_022513/weights/best.pt"),
        "node_executable": "coarse_inference_node.py",
        "node_name": "plant_detection",
    },
    "rellis_semantic": {
        "type": "semantic",
        "model_path": os.path.join(
            BENCHMARK_ROOT, "models/real2sim/rellis_semantic_fpn/model_final.pth"),
        "node_executable": "coarse_semantic_node.py",
        "node_name": "semantic_segmentation",
    },
    "rellis_yolo": {
        "type": "yolo",
        "model_path": os.path.join(
            BENCHMARK_ROOT, "models/real2sim/rellis_yolo_20260311_205509/weights/best.pt"),
        "node_executable": "coarse_inference_node.py",
        "node_name": "plant_detection",
    },
    # 6-class fine-grained models (vegetation split into canopy/trunk/low_veg)
    "freiburg_6class_semantic": {
        "type": "semantic",
        "num_classes": 6,
        "model_path": os.path.join(
            BENCHMARK_ROOT, "models/real2sim/freiburg_6class_semantic_fpn/model_final.pth"),
        "node_executable": "coarse_semantic_node.py",
        "node_name": "semantic_segmentation",
    },
    "goose_6class_semantic": {
        "type": "semantic",
        "num_classes": 6,
        "model_path": os.path.join(
            BENCHMARK_ROOT, "models/real2sim/goose_6class_semantic_fpn/model_final.pth"),
        "node_executable": "coarse_semantic_node.py",
        "node_name": "semantic_segmentation",
    },
    "rellis_6class_semantic": {
        "type": "semantic",
        "num_classes": 6,
        "model_path": os.path.join(
            BENCHMARK_ROOT, "models/real2sim/rellis_6class_semantic_fpn/model_final.pth"),
        "node_executable": "coarse_semantic_node.py",
        "node_name": "semantic_segmentation",
    },
}


def launch_setup(context):
    """Resolve launch arguments and create inference + metrics nodes."""
    model_type = LaunchConfiguration('model_type').perform(context)
    device = LaunchConfiguration('device').perform(context)
    collect_metrics = LaunchConfiguration('collect_metrics').perform(context)
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context)

    if model_type not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model_type: '{model_type}'. "
            f"Options: {list(MODEL_CONFIGS.keys())}"
        )

    config = MODEL_CONFIGS[model_type]
    nodes = []

    # Inference node (delayed to ensure Gazebo camera is ready)
    num_classes = config.get("num_classes", 4)
    if config["type"] == "semantic":
        inference_node = TimerAction(
            period=8.0,
            actions=[
                Node(
                    package='mini_bot_pkg',
                    executable=config["node_executable"],
                    name=config["node_name"],
                    output='screen',
                    parameters=[{
                        'use_sim_time': use_sim_time == 'true',
                        'model_path': config["model_path"],
                        'device': device,
                        'image_topic': '/camera/image_raw',
                        'publish_visualization': True,
                        'overlay_alpha': 0.6,
                        'num_classes': num_classes,
                    }]
                )
            ]
        )
    else:  # yolo
        inference_node = TimerAction(
            period=5.0,
            actions=[
                Node(
                    package='mini_bot_pkg',
                    executable=config["node_executable"],
                    name=config["node_name"],
                    output='screen',
                    parameters=[{
                        'use_sim_time': use_sim_time == 'true',
                        'model_path': config["model_path"],
                        'confidence_threshold': 0.25,
                        'iou_threshold': 0.45,
                        'publish_visualization': True,
                        'image_topic': '/camera/image_raw',
                    }]
                )
            ]
        )
    nodes.append(inference_node)

    # Metrics collection node (optional, delayed further to ensure inference is running)
    if collect_metrics.lower() == 'true':
        metrics_node = TimerAction(
            period=12.0,
            actions=[
                Node(
                    package='mini_bot_pkg',
                    executable='real2sim_metrics_node.py',
                    name='real2sim_metrics',
                    output='screen',
                    parameters=[{
                        'use_sim_time': use_sim_time == 'true',
                        'model_name': model_type,
                        'save_dir': os.path.join(
                            BENCHMARK_ROOT, 'results', 'real2sim_live'),
                        'save_interval': 10,
                        'mode': config["type"],
                    }]
                )
            ]
        )
        nodes.append(metrics_node)

    return nodes


def generate_launch_description():
    pkg_share = get_package_share_path('mini_bot_pkg')
    world_file = os.path.join(str(pkg_share), 'worlds', 'woodland.sdf')
    urdf_file = os.path.join(str(pkg_share), 'urdf', 'robo.urdf')
    bridge_params = os.path.join(str(pkg_share), 'config', 'gz_bridge.yaml')
    rviz_config = os.path.join(str(pkg_share), 'rviz', 'urdf_config.rviz')

    with open(urdf_file, 'r') as f:
        robot_description_content = f.read()

    use_sim_time = LaunchConfiguration('use_sim_time', default='true')

    # Declare launch arguments
    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time', default_value='true',
        description='Use simulation clock if true')

    declare_model_type = DeclareLaunchArgument(
        'model_type', default_value='freiburg_semantic',
        description='Model to test: freiburg_semantic, goose_semantic, rellis_semantic, freiburg_yolo, goose_yolo, rellis_yolo')

    declare_device = DeclareLaunchArgument(
        'device', default_value='cuda:0',
        description='Inference device (cuda:0 or cpu)')

    declare_collect_metrics = DeclareLaunchArgument(
        'collect_metrics', default_value='true',
        description='Whether to run the metrics collection node')

    # Robot state publisher
    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description_content,
            'use_sim_time': use_sim_time
        }]
    )

    # Spawn robot entity
    spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', 'mini_bot',
            '-file', urdf_file,
            '-x', '2.0',
            '-y', '2.0',
            '-z', '3.0'
        ],
        output='screen'
    )

    # ROS-Gazebo bridge
    ros_gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            '--ros-args', '-p', f'config_file:={bridge_params}',
        ]
    )

    # RViz
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': use_sim_time}]
    )

    # Gazebo simulation
    gz_sim = ExecuteProcess(
        cmd=['gz', 'sim', '-r', world_file],
        output='screen'
    )

    # Delay spawn until Gazebo is running
    spawn_delay = RegisterEventHandler(
        event_handler=OnProcessStart(
            target_action=gz_sim,
            on_start=[spawn_entity],
        )
    )

    # OpaqueFunction resolves model_type at launch time and creates
    # the appropriate inference + metrics nodes
    model_nodes = OpaqueFunction(function=launch_setup)

    return LaunchDescription([
        declare_use_sim_time,
        declare_model_type,
        declare_device,
        declare_collect_metrics,
        robot_state_publisher_node,
        gz_sim,
        spawn_delay,
        ros_gz_bridge,
        rviz_node,
        model_nodes,
    ])
