"""
Plant Detection Inference Launch File.

Launches the plant detection inference node for real-time detection.
"""

import os
from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, RegisterEventHandler, TimerAction
from launch.event_handlers import OnProcessStart
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_path('mini_bot_pkg')
    world_file = os.path.join(str(pkg_share), 'worlds', 'woodland.sdf')
    urdf_file = os.path.join(str(pkg_share), 'urdf', 'robo.urdf')
    bridge_params = os.path.join(str(pkg_share), 'config', 'gz_bridge.yaml')
    rviz_config = os.path.join(str(pkg_share), 'rviz', 'urdf_config.rviz')

    with open(urdf_file, 'r') as f:
        robot_description_content = f.read()

    # Launch configurations
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    model_path = LaunchConfiguration('model_path')
    confidence = LaunchConfiguration('confidence')

    # Declare launch arguments
    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation clock if true'
    )

    # Default model path relative to this launch file
    launch_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(launch_dir)
    default_model_path = os.path.join(
        project_root, 'runs/detect/runs/detect/plant_detect_m_20260221_205222/weights/best.pt')

    declare_model_path = DeclareLaunchArgument(
        'model_path',
        default_value=default_model_path,
        description='Path to trained YOLOv8 model (.pt file)'
    )

    declare_confidence = DeclareLaunchArgument(
        'confidence',
        default_value='0.25',
        description='Confidence threshold for detections'
    )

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
            '--ros-args',
            '-p',
            f'config_file:={bridge_params}',
        ]
    )

    # RViz
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
        parameters=[{
            'use_sim_time': use_sim_time
        }]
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

    # Plant detection inference node (delayed to ensure camera is ready)
    inference_node = TimerAction(
        period=5.0,
        actions=[
            Node(
                package='mini_bot_pkg',
                executable='inference_node.py',
                name='plant_detection',
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_time,
                    'model_path': model_path,
                    'confidence_threshold': confidence,
                    'iou_threshold': 0.45,
                    'publish_visualization': True,
                    'image_topic': '/camera/image_raw',
                }]
            )
        ]
    )

    return LaunchDescription([
        declare_use_sim_time,
        declare_model_path,
        declare_confidence,
        robot_state_publisher_node,
        gz_sim,
        spawn_delay,
        ros_gz_bridge,
        rviz_node,
        inference_node,
    ])
