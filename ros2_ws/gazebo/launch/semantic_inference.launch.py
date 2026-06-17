"""
Semantic Segmentation Inference Launch File.

Launches Gazebo simulation with Detectron2 Semantic FPN inference
for real-time pixel-wise semantic segmentation visualization.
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
    device = LaunchConfiguration('device')
    overlay_alpha = LaunchConfiguration('overlay_alpha')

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
        project_root, 'runs/detectron2/semantic_fpn/model_final.pth')

    declare_model_path = DeclareLaunchArgument(
        'model_path',
        default_value=default_model_path,
        description='Path to trained Semantic FPN model (.pth file)'
    )

    declare_device = DeclareLaunchArgument(
        'device',
        default_value='cuda:0',
        description='Inference device (cuda:0 or cpu)'
    )

    declare_overlay_alpha = DeclareLaunchArgument(
        'overlay_alpha',
        default_value='0.6',
        description='Overlay transparency (0.0-1.0)'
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

    # Semantic segmentation inference node (delayed to ensure camera is ready)
    semantic_node = TimerAction(
        period=8.0,
        actions=[
            Node(
                package='mini_bot_pkg',
                executable='semantic_node.py',
                name='semantic_segmentation',
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_time,
                    'model_path': model_path,
                    'device': device,
                    'image_topic': '/camera/image_raw',
                    'publish_visualization': True,
                    'overlay_alpha': overlay_alpha,
                }]
            )
        ]
    )

    return LaunchDescription([
        declare_use_sim_time,
        declare_model_path,
        declare_device,
        declare_overlay_alpha,
        robot_state_publisher_node,
        gz_sim,
        spawn_delay,
        ros_gz_bridge,
        rviz_node,
        semantic_node,
    ])
