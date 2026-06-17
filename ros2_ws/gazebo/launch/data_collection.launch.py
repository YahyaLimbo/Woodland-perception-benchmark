"""
Data Collection Launch File.

Launches the simulation environment along with data collection
and auto-navigation nodes for training data generation.
"""

import os
from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, ExecuteProcess, RegisterEventHandler,
    TimerAction, SetEnvironmentVariable, OpaqueFunction
)
from launch.event_handlers import OnProcessStart
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_gazebo(context):
    """Launch Gazebo with optional headless mode."""
    pkg_share = get_package_share_path('mini_bot_pkg')
    world_name = context.launch_configurations.get('world', 'woodland')
    world_file = os.path.join(str(pkg_share), 'worlds', f'{world_name}.sdf')
    headless = context.launch_configurations.get('headless', 'false')

    cmd = ['gz', 'sim', '-r']
    if headless.lower() == 'true':
        cmd.append('-s')  # server-only (no GUI)
    cmd.append(world_file)

    return [ExecuteProcess(cmd=cmd, output='screen')]


def generate_launch_description():
    pkg_share = get_package_share_path('mini_bot_pkg')
    world_file = os.path.join(str(pkg_share), 'worlds', 'woodland.sdf')
    worlds_dir = os.path.join(str(pkg_share), 'worlds')
    urdf_file = os.path.join(str(pkg_share), 'urdf', 'robo.urdf')
    bridge_params = os.path.join(str(pkg_share), 'config', 'gz_bridge.yaml')

    # Set Gazebo resource path to find meshes
    gz_resource_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    gz_resource_path = f"{worlds_dir}:{gz_resource_path}" if gz_resource_path else worlds_dir

    with open(urdf_file, 'r') as f:
        robot_description_content = f.read()

    # Launch configurations
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    output_dir = LaunchConfiguration('output_dir')
    nav_mode = LaunchConfiguration('nav_mode')
    capture_interval = LaunchConfiguration('capture_interval')
    rgb_only = LaunchConfiguration('rgb_only')
    max_images = LaunchConfiguration('max_images')
    save_depth = LaunchConfiguration('save_depth')
    save_imu = LaunchConfiguration('save_imu')

    # Declare launch arguments
    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation clock if true'
    )

    declare_output_dir = DeclareLaunchArgument(
        'output_dir',
        default_value='dataset',
        description='Directory to save collected data'
    )

    declare_nav_mode = DeclareLaunchArgument(
        'nav_mode',
        default_value='waypoint',
        description='Navigation mode: random, waypoint, or coverage'
    )

    declare_capture_interval = DeclareLaunchArgument(
        'capture_interval',
        default_value='0.5',
        description='Time interval between captures in seconds'
    )

    declare_rgb_only = DeclareLaunchArgument(
        'rgb_only',
        default_value='false',
        description='Collect RGB images only (no segmentation required)'
    )

    declare_max_images = DeclareLaunchArgument(
        'max_images',
        default_value='0',
        description='Maximum number of images to collect (0 = unlimited)'
    )

    declare_save_depth = DeclareLaunchArgument(
        'save_depth',
        default_value='true',
        description='Save depth images (requires depth camera in URDF)'
    )

    declare_save_imu = DeclareLaunchArgument(
        'save_imu',
        default_value='true',
        description='Save IMU data to CSV (requires IMU in URDF)'
    )

    declare_headless = DeclareLaunchArgument(
        'headless',
        default_value='false',
        description='Run Gazebo in headless mode (no GUI, faster)'
    )

    declare_world = DeclareLaunchArgument(
        'world',
        default_value='woodland',
        description='World name to load (e.g., woodland or woodland_rare)'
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

    # Gazebo simulation (launched via OpaqueFunction for headless support)
    gz_sim = OpaqueFunction(function=launch_gazebo)

    # Spawn robot (delayed to ensure Gazebo is ready)
    spawn_delay = TimerAction(
        period=3.0,
        actions=[spawn_entity]
    )

    # Data collector node (delayed to ensure simulation is ready)
    data_collector_node = TimerAction(
        period=5.0,
        actions=[
            Node(
                package='mini_bot_pkg',
                executable='data_collector.py',
                name='data_collector',
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_time,
                    'output_dir': output_dir,
                    'capture_interval': capture_interval,
                    'rgb_only': rgb_only,
                    'max_images': max_images,
                    'save_depth': save_depth,
                    'save_imu': save_imu,
                }]
            )
        ]
    )

    # Auto navigator node (delayed)
    auto_navigator_node = TimerAction(
        period=5.0,
        actions=[
            Node(
                package='mini_bot_pkg',
                executable='auto_navigator.py',
                name='auto_navigator',
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_time,
                    'mode': nav_mode,
                    'linear_speed': 0.3,
                    'angular_speed': 0.5,
                    'obstacle_distance': 0.6,
                }]
            )
        ]
    )

    # Set environment variable for Gazebo resource path
    set_gz_resource_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=gz_resource_path
    )

    return LaunchDescription([
        set_gz_resource_path,
        declare_use_sim_time,
        declare_output_dir,
        declare_nav_mode,
        declare_capture_interval,
        declare_rgb_only,
        declare_max_images,
        declare_save_depth,
        declare_save_imu,
        declare_headless,
        declare_world,
        robot_state_publisher_node,
        gz_sim,
        spawn_delay,
        ros_gz_bridge,
        data_collector_node,
        auto_navigator_node,
    ])
