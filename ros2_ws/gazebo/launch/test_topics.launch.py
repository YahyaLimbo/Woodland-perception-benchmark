import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

def generate_launch_description():
    pkg_path = get_package_share_directory('mini_bot_pkg')
    world_file = os.path.join(pkg_path, 'worlds', 'empty.sdf')
    
    # 1. Start Gazebo Sim (Using official launch file to ensure reliability)
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': f'-r {world_file} -v 4'}.items(), # Use full path and verbose
    )

    # 2. Robot State Publisher
    urdf_file_path = os.path.join(pkg_path, 'urdf', 'robo.urdf')
    with open(urdf_file_path, 'r') as f:
        robot_description_raw = f.read()

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description_raw, 'use_sim_time': True}]
    )

    # 3. The Spawn Node
    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', 'mini_bot',
            '-topic', 'robot_description',
            '-world', 'default',
            '-x', '0', '-y', '0', '-z', '0.5' # Using 0.5 as discussed
        ],
        output='screen',
    )

    # 4. The Parameter Bridge
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/model/mini_bot/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/model/mini_bot/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/lidar@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan', # Added
            '/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image', # Added
            '/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V', # Added
        ],
        output='screen'
    )

    return LaunchDescription([
        gz_sim,
        robot_state_publisher,
        spawn_robot,
        bridge
    ])