import os
from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, RegisterEventHandler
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

    use_sim_time = LaunchConfiguration('use_sim_time', default='true')

    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation clock if true'
    )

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


    ros_gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            '--ros-args',
            '-p',
            f'config_file:={bridge_params}',
        ]
    )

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

    gz_sim = ExecuteProcess(
        cmd=['gz', 'sim', '-r', world_file],
        output='screen'
    )

    # Delay the spawn_entity node until gz_sim is running
    spawn_delay = RegisterEventHandler(
        event_handler=OnProcessStart(
            target_action=gz_sim,
            on_start=[spawn_entity],
        )
    )

    return LaunchDescription([
        declare_use_sim_time,
        robot_state_publisher_node,
        gz_sim,
        spawn_delay,
        ros_gz_bridge,
        rviz_node
    ])
