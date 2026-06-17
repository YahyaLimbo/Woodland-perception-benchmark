import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    pkg_dir = get_package_share_directory('mini_bot_pkg')
    world_file = os.path.join(pkg_dir, 'worlds', 'empty.sdf')
    urdf_file = os.path.join(pkg_dir, 'urdf', 'robo.urdf')
    bridge_params = os.path.join(pkg_dir, 'config', 'gz_bridge.yaml')
    rviz_config = os.path.join(pkg_dir, 'rviz', 'urdf_config.rviz')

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

    ignition_gazebo = ExecuteProcess(
        cmd=['ign', 'gazebo', '-r', world_file],
        output='screen'
    )

    spawn_map = Node( # New node for map
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-file', os.path.join(pkg_dir, 'worlds', 'map_model.sdf'), # Path to map_model.sdf
            '-name', 'my_map'
        ],
        output='screen'
    )

    spawn_rocks = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-file', os.path.join(pkg_dir, 'worlds', 'rocks.sdf'),
            '-name', 'my_rocks'
        ],
        output='screen'
    )

    spawn_shrub = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-file', os.path.join(pkg_dir, 'worlds', 'shrub.sdf'),
            '-name', 'my_shrub',
            '-x', '1.0',
            '-y', '2.0',
            '-z', '0.0'
        ],
        output='screen'
    )

    # spawn_ulex = Node(
    #     package='ros_gz_sim',
    #     executable='create',
    #     arguments=[
    #         '-file', os.path.join(pkg_dir, 'worlds', 'ulex.sdf'),
    #         '-name', 'my_ulex',
    #         '-x', '3.0',
    #         '-y', '1.0',
    #         '-z', '0.0'
    #     ],
    #     output='screen'
    # )

    spawn_lavander = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-file', os.path.join(pkg_dir, 'worlds', 'lavander.sdf'),
            '-name', 'my_lavander',
            '-x', '2.0',
            '-y', '3.0',
            '-z', '0.0'
        ],
        output='screen'
    )

    spawn_tree_heather = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-file', os.path.join(pkg_dir, 'worlds', 'tree_heather.sdf'),
            '-name', 'my_tree_heather',
            '-x', '4.0',
            '-y', '4.0',
            '-z', '0.0'
        ],
        output='screen'
    )

    spawn_scot_pine = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-file', os.path.join(pkg_dir, 'worlds', 'scot_pine.sdf'),
            '-name', 'my_scot_pine',
            '-x', '5.0',
            '-y', '5.0',
            '-z', '0.0'
        ],
        output='screen'
    )

    spawn_pinus_pinea = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-file', os.path.join(pkg_dir, 'worlds', 'pinus_pinea.sdf'),
            '-name', 'my_pinus_pinea',
            '-x', '6.0',
            '-y', '6.0',
            '-z', '0.0'
        ],
        output='screen'
    )

    spawn_pinus_pinaster = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-file', os.path.join(pkg_dir, 'worlds', 'Pinus_pinaster.sdf'),
            '-name', 'my_pinus_pinaster',
            '-x', '7.0',
            '-y', '7.0',
            '-z', '0.0'
        ],
        output='screen'
    )

    spawn_euca_globulus = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-file', os.path.join(pkg_dir, 'worlds', 'Euca_globulus.sdf'),
            '-name', 'my_euca_globulus',
            '-x', '8.0',
            '-y', '8.0',
            '-z', '0.0'
        ],
        output='screen'
    )

    spawn_euca_redgum = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-file', os.path.join(pkg_dir, 'worlds', 'Euca_redgum.sdf'),
            '-name', 'my_euca_redgum',
            '-x', '9.0',
            '-y', '9.0',
            '-z', '0.0'
        ],
        output='screen'
    )

    spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', 'mini_bot',
            '-file', urdf_file,
            '-x', '2.0',
            '-y', '2.0',
            '-z', '0.5'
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

    return LaunchDescription([
        declare_use_sim_time,
        robot_state_publisher_node,
        ignition_gazebo,
        spawn_map,
        spawn_rocks,
        spawn_shrub,
        spawn_lavander,
        spawn_tree_heather,
        spawn_scot_pine,
        spawn_pinus_pinea,
        spawn_pinus_pinaster,
        spawn_euca_globulus,
        spawn_euca_redgum,  # Added Euca_RedGum spawn node
        spawn_entity,
        ros_gz_bridge,
        rviz_node
    ])