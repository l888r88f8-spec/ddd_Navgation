import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    ml_share_dir = get_package_share_directory('multilayer_exploration')
    p2p_share_dir = get_package_share_directory('p2p_move_base')

    use_sim_time = ParameterValue(LaunchConfiguration('use_sim'), value_type=bool)
    robot = LaunchConfiguration('robot')
    export_path = LaunchConfiguration('export_grid_map_path')

    mapping_base = ParameterValue([robot, '/mapping_base_link'], value_type=str)
    mapping_lidar = ParameterValue([robot, '/mapping_lidar_link'], value_type=str)

    explorer_config = os.path.join(ml_share_dir, 'config', 'multilayer_exploration.yaml')
    grid_config = os.path.join(ml_share_dir, 'config', 'grid_online_exploration.yaml')
    vehicle_config = PathJoinSubstitution([
        p2p_share_dir, 'config', ['vehicle_', robot, '.yaml'],
    ])
    explorer_vehicle_config = PathJoinSubstitution([
        ml_share_dir, 'config', ['multilayer_exploration_', robot, '.yaml'],
    ])

    fastdds_profile = EnvironmentVariable(
        'FASTRTPS_DEFAULT_PROFILES_FILE',
        default_value=PathJoinSubstitution([
            FindPackageShare('p2p_move_base'), 'config', 'fastdds_shm_profile.xml',
        ]),
    )
    cyclonedds_uri = EnvironmentVariable(
        'CYCLONEDDS_URI',
        default_value=['file://', PathJoinSubstitution([
            FindPackageShare('p2p_move_base'), 'config', 'cyclonedds.xml',
        ])],
    )
    fastdds_env = {
        'FASTRTPS_DEFAULT_PROFILES_FILE': fastdds_profile,
        'CYCLONEDDS_URI': cyclonedds_uri,
    }

    return LaunchDescription([
        DeclareLaunchArgument(
            'robot',
            default_value='diff_drive',
            choices=('diff_drive', 'ackermann'),
            description='Vehicle profile (diff_drive: 8 deg slope, ackermann: 30 deg slope).',
        ),
        DeclareLaunchArgument(
            'use_sim',
            default_value=os.environ.get('USE_SIM_TIME') or 'false',
            description='Use simulation clock if true.',
        ),
        DeclareLaunchArgument(
            'export_grid_map_path',
            default_value='',
            description='Optional output path to auto-export GridMap.bin.',
        ),
        SetEnvironmentVariable('RCUTILS_COLORIZED_OUTPUT', '1'),

        # 1. Online Multilayer Submap+Surfel Mapper (publishes latched ground & obstacle clouds)
        Node(
            package='multilayer_exploration',
            executable='multilayer_explorer_node',
            name='online_grid_mapper',
            output='screen',
            respawn=False,
            emulate_tty=True,
            additional_env=fastdds_env,
            parameters=[
                explorer_config,
                explorer_vehicle_config,
                {
                    'use_sim_time': use_sim_time,
                    'node_mode': 'mapper',
                    'sensor_frame': mapping_lidar,
                    'plan_rate_hz': 2.0,
                },
            ],
        ),

        # 2. Online Multilayer Grid Global Planner (/grid_global_planner/terrain, /get_plan, GridMap.bin export)
        Node(
            package='grid_global_planner',
            executable='grid_global_planner_node',
            name='grid_global_planner',
            output='screen',
            respawn=False,
            emulate_tty=True,
            additional_env=fastdds_env,
            remappings=[('/grid_global_planner/path', '/global_path')],
            parameters=[
                grid_config,
                vehicle_config,
                explorer_vehicle_config,
                {
                    'use_sim_time': use_sim_time,
                    'ros.robot_base_frame': mapping_base,
                    'online_exploration.export_cache_file': export_path,
                },
            ],
        ),
    ])
