import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    ml_share_dir = get_package_share_directory('multilayer_exploration')
    p2p_share_dir = get_package_share_directory('p2p_move_base')

    use_sim_time = ParameterValue(LaunchConfiguration('use_sim'), value_type=bool)
    robot = LaunchConfiguration('robot')
    global_frame = ParameterValue(LaunchConfiguration('global_frame'), value_type=str)
    export_path = LaunchConfiguration('export_grid_map_path')
    enable_local_mapper = LaunchConfiguration('enable_local_mapper')

    base_frame = ParameterValue([robot, '/base_link'], value_type=str)
    lidar_frame = ParameterValue([robot, '/lidar_link'], value_type=str)
    lidar_topic = ParameterValue(['/', robot, '/pgo/current_lidar'], value_type=str)
    odom_topic = ParameterValue(['/', robot, '/pgo/base_odom'], value_type=str)
    map_path_topic = ParameterValue(['/', robot, '/pgo/map_path'], value_type=str)
    ground_cloud_topic = ParameterValue(LaunchConfiguration('ground_cloud_topic'), value_type=str)
    obstacle_cloud_topic = ParameterValue(LaunchConfiguration('obstacle_cloud_topic'), value_type=str)
    export_grid_map_topic = ParameterValue(['/', robot, '/grid_global_planner/export_grid_map'], value_type=str)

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
            'global_frame',
            default_value=[robot, '/map_local'],
            description='Mapping global frame ({robot}/map_local in G0/G1, map in G2/G3 shared-map mode).',
        ),
        DeclareLaunchArgument(
            'enable_local_mapper',
            default_value='true',
            choices=('true', 'false'),
            description='Run local voxel/surfel mapper (set false in G2/G3 when consuming /coop_map/*).',
        ),
        DeclareLaunchArgument(
            'ground_cloud_topic',
            default_value=['/', robot, '/multilayer_exploration/ground_cloud'],
            description='Input ground cloud topic for grid_global_planner (override to /coop_map/ground_cloud in G2/G3).',
        ),
        DeclareLaunchArgument(
            'obstacle_cloud_topic',
            default_value=['/', robot, '/multilayer_exploration/obstacle_cloud'],
            description='Input obstacle cloud topic for grid_global_planner (override to /coop_map/obstacle_cloud in G2/G3).',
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

        # 1. Online Multilayer Submap+Surfel Mapper (disabled in G2/G3 shared-map mode)
        Node(
            package='multilayer_exploration',
            executable='multilayer_explorer_node',
            name='online_grid_mapper',
            namespace=robot,
            condition=IfCondition(enable_local_mapper),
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
                    'global_frame': global_frame,
                    'robot_base_frame': base_frame,
                    'sensor_frame': lidar_frame,
                    'lidar_topic': lidar_topic,
                    'odom_topic': odom_topic,
                    'map_path_topic': map_path_topic,
                    'ground_cloud_topic': ground_cloud_topic,
                    'obstacle_cloud_topic': obstacle_cloud_topic,
                    'export_grid_map_topic': export_grid_map_topic,
                    'plan_rate_hz': 2.0,
                },
            ],
        ),

        # 2. Online Multilayer Grid Global Planner (per-vehicle traversable MapSnapshot)
        Node(
            package='grid_global_planner',
            executable='grid_global_planner_node',
            name='grid_global_planner',
            namespace=robot,
            output='screen',
            respawn=False,
            emulate_tty=True,
            additional_env=fastdds_env,
            remappings=[('grid_global_planner/path', 'global_path')],
            parameters=[
                grid_config,
                vehicle_config,
                explorer_vehicle_config,
                {
                    'use_sim_time': use_sim_time,
                    'ros.global_frame': global_frame,
                    'ros.robot_base_frame': base_frame,
                    'ros.ground_cloud_topic': ground_cloud_topic,
                    'ros.static_obstacle_cloud_topic': obstacle_cloud_topic,
                    'online_exploration.export_cache_file': export_path,
                },
            ],
        ),
    ])
