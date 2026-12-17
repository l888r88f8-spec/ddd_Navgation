import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import (
    EnvironmentVariable,
    EqualsSubstitution,
    IfElseSubstitution,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    ml_share_dir = get_package_share_directory('multilayer_exploration')
    tare_share_dir = get_package_share_directory('tare_exploration')
    p2p_share_dir = get_package_share_directory('p2p_move_base')

    use_sim = ParameterValue(LaunchConfiguration('use_sim'), value_type=bool)
    use_rviz = LaunchConfiguration('use_rviz')
    rviz_config = LaunchConfiguration('rviz_config')
    robot = LaunchConfiguration('robot')
    global_frame = ParameterValue(LaunchConfiguration('global_frame'), value_type=str)
    cooperative = LaunchConfiguration('cooperative')
    standalone_grid = LaunchConfiguration('standalone_grid')
    external_goal_assignment = ParameterValue(
        LaunchConfiguration('external_goal_assignment'), value_type=bool
    )
    export_path = LaunchConfiguration('export_grid_map_path')

    base_frame = ParameterValue([robot, '/base_link'], value_type=str)
    lidar_frame = ParameterValue([robot, '/lidar_link'], value_type=str)
    pgo_current_lidar = ParameterValue(['/', robot, '/pgo/current_lidar'], value_type=str)
    pgo_base_odom = ParameterValue(['/', robot, '/pgo/base_odom'], value_type=str)
    pgo_map_path = ParameterValue(['/', robot, '/pgo/map_path'], value_type=str)
    ground_cloud_topic = ParameterValue(LaunchConfiguration('ground_cloud_topic'), value_type=str)
    obstacle_cloud_topic = ParameterValue(LaunchConfiguration('obstacle_cloud_topic'), value_type=str)
    frontier_cloud_topic = ParameterValue(['/', robot, '/uncovered_frontier_cloud'], value_type=str)
    way_point_topic = ParameterValue(['/', robot, '/way_point'], value_type=str)
    exploration_finish_topic = ParameterValue(['/', robot, '/exploration_finish'], value_type=str)
    export_grid_map_topic = ParameterValue(['/', robot, '/grid_global_planner/export_grid_map'], value_type=str)
    planner_snapshot_topic = ParameterValue(['/', robot, '/grid_global_planner/online_snapshot'], value_type=str)
    p2p_action_name = ParameterValue(['/', robot, '/p2p_move_base'], value_type=str)
    preprocessed_cloud_topic = ParameterValue(['/', robot, '/local_grid/obstacle_cloud'], value_type=str)
    active_cmd_vel = IfElseSubstitution(
        EqualsSubstitution(cooperative, 'true'),
        if_value=['/', robot, '/coop/cmd_vel_nav'],
        else_value=['/', robot, '/cmd_vel'],
    )
    explorer_node_mode = IfElseSubstitution(
        EqualsSubstitution(standalone_grid, 'true'),
        if_value='combined',
        else_value='explorer',
    )

    p2p_config = os.path.join(tare_share_dir, 'config', 'p2p_move_base_exploration.yaml')
    explorer_config = os.path.join(ml_share_dir, 'config', 'multilayer_exploration.yaml')
    grid_config = os.path.join(ml_share_dir, 'config', 'grid_online_exploration.yaml')
    vehicle_config = PathJoinSubstitution([
        p2p_share_dir, 'config', ['vehicle_', robot, '.yaml'],
    ])
    explorer_vehicle_config = PathJoinSubstitution([
        ml_share_dir, 'config', ['multilayer_exploration_', robot, '.yaml'],
    ])
    default_rviz_config = os.path.join(tare_share_dir, 'rviz', 'tare_exploration.rviz')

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
            description='Exploration global frame ({robot}/map_local in G0/G1, map in G2/G3 shared-map mode).',
        ),
        DeclareLaunchArgument(
            'ground_cloud_topic',
            default_value=['/', robot, '/multilayer_exploration/ground_cloud'],
            description='Ground cloud topic (override to /coop_map/ground_cloud in G2/G3).',
        ),
        DeclareLaunchArgument(
            'obstacle_cloud_topic',
            default_value=['/', robot, '/multilayer_exploration/obstacle_cloud'],
            description='Obstacle cloud topic (override to /coop_map/obstacle_cloud in G2/G3).',
        ),
        DeclareLaunchArgument(
            'external_goal_assignment',
            default_value='false',
            choices=('false', 'true'),
            description='When true (G3), delegate frontier selection to coop_frontier_coordinator.',
        ),
        DeclareLaunchArgument(
            'cooperative',
            default_value='false',
            choices=('false', 'true'),
            description='Route cmd_vel through /{robot}/coop/cmd_vel_nav for motion_guard.',
        ),
        DeclareLaunchArgument(
            'use_sim',
            default_value=os.environ.get('USE_SIM_TIME') or 'false',
            description='Use simulation clock if true.',
        ),
        DeclareLaunchArgument(
            'export_grid_map_path',
            default_value='',
            description='Optional output path to auto-export GridMap.bin upon exploration finish.',
        ),
        DeclareLaunchArgument(
            'standalone_grid',
            default_value='false',
            choices=('false', 'true'),
            description='Run grid_global_planner inside exploration launch.',
        ),
        DeclareLaunchArgument(
            'use_rviz',
            default_value='false',
            description='Start RViz2.',
        ),
        DeclareLaunchArgument(
            'rviz_config',
            default_value=default_rviz_config,
            description='Path to the RViz configuration file.',
        ),
        SetEnvironmentVariable('RCUTILS_COLORIZED_OUTPUT', '1'),

        # 1. Unified Multilayer Traversable Frontier Explorer
        Node(
            package='multilayer_exploration',
            executable='multilayer_explorer_node',
            name='multilayer_explorer',
            namespace=robot,
            output='screen',
            respawn=False,
            emulate_tty=True,
            additional_env=fastdds_env,
            parameters=[
                explorer_config,
                explorer_vehicle_config,
                {
                    'use_sim_time': use_sim,
                    'node_mode': explorer_node_mode,
                    'global_frame': global_frame,
                    'robot_base_frame': base_frame,
                    'sensor_frame': lidar_frame,
                    'external_goal_assignment': external_goal_assignment,
                    'lidar_topic': pgo_current_lidar,
                    'odom_topic': pgo_base_odom,
                    'map_path_topic': pgo_map_path,
                    'ground_cloud_topic': ground_cloud_topic,
                    'obstacle_cloud_topic': obstacle_cloud_topic,
                    'frontier_cloud_topic': frontier_cloud_topic,
                    'way_point_topic': way_point_topic,
                    'exploration_finish_topic': exploration_finish_topic,
                    'export_grid_map_topic': export_grid_map_topic,
                    'planner_snapshot_topic': planner_snapshot_topic,
                    'p2p_action_name': p2p_action_name,
                    'export_grid_map_path': export_path,
                },
            ],
        ),

        # 2. Online Multilayer Grid Global Planner (only in standalone_grid mode)
        Node(
            package='grid_global_planner',
            executable='grid_global_planner_node',
            name='grid_global_planner',
            namespace=robot,
            output='screen',
            respawn=False,
            emulate_tty=True,
            additional_env=fastdds_env,
            condition=IfCondition(standalone_grid),
            remappings=[('grid_global_planner/path', 'global_path')],
            parameters=[
                grid_config,
                vehicle_config,
                explorer_vehicle_config,
                {
                    'use_sim_time': use_sim,
                    'ros.global_frame': global_frame,
                    'ros.robot_base_frame': base_frame,
                    'ros.ground_cloud_topic': ground_cloud_topic,
                    'ros.static_obstacle_cloud_topic': obstacle_cloud_topic,
                    'online_exploration.export_cache_file': export_path,
                },
            ],
        ),

        # 3. p2p_move_base Orchestrator + CUDA MPPI Local Controller
        Node(
            package='p2p_move_base',
            executable='p2p_move_base_node',
            namespace=robot,
            output='screen',
            respawn=False,
            emulate_tty=True,
            additional_env=fastdds_env,
            parameters=[
                p2p_config,
                vehicle_config,
                explorer_vehicle_config,
                {
                    'use_sim_time': use_sim,
                    'global_frame': global_frame,
                    'robot_base_frame': base_frame,
                    'sensor_frame': lidar_frame,
                    'input_cloud_topic': pgo_current_lidar,
                    'preprocessed_cloud_topic': preprocessed_cloud_topic,
                    'odom_topic': ParameterValue(['/', robot, '/odom'], value_type=str),
                    'cmd_vel_topic': ParameterValue(active_cmd_vel, value_type=str),
                },
            ],
        ),

        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_config],
            emulate_tty=True,
            condition=IfCondition(use_rviz),
            parameters=[{'use_sim_time': use_sim}],
        ),
    ])
