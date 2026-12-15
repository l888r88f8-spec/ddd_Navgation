import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    SetEnvironmentVariable,
    SetLaunchConfiguration,
)
from launch.conditions import IfCondition
from launch.substitutions import (
    AndSubstitution,
    EnvironmentVariable,
    EqualsSubstitution,
    IfElseSubstitution,
    LaunchConfiguration,
    NotEqualsSubstitution,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _check_grid_cache(context):
    ns = LaunchConfiguration('namespace').perform(context).strip('/')
    robot = LaunchConfiguration('robot').perform(context)
    planner = LaunchConfiguration('planner').perform(context)
    cooperative = LaunchConfiguration('cooperative').perform(context) == 'true'
    if cooperative and (ns not in ('diff_drive', 'ackermann') or planner != 'grid'):
        raise ValueError('Cooperative navigation requires planner:=grid and a vehicle namespace.')
    if ns in ('diff_drive', 'ackermann') and robot not in ('configured', ns):
        raise ValueError(f'Robot {robot!r} does not match namespace {ns!r}.')
    map_dir = Path(LaunchConfiguration('map_path').perform(context))
    need_pcl = planner == 'grid' and not (map_dir / 'GridMap.bin').is_file()
    return [SetLaunchConfiguration('start_grid_pcl_publisher', 'true' if need_pcl else 'false')]


def generate_launch_description():
    p2p_share = get_package_share_directory('p2p_move_base')
    mcl_share = get_package_share_directory('mcl_3dl')

    ns = LaunchConfiguration('namespace')
    robot = LaunchConfiguration('robot')
    planner = LaunchConfiguration('planner')
    cooperative = LaunchConfiguration('cooperative')
    raw_backend = LaunchConfiguration('raw_route_backend')
    map_path = LaunchConfiguration('map_path')
    use_sim = ParameterValue(LaunchConfiguration('use_sim'), value_type=bool)

    is_grid = EqualsSubstitution(planner, 'grid')
    is_original = EqualsSubstitution(planner, 'original')
    has_ns = NotEqualsSubstitution(ns, '')
    is_coop = AndSubstitution(has_ns, EqualsSubstitution(cooperative, 'true'))

    effective_robot = IfElseSubstitution(
        EqualsSubstitution(robot, 'configured'),
        if_value=IfElseSubstitution(has_ns, if_value=ns, else_value='diff_drive'),
        else_value=robot,
    )
    base_yaml = PathJoinSubstitution([
        p2p_share, 'config',
        IfElseSubstitution(
            is_grid,
            if_value='p2p_move_base_grid_localization.yaml',
            else_value='p2p_move_base_localization.yaml',
        ),
    ])
    vehicle_yaml = PathJoinSubstitution([
        p2p_share, 'config', ['vehicle_', effective_robot, '.yaml'],
    ])
    pcl_yaml = os.path.join(mcl_share, 'config', 'pcl_publisher.yaml')
    fastdds_env = {
        'FASTRTPS_DEFAULT_PROFILES_FILE': EnvironmentVariable(
            'FASTRTPS_DEFAULT_PROFILES_FILE',
            default_value=PathJoinSubstitution([
                FindPackageShare('p2p_move_base'), 'config', 'fastdds_shm_profile.xml',
            ]),
        ),
        'CYCLONEDDS_URI': EnvironmentVariable(
            'CYCLONEDDS_URI',
            default_value=['file://', PathJoinSubstitution([
                FindPackageShare('p2p_move_base'), 'config', 'cyclonedds.xml',
            ])],
        ),
    }

    cmd_vel = IfElseSubstitution(
        is_coop, if_value=['/', ns, '/coop/cmd_vel_nav'], else_value=['/', effective_robot, '/cmd_vel'],
    )
    shared_params = {
        'use_sim_time': use_sim,
        'robot_base_frame': [effective_robot, '/base_link'],
        'sensor_frame': [effective_robot, '/lidar_link'],
        'odom_topic': ['/', effective_robot, '/odom'],
        'cmd_vel_topic': cmd_vel,
        'recovery_cmd_vel_topic': cmd_vel,
        'input_cloud_topic': IfElseSubstitution(
            has_ns, if_value=['/', ns, '/localization/current_lidar'], else_value='/localization/current_lidar',
        ),
        'preprocessed_cloud_topic': IfElseSubstitution(
            has_ns, if_value=['/', ns, '/local_grid/obstacle_cloud'], else_value='/local_grid/obstacle_cloud',
        ),
        'local_grid_ground_topic': IfElseSubstitution(
            has_ns, if_value=['/', ns, '/local_grid/ground_cloud'], else_value='/local_grid/ground_cloud',
        ),
        'external_obstacle_cloud_topic': IfElseSubstitution(
            has_ns, if_value=['/', ns, '/coop/external_obstacles'], else_value='',
        ),
        'mppi_safety_scale_topic': IfElseSubstitution(
            is_coop, if_value=['/', ns, '/coop/mppi_safety_scale'], else_value='',
        ),
        'map_topic': 'mapcloud',
        'ground_topic': 'mapground',
        'use_twist_stamped': False,
    }
    resolved_backend = IfElseSubstitution(
        EqualsSubstitution(raw_backend, 'auto'),
        if_value=IfElseSubstitution(is_grid, if_value='graph_a_star', else_value='hybrid_a_star'),
        else_value=raw_backend,
    )

    return LaunchDescription([
        DeclareLaunchArgument('cooperative', default_value='false', choices=['false', 'true'],
                              description='Route cmd_vel through motion_guard.'),
        DeclareLaunchArgument('namespace', default_value='', choices=['', 'diff_drive', 'ackermann'],
                              description='Optional vehicle namespace; empty uses root namespace.'),
        DeclareLaunchArgument('robot', default_value='configured', choices=['configured', 'diff_drive', 'ackermann'],
                              description='Vehicle static overlay (vehicle_<robot>.yaml).'),
        DeclareLaunchArgument('raw_route_backend', default_value='auto',
                              choices=['auto', 'graph_a_star', 'hybrid_a_star'],
                              description='Global search backend override.'),
        DeclareLaunchArgument('planner', default_value='grid', choices=['original', 'grid'],
                              description='Global planner backend: grid or original.'),
        DeclareLaunchArgument('use_sim', default_value=os.environ.get('USE_SIM_TIME') or 'false',
                              description='Use simulation clock.'),
        DeclareLaunchArgument('map_path', default_value='/home/robot/map/hesai_sim2',
                              description='Map directory containing GlobalMap.pcd and GridMap.bin.'),
        DeclareLaunchArgument('rviz_config',
                              default_value=os.path.join(p2p_share, 'rviz', 'p2p_move_base_navigation.rviz'),
                              description='Path to RViz config file.'),
        DeclareLaunchArgument('use_rviz', default_value='false', description='Start RViz2.'),
        DeclareLaunchArgument('global_planner_prefix', default_value='',
                              description='Optional command prefix for global planner (e.g. gdb).'),
        SetEnvironmentVariable('RCUTILS_COLORIZED_OUTPUT', '1'),
        OpaqueFunction(function=_check_grid_cache),

        Node(
            package='mcl_3dl', executable='pcl_publisher', namespace=ns,
            output='screen', emulate_tty=True, additional_env=fastdds_env,
            condition=IfCondition(is_original),
            parameters=[pcl_yaml, {
                'map_dir': PathJoinSubstitution([map_path, 'GroundMap.pcd']),
                'ground_dir': PathJoinSubstitution([map_path, 'GroundMap.pcd']),
                'map_topic': 'mapcloud', 'ground_topic': 'mapground', 'use_sim_time': use_sim,
            }],
        ),
        Node(
            package='mcl_3dl', executable='pcl_publisher', namespace=ns,
            output='screen', emulate_tty=True, additional_env=fastdds_env,
            condition=IfCondition(LaunchConfiguration('start_grid_pcl_publisher', default='false')),
            parameters=[pcl_yaml, {
                'map_dir': PathJoinSubstitution([map_path, 'GlobalMap.pcd']),
                'ground_dir': PathJoinSubstitution([map_path, 'GroundMap.pcd']),
                'map_topic': 'mapcloud', 'ground_topic': 'mapground',
                'map_down_sample': 0.15, 'ground_down_sample': 0.2, 'use_sim_time': use_sim,
            }],
        ),
        Node(
            package='global_planner', executable='global_planner_node', namespace=ns,
            output='screen', emulate_tty=True, additional_env=fastdds_env,
            prefix=LaunchConfiguration('global_planner_prefix'),
            condition=IfCondition(is_original),
            parameters=[base_yaml, vehicle_yaml, shared_params],
        ),
        Node(
            package='grid_global_planner', executable='grid_global_planner_node',
            name='grid_global_planner', namespace=ns,
            output='screen', emulate_tty=True, additional_env=fastdds_env,
            prefix=LaunchConfiguration('global_planner_prefix'),
            condition=IfCondition(is_grid),
            remappings=[(
                IfElseSubstitution(has_ns, if_value='grid_global_planner/path', else_value='/grid_global_planner/path'),
                IfElseSubstitution(has_ns, if_value='global_path', else_value='/global_path'),
            )],
            parameters=[base_yaml, vehicle_yaml, shared_params, {
                'offline.cache_file': PathJoinSubstitution([map_path, 'GridMap.bin']),
                'raw_route_backend': resolved_backend,
            }],
        ),
        Node(
            package='p2p_move_base', executable='p2p_move_base_node', namespace=ns,
            output='screen', emulate_tty=True, additional_env=fastdds_env,
            parameters=[base_yaml, vehicle_yaml, shared_params],
        ),
        Node(
            package='p2p_move_base', executable='clicked2goal.py', namespace=ns,
            output='screen', emulate_tty=True,
            parameters=[{'use_sim_time': use_sim}],
        ),
        Node(
            package='rviz2', executable='rviz2', name='rviz2',
            output='screen', emulate_tty=True,
            arguments=['-d', LaunchConfiguration('rviz_config')],
            condition=IfCondition(LaunchConfiguration('use_rviz')),
            parameters=[{'use_sim_time': use_sim}],
        ),
    ])
