import os
import tempfile
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    SetLaunchConfiguration,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnShutdown
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
import yaml


def _merge_nested_dict(target, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict):
            _merge_nested_dict(target.setdefault(key, {}), value)
        else:
            target[key] = value


def configure_vehicle(
    context,
    p2p_config_path,
    explorer_config_path,
    grid_config_path,
    profiles_path,
):
    robot = LaunchConfiguration('robot').perform(context)
    cooperative = LaunchConfiguration('cooperative').perform(context) == 'true'
    standalone_grid = LaunchConfiguration('standalone_grid').perform(context) == 'true'
    export_path = LaunchConfiguration('export_grid_map_path').perform(context)
    cmd_vel_topic = f'/{robot}/coop/cmd_vel_nav' if cooperative else f'/{robot}/cmd_vel'

    # 1. p2p_move_base + CUDA MPPI config (reusing shared mppi_vehicle_profiles.yaml)
    p2p_settings = yaml.safe_load(Path(p2p_config_path).read_text(encoding='utf-8'))
    p2p_settings['/**']['ros__parameters'].update({
        'robot_base_frame': f'{robot}/mapping_base_link',
        'sensor_frame': f'{robot}/mapping_lidar_link',
        'input_cloud_topic': '/pgo/current_lidar',
        'odom_topic': f'/{robot}/odom',
        'cmd_vel_topic': cmd_vel_topic,
    })
    profiles = yaml.safe_load(Path(profiles_path).read_text(encoding='utf-8'))
    profile = profiles[robot]
    if profile.get('cuboid'):
        _merge_nested_dict(
            p2p_settings['/**']['ros__parameters'].setdefault('cuboid', {}),
            profile['cuboid'],
        )
    mppi_profile = profile['mppi']
    mppi = p2p_settings['local_planner']['ros__parameters']['mppi']
    for overrides in (mppi_profile['common'], mppi_profile.get('exploration', {})):
        _merge_nested_dict(mppi, overrides)

    # 2. multilayer_explorer config (merge vehicle-specific slope/clearance overrides)
    explorer_settings = yaml.safe_load(Path(explorer_config_path).read_text(encoding='utf-8'))
    vehicle_override_path = Path(explorer_config_path).with_name(
        f'multilayer_exploration_{robot}.yaml'
    )
    vehicle_overrides = yaml.safe_load(vehicle_override_path.read_text(encoding='utf-8')) or {}
    _merge_nested_dict(explorer_settings, vehicle_overrides)
    explorer_params = explorer_settings['multilayer_explorer']['ros__parameters']
    explorer_params['node_mode'] = 'combined' if standalone_grid else 'explorer'
    explorer_params['sensor_frame'] = f'{robot}/mapping_lidar_link'
    if export_path:
        explorer_params['export_grid_map_path'] = export_path

    # 3. grid_global_planner online_exploration config (aligned with vehicle slope & backend)
    grid_settings = yaml.safe_load(Path(grid_config_path).read_text(encoding='utf-8'))
    grid_params = grid_settings['grid_global_planner']['ros__parameters']
    grid_params['ros']['robot_base_frame'] = f'{robot}/mapping_base_link'
    if export_path:
        grid_params['online_exploration']['export_cache_file'] = export_path
    if profile.get('cuboid'):
        grid_settings.setdefault('/**', {}).setdefault('ros__parameters', {})['cuboid'] = (
            profile['cuboid']
        )

    if robot == 'ackermann':
        grid_params['raw_route_backend'] = 'hybrid_a_star'
        grid_params['offline']['max_slope_rad'] = 0.53  # ~30.4 deg matching 30 deg climb limit
        grid_params['offline']['max_normal_angle_rad'] = 0.45
        grid_params['offline']['max_step_height_m'] = 0.08
        grid_params['offline']['max_plane_rms_m'] = 0.06
        grid_params['offline']['obstacle_blocking_height_m'] = 0.95
        grid_params['offline']['layer_gap_threshold_m'] = 0.35
        grid_params['offline']['ground_duplicate_tolerance_m'] = 0.09
        grid_params['offline']['continuous_ground']['max_plane_rms_m'] = 0.08
        grid_params['offline']['continuous_ground']['max_inlier_residual_m'] = 0.10
        grid_params['vehicle']['base_contact_height_m'] = 0.296
        grid_params['wheel_support']['offline_planar_collision_radius_m'] = 0.525
    else:
        grid_params['raw_route_backend'] = 'graph_a_star'
        grid_params['offline']['max_slope_rad'] = 0.145  # ~8.3 deg strictly matching 8 deg climb limit
        grid_params['offline']['max_normal_angle_rad'] = 0.16
        grid_params['offline']['max_step_height_m'] = 0.045
        grid_params['offline']['max_plane_rms_m'] = 0.055
        grid_params['offline']['obstacle_blocking_height_m'] = 0.80
        grid_params['offline']['layer_gap_threshold_m'] = 0.35
        grid_params['offline']['ground_duplicate_tolerance_m'] = 0.07
        grid_params['offline']['continuous_ground']['max_plane_rms_m'] = 0.065
        grid_params['offline']['continuous_ground']['max_inlier_residual_m'] = 0.08
        grid_params['vehicle']['base_contact_height_m'] = 0.1525
        grid_params['wheel_support']['offline_planar_collision_radius_m'] = 0.465

    directory = tempfile.TemporaryDirectory(prefix='dddmr_multilayer_exploration_')
    rewritten_p2p = Path(directory.name) / f'p2p_{robot}.yaml'
    rewritten_explorer = Path(directory.name) / f'explorer_{robot}.yaml'
    rewritten_grid = Path(directory.name) / f'grid_{robot}.yaml'
    rewritten_p2p.write_text(yaml.safe_dump(p2p_settings), encoding='utf-8')
    rewritten_explorer.write_text(yaml.safe_dump(explorer_settings), encoding='utf-8')
    rewritten_grid.write_text(yaml.safe_dump(grid_settings), encoding='utf-8')

    def remove_config(_context):
        directory.cleanup()

    return [
        RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(function=remove_config)])),
        SetLaunchConfiguration('active_p2p_config', str(rewritten_p2p)),
        SetLaunchConfiguration('active_explorer_config', str(rewritten_explorer)),
        SetLaunchConfiguration('active_grid_config', str(rewritten_grid)),
        SetLaunchConfiguration('active_cmd_vel', cmd_vel_topic),
    ]


def generate_launch_description():
    ml_share_dir = get_package_share_directory('multilayer_exploration')
    tare_share_dir = get_package_share_directory('tare_exploration')
    p2p_share_dir = get_package_share_directory('p2p_move_base')

    use_sim = LaunchConfiguration('use_sim')
    use_rviz = LaunchConfiguration('use_rviz')
    rviz_config = LaunchConfiguration('rviz_config')
    robot = LaunchConfiguration('robot')

    mapping_base = ParameterValue([robot, '/mapping_base_link'], value_type=str)
    mapping_lidar = ParameterValue([robot, '/mapping_lidar_link'], value_type=str)

    p2p_config = os.path.join(tare_share_dir, 'config', 'p2p_move_base_exploration.yaml')
    explorer_config = os.path.join(ml_share_dir, 'config', 'multilayer_exploration.yaml')
    grid_config = os.path.join(ml_share_dir, 'config', 'grid_online_exploration.yaml')
    profiles_config = os.path.join(p2p_share_dir, 'config', 'mppi_vehicle_profiles.yaml')
    default_rviz_config = os.path.join(tare_share_dir, 'rviz', 'tare_exploration.rviz')

    active_p2p_config = LaunchConfiguration('active_p2p_config', default=p2p_config)
    active_explorer_config = LaunchConfiguration('active_explorer_config', default=explorer_config)
    active_grid_config = LaunchConfiguration('active_grid_config', default=grid_config)
    active_cmd_vel = LaunchConfiguration('active_cmd_vel', default='/diff_drive/cmd_vel')

    fastdds_profile = EnvironmentVariable(
        'FASTRTPS_DEFAULT_PROFILES_FILE',
        default_value=PathJoinSubstitution([
            FindPackageShare('p2p_move_base'), 'config', 'fastdds_shm_profile.xml',
        ]),
    )
    fastdds_env = {'FASTRTPS_DEFAULT_PROFILES_FILE': fastdds_profile}

    return LaunchDescription([
        DeclareLaunchArgument(
            'robot',
            default_value='diff_drive',
            choices=('diff_drive', 'ackermann'),
            description='Vehicle profile (diff_drive: 8 deg slope, ackermann: 30 deg slope).',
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
            description=(
                'If true, run mapper + grid_global_planner inside exploration launch '
                '(use when hesai_mapping was started with enable_online_grid:=false).'
            ),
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
        OpaqueFunction(
            function=configure_vehicle,
            args=[p2p_config, explorer_config, grid_config, profiles_config],
        ),

        # 1. Unified Multilayer Submap+Surfel Mapping & Traversable Frontier Explorer
        Node(
            package='multilayer_exploration',
            executable='multilayer_explorer_node',
            name='multilayer_explorer',
            output='screen',
            respawn=False,
            emulate_tty=True,
            additional_env=fastdds_env,
            parameters=[active_explorer_config, {'use_sim_time': use_sim}],
        ),

        # 2. Online Multilayer Grid Global Planner (only in standalone_grid mode;
        #    normally owned by hesai_mapping.launch.py -> online_grid_mapping.launch.py)
        Node(
            package='grid_global_planner',
            executable='grid_global_planner_node',
            name='grid_global_planner',
            output='screen',
            respawn=False,
            emulate_tty=True,
            additional_env=fastdds_env,
            condition=IfCondition(LaunchConfiguration('standalone_grid')),
            remappings=[('/grid_global_planner/path', '/global_path')],
            parameters=[active_grid_config, {'use_sim_time': use_sim}],
        ),

        # 3. p2p_move_base Orchestrator + CUDA MPPI Local Controller
        Node(
            package='p2p_move_base',
            executable='p2p_move_base_node',
            output='screen',
            respawn=False,
            emulate_tty=True,
            additional_env=fastdds_env,
            parameters=[active_p2p_config, {
                'use_sim_time': use_sim,
                'robot_base_frame': mapping_base,
                'sensor_frame': mapping_lidar,
                'input_cloud_topic': '/pgo/current_lidar',
                'odom_topic': ParameterValue(['/', robot, '/odom'], value_type=str),
                'cmd_vel_topic': ParameterValue(active_cmd_vel, value_type=str),
            }],
        ),

        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_config],
            emulate_tty=True,
            condition=IfCondition(use_rviz),
            parameters=[{'use_sim_time': use_sim}],
        ),
    ])
