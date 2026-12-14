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


def configure_online_grid(
    context,
    explorer_config_path,
    grid_config_path,
    profiles_path,
):
    robot = LaunchConfiguration('robot').perform(context)
    export_path = LaunchConfiguration('export_grid_map_path').perform(context)

    profiles = yaml.safe_load(Path(profiles_path).read_text(encoding='utf-8'))
    profile = profiles[robot]

    # 1. online_grid_mapper (multilayer_explorer_node in mapper-only mode)
    explorer_settings = yaml.safe_load(Path(explorer_config_path).read_text(encoding='utf-8'))
    vehicle_override_path = Path(explorer_config_path).with_name(
        f'multilayer_exploration_{robot}.yaml'
    )
    vehicle_overrides = yaml.safe_load(vehicle_override_path.read_text(encoding='utf-8')) or {}
    _merge_nested_dict(explorer_settings, vehicle_overrides)
    mapper_params = dict(explorer_settings['multilayer_explorer']['ros__parameters'])
    mapper_params['node_mode'] = 'mapper'
    mapper_params['sensor_frame'] = f'{robot}/mapping_lidar_link'
    mapper_params['plan_rate_hz'] = 2.0
    mapper_settings = {
        'online_grid_mapper': {
            'ros__parameters': mapper_params,
        },
    }

    # 2. grid_global_planner online_exploration config (aligned with vehicle slope & backend)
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

    directory = tempfile.TemporaryDirectory(prefix='dddmr_online_grid_mapping_')
    rewritten_mapper = Path(directory.name) / f'online_grid_mapper_{robot}.yaml'
    rewritten_grid = Path(directory.name) / f'grid_{robot}.yaml'
    rewritten_mapper.write_text(yaml.safe_dump(mapper_settings), encoding='utf-8')
    rewritten_grid.write_text(yaml.safe_dump(grid_settings), encoding='utf-8')

    def remove_config(_context):
        directory.cleanup()

    return [
        RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(function=remove_config)])),
        SetLaunchConfiguration('active_mapper_config', str(rewritten_mapper)),
        SetLaunchConfiguration('active_grid_config', str(rewritten_grid)),
    ]


def generate_launch_description():
    ml_share_dir = get_package_share_directory('multilayer_exploration')
    p2p_share_dir = get_package_share_directory('p2p_move_base')

    use_sim_time = ParameterValue(LaunchConfiguration('use_sim'), value_type=bool)

    explorer_config = os.path.join(ml_share_dir, 'config', 'multilayer_exploration.yaml')
    grid_config = os.path.join(ml_share_dir, 'config', 'grid_online_exploration.yaml')
    profiles_config = os.path.join(p2p_share_dir, 'config', 'mppi_vehicle_profiles.yaml')

    active_mapper_config = LaunchConfiguration('active_mapper_config', default=explorer_config)
    active_grid_config = LaunchConfiguration('active_grid_config', default=grid_config)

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
        OpaqueFunction(
            function=configure_online_grid,
            args=[explorer_config, grid_config, profiles_config],
        ),

        # 1. Online Multilayer Submap+Surfel Mapper (publishes latched ground & obstacle clouds)
        Node(
            package='multilayer_exploration',
            executable='multilayer_explorer_node',
            name='online_grid_mapper',
            output='screen',
            respawn=False,
            emulate_tty=True,
            additional_env=fastdds_env,
            parameters=[active_mapper_config, {'use_sim_time': use_sim_time}],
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
            parameters=[active_grid_config, {'use_sim_time': use_sim_time}],
        ),
    ])
