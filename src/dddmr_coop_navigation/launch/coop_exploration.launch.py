"""
M03 Centralized Cooperative Mapping & Heterogeneous Exploration Launch.

Supports M03 experimental groups (Roadmap Section 4.2):
  - G2: Shared M02 map (coop_map_merger) + per-vehicle traversable grid layers + independent frontiers
  - G3: Shared M02 map (coop_map_merger) + per-vehicle traversable grid layers + joint heterogeneous frontier allocation

Runs centrally alongside both vehicles' `hesai_mapping.launch.py` (with `enable_online_grid:=false`)
and `multilayer_exploration.launch.py` (with `global_frame:=map`, `external_goal_assignment:=true` for G3).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EqualsSubstitution, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_sim = LaunchConfiguration('use_sim')
    use_sim_bool = ParameterValue(use_sim, value_type=bool)
    mapping_group = LaunchConfiguration('mapping_group')
    frozen_export_dir = LaunchConfiguration('frozen_export_dir')
    auto_freeze_on_finish = ParameterValue(LaunchConfiguration('auto_freeze_on_finish'), value_type=bool)
    merger_config = LaunchConfiguration('merger_config')

    pgo_share = get_package_share_directory('pgo')
    ml_share = get_package_share_directory('multilayer_exploration')

    is_g3 = EqualsSubstitution(mapping_group, 'G3')

    return LaunchDescription([
        DeclareLaunchArgument('use_sim', default_value='true'),
        DeclareLaunchArgument(
            'mapping_group',
            default_value='G3',
            choices=('G2', 'G3'),
            description='G2: shared map + independent frontiers; G3: shared map + heterogeneous joint frontiers.',
        ),
        DeclareLaunchArgument(
            'frozen_export_dir',
            default_value='',
            description='Target directory for /coop_explore/freeze_map (GlobalMap.pcd + GridMap.bin + manifest).',
        ),
        DeclareLaunchArgument('auto_freeze_on_finish', default_value='false', choices=('false', 'true')),
        DeclareLaunchArgument(
            'merger_config',
            default_value=PathJoinSubstitution([FindPackageShare('pgo'), 'config', 'coop_map_merger.yaml']),
        ),

        # 1. M02 Centralized GTSAM Dual-Robot Submap Pose Graph & Rigid Reconstructor
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pgo_share, 'launch', 'coop_map_merger.launch.py')),
            launch_arguments={
                'use_sim': use_sim,
                'config_file': merger_config,
            }.items(),
        ),

        # 2. Per-vehicle Traversable Grid Layers from the SAME shared /coop_map/{ground,obstacle}_cloud
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(ml_share, 'launch', 'online_grid_mapping.launch.py')),
            launch_arguments={
                'robot': 'diff_drive',
                'use_sim': use_sim,
                'global_frame': 'map',
                'enable_local_mapper': 'false',
                'ground_cloud_topic': '/coop_map/ground_cloud',
                'obstacle_cloud_topic': '/coop_map/obstacle_cloud',
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(ml_share, 'launch', 'online_grid_mapping.launch.py')),
            launch_arguments={
                'robot': 'ackermann',
                'use_sim': use_sim,
                'global_frame': 'map',
                'enable_local_mapper': 'false',
                'ground_cloud_topic': '/coop_map/ground_cloud',
                'obstacle_cloud_topic': '/coop_map/obstacle_cloud',
            }.items(),
        ),

        # 3. M03 Heterogeneous Joint Frontier Allocator & Frozen-Map Exporter (G3)
        Node(
            package='dddmr_coop_navigation',
            executable='coop_frontier_coordinator.py',
            name='coop_frontier_coordinator',
            condition=IfCondition(is_g3),
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_bool,
                'robots': ['diff_drive', 'ackermann'],
                'global_frame': 'map',
                'frozen_export_dir': ParameterValue(frozen_export_dir, value_type=str),
                'auto_freeze_on_finish': auto_freeze_on_finish,
            }],
        ),
    ])
