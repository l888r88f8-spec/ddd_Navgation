from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _spawn_coordinator(context):
    clock = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    enable_fault = (
        context.launch_configurations.get("enable_fault_injector", "false").lower() == "true"
    )
    bridge_remaps = []
    if enable_fault:
        bridge_remaps = [
            ("/diff_drive/coop/external_obstacles", "/diff_drive/coop/external_obstacles_raw"),
            ("/ackermann/coop/external_obstacles", "/ackermann/coop/external_obstacles_raw"),
        ]
    return [
        Node(
            package="dddmr_coop_navigation",
            executable="coop_mission_coordinator",
            parameters=[{"use_sim_time": clock}],
            output="screen",
        ),
        Node(
            package="dddmr_coop_navigation",
            executable="peer_obstacle_bridge",
            parameters=[{"use_sim_time": clock}],
            remappings=bridge_remaps,
            output="screen",
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="false",
            description="Use simulation clock for cooperative coordinator and peer obstacle bridge.",
        ),
        DeclareLaunchArgument(
            "enable_fault_injector",
            default_value="false",
            choices=["false", "true"],
            description="Route peer_obstacle_bridge outputs through fault_injector *_raw topics.",
        ),
        OpaqueFunction(function=_spawn_coordinator),
    ])
