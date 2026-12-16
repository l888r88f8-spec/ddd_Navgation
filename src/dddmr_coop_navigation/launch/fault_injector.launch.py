from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _spawn_injectors(context):
    robot = context.launch_configurations.get("robot", "diff_drive").strip()
    targets = ["diff_drive", "ackermann"] if robot == "both" else [robot]
    use_sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    active = ParameterValue(LaunchConfiguration("active"), value_type=bool)
    comms_degrade = ParameterValue(LaunchConfiguration("comms_degrade_enabled"), value_type=bool)
    trigger_after = ParameterValue(LaunchConfiguration("trigger_after_sec"), value_type=float)
    duration = ParameterValue(LaunchConfiguration("duration_sec"), value_type=float)
    seed = ParameterValue(LaunchConfiguration("seed"), value_type=int)

    nodes = []
    for name in targets:
        nodes.append(
            Node(
                package="dddmr_coop_navigation",
                executable="fault_injector",
                name="fault_injector",
                namespace=name,
                output="screen",
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        "robot": name,
                        "active": active,
                        "fault_mode": LaunchConfiguration("fault_mode"),
                        "comms_degrade_enabled": comms_degrade,
                        "trigger_after_sec": trigger_after,
                        "duration_sec": duration,
                        "seed": seed,
                        "lidar_in_topic": LaunchConfiguration("lidar_in_topic"),
                        "lidar_out_topic": LaunchConfiguration("lidar_out_topic"),
                        "odom_in_topic": LaunchConfiguration("odom_in_topic"),
                        "odom_out_topic": LaunchConfiguration("odom_out_topic"),
                        "comms_cloud_in_topic": LaunchConfiguration("comms_cloud_in_topic"),
                        "comms_cloud_out_topic": LaunchConfiguration("comms_cloud_out_topic"),
                    }
                ],
            )
        )
    return nodes


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot",
                default_value="diff_drive",
                choices=["diff_drive", "ackermann", "both"],
                description="Target robot namespace(s) for fault_injector.",
            ),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("active", default_value="false"),
            DeclareLaunchArgument(
                "fault_mode",
                default_value="none",
                choices=[
                    "none",
                    "lidar_drop",
                    "lidar_noise",
                    "gradual_drift",
                    "low_cost_mask",
                    "weak_network",
                ],
            ),
            DeclareLaunchArgument("comms_degrade_enabled", default_value="false"),
            DeclareLaunchArgument("trigger_after_sec", default_value="-1.0"),
            DeclareLaunchArgument("duration_sec", default_value="-1.0"),
            DeclareLaunchArgument("seed", default_value="42"),
            DeclareLaunchArgument("lidar_in_topic", default_value="lidar/points"),
            DeclareLaunchArgument("lidar_out_topic", default_value="lidar/points_injected"),
            DeclareLaunchArgument("odom_in_topic", default_value="localization/odometry_raw"),
            DeclareLaunchArgument("odom_out_topic", default_value="localization/odometry"),
            DeclareLaunchArgument(
                "comms_cloud_in_topic", default_value="coop/external_obstacles_raw"
            ),
            DeclareLaunchArgument(
                "comms_cloud_out_topic", default_value="coop/external_obstacles"
            ),
            OpaqueFunction(function=_spawn_injectors),
        ]
    )
