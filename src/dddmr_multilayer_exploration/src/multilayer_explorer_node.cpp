#include "multilayer_exploration/multilayer_submap_manager.hpp"
#include "multilayer_exploration/polar_ground_segmentation.hpp"
#include "multilayer_exploration/traversable_frontier_explorer.hpp"
#include "multilayer_exploration/voxel_occupancy_submap_manager.hpp"

#include "dddmr_sys_core/action/p_to_p_move_base.hpp"
#include "grid_global_planner/offline_static_map.h"
#include "grid_global_planner/offline_static_map_io.h"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/byte_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace multilayer_exploration
{
namespace
{

using PToPMoveBase = dddmr_sys_core::action::PToPMoveBase;
using P2PGoalHandle = rclcpp_action::ClientGoalHandle<PToPMoveBase>;

Eigen::Isometry3d poseToIsometry(const geometry_msgs::msg::Pose & pose)
{
  Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
  iso.translation() = Eigen::Vector3d(
    pose.position.x, pose.position.y, pose.position.z);
  Eigen::Quaterniond q(
    pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
  if (q.squaredNorm() > 1e-12) {
    q.normalize();
    iso.linear() = q.toRotationMatrix();
  }
  return iso;
}

Eigen::Isometry3d transformToIsometry(const geometry_msgs::msg::Transform & tf)
{
  Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
  iso.translation() = Eigen::Vector3d(
    tf.translation.x, tf.translation.y, tf.translation.z);
  Eigen::Quaterniond q(
    tf.rotation.w, tf.rotation.x, tf.rotation.y, tf.rotation.z);
  if (q.squaredNorm() > 1e-12) {
    q.normalize();
    iso.linear() = q.toRotationMatrix();
  }
  return iso;
}

geometry_msgs::msg::Quaternion yawToQuaternion(double yaw)
{
  geometry_msgs::msg::Quaternion q;
  q.x = 0.0;
  q.y = 0.0;
  q.z = std::sin(0.5 * yaw);
  q.w = std::cos(0.5 * yaw);
  return q;
}

sensor_msgs::msg::PointCloud2 makePointCloud2(
  const std::vector<Eigen::Vector3f> & pts,
  const std::string & frame_id,
  const rclcpp::Time & stamp)
{
  sensor_msgs::msg::PointCloud2 msg;
  msg.header.frame_id = frame_id;
  msg.header.stamp = stamp;
  msg.height = 1;
  msg.width = static_cast<std::uint32_t>(pts.size());
  msg.is_dense = true;

  sensor_msgs::PointCloud2Modifier modifier(msg);
  modifier.setPointCloud2FieldsByString(1, "xyz");
  modifier.resize(pts.size());

  sensor_msgs::PointCloud2Iterator<float> iter_x(msg, "x");
  sensor_msgs::PointCloud2Iterator<float> iter_y(msg, "y");
  sensor_msgs::PointCloud2Iterator<float> iter_z(msg, "z");
  for (const auto & p : pts) {
    *iter_x = p.x();
    *iter_y = p.y();
    *iter_z = p.z();
    ++iter_x;
    ++iter_y;
    ++iter_z;
  }
  return msg;
}

std::vector<Eigen::Vector3f> extractPointCloudXYZ(
  const sensor_msgs::msg::PointCloud2 & msg,
  const Eigen::Isometry3f & map_from_cloud)
{
  std::vector<Eigen::Vector3f> out;
  const std::size_t n = static_cast<std::size_t>(msg.width) * static_cast<std::size_t>(msg.height);
  if (n == 0u) {
    return out;
  }
  out.reserve(n);
  sensor_msgs::PointCloud2ConstIterator<float> iter_x(msg, "x");
  sensor_msgs::PointCloud2ConstIterator<float> iter_y(msg, "y");
  sensor_msgs::PointCloud2ConstIterator<float> iter_z(msg, "z");
  for (std::size_t i = 0; i < n; ++i, ++iter_x, ++iter_y, ++iter_z) {
    const float x = *iter_x;
    const float y = *iter_y;
    const float z = *iter_z;
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
      continue;
    }
    out.push_back(map_from_cloud * Eigen::Vector3f(x, y, z));
  }
  return out;
}

std::vector<grid_global_planner::Point3> toGridPoints(
  const std::vector<Eigen::Vector3f> & pts)
{
  std::vector<grid_global_planner::Point3> out;
  out.reserve(pts.size());
  for (const auto & p : pts) {
    out.push_back(grid_global_planner::Point3{p.x(), p.y(), p.z()});
  }
  return out;
}

}  // namespace

class MultilayerExplorerNode : public rclcpp::Node
{
public:
  MultilayerExplorerNode()
  : Node("multilayer_explorer")
  {
    loadParameters();

    rclcpp::QoS map_qos(rclcpp::KeepLast(1));
    map_qos.reliable();
    map_qos.transient_local();

    if (run_mapper_ || !robot_base_frame_.empty()) {
      tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
      tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
    }

    if (run_mapper_) {
      // Publishers for grid_global_planner online_exploration mode & explorer node
      ground_cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        ground_cloud_topic_, map_qos);
      obstacle_cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        obstacle_cloud_topic_, map_qos);

      lidar_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        lidar_topic_, rclcpp::SensorDataQoS().keep_last(5),
        std::bind(&MultilayerExplorerNode::onLidarCloud, this, std::placeholders::_1));
    }

    if (run_explorer_) {
      export_grid_map_pub_ = create_publisher<std_msgs::msg::String>(
        export_grid_map_topic_, rclcpp::QoS(10).reliable());

      // WebControl & RViz compatible visualization topics
      frontier_cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        frontier_cloud_topic_, rclcpp::QoS(1).reliable());
      way_point_pub_ = create_publisher<geometry_msgs::msg::PointStamped>(
        way_point_topic_, rclcpp::QoS(10).reliable());
      exploration_finish_pub_ = create_publisher<std_msgs::msg::Bool>(
        exploration_finish_topic_, map_qos);
      frontier_markers_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
        "~/frontier_markers", rclcpp::QoS(1).reliable());
      frontier_candidates_pub_ = create_publisher<std_msgs::msg::String>(
        frontier_candidates_topic_, rclcpp::QoS(5).reliable());
      if (external_goal_assignment_) {
        assigned_frontier_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
          assigned_frontier_topic_, rclcpp::QoS(10).reliable(),
          std::bind(
            &MultilayerExplorerNode::onAssignedFrontier, this, std::placeholders::_1));
      }

      // Action client to /p2p_move_base
      p2p_client_ = rclcpp_action::create_client<PToPMoveBase>(this, p2p_action_name_);

      if (!run_mapper_) {
        if (use_planner_snapshot_) {
          planner_snapshot_sub_ = create_subscription<std_msgs::msg::ByteMultiArray>(
            planner_snapshot_topic_, map_qos,
            std::bind(
              &MultilayerExplorerNode::onPlannerSnapshot, this, std::placeholders::_1));
        } else {
          external_ground_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            ground_cloud_topic_, map_qos,
            std::bind(
              &MultilayerExplorerNode::onExternalGroundCloud, this, std::placeholders::_1));
          external_obstacle_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            obstacle_cloud_topic_, map_qos,
            std::bind(
              &MultilayerExplorerNode::onExternalObstacleCloud, this, std::placeholders::_1));
        }
      }
    }

    // Subscribers to PGO outputs (used in all modes)
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      odom_topic_, rclcpp::QoS(20),
      std::bind(&MultilayerExplorerNode::onBaseOdom, this, std::placeholders::_1));
    map_path_sub_ = create_subscription<nav_msgs::msg::Path>(
      map_path_topic_, rclcpp::QoS(5).reliable(),
      std::bind(&MultilayerExplorerNode::onMapPath, this, std::placeholders::_1));

    const auto period_ms = std::max(
      100, static_cast<int>(std::round(1000.0 / std::max(0.2, plan_rate_hz_))));
    explore_timer_ = create_wall_timer(
      std::chrono::milliseconds(period_ms),
      std::bind(&MultilayerExplorerNode::onExploreTimer, this));

    RCLCPP_INFO(
      get_logger(),
      "multilayer_explorer started (mode=%s, backend=%s): max_slope=%.1f deg, clearance=%.2f m, "
      "lidar=%s, odom=%s, map_path=%s, p2p=%s",
      node_mode_.c_str(),
      mapping_backend_.c_str(),
      segmenter_.config().max_ground_slope_deg,
      explorer_.config().min_obstacle_clearance_m,
      lidar_topic_.c_str(), odom_topic_.c_str(),
      map_path_topic_.c_str(), p2p_action_name_.c_str());
  }

  ~MultilayerExplorerNode() override
  {
    if (run_explorer_) {
      cancelActiveGoal();
    }
  }

private:
  void loadParameters()
  {
    node_mode_ = declare_parameter<std::string>("node_mode", "combined");
    if (node_mode_ != "combined" && node_mode_ != "mapper" && node_mode_ != "explorer") {
      RCLCPP_WARN(
        get_logger(),
        "Unknown node_mode '%s'; defaulting to 'combined'.",
        node_mode_.c_str());
      node_mode_ = "combined";
    }
    run_mapper_ = (node_mode_ == "mapper" || node_mode_ == "combined");
    run_explorer_ = (node_mode_ == "explorer" || node_mode_ == "combined");
    use_planner_snapshot_ = declare_parameter<bool>(
      "use_planner_snapshot", (!run_mapper_ && run_explorer_));
    planner_snapshot_topic_ = declare_parameter<std::string>(
      "planner_snapshot_topic", "/grid_global_planner/online_snapshot");

    mapping_backend_ = declare_parameter<std::string>("mapping_backend", "voxel");
    if (mapping_backend_ != "voxel" && mapping_backend_ != "polar") {
      RCLCPP_WARN(
        get_logger(),
        "Unknown mapping_backend '%s'; defaulting to 'voxel'.",
        mapping_backend_.c_str());
      mapping_backend_ = "voxel";
    }
    use_voxel_backend_ = (mapping_backend_ == "voxel");

    global_frame_ = declare_parameter<std::string>("global_frame", "map");
    robot_base_frame_ = declare_parameter<std::string>("robot_base_frame", "");
    sensor_frame_ = declare_parameter<std::string>("sensor_frame", "");
    sensor_height_offset_ = declare_parameter<double>("sensor_height_offset", 0.3075);
    external_goal_assignment_ = declare_parameter<bool>("external_goal_assignment", false);
    frontier_candidates_topic_ = declare_parameter<std::string>(
      "frontier_candidates_topic", "~/frontier_candidates");
    assigned_frontier_topic_ = declare_parameter<std::string>(
      "assigned_frontier_topic", "coop/assigned_frontier");

    lidar_topic_ = declare_parameter<std::string>("lidar_topic", "/pgo/current_lidar");
    odom_topic_ = declare_parameter<std::string>("odom_topic", "/pgo/base_odom");
    map_path_topic_ = declare_parameter<std::string>("map_path_topic", "/pgo/map_path");
    ground_cloud_topic_ = declare_parameter<std::string>(
      "ground_cloud_topic", "/multilayer_exploration/ground_cloud");
    obstacle_cloud_topic_ = declare_parameter<std::string>(
      "obstacle_cloud_topic", "/multilayer_exploration/obstacle_cloud");
    frontier_cloud_topic_ = declare_parameter<std::string>(
      "frontier_cloud_topic", "/uncovered_frontier_cloud");
    way_point_topic_ = declare_parameter<std::string>("way_point_topic", "/way_point");
    exploration_finish_topic_ = declare_parameter<std::string>(
      "exploration_finish_topic", "/exploration_finish");
    export_grid_map_topic_ = declare_parameter<std::string>(
      "export_grid_map_topic", "/grid_global_planner/export_grid_map");
    export_grid_map_path_ = declare_parameter<std::string>("export_grid_map_path", "");
    p2p_action_name_ = declare_parameter<std::string>("p2p_action_name", "/p2p_move_base");

    plan_rate_hz_ = declare_parameter<double>("plan_rate_hz", 1.0);
    goal_reached_radius_m_ = declare_parameter<double>("goal_reached_radius_m", 0.80);
    visited_goal_ttl_sec_ = declare_parameter<double>("visited_goal_ttl_sec", 600.0);
    min_goal_hold_sec_ = declare_parameter<double>("min_goal_hold_sec", 2.5);
    goal_timeout_sec_ = declare_parameter<double>("goal_timeout_sec", 30.0);
    goal_stall_sec_ = declare_parameter<double>("goal_stall_sec", 8.0);
    goal_stall_min_progress_m_ = declare_parameter<double>("goal_stall_min_progress_m", 0.25);
    finish_consecutive_empty_cycles_ = static_cast<std::size_t>(std::max<std::int64_t>(
      1, declare_parameter<std::int64_t>("finish_consecutive_empty_cycles", 5)));
    auto_export_on_finish_ = declare_parameter<bool>("auto_export_on_finish", true);

    // Polar ground segmentation config
    PolarGroundConfig polar;
    polar.num_sectors = static_cast<int>(declare_parameter<std::int64_t>("polar.num_sectors", 180));
    polar.bin_size = declare_parameter<double>("polar.bin_size", 0.10);
    polar.min_range = declare_parameter<double>("polar.min_range", 0.35);
    polar.max_range = declare_parameter<double>("polar.max_range", 15.0);
    polar.max_ground_range_m = declare_parameter<double>("polar.max_ground_range_m", 10.0);
    polar.base_contact_height = declare_parameter<double>("polar.base_contact_height", 0.1525);
    polar.max_ground_slope_deg = declare_parameter<double>("polar.max_ground_slope_deg", 8.0);
    polar.ground_slope_slack = declare_parameter<double>("polar.ground_slope_slack", 0.05);
    polar.max_step_height = declare_parameter<double>("polar.max_step_height", 0.10);
    polar.max_gap_z_jump_m = declare_parameter<double>("polar.max_gap_z_jump_m", 0.20);
    polar.max_ground_run_thickness = declare_parameter<double>(
      "polar.max_ground_run_thickness", 0.20);
    polar.ground_seed_radius = declare_parameter<double>("polar.ground_seed_radius", 2.0);
    polar.ground_seed_z_tol = declare_parameter<double>("polar.ground_seed_z_tol", 0.18);
    polar.obstacle_min_height = declare_parameter<double>("polar.obstacle_min_height", 0.08);
    polar.obstacle_max_height = declare_parameter<double>("polar.obstacle_max_height", 0.85);
    polar.drop_obstacle_depth = declare_parameter<double>("polar.drop_obstacle_depth", 0.25);
    polar.include_drop_off_in_obstacles = declare_parameter<bool>(
      "polar.include_drop_off_in_obstacles", true);
    polar.blind_spot_fill_radius_m = declare_parameter<double>(
      "polar.blind_spot_fill_radius_m", 2.1);
    polar.blind_spot_fill_step_m = declare_parameter<double>(
      "polar.blind_spot_fill_step_m", 0.20);
    segmenter_.setConfig(polar);

    // Submap manager config
    SubmapManagerConfig sm;
    sm.cell_resolution = declare_parameter<double>("submap.cell_resolution", 0.20);
    sm.submap_cell_resolution = declare_parameter<double>(
      "submap.submap_cell_resolution", 0.14);
    sm.layer_gap_threshold = declare_parameter<double>("submap.layer_gap_threshold", 1.0);
    sm.max_ground_fusion_dz_m = declare_parameter<double>(
      "submap.max_ground_fusion_dz_m", 0.08);
    sm.min_obstacle_observations = static_cast<std::uint32_t>(std::max<std::int64_t>(
      1, declare_parameter<std::int64_t>("submap.min_obstacle_observations", 3)));
    sm.submap_max_distance_m = declare_parameter<double>("submap.submap_max_distance_m", 3.5);
    sm.submap_max_keyframes = static_cast<std::size_t>(std::max<std::int64_t>(
      1, declare_parameter<std::int64_t>("submap.submap_max_keyframes", 15)));
    sm.max_points_per_surfel = static_cast<std::uint32_t>(std::max<std::int64_t>(
      1, declare_parameter<std::int64_t>("submap.max_points_per_surfel", 64)));
    sm.loop_translation_threshold_m = declare_parameter<double>(
      "submap.loop_translation_threshold_m", 0.05);
    sm.loop_rotation_threshold_rad = declare_parameter<double>(
      "submap.loop_rotation_threshold_rad", 0.0175);
    submap_manager_.setConfig(sm);

    // 3D Occupancy Voxel Submap config (default backend; inherits vehicle bounds)
    VoxelOccupancyConfig vcfg;
    vcfg.voxel_size_m = declare_parameter<double>("voxel.voxel_size_m", 0.12);
    vcfg.column_resolution_m = sm.cell_resolution;
    vcfg.submap_ground_resolution_m = sm.submap_cell_resolution;
    vcfg.ground_layer_gap_m = declare_parameter<double>(
      "voxel.ground_layer_gap_m", 0.35);
    vcfg.max_ground_fusion_dz_m = sm.max_ground_fusion_dz_m;
    vcfg.min_range_m = polar.min_range;
    vcfg.max_mapping_range_m = declare_parameter<double>(
      "voxel.max_mapping_range_m", polar.max_ground_range_m + 0.5);
    vcfg.max_height_above_base_m = declare_parameter<double>(
      "voxel.max_height_above_base_m", 2.0);
    vcfg.max_depth_below_base_m = declare_parameter<double>(
      "voxel.max_depth_below_base_m", 2.0);
    vcfg.base_contact_height_m = polar.base_contact_height;
    vcfg.max_ground_thickness_m = declare_parameter<double>(
      "voxel.max_ground_thickness_m", 0.10);
    vcfg.vertical_segment_gap_m = declare_parameter<double>(
      "voxel.vertical_segment_gap_m", 0.22);
    vcfg.headroom_clearance_m = declare_parameter<double>(
      "voxel.headroom_clearance_m", 1.0);
    vcfg.min_deck_separation_m = declare_parameter<double>(
      "voxel.min_deck_separation_m", 0.40);
    vcfg.obstacle_min_height_m = polar.obstacle_min_height;
    vcfg.obstacle_max_height_m = polar.obstacle_max_height;
    vcfg.enable_raycast_clearing = declare_parameter<bool>(
      "voxel.enable_raycast_clearing", true);
    vcfg.raycast_endpoint_margin_m = declare_parameter<double>(
      "voxel.raycast_endpoint_margin_m", 0.35);
    vcfg.min_ground_hit_scans = static_cast<std::uint16_t>(std::max<std::int64_t>(
      1, declare_parameter<std::int64_t>("voxel.min_ground_hit_scans", 1)));
    vcfg.min_obstacle_hit_scans = static_cast<std::uint16_t>(std::max<std::int64_t>(
      1, declare_parameter<std::int64_t>("voxel.min_obstacle_hit_scans", 2)));
    vcfg.chassis_footprint_radius_m = declare_parameter<double>(
      "voxel.chassis_footprint_radius_m", 0.45);
    vcfg.blind_spot_fill_radius_m = declare_parameter<double>(
      "voxel.blind_spot_fill_radius_m", 1.85);
    vcfg.blind_spot_fill_step_m = polar.blind_spot_fill_step_m;
    vcfg.blind_spot_obstacle_margin_m = declare_parameter<double>(
      "voxel.blind_spot_obstacle_margin_m", 0.50);
    vcfg.submap_max_distance_m = sm.submap_max_distance_m;
    vcfg.submap_max_keyframes = sm.submap_max_keyframes;
    vcfg.loop_translation_threshold_m = sm.loop_translation_threshold_m;
    vcfg.loop_rotation_threshold_rad = sm.loop_rotation_threshold_rad;
    voxel_submap_manager_.setConfig(vcfg);

    // Grid builder options (matching grid_global_planner online_exploration settings)
    grid_opts_.resolution = sm.cell_resolution;
    grid_opts_.neighborhood_radius_m = declare_parameter<double>(
      "grid.neighborhood_radius_m", 0.35);
    grid_opts_.max_sampling_gap_m = declare_parameter<double>("grid.max_sampling_gap_m", 0.30);
    grid_opts_.layer_gap_threshold_m = declare_parameter<double>(
      "grid.layer_gap_threshold_m", 0.35);
    grid_opts_.ground_duplicate_tolerance_m = declare_parameter<double>(
      "grid.ground_duplicate_tolerance_m", 0.07);
    const double default_max_slope_rad = std::clamp(
      (polar.max_ground_slope_deg + 0.5) * 3.14159265358979323846 / 180.0, 0.12, 0.65);
    grid_opts_.max_slope_rad = declare_parameter<double>(
      "grid.max_slope_rad", default_max_slope_rad);
    grid_opts_.max_normal_angle_rad = declare_parameter<double>(
      "grid.max_normal_angle_rad", std::min(0.45, grid_opts_.max_slope_rad + 0.03));
    grid_opts_.max_step_height_m = declare_parameter<double>("grid.max_step_height_m", 0.045);
    grid_opts_.max_plane_rms_m = declare_parameter<double>("grid.max_plane_rms_m", 0.04);
    grid_opts_.min_neighborhood_points = static_cast<std::size_t>(std::max<std::int64_t>(
      3, declare_parameter<std::int64_t>("grid.min_neighborhood_points", 4)));
    grid_opts_.obstacle_blocking_height_m = polar.obstacle_max_height;
    grid_opts_.obstacle_association_radius_m = declare_parameter<double>(
      "grid.obstacle_association_radius_m", 0.25);
    grid_opts_.continuous_ground.enabled = declare_parameter<bool>(
      "grid.continuous_ground_enabled", true);
    grid_opts_.continuous_ground.regional_radius_m = declare_parameter<double>(
      "grid.continuous_ground_radius_m", 0.55);
    grid_opts_.continuous_ground.max_gap_fill_m = declare_parameter<double>(
      "grid.continuous_ground_max_gap_m", 0.75);
    grid_opts_.continuous_ground.max_plane_rms_m = declare_parameter<double>(
      "grid.continuous_ground_max_plane_rms_m", 0.05);
    grid_opts_.continuous_ground.max_inlier_residual_m = declare_parameter<double>(
      "grid.continuous_ground_max_inlier_residual_m", 0.06);
    grid_opts_.continuous_ground.min_region_points = 5;

    // Frontier explorer config
    FrontierExplorerConfig fcfg;
    fcfg.min_obstacle_clearance_m = declare_parameter<double>(
      "frontier.min_obstacle_clearance_m", 0.55);
    fcfg.wall_adjacency_clearance_m = declare_parameter<double>(
      "frontier.wall_adjacency_clearance_m", 0.40);
    fcfg.same_layer_dz_m = declare_parameter<double>("frontier.same_layer_dz_m", 0.45);
    fcfg.cluster_radius_m = declare_parameter<double>("frontier.cluster_radius_m", 0.65);
    fcfg.min_cluster_cells = static_cast<std::size_t>(std::max<std::int64_t>(
      1, declare_parameter<std::int64_t>("frontier.min_cluster_cells", 8)));
    fcfg.fallback_min_cluster_cells = static_cast<std::size_t>(std::max<std::int64_t>(
      0, declare_parameter<std::int64_t>("frontier.fallback_min_cluster_cells", 4)));
    fcfg.max_cluster_span_m = declare_parameter<double>("frontier.max_cluster_span_m", 6.0);
    fcfg.local_horizon_m = declare_parameter<double>("frontier.local_horizon_m", 12.0);
    fcfg.max_tsp_clusters = static_cast<std::size_t>(std::max<std::int64_t>(
      2, declare_parameter<std::int64_t>("frontier.max_tsp_clusters", 18)));
    fcfg.min_goal_distance_m = declare_parameter<double>("frontier.min_goal_distance_m", 0.60);
    fcfg.stand_off_distance_m = declare_parameter<double>("frontier.stand_off_distance_m", 0.60);
    fcfg.gain_weight = declare_parameter<double>("frontier.gain_weight", 2.0);
    fcfg.distance_weight = declare_parameter<double>("frontier.distance_weight", 0.20);
    fcfg.heading_weight = declare_parameter<double>("frontier.heading_weight", 0.50);
    fcfg.layer_switch_penalty = declare_parameter<double>("frontier.layer_switch_penalty", 2.0);
    fcfg.blacklist_radius_m = declare_parameter<double>("frontier.blacklist_radius_m", 1.2);
    fcfg.blacklist_ttl_sec = declare_parameter<double>("frontier.blacklist_ttl_sec", 90.0);
    explorer_.setConfig(fcfg);
  }

  double monoNowSec() const noexcept
  {
    return std::chrono::duration<double>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  void onBaseOdom(const nav_msgs::msg::Odometry::ConstSharedPtr msg)
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    latest_map_from_base_ = poseToIsometry(msg->pose.pose);
    have_base_odom_ = true;
  }

  void onMapPath(const nav_msgs::msg::Path::ConstSharedPtr msg)
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (msg->poses.empty()) {
      if (!latest_keyframe_poses_.empty()) {
        RCLCPP_INFO(
          get_logger(),
          "PGO map_path reset detected (mode=%s); clearing state.",
          node_mode_.c_str());
        if (run_mapper_) {
          submap_manager_.clear();
          voxel_submap_manager_.clear();
          inserted_scan_count_ = 0;
          last_inserted_keyframe_idx_ = 0;
          publish_empty_clouds_ = true;
        } else {
          external_ground_pts_.clear();
          external_obstacle_pts_.clear();
          external_ground_received_ = false;
          external_obstacle_received_ = false;
        }
        latest_keyframe_poses_.clear();
        map_dirty_ = true;
        reset_explorer_state_ = true;
      }
      return;
    }

    latest_keyframe_poses_.clear();
    latest_keyframe_poses_.reserve(msg->poses.size());
    for (const auto & ps : msg->poses) {
      latest_keyframe_poses_.push_back(poseToIsometry(ps.pose));
    }

    if (!run_mapper_) {
      return;
    }

    const auto recomp = use_voxel_backend_ ?
      voxel_submap_manager_.syncKeyframePoses(latest_keyframe_poses_) :
      submap_manager_.syncKeyframePoses(latest_keyframe_poses_);
    if (recomp.recomposed) {
      map_dirty_ = true;
      RCLCPP_INFO(
        get_logger(),
        "PGO loop closure recomposed %zu submaps (%s) in %.1f ms "
        "(max_trans=%.3f m, max_rot=%.2f deg, surfels/voxels=%zu, obstacle=%zu)",
        recomp.submap_count,
        mapping_backend_.c_str(),
        recomp.elapsed_ms,
        recomp.max_translation_shift_m,
        recomp.max_rotation_shift_rad * 180.0 / 3.14159265358979323846,
        recomp.ground_surfel_count,
        recomp.obstacle_surfel_count);
    }
  }

  void onExternalGroundCloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg)
  {
    auto pts = extractPointCloudXYZ(*msg, Eigen::Isometry3f::Identity());
    std::lock_guard<std::mutex> lock(state_mutex_);
    external_ground_pts_ = std::move(pts);
    external_ground_received_ = true;
    map_dirty_ = true;
  }

  void onExternalObstacleCloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg)
  {
    auto pts = extractPointCloudXYZ(*msg, Eigen::Isometry3f::Identity());
    std::lock_guard<std::mutex> lock(state_mutex_);
    external_obstacle_pts_ = std::move(pts);
    external_obstacle_received_ = true;
    if (external_ground_received_) {
      map_dirty_ = true;
    }
  }

  void onLidarCloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg)
  {
    Eigen::Isometry3d map_from_base = Eigen::Isometry3d::Identity();
    std::size_t keyframe_idx = 0;
    Eigen::Isometry3d keyframe_pose = Eigen::Isometry3d::Identity();
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!have_base_odom_ || latest_keyframe_poses_.empty()) {
        return;
      }
      map_from_base = latest_map_from_base_;
      keyframe_idx = latest_keyframe_poses_.size() - 1u;
      keyframe_pose = latest_keyframe_poses_.back();

      // Guard against DDS arrival skew right at a PGO loop closure: if
      // /pgo/base_odom & /pgo/current_lidar have already jumped to the new
      // loop-closed coordinates while /pgo/map_path is still a few ms behind,
      // skip this frame rather than baking a double-shifted wall into the old
      // submap anchor.
      const double odom_kf_dxy =
        (map_from_base.translation().head<2>() - keyframe_pose.translation().head<2>()).norm();
      if (odom_kf_dxy > 0.85) {
        RCLCPP_DEBUG_THROTTLE(
          get_logger(), *get_clock(), 1000,
          "Deferring scan insertion: base_odom/map_path skew %.2f m > 0.85 m",
          odom_kf_dxy);
        return;
      }

      // Throttle scan insertion to PGO keyframes or meaningful robot motion
      // (after the first 5 startup scans that seed multi-frame wall counts)
      // so stationary/10 Hz scans never spam submap boundaries or amplify drift.
      if (inserted_scan_count_ >= 5u && keyframe_idx == last_inserted_keyframe_idx_) {
        const double move_dist =
          (map_from_base.translation() - last_inserted_pose_.translation()).norm();
        const Eigen::Matrix3d rel_rot =
          last_inserted_pose_.linear().transpose() * map_from_base.linear();
        const double move_rot = std::fabs(Eigen::AngleAxisd(rel_rot).angle());
        if (move_dist < 0.25 && move_rot < 0.14) {
          return;
        }
      }
    }

    // Transform cloud into global_frame_ if needed.
    Eigen::Isometry3f map_from_cloud = Eigen::Isometry3f::Identity();
    if (!msg->header.frame_id.empty() && msg->header.frame_id != global_frame_) {
      try {
        const auto tf = tf_buffer_->lookupTransform(
          global_frame_, msg->header.frame_id, tf2::TimePointZero);
        map_from_cloud = transformToIsometry(tf.transform).cast<float>();
      } catch (const tf2::TransformException & ex) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 3000,
          "Skipping scan: TF %s -> %s unavailable (%s)",
          global_frame_.c_str(), msg->header.frame_id.c_str(), ex.what());
        return;
      }
    }

    // Resolve sensor position in map frame.
    Eigen::Vector3d sensor_pos_map =
      map_from_base.translation() + map_from_base.linear().col(2) * sensor_height_offset_;
    if (!sensor_frame_.empty()) {
      try {
        const auto tf = tf_buffer_->lookupTransform(
          global_frame_, sensor_frame_, tf2::TimePointZero);
        sensor_pos_map = Eigen::Vector3d(
          tf.transform.translation.x,
          tf.transform.translation.y,
          tf.transform.translation.z);
      } catch (const tf2::TransformException &) {
        // Fallback to base + sensor_height_offset_ along body up.
      }
    }

    const auto map_points = extractPointCloudXYZ(*msg, map_from_cloud);
    if (map_points.empty()) {
      return;
    }

    if (use_voxel_backend_) {
      std::lock_guard<std::mutex> lock(state_mutex_);
      voxel_submap_manager_.insertRawScan(
        keyframe_idx, keyframe_pose, map_from_base, sensor_pos_map,
        map_points, segmenter_.config());
      last_inserted_keyframe_idx_ = keyframe_idx;
      last_inserted_pose_ = map_from_base;
      ++inserted_scan_count_;
      map_dirty_ = true;
      return;
    }

    const auto seg = segmenter_.segment(map_points, map_from_base, sensor_pos_map);
    if (seg.ground_points.empty() && seg.obstacle_points.empty()) {
      return;
    }

    std::lock_guard<std::mutex> lock(state_mutex_);
    submap_manager_.insertScan(keyframe_idx, keyframe_pose, seg);
    last_inserted_keyframe_idx_ = keyframe_idx;
    last_inserted_pose_ = map_from_base;
    ++inserted_scan_count_;
    map_dirty_ = true;
  }

  void onPlannerSnapshot(const std_msgs::msg::ByteMultiArray::ConstSharedPtr msg)
  {
    if (!msg || msg->data.empty()) {
      return;
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    pending_planner_snapshot_ = msg;
    planner_snapshot_dirty_ = true;
  }

  void onExploreTimer()
  {
    std::vector<Eigen::Vector3f> ground_pts;
    std::vector<Eigen::Vector3f> obstacle_pts;
    std_msgs::msg::ByteMultiArray::ConstSharedPtr planner_snap_msg;
    Eigen::Isometry3d map_from_base = Eigen::Isometry3d::Identity();
    bool has_map_update = false;
    bool has_planner_snap = false;
    bool have_odom = false;
    bool do_reset = false;
    bool do_publish_empty = false;

    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      have_odom = have_base_odom_;
      map_from_base = latest_map_from_base_;
      do_reset = reset_explorer_state_;
      reset_explorer_state_ = false;
      do_publish_empty = publish_empty_clouds_;
      publish_empty_clouds_ = false;
      if (planner_snapshot_dirty_ && pending_planner_snapshot_) {
        planner_snap_msg = pending_planner_snapshot_;
        planner_snapshot_dirty_ = false;
        has_planner_snap = true;
      }
      if (map_dirty_) {
        if (run_mapper_) {
          if (use_voxel_backend_) {
            voxel_submap_manager_.extractGlobalClouds(&ground_pts, &obstacle_pts);
          } else {
            ground_pts = submap_manager_.extractGlobalGroundPoints();
            obstacle_pts = submap_manager_.extractGlobalObstaclePoints();
          }
          map_dirty_ = false;
          has_map_update = true;
        } else if (external_ground_received_) {
          ground_pts = external_ground_pts_;
          obstacle_pts = external_obstacle_pts_;
          map_dirty_ = false;
          has_map_update = true;
        }
      }
    }

    const rclcpp::Time now_ros = get_clock()->now();
    const double now_mono = monoNowSec();

    if (do_reset && run_explorer_) {
      latest_snapshot_.reset();
      blacklist_.clear();
      cancelActiveGoal();
      active_goal_.reset();
      finished_ = false;
      empty_frontier_cycles_ = 0;
      dispatched_goal_count_ = 0;
    }

    if (do_publish_empty && run_mapper_) {
      const std::vector<Eigen::Vector3f> empty_pts;
      ground_cloud_pub_->publish(makePointCloud2(empty_pts, global_frame_, now_ros));
      obstacle_cloud_pub_->publish(makePointCloud2(empty_pts, global_frame_, now_ros));
    }

    if (has_planner_snap && run_explorer_ && planner_snap_msg) {
      std::shared_ptr<const grid_global_planner::MapSnapshot> decoded;
      if (grid_global_planner::DeserializeCompactMapSnapshot(
          planner_snap_msg->data.data(), planner_snap_msg->data.size(), &decoded) && decoded)
      {
        latest_snapshot_ = std::move(decoded);
      }
    }

    if (has_map_update) {
      if (run_mapper_ && !ground_pts.empty()) {
        // Publish surfel ground & obstacle clouds to grid_global_planner & explorer.
        ground_cloud_pub_->publish(makePointCloud2(ground_pts, global_frame_, now_ros));
        obstacle_cloud_pub_->publish(makePointCloud2(obstacle_pts, global_frame_, now_ros));
      }
      if (run_explorer_) {
        if (ground_pts.empty()) {
          latest_snapshot_.reset();
        } else {
          auto built = grid_global_planner::BuildOfflineStaticMap(
            toGridPoints(ground_pts),
            toGridPoints(obstacle_pts),
            grid_opts_,
            global_frame_);
          if (built.ok() && built.snapshot) {
            latest_snapshot_ = std::move(built.snapshot);
          }
        }
      }
    }

    if (!run_explorer_) {
      return;
    }

    // In shared-map cooperative exploration (global_frame_ == "map"), resolve
    // robot pose directly in global_frame_ via TF so cross-robot loop corrections
    // in map -> {robot}/map_local are seamlessly reflected.
    if (tf_buffer_ && !robot_base_frame_.empty()) {
      try {
        const auto tf_msg = tf_buffer_->lookupTransform(
          global_frame_, robot_base_frame_, tf2::TimePointZero);
        Eigen::Isometry3d tf_iso = Eigen::Isometry3d::Identity();
        tf_iso.translation() = Eigen::Vector3d(
          tf_msg.transform.translation.x,
          tf_msg.transform.translation.y,
          tf_msg.transform.translation.z);
        Eigen::Quaterniond q(
          tf_msg.transform.rotation.w,
          tf_msg.transform.rotation.x,
          tf_msg.transform.rotation.y,
          tf_msg.transform.rotation.z);
        if (q.squaredNorm() > 1e-12) {
          q.normalize();
          tf_iso.linear() = q.toRotationMatrix();
        }
        map_from_base = tf_iso;
        have_odom = true;
      } catch (const tf2::TransformException &) {
        // Fall back to base_odom when TF is not yet ready
      }
    }

    if (!have_odom || !latest_snapshot_ || finished_) {
      return;
    }

    // Prune expired blacklist entries.
    blacklist_.erase(
      std::remove_if(
        blacklist_.begin(), blacklist_.end(),
        [now_mono](const BlacklistedGoal & g) {
          return g.expire_time_sec > 0.0 && now_mono > g.expire_time_sec;
        }),
      blacklist_.end());

    // Check active goal progress / completion / stall / timeout BEFORE frontier
    // selection so a newly blacklisted goal is immediately excluded this cycle.
    if (active_goal_.has_value()) {
      const Eigen::Vector3d robot_pos = map_from_base.translation();
      const double dist_to_goal =
        (robot_pos.head<2>() - active_goal_->position.cast<double>().head<2>()).norm();
      const double dz_to_goal = std::fabs(
        (robot_pos.z() - segmenter_.config().base_contact_height) -
        static_cast<double>(active_goal_->position.z()));

      if (dist_to_goal <= goal_reached_radius_m_ && dz_to_goal <= 0.6) {
        RCLCPP_INFO(
          get_logger(),
          "Reached frontier goal (%.2f, %.2f, %.2f); marking visited and selecting next.",
          active_goal_->position.x(), active_goal_->position.y(), active_goal_->position.z());
        // Mark both the reached goal and its frontier centroid as visited so
        // persistent guardrail/ramp LiDAR shadow holes cannot ping-pong.
        blacklistActiveGoal(*active_goal_, now_mono, visited_goal_ttl_sec_);
        active_goal_.reset();
      } else {
        const double progress = (robot_pos - active_goal_->last_progress_pos).norm();
        if (progress >= goal_stall_min_progress_m_) {
          active_goal_->last_progress_pos = robot_pos;
          active_goal_->last_progress_time_sec = now_mono;
        }
        const bool timed_out = (now_mono - active_goal_->sent_time_sec) > goal_timeout_sec_;
        const bool stalled = (now_mono - active_goal_->last_progress_time_sec) > goal_stall_sec_;
        if (timed_out || stalled) {
          RCLCPP_WARN(
            get_logger(),
            "Frontier goal (%.2f, %.2f, %.2f) %s; blacklisting and replanning.",
            active_goal_->position.x(), active_goal_->position.y(), active_goal_->position.z(),
            timed_out ? "timed out" : "stalled");
          blacklistActiveGoal(*active_goal_, now_mono);
          cancelActiveGoal();
          active_goal_.reset();
        }
      }
    }

    const auto sel = explorer_.extractAndSelect(
      *latest_snapshot_,
      map_from_base,
      segmenter_.config().base_contact_height,
      blacklist_,
      now_mono);

    // Publish frontier visualization cloud, markers, and candidate JSON for M03 coordinator.
    frontier_cloud_pub_->publish(
      makePointCloud2(sel.all_frontier_points, global_frame_, now_ros));
    publishFrontierMarkers(sel, now_ros);
    publishFrontierCandidates(sel, map_from_base, now_ros);

    if (external_goal_assignment_) {
      std::optional<geometry_msgs::msg::PoseStamped> pending;
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (pending_assigned_frontier_.has_value()) {
          pending = pending_assigned_frontier_;
          pending_assigned_frontier_.reset();
        }
      }
      if (pending.has_value()) {
        if (pending->header.frame_id == "__FINISH__") {
          finished_ = true;
          std_msgs::msg::Bool done_msg;
          done_msg.data = true;
          exploration_finish_pub_->publish(done_msg);
          if (auto_export_on_finish_ && !export_grid_map_path_.empty()) {
            std_msgs::msg::String exp_msg;
            exp_msg.data = export_grid_map_path_;
            export_grid_map_pub_->publish(exp_msg);
          }
          return;
        }
        if (pending->header.frame_id == "__IDLE__") {
          if (active_goal_.has_value()) {
            RCLCPP_INFO(
              get_logger(),
              "Received coordinator __IDLE__ yield signal; cancelling active goal (%.2f, %.2f, %.2f).",
              active_goal_->position.x(), active_goal_->position.y(), active_goal_->position.z());
            cancelActiveGoal();
            active_goal_.reset();
          }
          return;
        }
        const Eigen::Vector3f goal_pos(
          static_cast<float>(pending->pose.position.x),
          static_cast<float>(pending->pose.position.y),
          static_cast<float>(pending->pose.position.z));
        const double goal_yaw = std::atan2(
          2.0 * (pending->pose.orientation.w * pending->pose.orientation.z +
          pending->pose.orientation.x * pending->pose.orientation.y),
          1.0 - 2.0 * (pending->pose.orientation.y * pending->pose.orientation.y +
          pending->pose.orientation.z * pending->pose.orientation.z));
        const bool is_blacklisted = std::any_of(
          blacklist_.begin(), blacklist_.end(),
          [&](const BlacklistedGoal & bg) {
            if (bg.expire_time_sec > 0.0 && now_mono > bg.expire_time_sec) {
              return false;
            }
            const double dxy = (bg.position.head<2>() - goal_pos.head<2>()).norm();
            const double dz = std::fabs(bg.position.z() - goal_pos.z());
            return dxy <= explorer_.config().blacklist_radius_m && dz <= 0.60;
          });
        const bool same_as_active =
          active_goal_.has_value() &&
          (active_goal_->position.head<2>() - goal_pos.head<2>()).norm() < 0.75f &&
          std::fabs(active_goal_->position.z() - goal_pos.z()) < 0.50f;
        const bool hold_elapsed =
          !active_goal_.has_value() ||
          (now_mono - active_goal_->sent_time_sec) >= min_goal_hold_sec_;
        if (!is_blacklisted && !same_as_active && hold_elapsed) {
          FrontierCluster ext_target;
          ext_target.goal_position = goal_pos;
          ext_target.centroid = goal_pos;
          ext_target.goal_yaw = goal_yaw;
          float best_d = 1.5f;
          for (const auto & c : sel.clusters) {
            const float d = (c.goal_position - goal_pos).norm();
            if (d < best_d) {
              best_d = d;
              ext_target.centroid = c.centroid;
            }
          }
          dispatchGoal(ext_target, map_from_base.translation(), now_ros, now_mono);
        }
      }
      if (active_goal_.has_value()) {
        geometry_msgs::msg::PointStamped wp;
        wp.header.frame_id = global_frame_;
        wp.header.stamp = now_ros;
        wp.point.x = active_goal_->position.x();
        wp.point.y = active_goal_->position.y();
        wp.point.z = active_goal_->position.z();
        way_point_pub_->publish(wp);
      }
      return;
    }

    if (!sel.robot_localized_on_terrain || sel.reachable_node_count < 10u) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 3000,
        "Waiting for connected terrain under robot (localized=%d, reachable_nodes=%zu, total_nodes=%zu).",
        sel.robot_localized_on_terrain ? 1 : 0,
        sel.reachable_node_count,
        latest_snapshot_->fine_terrain() ? latest_snapshot_->fine_terrain()->nodes().size() : 0u);
      return;
    }

    if (!sel.best_target.has_value()) {
      if (active_goal_.has_value()) {
        // Never count down exploration completion while the robot is still
        // moving toward its last goal; wait until it arrives and scans first.
        empty_frontier_cycles_ = 0;
        geometry_msgs::msg::PointStamped wp;
        wp.header.frame_id = global_frame_;
        wp.header.stamp = now_ros;
        wp.point.x = active_goal_->position.x();
        wp.point.y = active_goal_->position.y();
        wp.point.z = active_goal_->position.z();
        way_point_pub_->publish(wp);
        return;
      }
      ++empty_frontier_cycles_;
      RCLCPP_INFO(
        get_logger(),
        "No valid frontier target (cycle %zu/%zu): reachable=%zu frontiers=%zu "
        "raw_clusters=%zu rej_clear=%zu rej_bl=%zu rej_dist=%zu active_goal=0 dispatched=%zu",
        empty_frontier_cycles_, finish_consecutive_empty_cycles_,
        sel.reachable_node_count, sel.frontier_node_count, sel.raw_cluster_count,
        sel.rejected_by_clearance_count, sel.rejected_by_blacklist_count,
        sel.rejected_by_min_dist_count, dispatched_goal_count_);
      const std::size_t required_empty =
        (dispatched_goal_count_ == 0u) ?
        std::max<std::size_t>(finish_consecutive_empty_cycles_ * 3u, 15u) :
        finish_consecutive_empty_cycles_;
      if (empty_frontier_cycles_ >= required_empty) {
        finished_ = true;
        std_msgs::msg::Bool done_msg;
        done_msg.data = true;
        exploration_finish_pub_->publish(done_msg);
        RCLCPP_INFO(
          get_logger(),
          "Multilayer autonomous exploration COMPLETE (reachable_nodes=%zu).",
          sel.reachable_node_count);
        if (auto_export_on_finish_ && !export_grid_map_path_.empty()) {
          std_msgs::msg::String exp_msg;
          exp_msg.data = export_grid_map_path_;
          export_grid_map_pub_->publish(exp_msg);
          RCLCPP_INFO(
            get_logger(), "Requested online GridMap export to: %s",
            export_grid_map_path_.c_str());
        }
      }
      return;
    }

    empty_frontier_cycles_ = 0;

    // Decide whether to dispatch a new goal. Switch early once the active goal
    // has been held for at least min_goal_hold_sec_, its 2.5m frontier/goal
    // neighborhood has no remaining frontier points, and the next TSP target
    // is distinct (within sensor coverage distance).
    bool should_dispatch = !active_goal_.has_value();
    if (!should_dispatch && active_goal_.has_value() &&
      (now_mono - active_goal_->sent_time_sec) >= min_goal_hold_sec_)
    {
      bool still_has_nearby_frontier = false;
      for (const auto & fp : sel.all_frontier_points) {
        const float dxy_goal = (fp.head<2>() - active_goal_->position.head<2>()).norm();
        const float dz_goal = std::fabs(fp.z() - active_goal_->position.z());
        const float dxy_cent = (fp.head<2>() - active_goal_->centroid.head<2>()).norm();
        const float dz_cent = std::fabs(fp.z() - active_goal_->centroid.z());
        if ((dxy_goal <= 2.5f && dz_goal <= 0.6f) ||
          (dxy_cent <= 2.5f && dz_cent <= 0.6f))
        {
          still_has_nearby_frontier = true;
          break;
        }
      }
      const Eigen::Vector3d robot_pos = map_from_base.translation();
      const double dist_to_active =
        (robot_pos.head<2>() - active_goal_->position.cast<double>().head<2>()).norm();
      const double next_delta =
        (sel.best_target->goal_position - active_goal_->position).norm();
      if (!still_has_nearby_frontier && next_delta > 1.5 && dist_to_active <= 12.0) {
        RCLCPP_INFO(
          get_logger(),
          "Active frontier already observed (dist=%.2f m); switching to next TSP target.",
          dist_to_active);
        blacklistActiveGoal(*active_goal_, now_mono, visited_goal_ttl_sec_);
        should_dispatch = true;
      }
    }

    if (should_dispatch) {
      if (sel.used_fallback_small_clusters) {
        RCLCPP_INFO(
          get_logger(),
          "Primary frontiers cleared; dispatching fallback doorway/corner sweep (tour=%zu).",
          sel.tour_order.size());
      }
      dispatchGoal(*sel.best_target, map_from_base.translation(), now_ros, now_mono);
    } else if (active_goal_.has_value()) {
      // Keep /way_point fresh in WebControl while actively navigating to the goal.
      geometry_msgs::msg::PointStamped wp;
      wp.header.frame_id = global_frame_;
      wp.header.stamp = now_ros;
      wp.point.x = active_goal_->position.x();
      wp.point.y = active_goal_->position.y();
      wp.point.z = active_goal_->position.z();
      way_point_pub_->publish(wp);
    }
  }

  struct ActiveGoalState
  {
    std::uint64_t seq{0};
    Eigen::Vector3f position{Eigen::Vector3f::Zero()};
    Eigen::Vector3f centroid{Eigen::Vector3f::Zero()};
    double sent_time_sec{0.0};
    double last_progress_time_sec{0.0};
    Eigen::Vector3d last_progress_pos{Eigen::Vector3d::Zero()};
  };

  void onAssignedFrontier(const geometry_msgs::msg::PoseStamped::ConstSharedPtr msg)
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    pending_assigned_frontier_ = *msg;
  }

  void publishFrontierCandidates(
    const FrontierSelectionResult & sel,
    const Eigen::Isometry3d & map_from_base,
    const rclcpp::Time & stamp)
  {
    if (!frontier_candidates_pub_ || frontier_candidates_pub_->get_subscription_count() == 0u) {
      return;
    }
    const auto & t = map_from_base.translation();
    const double yaw = std::atan2(map_from_base.linear()(1, 0), map_from_base.linear()(0, 0));
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{\"frame_id\":\"" << global_frame_ << "\""
        << ",\"stamp\":" << stamp.seconds()
        << ",\"localized\":" << (sel.robot_localized_on_terrain ? "true" : "false")
        << ",\"reachable_nodes\":" << sel.reachable_node_count
        << ",\"frontier_nodes\":" << sel.frontier_node_count
        << ",\"robot_pose\":[" << t.x() << "," << t.y() << "," << t.z() << "," << yaw << "]"
        << ",\"has_active_goal\":" << (active_goal_.has_value() ? "true" : "false");
    if (active_goal_.has_value()) {
      oss << ",\"active_goal\":["
          << active_goal_->position.x() << ","
          << active_goal_->position.y() << ","
          << active_goal_->position.z() << "]";
    }
    oss << ",\"clusters\":[";
    for (std::size_t i = 0; i < sel.clusters.size(); ++i) {
      const auto & c = sel.clusters[i];
      if (i > 0) {
        oss << ",";
      }
      oss << "{\"id\":" << c.id
          << ",\"gain\":" << c.frontier_points.size()
          << ",\"graph_dist\":" << c.graph_distance_m
          << ",\"score\":" << c.score
          << ",\"centroid\":[" << c.centroid.x() << "," << c.centroid.y() << "," << c.centroid.z() << "]"
          << ",\"goal\":[" << c.goal_position.x() << "," << c.goal_position.y() << "," << c.goal_position.z() << "," << c.goal_yaw << "]}";
    }
    oss << "]}";
    std_msgs::msg::String msg;
    msg.data = oss.str();
    frontier_candidates_pub_->publish(msg);
  }

  void blacklistGoal(
    const Eigen::Vector3f & pos,
    double now_mono,
    double ttl_sec = -1.0)
  {
    const double effective_ttl =
      (ttl_sec >= 0.0) ? ttl_sec : explorer_.config().blacklist_ttl_sec;
    BlacklistedGoal bg;
    bg.position = pos;
    bg.expire_time_sec = (effective_ttl > 0.0) ? (now_mono + effective_ttl) : 0.0;
    blacklist_.push_back(bg);
  }

  void blacklistActiveGoal(
    const ActiveGoalState & goal,
    double now_mono,
    double ttl_sec = -1.0)
  {
    blacklistGoal(goal.position, now_mono, ttl_sec);
    if ((goal.centroid - goal.position).head<2>().norm() > 0.30f) {
      blacklistGoal(goal.centroid, now_mono, ttl_sec);
    }
  }

  void cancelActiveGoal()
  {
    if (active_goal_handle_ && p2p_client_) {
      p2p_client_->async_cancel_goal(active_goal_handle_);
      active_goal_handle_.reset();
    }
  }

  void dispatchGoal(
    const FrontierCluster & target,
    const Eigen::Vector3d & current_robot_pos,
    const rclcpp::Time & now_ros,
    double now_mono)
  {
    // Publish /way_point for WebControl / RViz visibility regardless of action state.
    geometry_msgs::msg::PointStamped wp;
    wp.header.frame_id = global_frame_;
    wp.header.stamp = now_ros;
    wp.point.x = target.goal_position.x();
    wp.point.y = target.goal_position.y();
    wp.point.z = target.goal_position.z();
    way_point_pub_->publish(wp);

    if (!p2p_client_->action_server_is_ready()) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 3000,
        "Waiting for %s action server...", p2p_action_name_.c_str());
      return;
    }

    PToPMoveBase::Goal goal_msg;
    goal_msg.target_pose.header.frame_id = global_frame_;
    goal_msg.target_pose.header.stamp = now_ros;
    goal_msg.target_pose.pose.position.x = target.goal_position.x();
    goal_msg.target_pose.pose.position.y = target.goal_position.y();
    goal_msg.target_pose.pose.position.z =
      target.goal_position.z() + segmenter_.config().base_contact_height;
    goal_msg.target_pose.pose.orientation = yawToQuaternion(target.goal_yaw);

    const std::uint64_t this_seq = ++active_goal_seq_;
    ActiveGoalState state;
    state.seq = this_seq;
    state.position = target.goal_position;
    state.centroid = target.centroid;
    state.sent_time_sec = now_mono;
    state.last_progress_time_sec = now_mono;
    state.last_progress_pos = current_robot_pos;
    active_goal_ = state;

    auto send_opts = rclcpp_action::Client<PToPMoveBase>::SendGoalOptions();
    send_opts.goal_response_callback =
      [this, this_seq](const P2PGoalHandle::SharedPtr & handle) {
        if (this_seq != active_goal_seq_) {
          return;
        }
        if (!handle) {
          RCLCPP_WARN(get_logger(), "Frontier goal rejected by p2p_move_base.");
          if (active_goal_.has_value() && active_goal_->seq == this_seq) {
            blacklistActiveGoal(*active_goal_, monoNowSec());
            active_goal_.reset();
          }
          return;
        }
        active_goal_handle_ = handle;
      };
    send_opts.result_callback =
      [this, this_seq](const P2PGoalHandle::WrappedResult & res) {
        // Ignore terminal callbacks from superseded/preempted older goals so
        // seamless goal preemption NEVER blacklists or clears the new goal.
        if (this_seq != active_goal_seq_) {
          return;
        }
        if (res.code == rclcpp_action::ResultCode::ABORTED) {
          RCLCPP_WARN(
            get_logger(),
            "p2p_move_base aborted frontier goal (%.2f, %.2f, %.2f); blacklisting.",
            active_goal_ ? active_goal_->position.x() : 0.0f,
            active_goal_ ? active_goal_->position.y() : 0.0f,
            active_goal_ ? active_goal_->position.z() : 0.0f);
          if (active_goal_.has_value()) {
            blacklistActiveGoal(*active_goal_, monoNowSec());
          }
        } else if (res.code == rclcpp_action::ResultCode::SUCCEEDED) {
          if (active_goal_.has_value()) {
            blacklistActiveGoal(*active_goal_, monoNowSec(), visited_goal_ttl_sec_);
          }
        }
        active_goal_.reset();
        active_goal_handle_.reset();
      };

    p2p_client_->async_send_goal(goal_msg, send_opts);
    ++dispatched_goal_count_;
    RCLCPP_INFO(
      get_logger(),
      "Dispatched multilayer frontier goal: (%.2f, %.2f, %.2f) yaw=%.1f deg "
      "cluster=%zu graph_dist=%.2f m score=%.2f",
      target.goal_position.x(), target.goal_position.y(), target.goal_position.z(),
      target.goal_yaw * 180.0 / 3.14159265358979323846,
      target.frontier_points.size(), target.graph_distance_m, target.score);
  }

  void publishFrontierMarkers(
    const FrontierSelectionResult & sel,
    const rclcpp::Time & stamp)
  {
    visualization_msgs::msg::MarkerArray arr;
    visualization_msgs::msg::Marker clear_m;
    clear_m.header.frame_id = global_frame_;
    clear_m.header.stamp = stamp;
    clear_m.action = visualization_msgs::msg::Marker::DELETEALL;
    arr.markers.push_back(clear_m);

    int id = 1;
    for (const auto & c : sel.clusters) {
      visualization_msgs::msg::Marker m;
      m.header.frame_id = global_frame_;
      m.header.stamp = stamp;
      m.ns = "frontier_clusters";
      m.id = id++;
      m.type = visualization_msgs::msg::Marker::SPHERE;
      m.action = visualization_msgs::msg::Marker::ADD;
      m.pose.position.x = c.goal_position.x();
      m.pose.position.y = c.goal_position.y();
      m.pose.position.z = c.goal_position.z() + 0.15;
      m.pose.orientation.w = 1.0;
      const bool is_best = sel.best_target.has_value() && sel.best_target->id == c.id;
      const double scale = is_best ? 0.45 : 0.28;
      m.scale.x = scale;
      m.scale.y = scale;
      m.scale.z = scale;
      m.color.r = is_best ? 1.0f : 0.1f;
      m.color.g = is_best ? 0.85f : 0.85f;
      m.color.b = is_best ? 0.0f : 1.0f;
      m.color.a = 0.9f;
      arr.markers.push_back(m);
    }
    frontier_markers_pub_->publish(arr);
  }

  // Parameters
  std::string node_mode_{"combined"};
  bool run_mapper_{true};
  bool run_explorer_{true};
  std::string mapping_backend_{"voxel"};
  bool use_voxel_backend_{true};
  std::string global_frame_{"map"};
  std::string robot_base_frame_;
  std::string sensor_frame_;
  double sensor_height_offset_{0.3075};
  bool external_goal_assignment_{false};
  std::string frontier_candidates_topic_;
  std::string assigned_frontier_topic_;
  std::string lidar_topic_;
  std::string odom_topic_;
  std::string map_path_topic_;
  std::string ground_cloud_topic_;
  std::string obstacle_cloud_topic_;
  std::string frontier_cloud_topic_;
  std::string way_point_topic_;
  std::string exploration_finish_topic_;
  std::string export_grid_map_topic_;
  std::string export_grid_map_path_;
  std::string p2p_action_name_;
  bool use_planner_snapshot_{false};
  std::string planner_snapshot_topic_;
  double plan_rate_hz_{1.0};
  double goal_reached_radius_m_{0.80};
  double visited_goal_ttl_sec_{600.0};
  double min_goal_hold_sec_{2.5};
  double goal_timeout_sec_{30.0};
  double goal_stall_sec_{8.0};
  double goal_stall_min_progress_m_{0.25};
  std::size_t finish_consecutive_empty_cycles_{5};
  bool auto_export_on_finish_{true};

  // Core algorithm modules
  PolarGroundSegmenter segmenter_;
  MultilayerSubmapManager submap_manager_;
  VoxelOccupancySubmapManager voxel_submap_manager_;
  TraversableFrontierExplorer explorer_;
  grid_global_planner::OfflineStaticMapOptions grid_opts_;

  // State
  mutable std::mutex state_mutex_;
  bool have_base_odom_{false};
  Eigen::Isometry3d latest_map_from_base_{Eigen::Isometry3d::Identity()};
  std::vector<Eigen::Isometry3d> latest_keyframe_poses_;
  std::size_t last_inserted_keyframe_idx_{0};
  Eigen::Isometry3d last_inserted_pose_{Eigen::Isometry3d::Identity()};
  std::size_t inserted_scan_count_{0};
  bool map_dirty_{false};
  bool publish_empty_clouds_{false};
  bool reset_explorer_state_{false};
  std::vector<Eigen::Vector3f> external_ground_pts_;
  std::vector<Eigen::Vector3f> external_obstacle_pts_;
  bool external_ground_received_{false};
  bool external_obstacle_received_{false};
  std_msgs::msg::ByteMultiArray::ConstSharedPtr pending_planner_snapshot_;
  bool planner_snapshot_dirty_{false};

  std::optional<geometry_msgs::msg::PoseStamped> pending_assigned_frontier_;
  std::shared_ptr<const grid_global_planner::MapSnapshot> latest_snapshot_;
  std::vector<BlacklistedGoal> blacklist_;
  std::uint64_t active_goal_seq_{0};
  std::optional<ActiveGoalState> active_goal_;
  P2PGoalHandle::SharedPtr active_goal_handle_;
  std::size_t empty_frontier_cycles_{0};
  std::size_t dispatched_goal_count_{0};
  bool finished_{false};

  // ROS interfaces
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr external_ground_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr external_obstacle_sub_;
  rclcpp::Subscription<std_msgs::msg::ByteMultiArray>::SharedPtr planner_snapshot_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr map_path_sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr ground_cloud_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr obstacle_cloud_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr frontier_cloud_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr way_point_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr exploration_finish_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr export_grid_map_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr frontier_markers_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr frontier_candidates_pub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr assigned_frontier_sub_;
  rclcpp_action::Client<PToPMoveBase>::SharedPtr p2p_client_;
  rclcpp::TimerBase::SharedPtr explore_timer_;
};

}  // namespace multilayer_exploration

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<multilayer_exploration::MultilayerExplorerNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
