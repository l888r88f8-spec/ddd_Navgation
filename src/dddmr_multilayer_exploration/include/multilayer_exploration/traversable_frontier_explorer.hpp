#ifndef MULTILAYER_EXPLORATION__TRAVERSABLE_FRONTIER_EXPLORER_HPP_
#define MULTILAYER_EXPLORATION__TRAVERSABLE_FRONTIER_EXPLORER_HPP_

#include "grid_global_planner/distance_field.h"
#include "grid_global_planner/map_snapshot.h"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstddef>
#include <optional>
#include <vector>

namespace multilayer_exploration
{

struct FrontierExplorerConfig
{
  // Minimum obstacle clearance required to traverse/target a frontier goal.
  // Override per vehicle (diff_drive ~= 0.55m, ackermann ~= 0.65m).
  double min_obstacle_clearance_m{0.55};

  // A boundary cell closer than this to a static/dynamic obstacle is treated as
  // a wall/drop-off edge rather than an open explorable frontier.
  double wall_adjacency_clearance_m{0.40};

  // Vertical separation threshold to treat two cells/frontiers as the same deck.
  double same_layer_dz_m{0.45};

  // 3D same-layer frontier clustering & splitting parameters.
  double cluster_radius_m{0.65};
  std::size_t min_cluster_cells{8};
  std::size_t fallback_min_cluster_cells{4};
  double max_cluster_span_m{6.0};

  // Hierarchical local-first + Open-Loop TSP routing parameters.
  double local_horizon_m{12.0};
  std::size_t max_tsp_clusters{18};

  // Goal placement and utility weights.
  double min_goal_distance_m{0.60};
  double stand_off_distance_m{0.60};
  double gain_weight{2.0};
  double distance_weight{0.20};
  double heading_weight{0.50};
  double layer_switch_penalty{2.0};

  // Failure blacklist radius & TTL.
  double blacklist_radius_m{1.2};
  double blacklist_ttl_sec{90.0};
};

struct BlacklistedGoal
{
  Eigen::Vector3f position{Eigen::Vector3f::Zero()};
  double expire_time_sec{0.0};
};

struct FrontierCluster
{
  std::size_t id{0};
  std::vector<Eigen::Vector3f> frontier_points;
  Eigen::Vector3f centroid{Eigen::Vector3f::Zero()};
  Eigen::Vector3f goal_position{Eigen::Vector3f::Zero()};
  double goal_yaw{0.0};
  double graph_distance_m{0.0};
  double score{0.0};
  grid_global_planner::TerrainNodeId goal_node_id{
    grid_global_planner::kInvalidTerrainNodeId};
};

struct FrontierSelectionResult
{
  std::vector<FrontierCluster> clusters;
  std::vector<std::size_t> tour_order;
  std::vector<Eigen::Vector3f> all_frontier_points;
  std::optional<FrontierCluster> best_target;
  std::size_t reachable_node_count{0};
  std::size_t frontier_node_count{0};
  std::size_t raw_cluster_count{0};
  std::size_t rejected_by_clearance_count{0};
  std::size_t rejected_by_blacklist_count{0};
  std::size_t rejected_by_min_dist_count{0};
  bool used_relaxed_clearance{false};
  bool used_fallback_small_clusters{false};
  bool robot_localized_on_terrain{false};
};

class TraversableFrontierExplorer
{
public:
  explicit TraversableFrontierExplorer(
    const FrontierExplorerConfig & config = FrontierExplorerConfig{});

  void setConfig(const FrontierExplorerConfig & config);
  const FrontierExplorerConfig & config() const noexcept {return config_;}

  // Extract reachable multilayer traversable frontiers from the unified
  // MapSnapshot, cluster them per layer, pull target poses back to safe
  // interior nodes, and select the highest-utility target.
  FrontierSelectionResult extractAndSelect(
    const grid_global_planner::MapSnapshot & snapshot,
    const Eigen::Isometry3d & map_from_base,
    double base_contact_height,
    const std::vector<BlacklistedGoal> & blacklist,
    double now_sec) const;

private:
  FrontierExplorerConfig config_;
};

}  // namespace multilayer_exploration

#endif  // MULTILAYER_EXPLORATION__TRAVERSABLE_FRONTIER_EXPLORER_HPP_
