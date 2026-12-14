#include "multilayer_exploration/traversable_frontier_explorer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace multilayer_exploration
{
namespace
{

constexpr std::array<std::pair<std::int64_t, std::int64_t>, 4> kCardinalOffsets = {{
  {1, 0}, {-1, 0}, {0, 1}, {0, -1}
}};

double nodeClearance(
  const grid_global_planner::ObstacleDistanceField * field,
  grid_global_planner::TerrainNodeId id) noexcept
{
  if (field == nullptr) {
    return std::numeric_limits<double>::infinity();
  }
  if (!field->IsTraversable(id)) {
    return 0.0;
  }
  const double d = field->DistanceM(id);
  if (!std::isfinite(d)) {
    // Traversable node with no observed obstacle within truncation radius.
    return field->truncation_distance_m();
  }
  return d;
}

bool isBlacklisted(
  const Eigen::Vector3f & pt,
  const std::vector<BlacklistedGoal> & blacklist,
  double now_sec,
  double radius_m,
  double same_layer_dz_m)
{
  const double r2 = radius_m * radius_m;
  for (const auto & item : blacklist) {
    if (item.expire_time_sec > 0.0 && now_sec > item.expire_time_sec) {
      continue;
    }
    const double dx = static_cast<double>(pt.x() - item.position.x());
    const double dy = static_cast<double>(pt.y() - item.position.y());
    const double dz = std::fabs(static_cast<double>(pt.z() - item.position.z()));
    if (dx * dx + dy * dy <= r2 && dz <= std::max(0.8, same_layer_dz_m)) {
      return true;
    }
  }
  return false;
}

grid_global_planner::TerrainNodeId findRobotTerrainNode(
  const grid_global_planner::TerrainSnapshot & terrain,
  double rx,
  double ry,
  double r_ground_z,
  double max_z_diff)
{
  const double res = terrain.resolution();
  const auto cx = static_cast<std::int64_t>(std::floor((rx - terrain.origin_x()) / res));
  const auto cy = static_cast<std::int64_t>(std::floor((ry - terrain.origin_y()) / res));

  grid_global_planner::TerrainNodeId best_id = grid_global_planner::kInvalidTerrainNodeId;
  double best_cost = std::numeric_limits<double>::infinity();

  for (int rad = 0; rad <= 12; ++rad) {
    for (int dx = -rad; dx <= rad; ++dx) {
      for (int dy = -rad; dy <= rad; ++dy) {
        if (rad > 0 && std::abs(dx) < rad && std::abs(dy) < rad) {
          continue;
        }
        const auto * ids = terrain.FindNodesInCell(
          grid_global_planner::FineCellIndex{cx + dx, cy + dy});
        if (ids == nullptr) {
          continue;
        }
        for (const auto id : *ids) {
          const auto * node = terrain.FindNode(id);
          if (node == nullptr || !node->IsSupported()) {
            continue;
          }
          const double dz = std::fabs(node->representative.z - r_ground_z);
          if (dz > max_z_diff) {
            continue;
          }
          const double dxy = std::hypot(node->representative.x - rx, node->representative.y - ry);
          const double cost = dxy + 2.0 * dz;
          if (cost < best_cost) {
            best_cost = cost;
            best_id = id;
          }
        }
      }
    }
    if (best_id != grid_global_planner::kInvalidTerrainNodeId) {
      return best_id;
    }
  }
  return best_id;
}

// Returns true if cell already contains a same-layer node that closes off this
// edge:
//  - a prohibited obstacle/wall node, OR
//  - a supported terrain node that is either already reachable OR lies inside
//    the wall-adjacency buffer strip (clearance < wall_adjacency_clearance_m).
// An empty cell, an unconfirmed/unknown cell, or a disconnected same-layer
// sparse LiDAR ring (clearance >= wall_adjacency_clearance_m, not reachable)
// returns false so the boundary stays an active frontier.
bool isSameLayerNeighborClosed(
  const grid_global_planner::TerrainSnapshot & terrain,
  const grid_global_planner::ObstacleDistanceField * dist_field,
  const std::unordered_set<grid_global_planner::TerrainNodeId> & reachable_set,
  const grid_global_planner::FineCellIndex & cell,
  double ref_z,
  double same_layer_dz_m,
  double wall_adjacency_clearance_m)
{
  const auto * ids = terrain.FindNodesInCell(cell);
  if (ids == nullptr) {
    return false;
  }
  for (const auto id : *ids) {
    const auto * n = terrain.FindNode(id);
    if (n == nullptr || std::fabs(n->representative.z - ref_z) > same_layer_dz_m) {
      continue;
    }
    if (n->status == grid_global_planner::TerrainStatus::kProhibited) {
      return true;
    }
    if (n->IsSupported()) {
      if (reachable_set.count(id) > 0u ||
        nodeClearance(dist_field, id) < wall_adjacency_clearance_m)
      {
        return true;
      }
    }
  }
  return false;
}

// Returns true if looking 1-2 cells in direction (dx, dy) hits:
//  1) an already-observed surface at a DIFFERENT height (0.12..1.2 m) — a known
//     geometric drop-off or ramp side wall, NOT unexplored space; OR
//  2) a SAME-height surface that is ALREADY reachable — a tiny 1-cell interior
//     scan hole inside an already-explored room.
// Crucially, if a same-height surface 2 cells away is NOT reachable (e.g. a
// sparse distant LiDAR scan ring down an unexplored corridor), this returns
// false so the gap edge stays an active frontier and the robot advances to
// densify and connect the corridor.
bool hasKnownDropOffOrStepInDirection(
  const grid_global_planner::TerrainSnapshot & terrain,
  const std::unordered_set<grid_global_planner::TerrainNodeId> & reachable_set,
  const grid_global_planner::FineCellIndex & origin_cell,
  std::int64_t dx,
  std::int64_t dy,
  double ref_z,
  double min_step_dz_m = 0.12,
  double max_step_dz_m = 1.2)
{
  // Probe up to 3 cells (0.6m) for a different-height deck/ramp drop-off across
  // a guardrail strip, and up to 2 cells (0.4m) for tiny same-height interior holes.
  for (std::int64_t step = 1; step <= 3; ++step) {
    const grid_global_planner::FineCellIndex probe{
      origin_cell.x + dx * step,
      origin_cell.y + dy * step
    };
    const auto * ids = terrain.FindNodesInCell(probe);
    if (ids == nullptr) {
      continue;
    }
    for (const auto id : *ids) {
      const auto * n = terrain.FindNode(id);
      if (n == nullptr) {
        continue;
      }
      const double dz = std::fabs(n->representative.z - ref_z);
      if (dz >= min_step_dz_m && dz <= max_step_dz_m) {
        return true;
      }
      if (step <= 2 && dz < min_step_dz_m && reachable_set.count(id) > 0u) {
        return true;
      }
    }
  }
  return false;
}

// Recursively bisect overly wide frontier clusters along their principal XY
// axis (FUEL-style PCA splitting) so a 15-25 m curved boundary becomes several
// compact viewpoints and never hides room doorways or corners.
void splitLargeCluster(
  const grid_global_planner::TerrainSnapshot & terrain,
  const std::vector<grid_global_planner::TerrainNodeId> & members,
  double max_span_m,
  std::size_t min_piece_cells,
  int depth,
  std::vector<std::vector<grid_global_planner::TerrainNodeId>> & out)
{
  if (members.size() < 2u * min_piece_cells || max_span_m <= 0.0 || depth >= 6) {
    out.push_back(members);
    return;
  }

  double min_x = std::numeric_limits<double>::infinity();
  double max_x = -std::numeric_limits<double>::infinity();
  double min_y = std::numeric_limits<double>::infinity();
  double max_y = -std::numeric_limits<double>::infinity();
  double sum_x = 0.0;
  double sum_y = 0.0;
  std::size_t count = 0u;

  for (const auto id : members) {
    const auto * n = terrain.FindNode(id);
    if (n == nullptr) {
      continue;
    }
    const double x = n->representative.x;
    const double y = n->representative.y;
    min_x = std::min(min_x, x);
    max_x = std::max(max_x, x);
    min_y = std::min(min_y, y);
    max_y = std::max(max_y, y);
    sum_x += x;
    sum_y += y;
    ++count;
  }

  if (count < 2u * min_piece_cells) {
    out.push_back(members);
    return;
  }

  const double span = std::hypot(max_x - min_x, max_y - min_y);
  if (span <= max_span_m) {
    out.push_back(members);
    return;
  }

  const double mx = sum_x / static_cast<double>(count);
  const double my = sum_y / static_cast<double>(count);
  double cxx = 0.0;
  double cxy = 0.0;
  double cyy = 0.0;
  for (const auto id : members) {
    const auto * n = terrain.FindNode(id);
    if (n == nullptr) {
      continue;
    }
    const double dx = n->representative.x - mx;
    const double dy = n->representative.y - my;
    cxx += dx * dx;
    cxy += dx * dy;
    cyy += dy * dy;
  }
  const double theta = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
  const double vx = std::cos(theta);
  const double vy = std::sin(theta);

  std::vector<grid_global_planner::TerrainNodeId> left;
  std::vector<grid_global_planner::TerrainNodeId> right;
  left.reserve(members.size() / 2u + 1u);
  right.reserve(members.size() / 2u + 1u);
  for (const auto id : members) {
    const auto * n = terrain.FindNode(id);
    if (n == nullptr) {
      continue;
    }
    const double proj = (n->representative.x - mx) * vx + (n->representative.y - my) * vy;
    if (proj < 0.0) {
      left.push_back(id);
    } else {
      right.push_back(id);
    }
  }

  if (left.size() < min_piece_cells || right.size() < min_piece_cells) {
    out.push_back(members);
    return;
  }
  splitLargeCluster(terrain, left, max_span_m, min_piece_cells, depth + 1, out);
  splitLargeCluster(terrain, right, max_span_m, min_piece_cells, depth + 1, out);
}

// Solve the Open-Loop Traveling Salesman Problem (fixed robot start, free end)
// using multi-start nearest-neighbor followed by exact open-loop 2-opt.
std::vector<std::size_t> solveOpenLoopTsp2Opt(
  const std::vector<double> & start_cost,
  const std::vector<std::vector<double>> & pair_cost)
{
  const std::size_t k = start_cost.size();
  if (k == 0u) {
    return {};
  }
  if (k == 1u) {
    return {0u};
  }

  auto tourCost = [&](const std::vector<std::size_t> & order) -> double {
    double total = start_cost[order[0]];
    for (std::size_t i = 0; i + 1u < k; ++i) {
      total += pair_cost[order[i]][order[i + 1u]];
    }
    return total;
  };

  std::vector<std::size_t> best_order;
  double best_total = std::numeric_limits<double>::infinity();

  for (std::size_t first = 0u; first < k; ++first) {
    std::vector<std::size_t> order;
    order.reserve(k);
    std::vector<std::uint8_t> used(k, 0u);
    order.push_back(first);
    used[first] = 1u;

    for (std::size_t step = 1u; step < k; ++step) {
      const std::size_t prev = order.back();
      std::size_t next = k;
      double best_d = std::numeric_limits<double>::infinity();
      for (std::size_t cand = 0u; cand < k; ++cand) {
        if (used[cand] != 0u) {
          continue;
        }
        const double d = pair_cost[prev][cand];
        if (d < best_d) {
          best_d = d;
          next = cand;
        }
      }
      if (next == k) {
        break;
      }
      order.push_back(next);
      used[next] = 1u;
    }

    // Polish open-loop path with 2-opt reversals (symmetric pair_cost).
    bool improved = true;
    int iter = 0;
    while (improved && iter < 64) {
      improved = false;
      ++iter;
      for (std::size_t a = 0u; a + 1u < k; ++a) {
        for (std::size_t b = a + 1u; b < k; ++b) {
          const double cur_a = (a == 0u) ?
            start_cost[order[0]] : pair_cost[order[a - 1u]][order[a]];
          const double cur_b = (b + 1u < k) ?
            pair_cost[order[b]][order[b + 1u]] : 0.0;
          const double new_a = (a == 0u) ?
            start_cost[order[b]] : pair_cost[order[a - 1u]][order[b]];
          const double new_b = (b + 1u < k) ?
            pair_cost[order[a]][order[b + 1u]] : 0.0;
          if (new_a + new_b + 1e-6 < cur_a + cur_b) {
            std::reverse(order.begin() + static_cast<std::ptrdiff_t>(a),
              order.begin() + static_cast<std::ptrdiff_t>(b + 1u));
            improved = true;
          }
        }
      }
    }

    const double total = tourCost(order);
    if (total < best_total) {
      best_total = total;
      best_order = std::move(order);
    }
  }
  return best_order;
}

}  // namespace

TraversableFrontierExplorer::TraversableFrontierExplorer(
  const FrontierExplorerConfig & config)
{
  setConfig(config);
}

void TraversableFrontierExplorer::setConfig(const FrontierExplorerConfig & config)
{
  config_ = config;
  config_.min_obstacle_clearance_m = std::max(0.10, config_.min_obstacle_clearance_m);
  config_.wall_adjacency_clearance_m = std::max(0.10, config_.wall_adjacency_clearance_m);
  config_.same_layer_dz_m = std::max(0.15, config_.same_layer_dz_m);
  config_.cluster_radius_m = std::max(0.20, config_.cluster_radius_m);
  config_.min_cluster_cells = std::max<std::size_t>(1, config_.min_cluster_cells);
  config_.fallback_min_cluster_cells =
    std::min(config_.fallback_min_cluster_cells, config_.min_cluster_cells);
  config_.max_cluster_span_m = std::max(0.0, config_.max_cluster_span_m);
  config_.local_horizon_m = std::max(2.0, config_.local_horizon_m);
  config_.max_tsp_clusters = std::clamp<std::size_t>(config_.max_tsp_clusters, 2u, 32u);
  config_.min_goal_distance_m = std::max(0.10, config_.min_goal_distance_m);
  config_.stand_off_distance_m = std::max(0.0, config_.stand_off_distance_m);
  config_.blacklist_radius_m = std::max(0.20, config_.blacklist_radius_m);
}

FrontierSelectionResult TraversableFrontierExplorer::extractAndSelect(
  const grid_global_planner::MapSnapshot & snapshot,
  const Eigen::Isometry3d & map_from_base,
  double base_contact_height,
  const std::vector<BlacklistedGoal> & blacklist,
  double now_sec) const
{
  FrontierSelectionResult result;
  if (!snapshot.IsReady() || snapshot.fine_terrain() == nullptr) {
    return result;
  }

  const auto & terrain = *snapshot.fine_terrain();
  const auto * dist_field = snapshot.distance_field().get();
  const std::size_t num_nodes = terrain.nodes().size();
  if (num_nodes == 0u) {
    return result;
  }

  const Eigen::Vector3d body_up = map_from_base.linear().col(2);
  const Eigen::Vector3d contact_pos =
    map_from_base.translation() - body_up * base_contact_height;
  const double rx = contact_pos.x();
  const double ry = contact_pos.y();
  const double rz = contact_pos.z();
  const double robot_yaw = std::atan2(
    map_from_base.linear()(1, 0), map_from_base.linear()(0, 0));

  const auto start_id = findRobotTerrainNode(terrain, rx, ry, rz, 1.0);
  if (start_id == grid_global_planner::kInvalidTerrainNodeId) {
    return result;
  }
  result.robot_localized_on_terrain = true;

  // 1. Multilayer Dijkstra from the robot's current supported terrain node.
  const double start_clearance = nodeClearance(dist_field, start_id);
  const double traverse_clearance_floor = std::min(
    config_.min_obstacle_clearance_m,
    std::max(0.15, start_clearance * 0.8));

  std::unordered_map<grid_global_planner::TerrainNodeId, double> dist;
  dist.reserve(num_nodes);
  using QueueItem = std::pair<double, grid_global_planner::TerrainNodeId>;
  std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> pq;

  dist[start_id] = 0.0;
  pq.emplace(0.0, start_id);

  std::vector<grid_global_planner::TerrainNodeId> reachable_nodes;
  reachable_nodes.reserve(num_nodes / 2);

  while (!pq.empty()) {
    const auto [d, u] = pq.top();
    pq.pop();
    const auto du_it = dist.find(u);
    if (du_it == dist.end() || d > du_it->second) {
      continue;
    }
    const auto * u_node = terrain.FindNode(u);
    if (u_node == nullptr) {
      continue;
    }
    reachable_nodes.push_back(u);

    const auto * neighbors = terrain.ConnectedNeighbors(u);
    if (neighbors == nullptr) {
      continue;
    }
    for (const auto v : *neighbors) {
      const auto * v_node = terrain.FindNode(v);
      if (v_node == nullptr || !v_node->IsSupported()) {
        continue;
      }
      const double v_clear = nodeClearance(dist_field, v);
      // Allow moving away from tight starting spots, otherwise enforce clearance.
      const double required_clear = (d < 0.8) ?
        traverse_clearance_floor :
        config_.wall_adjacency_clearance_m;
      if (v_clear < required_clear) {
        continue;
      }
      const double step = std::sqrt(
        std::pow(v_node->representative.x - u_node->representative.x, 2) +
        std::pow(v_node->representative.y - u_node->representative.y, 2) +
        std::pow(v_node->representative.z - u_node->representative.z, 2));
      const double nd = d + step;
      const auto dv_it = dist.find(v);
      if (dv_it == dist.end() || nd < dv_it->second) {
        dist[v] = nd;
        pq.emplace(nd, v);
      }
    }
  }
  result.reachable_node_count = reachable_nodes.size();

  // Pre-index nodes that touch an explicit geometric height/normal discontinuity
  // (step/cliff or sharp normal kink, such as an unguarded ramp side drop-off)
  // so we never treat ramp drop-off edges as open frontiers. Note: a flat-floor
  // sparse LiDAR sampling gap (kDiscontinuous with |dz| < 0.08 m) is NOT a
  // drop-off and must remain explorable!
  std::unordered_set<grid_global_planner::TerrainNodeId> discontinuity_nodes;
  for (const auto & conn : terrain.connections()) {
    if (conn.status == grid_global_planner::ConnectionStatus::kInconsistentNormals) {
      discontinuity_nodes.insert(conn.source);
      discontinuity_nodes.insert(conn.target);
    } else if (conn.status == grid_global_planner::ConnectionStatus::kDiscontinuous) {
      const auto * src = terrain.FindNode(conn.source);
      const auto * dst = terrain.FindNode(conn.target);
      if (src != nullptr && dst != nullptr &&
        std::fabs(src->representative.z - dst->representative.z) >= 0.08)
      {
        discontinuity_nodes.insert(conn.source);
        discontinuity_nodes.insert(conn.target);
      }
    }
  }

  std::unordered_set<grid_global_planner::TerrainNodeId> reachable_set(
    reachable_nodes.begin(), reachable_nodes.end());

  // 2. Identify traversable frontier nodes:
  //    - Reachable on the connected terrain graph
  //    - Safe distance from obstacles/walls/drop-offs (>= wall_adjacency_clearance_m)
  //    - At least one 4-connected neighbor cell has NO same-layer terrain node
  //      AND is neither a known height drop-off nor a tiny interior hole.
  std::vector<grid_global_planner::TerrainNodeId> frontier_nodes;
  frontier_nodes.reserve(reachable_nodes.size() / 4);

  for (const auto u : reachable_nodes) {
    const auto * u_node = terrain.FindNode(u);
    if (u_node == nullptr) {
      continue;
    }
    const double u_clear = nodeClearance(dist_field, u);
    if (u_clear < config_.wall_adjacency_clearance_m) {
      continue;
    }
    // Never seed a frontier directly on a geometric cliff / ramp side drop-off.
    if (discontinuity_nodes.count(u) > 0u) {
      continue;
    }

    bool has_open_unknown_neighbor = false;
    for (const auto & [dx, dy] : kCardinalOffsets) {
      const grid_global_planner::FineCellIndex ncell{
        u_node->cell.x + dx, u_node->cell.y + dy};
      if (isSameLayerNeighborClosed(
          terrain, dist_field, reachable_set, ncell,
          u_node->representative.z, config_.same_layer_dz_m,
          config_.wall_adjacency_clearance_m))
      {
        continue;
      }
      if (hasKnownDropOffOrStepInDirection(
          terrain, reachable_set, u_node->cell, dx, dy, u_node->representative.z))
      {
        continue;
      }
      has_open_unknown_neighbor = true;
      break;
    }
    if (has_open_unknown_neighbor) {
      frontier_nodes.push_back(u);
      result.all_frontier_points.emplace_back(
        static_cast<float>(u_node->representative.x),
        static_cast<float>(u_node->representative.y),
        static_cast<float>(u_node->representative.z));
    }
  }

  if (frontier_nodes.empty()) {
    return result;
  }
  result.frontier_node_count = frontier_nodes.size();

  // 3. Cluster frontier nodes in 3D with strict same-layer dz gating, then
  //    split oversized clusters along their principal XY axis (FUEL-style) and
  //    separate primary vs fallback small clusters for two-stage completeness.
  const std::size_t nf = frontier_nodes.size();
  std::vector<std::uint8_t> visited(nf, 0u);
  const double r_cluster_sq = config_.cluster_radius_m * config_.cluster_radius_m;
  const std::size_t min_keep_cells =
    (config_.fallback_min_cluster_cells > 0u) ?
    std::min(config_.min_cluster_cells, config_.fallback_min_cluster_cells) :
    config_.min_cluster_cells;

  std::vector<std::vector<grid_global_planner::TerrainNodeId>> split_clusters;
  for (std::size_t i = 0; i < nf; ++i) {
    if (visited[i] != 0u) {
      continue;
    }
    visited[i] = 1u;
    const auto * seed_node = terrain.FindNode(frontier_nodes[i]);
    if (seed_node == nullptr) {
      continue;
    }
    const double seed_z = seed_node->representative.z;
    std::vector<grid_global_planner::TerrainNodeId> cluster;
    std::queue<std::size_t> q;
    q.push(i);
    while (!q.empty()) {
      const std::size_t cur_idx = q.front();
      q.pop();
      const auto cur_id = frontier_nodes[cur_idx];
      const auto * cur_node = terrain.FindNode(cur_id);
      if (cur_node == nullptr) {
        continue;
      }
      const auto & cur_pt = cur_node->representative;
      cluster.push_back(cur_id);

      for (std::size_t j = 0; j < nf; ++j) {
        if (visited[j] != 0u) {
          continue;
        }
        const auto * cand_node = terrain.FindNode(frontier_nodes[j]);
        if (cand_node == nullptr) {
          continue;
        }
        const auto & cand_pt = cand_node->representative;
        const double dz = std::fabs(cand_pt.z - cur_pt.z);
        const double seed_dz = std::fabs(cand_pt.z - seed_z);
        if (dz > config_.same_layer_dz_m || seed_dz > config_.same_layer_dz_m) {
          continue;
        }
        const double dx = cand_pt.x - cur_pt.x;
        const double dy = cand_pt.y - cur_pt.y;
        if (dx * dx + dy * dy <= r_cluster_sq) {
          visited[j] = 1u;
          q.push(j);
        }
      }
    }
    if (cluster.size() >= min_keep_cells) {
      splitLargeCluster(
        terrain, cluster, config_.max_cluster_span_m,
        std::max<std::size_t>(min_keep_cells, 3u), 0, split_clusters);
    }
  }

  std::vector<std::vector<grid_global_planner::TerrainNodeId>> primary_raw_clusters;
  std::vector<std::vector<grid_global_planner::TerrainNodeId>> fallback_raw_clusters;
  for (auto & c : split_clusters) {
    if (c.size() >= config_.min_cluster_cells) {
      primary_raw_clusters.push_back(std::move(c));
    } else if (config_.fallback_min_cluster_cells > 0u &&
      c.size() >= config_.fallback_min_cluster_cells)
    {
      fallback_raw_clusters.push_back(std::move(c));
    }
  }

  if (primary_raw_clusters.empty() && fallback_raw_clusters.empty()) {
    return result;
  }
  result.raw_cluster_count = primary_raw_clusters.size();

  // 4. For each cluster, pick a safe well-supported interior goal node.
  //    First pass uses primary clusters with full clearance (with relaxed
  //    clearance fallback for narrow doorways); only if NO primary cluster
  //    remains valid do we perform a completeness sweep over smaller doorway
  //    clusters (fallback_min_cluster_cells .. min_cluster_cells - 1).
  auto buildClusters = [&](
    const std::vector<std::vector<grid_global_planner::TerrainNodeId>> & source_clusters,
    double required_goal_clearance,
    bool record_rejections)
  {
    result.clusters.clear();
    result.tour_order.clear();
    result.best_target.reset();

    for (std::size_t cidx = 0; cidx < source_clusters.size(); ++cidx) {
      const auto & members = source_clusters[cidx];
      FrontierCluster fc;
      fc.id = cidx;
      fc.frontier_points.reserve(members.size());

      Eigen::Vector3d sum = Eigen::Vector3d::Zero();
      std::size_t valid_member_count = 0;
      for (const auto id : members) {
        const auto * mnode = terrain.FindNode(id);
        if (mnode == nullptr) {
          continue;
        }
        const auto & p = mnode->representative;
        fc.frontier_points.emplace_back(
          static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z));
        sum += Eigen::Vector3d(p.x, p.y, p.z);
        ++valid_member_count;
      }
      if (valid_member_count == 0u) {
        continue;
      }
      const Eigen::Vector3d centroid = sum / static_cast<double>(valid_member_count);
      fc.centroid = centroid.cast<float>();

      // If the cluster centroid itself lies in a visited/failed blacklist zone
      // (e.g. a persistent guardrail shadow), skip the entire cluster rather
      // than evading the blacklist via a nearby interior standoff node.
      if (isBlacklisted(
          fc.centroid, blacklist, now_sec,
          config_.blacklist_radius_m, config_.same_layer_dz_m))
      {
        if (record_rejections) {
          ++result.rejected_by_blacklist_count;
        }
        continue;
      }

      // Gather candidate goal nodes up to 3 hops inward from the raw frontier
      // edge so the selected target lies solidly inside well-supported terrain.
      std::unordered_set<grid_global_planner::TerrainNodeId> candidate_ids;
      std::vector<grid_global_planner::TerrainNodeId> ring(members.begin(), members.end());
      for (const auto id : ring) {
        candidate_ids.insert(id);
      }
      const int max_hops = (config_.stand_off_distance_m > 0.45) ? 3 : 2;
      for (int hop = 0; hop < max_hops; ++hop) {
        std::vector<grid_global_planner::TerrainNodeId> next_ring;
        for (const auto id : ring) {
          if (const auto * nbrs = terrain.ConnectedNeighbors(id)) {
            for (const auto nid : *nbrs) {
              if (candidate_ids.insert(nid).second) {
                next_ring.push_back(nid);
              }
            }
          }
        }
        ring = std::move(next_ring);
        if (ring.empty()) {
          break;
        }
      }

      // Choose best safe interior goal node near cluster centroid with preferred standoff.
      grid_global_planner::TerrainNodeId chosen_id = grid_global_planner::kInvalidTerrainNodeId;
      double best_node_cost = std::numeric_limits<double>::infinity();
      bool saw_clear_candidate = false;
      bool saw_blacklisted_candidate = false;

      for (const auto cid : candidate_ids) {
        const auto d_it = dist.find(cid);
        if (d_it == dist.end() || !std::isfinite(d_it->second)) {
          continue;
        }
        const auto * cnode = terrain.FindNode(cid);
        if (cnode == nullptr || !cnode->IsSupported()) {
          continue;
        }
        if (std::fabs(cnode->representative.z - centroid.z()) > config_.same_layer_dz_m) {
          continue;
        }
        const double c_clear = nodeClearance(dist_field, cid);
        if (c_clear < required_goal_clearance) {
          continue;
        }
        saw_clear_candidate = true;
        const Eigen::Vector3f cpos(
          static_cast<float>(cnode->representative.x),
          static_cast<float>(cnode->representative.y),
          static_cast<float>(cnode->representative.z));
        if (isBlacklisted(
            cpos, blacklist, now_sec,
            config_.blacklist_radius_m, config_.same_layer_dz_m))
        {
          saw_blacklisted_candidate = true;
          continue;
        }
        const double d_to_centroid = std::hypot(
          cnode->representative.x - centroid.x(),
          cnode->representative.y - centroid.y());
        const double standoff_err = std::fabs(d_to_centroid - config_.stand_off_distance_m);
        // Strongly avoid placing goals on unguarded support/ramp drop-off edges
        // or fragile 1-2 neighbor outer rim tips that may lag global planner sync.
        double edge_penalty = 0.0;
        if (discontinuity_nodes.count(cid) > 0u) {
          edge_penalty += 2.0;
        }
        const auto * c_nbrs = terrain.ConnectedNeighbors(cid);
        if (c_nbrs == nullptr || c_nbrs->size() < 4u) {
          edge_penalty += 0.45;
        }
        const double bdist = terrain.MeasuredSupportBoundaryDistanceM(cid);
        if (std::isfinite(bdist) && bdist < 0.60) {
          edge_penalty += 1.5 * (0.60 - bdist);
        }
        const double node_cost = standoff_err + edge_penalty - 0.25 * std::min(c_clear, 1.5);
        if (node_cost < best_node_cost) {
          best_node_cost = node_cost;
          chosen_id = cid;
        }
      }

      if (chosen_id == grid_global_planner::kInvalidTerrainNodeId) {
        if (record_rejections) {
          if (!saw_clear_candidate) {
            ++result.rejected_by_clearance_count;
          } else if (saw_blacklisted_candidate) {
            ++result.rejected_by_blacklist_count;
          }
        }
        continue;
      }

      const auto * gnode = terrain.FindNode(chosen_id);
      if (gnode == nullptr) {
        continue;
      }
      fc.goal_node_id = chosen_id;
      fc.goal_position = Eigen::Vector3f(
        static_cast<float>(gnode->representative.x),
        static_cast<float>(gnode->representative.y),
        static_cast<float>(gnode->representative.z));
      fc.graph_distance_m = dist[chosen_id];

      const double direct_dist = std::hypot(
        gnode->representative.x - rx, gnode->representative.y - ry);
      if (direct_dist < config_.min_goal_distance_m &&
        fc.graph_distance_m < config_.min_goal_distance_m)
      {
        if (record_rejections) {
          ++result.rejected_by_min_dist_count;
        }
        continue;
      }

      const double look_dx = centroid.x() - gnode->representative.x;
      const double look_dy = centroid.y() - gnode->representative.y;
      if (std::hypot(look_dx, look_dy) > 0.10) {
        fc.goal_yaw = std::atan2(look_dy, look_dx);
      } else {
        fc.goal_yaw = std::atan2(gnode->representative.y - ry, gnode->representative.x - rx);
      }

      const double bearing = std::atan2(
        gnode->representative.y - ry, gnode->representative.x - rx);
      const double heading_align = std::cos(bearing - robot_yaw);
      const double layer_penalty =
        (std::fabs(gnode->representative.z - rz) > config_.same_layer_dz_m) ?
        config_.layer_switch_penalty :
        0.0;

      fc.score =
        config_.gain_weight * std::log1p(static_cast<double>(fc.frontier_points.size())) -
        config_.distance_weight * fc.graph_distance_m +
        config_.heading_weight * heading_align -
        layer_penalty;

      result.clusters.push_back(std::move(fc));
    }

    if (result.clusters.empty()) {
      return;
    }
    if (result.clusters.size() == 1u) {
      result.tour_order = {0u};
      result.best_target = result.clusters[0];
      return;
    }

    // 5. Select optimal visiting order via Open-Loop Multilayer Graph TSP (2-opt)
    //    so dead-ends and nearby local zones are cleared cleanly before long
    //    cross-map transitions, eliminating back-and-forth backtracking.
    std::vector<std::size_t> tsp_indices;
    tsp_indices.reserve(result.clusters.size());
    for (std::size_t i = 0; i < result.clusters.size(); ++i) {
      tsp_indices.push_back(i);
    }
    if (tsp_indices.size() > config_.max_tsp_clusters) {
      // Always retain local same-floor clusters first, then closest global clusters.
      std::sort(
        tsp_indices.begin(), tsp_indices.end(),
        [&](std::size_t a, std::size_t b) {
          const auto & ca = result.clusters[a];
          const auto & cb = result.clusters[b];
          const bool a_local =
            std::fabs(ca.goal_position.z() - rz) <= config_.same_layer_dz_m &&
            ca.graph_distance_m <= config_.local_horizon_m;
          const bool b_local =
            std::fabs(cb.goal_position.z() - rz) <= config_.same_layer_dz_m &&
            cb.graph_distance_m <= config_.local_horizon_m;
          if (a_local != b_local) {
            return a_local;
          }
          return ca.graph_distance_m < cb.graph_distance_m;
        });
      tsp_indices.resize(config_.max_tsp_clusters);
    }

    const std::size_t k = tsp_indices.size();
    std::vector<double> start_cost(k, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
      const auto & c = result.clusters[tsp_indices[i]];
      const double bearing = std::atan2(
        static_cast<double>(c.goal_position.y()) - ry,
        static_cast<double>(c.goal_position.x()) - rx);
      const double heading_bonus =
        config_.heading_weight * std::max(0.0, std::cos(bearing - robot_yaw));
      const double layer_pen =
        (std::fabs(static_cast<double>(c.goal_position.z()) - rz) > config_.same_layer_dz_m) ?
        config_.layer_switch_penalty :
        0.0;
      start_cost[i] = std::max(0.05, c.graph_distance_m - heading_bonus + layer_pen);
    }

    // Build a flat-indexed adjacency graph over reachable_nodes once, then run
    // early-terminated multi-target Dijkstra from each candidate cluster goal.
    const std::size_t r_count = reachable_nodes.size();
    std::unordered_map<grid_global_planner::TerrainNodeId, std::uint32_t> id_to_idx;
    id_to_idx.reserve(r_count * 2u);
    for (std::uint32_t idx = 0u; idx < static_cast<std::uint32_t>(r_count); ++idx) {
      id_to_idx[reachable_nodes[idx]] = idx;
    }

    std::vector<std::vector<std::pair<std::uint32_t, float>>> flat_adj(r_count);
    for (std::uint32_t u_idx = 0u; u_idx < static_cast<std::uint32_t>(r_count); ++u_idx) {
      const auto u_id = reachable_nodes[u_idx];
      const auto * u_node = terrain.FindNode(u_id);
      const auto * nbrs = terrain.ConnectedNeighbors(u_id);
      if (u_node == nullptr || nbrs == nullptr) {
        continue;
      }
      auto & edges = flat_adj[u_idx];
      edges.reserve(nbrs->size());
      for (const auto v_id : *nbrs) {
        const auto v_it = id_to_idx.find(v_id);
        if (v_it == id_to_idx.end()) {
          continue;
        }
        const auto * v_node = terrain.FindNode(v_id);
        if (v_node == nullptr) {
          continue;
        }
        const float dx = static_cast<float>(v_node->representative.x - u_node->representative.x);
        const float dy = static_cast<float>(v_node->representative.y - u_node->representative.y);
        const float dz = static_cast<float>(v_node->representative.z - u_node->representative.z);
        edges.emplace_back(v_it->second, std::sqrt(dx * dx + dy * dy + dz * dz));
      }
    }

    std::vector<std::int32_t> goal_flat_idx(k, -1);
    for (std::size_t i = 0; i < k; ++i) {
      const auto it = id_to_idx.find(result.clusters[tsp_indices[i]].goal_node_id);
      if (it != id_to_idx.end()) {
        goal_flat_idx[i] = static_cast<std::int32_t>(it->second);
      }
    }

    std::vector<std::vector<double>> pair_cost(k, std::vector<double>(k, 0.0));
    constexpr float kInfF = std::numeric_limits<float>::infinity();
    std::vector<float> d_buf(r_count, kInfF);
    std::vector<std::uint8_t> target_mask(r_count, 0u);
    using HeapItem = std::pair<float, std::uint32_t>;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap;

    for (std::size_t i = 0; i < k; ++i) {
      if (goal_flat_idx[i] < 0) {
        continue;
      }
      std::fill(d_buf.begin(), d_buf.end(), kInfF);
      while (!heap.empty()) {
        heap.pop();
      }
      const auto src = static_cast<std::uint32_t>(goal_flat_idx[i]);
      d_buf[src] = 0.0f;
      heap.emplace(0.0f, src);

      std::size_t targets_left = 0u;
      std::vector<std::uint32_t> marked_targets;
      marked_targets.reserve(k);
      for (std::size_t j = i + 1u; j < k; ++j) {
        if (goal_flat_idx[j] >= 0 && goal_flat_idx[j] != goal_flat_idx[i]) {
          const auto t_idx = static_cast<std::uint32_t>(goal_flat_idx[j]);
          if (target_mask[t_idx] == 0u) {
            target_mask[t_idx] = 1u;
            marked_targets.push_back(t_idx);
            ++targets_left;
          }
        }
      }

      while (!heap.empty() && targets_left > 0u) {
        const auto [du, u] = heap.top();
        heap.pop();
        if (du > d_buf[u]) {
          continue;
        }
        if (target_mask[u] != 0u) {
          target_mask[u] = 0u;
          --targets_left;
        }
        for (const auto & [v, w] : flat_adj[u]) {
          const float nd = du + w;
          if (nd < d_buf[v]) {
            d_buf[v] = nd;
            heap.emplace(nd, v);
          }
        }
      }
      for (const auto t_idx : marked_targets) {
        target_mask[t_idx] = 0u;
      }

      const auto & ci = result.clusters[tsp_indices[i]];
      for (std::size_t j = i + 1u; j < k; ++j) {
        const auto & cj = result.clusters[tsp_indices[j]];
        const double dz_ij = std::fabs(
          static_cast<double>(ci.goal_position.z() - cj.goal_position.z()));
        const double layer_pen =
          (dz_ij > config_.same_layer_dz_m) ? config_.layer_switch_penalty : 0.0;
        double gdist = std::numeric_limits<double>::infinity();
        if (goal_flat_idx[j] >= 0) {
          gdist = static_cast<double>(d_buf[static_cast<std::size_t>(goal_flat_idx[j])]);
        }
        if (!std::isfinite(gdist)) {
          const double dxy = std::hypot(
            static_cast<double>(ci.goal_position.x() - cj.goal_position.x()),
            static_cast<double>(ci.goal_position.y() - cj.goal_position.y()));
          gdist = dxy + 3.0 * dz_ij;
        }
        const double cost = gdist + layer_pen;
        pair_cost[i][j] = cost;
        pair_cost[j][i] = cost;
      }
    }

    const auto local_order = solveOpenLoopTsp2Opt(start_cost, pair_cost);
    result.tour_order.reserve(local_order.size());
    for (const auto idx : local_order) {
      result.tour_order.push_back(tsp_indices[idx]);
    }
    if (!result.tour_order.empty()) {
      result.best_target = result.clusters[result.tour_order.front()];
    }
  };

  if (!primary_raw_clusters.empty()) {
    buildClusters(primary_raw_clusters, config_.min_obstacle_clearance_m, true);
    if (!result.best_target.has_value() &&
      result.rejected_by_clearance_count > 0u &&
      config_.wall_adjacency_clearance_m < config_.min_obstacle_clearance_m)
    {
      buildClusters(primary_raw_clusters, config_.wall_adjacency_clearance_m, false);
      if (result.best_target.has_value()) {
        result.used_relaxed_clearance = true;
      }
    }
  }

  // Two-stage completeness sweep: once all primary clusters are cleared, check
  // smaller doorway/corner clusters (>= fallback_min_cluster_cells) so narrow
  // room entrances are never missed while guardrail shadows stay suppressed.
  if (!result.best_target.has_value() && !fallback_raw_clusters.empty()) {
    result.raw_cluster_count = fallback_raw_clusters.size();
    buildClusters(fallback_raw_clusters, config_.min_obstacle_clearance_m, true);
    if (!result.best_target.has_value() &&
      result.rejected_by_clearance_count > 0u &&
      config_.wall_adjacency_clearance_m < config_.min_obstacle_clearance_m)
    {
      buildClusters(fallback_raw_clusters, config_.wall_adjacency_clearance_m, false);
      if (result.best_target.has_value()) {
        result.used_relaxed_clearance = true;
      }
    }
    if (result.best_target.has_value()) {
      result.used_fallback_small_clusters = true;
    }
  }

  return result;
}

}  // namespace multilayer_exploration
