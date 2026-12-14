#include "multilayer_exploration/multilayer_submap_manager.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace multilayer_exploration
{
namespace
{

std::int32_t floorDiv(std::int32_t a, std::int32_t b) noexcept
{
  const std::int32_t q = a / b;
  const std::int32_t r = a % b;
  return (r != 0 && ((r < 0) != (b < 0))) ? (q - 1) : q;
}

std::size_t countSurfels(const MultilayerGrid & grid) noexcept
{
  std::size_t total = 0;
  for (const auto & kv : grid) {
    total += kv.second.size();
  }
  return total;
}

std::vector<Eigen::Vector3f> extractAllPoints(const MultilayerGrid & grid)
{
  std::vector<Eigen::Vector3f> out;
  out.reserve(countSurfels(grid));
  for (const auto & kv : grid) {
    for (const auto & surfel : kv.second) {
      out.push_back(surfel.centroid);
    }
  }
  return out;
}

}  // namespace

MultilayerSubmapManager::MultilayerSubmapManager(const SubmapManagerConfig & config)
{
  setConfig(config);
}

void MultilayerSubmapManager::setConfig(const SubmapManagerConfig & config)
{
  config_ = config;
  config_.cell_resolution = std::max(0.05, config_.cell_resolution);
  config_.submap_cell_resolution = std::clamp(
    config_.submap_cell_resolution, 0.05, config_.cell_resolution);
  config_.layer_gap_threshold = std::max(0.10, config_.layer_gap_threshold);
  config_.max_ground_fusion_dz_m = std::clamp(
    config_.max_ground_fusion_dz_m, 0.02, config_.layer_gap_threshold);
  config_.min_obstacle_observations = std::max<std::uint32_t>(
    1u, config_.min_obstacle_observations);
  config_.submap_max_distance_m = std::max(1.0, config_.submap_max_distance_m);
  config_.submap_max_keyframes = std::max<std::size_t>(1, config_.submap_max_keyframes);
  config_.max_points_per_surfel = std::max<std::uint32_t>(1, config_.max_points_per_surfel);
  config_.loop_translation_threshold_m = std::max(0.005, config_.loop_translation_threshold_m);
  config_.loop_rotation_threshold_rad = std::max(0.001, config_.loop_rotation_threshold_rad);
  config_.tile_size_cells = std::max(1, config_.tile_size_cells);
}

void MultilayerSubmapManager::clear()
{
  submaps_.clear();
  global_ground_layers_.clear();
  global_obstacle_layers_.clear();
  dirty_tiles_.clear();
  full_rebuild_pending_ = false;
  ++revision_;
}

CellKey MultilayerSubmapManager::pointToCell(
  double x, double y, double resolution) const noexcept
{
  const double inv_res = 1.0 / resolution;
  return CellKey{
    static_cast<std::int32_t>(std::floor(x * inv_res)),
    static_cast<std::int32_t>(std::floor(y * inv_res))
  };
}

CellKey MultilayerSubmapManager::worldToCell(double x, double y) const noexcept
{
  return pointToCell(x, y, config_.cell_resolution);
}

TileKey MultilayerSubmapManager::cellToTile(const CellKey & cell) const noexcept
{
  return TileKey{
    floorDiv(cell.ix, config_.tile_size_cells),
    floorDiv(cell.iy, config_.tile_size_cells)
  };
}

bool MultilayerSubmapManager::shouldStartNewSubmap(
  const Eigen::Isometry3d & keyframe_pose_map) const
{
  if (submaps_.empty()) {
    return true;
  }
  const Submap & active = submaps_.back();
  if (active.sealed) {
    return true;
  }
  if (active.keyframe_count >= config_.submap_max_keyframes) {
    return true;
  }
  const double dist =
    (keyframe_pose_map.translation() - active.anchor_pose_map.translation()).norm();
  return dist >= config_.submap_max_distance_m;
}

void MultilayerSubmapManager::fuseSurfelIntoGrid(
  MultilayerGrid & grid,
  double grid_resolution,
  const Eigen::Vector3f & point,
  float z_min,
  float z_max,
  std::uint32_t weight,
  bool record_dirty_tile,
  bool apply_ground_drift_gate,
  float obs_range_m)
{
  if (!point.allFinite() || weight == 0u) {
    return;
  }

  const CellKey cell = pointToCell(point.x(), point.y(), grid_resolution);
  auto & layers = grid[cell];

  const float gap = static_cast<float>(config_.layer_gap_threshold);
  const float max_drift_dz = static_cast<float>(config_.max_ground_fusion_dz_m);
  const std::uint32_t max_count = config_.max_points_per_surfel;

  std::size_t best_idx = layers.size();
  float best_dz = std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const float dz = std::fabs(point.z() - layers[i].centroid.z());
    if (dz <= gap && dz < best_dz) {
      best_dz = dz;
      best_idx = i;
    }
  }

  if (best_idx < layers.size()) {
    Surfel & target = layers[best_idx];
    float w_old = static_cast<float>(std::min(target.count, max_count));
    float w_new = static_cast<float>(std::min(weight, max_count));
    bool count_increment_allowed = true;

    if (apply_ground_drift_gate) {
      // Cap inertia so multi-scan close-range revisits blend smoothly instead of
      // freezing checkerboard step seams between adjacent old and new cells.
      w_old = std::min(w_old, 20.0f);
      const bool have_ranges =
        std::isfinite(obs_range_m) && std::isfinite(target.min_range_m);
      if (have_ranges && obs_range_m + 1.5f < target.min_range_m) {
        // Much closer observation supersedes earlier far-range tilted estimate.
        w_old = std::min(w_old, 2.0f);
      } else if (have_ranges && target.min_range_m + 1.5f < obs_range_m) {
        // Distant observation must not corrupt an established close-range cell.
        w_new = std::min(w_new, 0.25f);
        count_increment_allowed = false;
      } else if (target.count >= 4u && best_dz > max_drift_dz) {
        // Same-range large Z offset: bound single-frame spike impact while
        // allowing genuine multi-scan passes to converge smoothly.
        w_new = std::min(w_new, 1.0f);
      }
      target.min_range_m = std::min(target.min_range_m, obs_range_m);
    }

    const float w_sum = w_old + w_new;
    target.centroid = (target.centroid * w_old + point * w_new) / w_sum;
    target.z_min = std::min(target.z_min, z_min);
    target.z_max = std::max(target.z_max, z_max);
    if (count_increment_allowed) {
      target.count = std::min(
        max_count,
        target.count + std::min(weight, max_count));
    }
  } else {
    Surfel s;
    s.centroid = point;
    s.z_min = z_min;
    s.z_max = z_max;
    s.count = std::min(weight, max_count);
    s.min_range_m = obs_range_m;
    layers.push_back(s);
  }

  if (layers.size() > 1u) {
    std::sort(
      layers.begin(), layers.end(),
      [](const Surfel & a, const Surfel & b) {
        return a.centroid.z() < b.centroid.z();
      });
  }

  if (record_dirty_tile) {
    dirty_tiles_.insert(cellToTile(cell));
  }
}

bool MultilayerSubmapManager::isConfirmedObstacleSurfel(
  const CellKey & cell,
  const Surfel & obs_surfel) const noexcept
{
  if (obs_surfel.count < config_.min_obstacle_observations) {
    return false;
  }
  if (config_.min_obstacle_observations <= 1u) {
    return true;
  }
  const auto git = global_ground_layers_.find(cell);
  if (git == global_ground_layers_.end()) {
    return true;
  }
  for (const auto & g : git->second) {
    if (g.count >= 6u &&
      std::fabs(obs_surfel.centroid.z() - g.centroid.z()) <= 0.04f &&
      g.count >= 3u * obs_surfel.count)
    {
      return false;
    }
  }
  return true;
}

InsertScanResult MultilayerSubmapManager::insertScan(
  std::size_t keyframe_idx,
  const Eigen::Isometry3d & keyframe_pose_map,
  const PolarSegmentationResult & segmentation)
{
  InsertScanResult result;
  if (!keyframe_pose_map.matrix().allFinite()) {
    return result;
  }

  if (shouldStartNewSubmap(keyframe_pose_map)) {
    if (!submaps_.empty()) {
      submaps_.back().sealed = true;
    }
    Submap submap;
    submap.id = submaps_.size();
    submap.anchor_keyframe_idx = keyframe_idx;
    submap.anchor_pose_map = keyframe_pose_map;
    submaps_.push_back(std::move(submap));
    result.created_new_submap = true;
  }

  Submap & active = submaps_.back();
  if (!active.has_last_keyframe || active.last_keyframe_idx != keyframe_idx) {
    ++active.keyframe_count;
    active.last_keyframe_idx = keyframe_idx;
    active.has_last_keyframe = true;
  }

  const Eigen::Isometry3f anchor_from_map =
    active.anchor_pose_map.inverse().cast<float>();
  const Eigen::Vector2f kf_xy = keyframe_pose_map.translation().head<2>().cast<float>();

  for (const auto & pt_map : segmentation.ground_points) {
    if (!pt_map.allFinite()) {
      continue;
    }
    const float r_xy = (pt_map.head<2>() - kf_xy).norm();
    const std::uint32_t gnd_weight = (r_xy <= 4.0f) ? 4u : ((r_xy <= 7.0f) ? 2u : 1u);
    const Eigen::Vector3f pt_local = anchor_from_map * pt_map;
    fuseSurfelIntoGrid(
      active.ground_layers, config_.submap_cell_resolution,
      pt_local, pt_local.z(), pt_local.z(), gnd_weight, false, true, r_xy);
    fuseSurfelIntoGrid(
      global_ground_layers_, config_.cell_resolution,
      pt_map, pt_map.z(), pt_map.z(), gnd_weight, true, true, r_xy);
  }

  for (const auto & pt_map : segmentation.obstacle_points) {
    if (!pt_map.allFinite()) {
      continue;
    }
    const Eigen::Vector3f pt_local = anchor_from_map * pt_map;
    fuseSurfelIntoGrid(
      active.obstacle_layers, config_.submap_cell_resolution,
      pt_local, pt_local.z(), pt_local.z(), 1u, false, false);
    fuseSurfelIntoGrid(
      global_obstacle_layers_, config_.cell_resolution,
      pt_map, pt_map.z(), pt_map.z(), 1u, true, false);
  }

  ++revision_;
  result.active_submap_id = active.id;
  result.dirty_tile_count = dirty_tiles_.size();
  return result;
}

RecompositionResult MultilayerSubmapManager::syncKeyframePoses(
  const std::vector<Eigen::Isometry3d> & optimized_keyframe_poses)
{
  RecompositionResult res;
  res.submap_count = submaps_.size();
  if (submaps_.empty() || optimized_keyframe_poses.empty()) {
    return res;
  }

  double max_trans = 0.0;
  double max_rot = 0.0;
  for (const auto & submap : submaps_) {
    if (submap.anchor_keyframe_idx >= optimized_keyframe_poses.size()) {
      continue;
    }
    const Eigen::Isometry3d & new_pose = optimized_keyframe_poses[submap.anchor_keyframe_idx];
    if (!new_pose.matrix().allFinite()) {
      continue;
    }
    const double trans_shift =
      (new_pose.translation() - submap.anchor_pose_map.translation()).norm();
    const Eigen::Matrix3d rel_rot =
      submap.anchor_pose_map.linear().transpose() * new_pose.linear();
    const double rot_shift = std::fabs(Eigen::AngleAxisd(rel_rot).angle());
    max_trans = std::max(max_trans, trans_shift);
    max_rot = std::max(max_rot, rot_shift);
  }

  res.max_translation_shift_m = max_trans;
  res.max_rotation_shift_rad = max_rot;

  if (max_trans <= config_.loop_translation_threshold_m &&
    max_rot <= config_.loop_rotation_threshold_rad)
  {
    res.ground_surfel_count = globalGroundSurfelCount();
    res.obstacle_surfel_count = globalObstacleSurfelCount();
    return res;
  }

  for (auto & submap : submaps_) {
    if (submap.anchor_keyframe_idx < optimized_keyframe_poses.size()) {
      const Eigen::Isometry3d & new_pose = optimized_keyframe_poses[submap.anchor_keyframe_idx];
      if (new_pose.matrix().allFinite()) {
        submap.anchor_pose_map = new_pose;
      }
    }
  }

  RecompositionResult rebuilt = recomposeGlobalGrid();
  rebuilt.max_translation_shift_m = max_trans;
  rebuilt.max_rotation_shift_rad = max_rot;
  return rebuilt;
}

RecompositionResult MultilayerSubmapManager::recomposeGlobalGrid()
{
  const auto t0 = std::chrono::steady_clock::now();

  global_ground_layers_.clear();
  global_obstacle_layers_.clear();
  dirty_tiles_.clear();

  for (const auto & submap : submaps_) {
    const Eigen::Isometry3f map_from_anchor = submap.anchor_pose_map.cast<float>();

    for (const auto & kv : submap.ground_layers) {
      for (const auto & local_surfel : kv.second) {
        const Eigen::Vector3f pt_map = map_from_anchor * local_surfel.centroid;
        const float half_span = 0.5f * std::max(0.0f, local_surfel.z_max - local_surfel.z_min);
        fuseSurfelIntoGrid(
          global_ground_layers_,
          config_.cell_resolution,
          pt_map,
          pt_map.z() - half_span,
          pt_map.z() + half_span,
          local_surfel.count,
          true,
          true,
          local_surfel.min_range_m);
      }
    }

    for (const auto & kv : submap.obstacle_layers) {
      for (const auto & local_surfel : kv.second) {
        const Eigen::Vector3f pt_map = map_from_anchor * local_surfel.centroid;
        const float half_span = 0.5f * std::max(0.0f, local_surfel.z_max - local_surfel.z_min);
        fuseSurfelIntoGrid(
          global_obstacle_layers_,
          config_.cell_resolution,
          pt_map,
          pt_map.z() - half_span,
          pt_map.z() + half_span,
          local_surfel.count,
          true,
          false);
      }
    }
  }

  full_rebuild_pending_ = true;
  ++revision_;

  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms =
    std::chrono::duration<double, std::milli>(t1 - t0).count();

  RecompositionResult res;
  res.recomposed = true;
  res.submap_count = submaps_.size();
  res.ground_surfel_count = globalGroundSurfelCount();
  res.obstacle_surfel_count = globalObstacleSurfelCount();
  res.elapsed_ms = elapsed_ms;
  return res;
}

std::vector<Eigen::Vector3f> MultilayerSubmapManager::extractGlobalGroundPoints() const
{
  return extractAllPoints(global_ground_layers_);
}

std::vector<Eigen::Vector3f> MultilayerSubmapManager::extractGlobalObstaclePoints() const
{
  std::vector<Eigen::Vector3f> out;
  out.reserve(countSurfels(global_obstacle_layers_));
  for (const auto & kv : global_obstacle_layers_) {
    for (const auto & surfel : kv.second) {
      if (isConfirmedObstacleSurfel(kv.first, surfel)) {
        out.push_back(surfel.centroid);
      }
    }
  }
  return out;
}

std::vector<Eigen::Vector3f> MultilayerSubmapManager::extractTileGroundPoints(
  const std::vector<TileKey> & tiles) const
{
  std::unordered_set<TileKey, TileKeyHash> tile_set(tiles.begin(), tiles.end());
  std::vector<Eigen::Vector3f> out;
  for (const auto & kv : global_ground_layers_) {
    if (tile_set.find(cellToTile(kv.first)) == tile_set.end()) {
      continue;
    }
    for (const auto & s : kv.second) {
      out.push_back(s.centroid);
    }
  }
  return out;
}

std::vector<Eigen::Vector3f> MultilayerSubmapManager::extractTileObstaclePoints(
  const std::vector<TileKey> & tiles) const
{
  std::unordered_set<TileKey, TileKeyHash> tile_set(tiles.begin(), tiles.end());
  std::vector<Eigen::Vector3f> out;
  for (const auto & kv : global_obstacle_layers_) {
    if (tile_set.find(cellToTile(kv.first)) == tile_set.end()) {
      continue;
    }
    for (const auto & s : kv.second) {
      if (isConfirmedObstacleSurfel(kv.first, s)) {
        out.push_back(s.centroid);
      }
    }
  }
  return out;
}

std::vector<TileKey> MultilayerSubmapManager::consumeDirtyTiles()
{
  std::vector<TileKey> out(dirty_tiles_.begin(), dirty_tiles_.end());
  dirty_tiles_.clear();
  return out;
}

bool MultilayerSubmapManager::consumeFullRebuildPending() noexcept
{
  const bool was_pending = full_rebuild_pending_;
  full_rebuild_pending_ = false;
  return was_pending;
}

std::vector<Surfel> MultilayerSubmapManager::queryGroundLayers(double x, double y) const
{
  const auto it = global_ground_layers_.find(worldToCell(x, y));
  if (it == global_ground_layers_.end()) {
    return {};
  }
  return it->second;
}

std::vector<Surfel> MultilayerSubmapManager::queryObstacleLayers(double x, double y) const
{
  const auto it = global_obstacle_layers_.find(worldToCell(x, y));
  if (it == global_obstacle_layers_.end()) {
    return {};
  }
  return it->second;
}

std::size_t MultilayerSubmapManager::globalGroundSurfelCount() const noexcept
{
  return countSurfels(global_ground_layers_);
}

std::size_t MultilayerSubmapManager::globalObstacleSurfelCount() const noexcept
{
  return countSurfels(global_obstacle_layers_);
}

}  // namespace multilayer_exploration
