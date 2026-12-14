#include "multilayer_exploration/voxel_occupancy_submap_manager.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace multilayer_exploration
{
namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;

struct ScanVoxelAccum
{
  Eigen::Vector3f sum{Eigen::Vector3f::Zero()};
  float z_min{std::numeric_limits<float>::infinity()};
  float z_max{-std::numeric_limits<float>::infinity()};
  float min_range_m{std::numeric_limits<float>::infinity()};
  std::uint32_t count{0};
};

}  // namespace

VoxelOccupancySubmapManager::VoxelOccupancySubmapManager(
  const VoxelOccupancyConfig & config)
{
  setConfig(config);
}

void VoxelOccupancySubmapManager::setConfig(const VoxelOccupancyConfig & config)
{
  config_ = config;
  config_.voxel_size_m = std::clamp(config_.voxel_size_m, 0.05, 0.50);
  config_.column_resolution_m = std::clamp(config_.column_resolution_m, 0.05, 0.50);
  config_.submap_ground_resolution_m = std::clamp(
    config_.submap_ground_resolution_m, 0.05, config_.column_resolution_m);
  config_.ground_layer_gap_m = std::clamp(config_.ground_layer_gap_m, 0.15, 1.50);
  config_.max_ground_fusion_dz_m = std::clamp(
    config_.max_ground_fusion_dz_m, 0.02, config_.ground_layer_gap_m);
  config_.max_ground_samples_per_surfel = std::max<std::uint32_t>(
    1u, config_.max_ground_samples_per_surfel);
  config_.min_range_m = std::max(0.05, config_.min_range_m);
  config_.max_mapping_range_m = std::max(
    config_.min_range_m + 0.5, config_.max_mapping_range_m);
  config_.max_height_above_base_m = std::max(0.5, config_.max_height_above_base_m);
  config_.max_depth_below_base_m = std::max(0.5, config_.max_depth_below_base_m);
  config_.headroom_clearance_m = std::max(0.45, config_.headroom_clearance_m);
  config_.obstacle_min_height_m = std::max(0.02, config_.obstacle_min_height_m);
  config_.obstacle_max_height_m = std::max(
    config_.obstacle_min_height_m + 0.10, config_.obstacle_max_height_m);
  config_.raycast_endpoint_margin_m = std::max(
    config_.voxel_size_m * 1.5, config_.raycast_endpoint_margin_m);
  config_.min_obstacle_hit_scans = std::max<std::uint16_t>(1u, config_.min_obstacle_hit_scans);
  config_.max_samples_per_voxel = std::max<std::uint16_t>(1u, config_.max_samples_per_voxel);
  config_.submap_max_distance_m = std::max(1.0, config_.submap_max_distance_m);
  config_.submap_max_keyframes = std::max<std::size_t>(1u, config_.submap_max_keyframes);
  config_.loop_translation_threshold_m = std::max(0.005, config_.loop_translation_threshold_m);
  config_.loop_rotation_threshold_rad = std::max(0.001, config_.loop_rotation_threshold_rad);
}

void VoxelOccupancySubmapManager::clear()
{
  submaps_.clear();
  global_ground_layers_.clear();
  global_obstacle_voxels_.clear();
  global_contact_seeds_.clear();
  ++revision_;
}

VoxelKey VoxelOccupancySubmapManager::pointToVoxel(
  double x, double y, double z) const noexcept
{
  const double inv = 1.0 / config_.voxel_size_m;
  return VoxelKey{
    static_cast<std::int32_t>(std::floor(x * inv)),
    static_cast<std::int32_t>(std::floor(y * inv)),
    static_cast<std::int32_t>(std::floor(z * inv))
  };
}

CellKey VoxelOccupancySubmapManager::pointToCell(
  double x, double y, double resolution) const noexcept
{
  const double inv = 1.0 / resolution;
  return CellKey{
    static_cast<std::int32_t>(std::floor(x * inv)),
    static_cast<std::int32_t>(std::floor(y * inv))
  };
}

CellKey VoxelOccupancySubmapManager::pointToColumn(
  double x, double y) const noexcept
{
  return pointToCell(x, y, config_.column_resolution_m);
}

bool VoxelOccupancySubmapManager::shouldStartNewSubmap(
  const Eigen::Isometry3d & keyframe_pose_map) const
{
  if (submaps_.empty()) {
    return true;
  }
  const VoxelSubmap & active = submaps_.back();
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

void VoxelOccupancySubmapManager::fuseGroundSurfel(
  MultilayerGrid & grid,
  double resolution,
  const Eigen::Vector3f & point,
  std::uint32_t weight,
  float obs_range_m)
{
  if (!point.allFinite() || weight == 0u) {
    return;
  }

  const CellKey cell = pointToCell(point.x(), point.y(), resolution);
  auto & layers = grid[cell];
  const float gap = static_cast<float>(config_.ground_layer_gap_m);
  const float max_drift_dz = static_cast<float>(config_.max_ground_fusion_dz_m);
  const std::uint32_t max_count = config_.max_ground_samples_per_surfel;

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
    float w_old = static_cast<float>(std::min(target.count, 20u));
    float w_new = static_cast<float>(std::min(weight, max_count));
    bool count_increment_allowed = true;

    const bool have_ranges =
      std::isfinite(obs_range_m) && std::isfinite(target.min_range_m);
    if (have_ranges && obs_range_m + 1.5f < target.min_range_m) {
      // Closer pass supersedes earlier far-range tilted estimate.
      w_old = std::min(w_old, 2.0f);
    } else if (have_ranges && target.min_range_m + 1.5f < obs_range_m) {
      // Distant revisit must not corrupt an established close-range ground cell.
      w_new = std::min(w_new, 0.25f);
      count_increment_allowed = false;
    } else if (target.count >= 4u && best_dz > max_drift_dz) {
      // Same-range revisit with SLAM Z-drift: keep convergence smooth without
      // jumping into a jagged step seam or spawning a false double layer.
      w_new = std::min(w_new, 1.0f);
    }

    const float w_sum = w_old + w_new;
    if (w_sum > 0.0f) {
      target.centroid = (target.centroid * w_old + point * w_new) / w_sum;
    }
    target.z_min = std::min(target.z_min, point.z());
    target.z_max = std::max(target.z_max, point.z());
    target.min_range_m = std::min(target.min_range_m, obs_range_m);
    if (count_increment_allowed) {
      target.count = std::min(max_count, target.count + std::min(weight, max_count));
    }
  } else {
    Surfel s;
    s.centroid = point;
    s.z_min = point.z();
    s.z_max = point.z();
    s.count = std::min(weight, max_count);
    s.min_range_m = obs_range_m;
    layers.push_back(s);
    if (layers.size() > 1u) {
      std::sort(
        layers.begin(), layers.end(),
        [](const Surfel & a, const Surfel & b) {
          return a.centroid.z() < b.centroid.z();
        });
    }
  }
}

void VoxelOccupancySubmapManager::fuseObstacleVoxel(
  VoxelGrid & grid,
  const VoxelKey & key,
  const Eigen::Vector3f & centroid,
  float z_min,
  float z_max,
  float log_odds_delta,
  std::uint16_t hit_scan_inc,
  std::uint16_t samples,
  float obs_range_m,
  std::uint32_t owner_submap_id)
{
  if (!centroid.allFinite()) {
    return;
  }
  auto it = grid.find(key);
  if (it == grid.end()) {
    OccupancyVoxel v;
    v.centroid = centroid;
    v.z_min = z_min;
    v.z_max = z_max;
    v.log_odds = std::clamp(log_odds_delta, config_.log_odds_min, config_.log_odds_max);
    v.hit_scans = hit_scan_inc;
    v.sample_count = std::min(config_.max_samples_per_voxel, samples);
    v.min_range_m = obs_range_m;
    v.owner_submap_id = owner_submap_id;
    grid.emplace(key, v);
    return;
  }

  OccupancyVoxel & target = it->second;
  if (target.log_odds <= 0.0f && log_odds_delta > 0.0f) {
    target.centroid = centroid;
    target.z_min = z_min;
    target.z_max = z_max;
    target.log_odds = std::clamp(
      std::max(0.0f, target.log_odds) + log_odds_delta,
      config_.log_odds_min, config_.log_odds_max);
    target.hit_scans = hit_scan_inc;
    target.sample_count = std::min(config_.max_samples_per_voxel, samples);
    target.min_range_m = obs_range_m;
    target.owner_submap_id = owner_submap_id;
    return;
  }

  float w_old = static_cast<float>(std::min<std::uint16_t>(target.sample_count, 20u));
  float w_new = static_cast<float>(std::min<std::uint16_t>(samples, 8u));
  const bool have_ranges =
    std::isfinite(obs_range_m) && std::isfinite(target.min_range_m);
  bool replace_extents = false;
  if (have_ranges && obs_range_m + 1.5f < target.min_range_m) {
    w_old = std::min(w_old, 1.5f);
    replace_extents = true;
  } else if (have_ranges && target.min_range_m + 1.5f < obs_range_m) {
    w_new = std::min(w_new, 0.25f);
  }

  const float w_sum = w_old + w_new;
  if (w_sum > 0.0f) {
    target.centroid = (target.centroid * w_old + centroid * w_new) / w_sum;
    if (replace_extents) {
      target.z_min = z_min;
      target.z_max = z_max;
      target.owner_submap_id = owner_submap_id;
    } else {
      target.z_min = (target.z_min * w_old + z_min * w_new) / w_sum;
      target.z_max = (target.z_max * w_old + z_max * w_new) / w_sum;
    }
    target.z_min = std::min(target.z_min, target.centroid.z());
    target.z_max = std::max(target.z_max, target.centroid.z());
  }
  target.min_range_m = std::min(target.min_range_m, obs_range_m);
  target.log_odds = std::clamp(
    target.log_odds + log_odds_delta, config_.log_odds_min, config_.log_odds_max);
  target.hit_scans = static_cast<std::uint16_t>(
    std::min<std::uint32_t>(1000u, static_cast<std::uint32_t>(target.hit_scans) + hit_scan_inc));
  target.sample_count = static_cast<std::uint16_t>(
    std::min<std::uint32_t>(
      config_.max_samples_per_voxel,
      static_cast<std::uint32_t>(target.sample_count) + samples));
}

void VoxelOccupancySubmapManager::clearRayObstacles(
  const Eigen::Vector3f & origin,
  const Eigen::Vector3f & endpoint,
  const VoxelKey & end_key,
  std::unordered_set<VoxelKey, VoxelKeyHash> * protected_or_cleared)
{
  const Eigen::Vector3f dir = endpoint - origin;
  const float ray_len = dir.norm();
  const float margin = static_cast<float>(config_.raycast_endpoint_margin_m);
  const float min_r = static_cast<float>(config_.min_range_m);
  if (ray_len <= min_r + margin || !std::isfinite(ray_len)) {
    return;
  }

  const float max_clear_dist = ray_len - margin;
  const float max_t = max_clear_dist / ray_len;
  const float min_t = min_r / ray_len;
  const float vs = static_cast<float>(config_.voxel_size_m);
  const float max_perp = 0.90f * vs;

  VoxelKey cur = pointToVoxel(origin.x(), origin.y(), origin.z());

  const int step_x = (dir.x() > 0.0f) ? 1 : ((dir.x() < 0.0f) ? -1 : 0);
  const int step_y = (dir.y() > 0.0f) ? 1 : ((dir.y() < 0.0f) ? -1 : 0);
  const int step_z = (dir.z() > 0.0f) ? 1 : ((dir.z() < 0.0f) ? -1 : 0);

  auto init_axis = [vs](float orig, float d, std::int32_t idx, int step,
      float & t_max, float & t_delta) {
      if (step == 0 || std::fabs(d) < 1e-7f) {
        t_max = std::numeric_limits<float>::infinity();
        t_delta = std::numeric_limits<float>::infinity();
        return;
      }
      const float next_boundary =
        static_cast<float>(idx + (step > 0 ? 1 : 0)) * vs;
      t_max = (next_boundary - orig) / d;
      t_delta = vs / std::fabs(d);
    };

  float t_max_x = 0.0f, t_delta_x = 0.0f;
  float t_max_y = 0.0f, t_delta_y = 0.0f;
  float t_max_z = 0.0f, t_delta_z = 0.0f;
  init_axis(origin.x(), dir.x(), cur.ix, step_x, t_max_x, t_delta_x);
  init_axis(origin.y(), dir.y(), cur.iy, step_y, t_max_y, t_delta_y);
  init_axis(origin.z(), dir.z(), cur.iz, step_z, t_max_z, t_delta_z);

  const float inv_len_sq = 1.0f / (ray_len * ray_len);
  const int max_steps = static_cast<int>(std::ceil(max_clear_dist / vs)) * 3 + 4;
  float t_cur = 0.0f;

  for (int step = 0; step < max_steps; ++step) {
    if (t_cur >= max_t || cur == end_key) {
      break;
    }

    if (t_cur >= min_t && protected_or_cleared->find(cur) == protected_or_cleared->end()) {
      auto it = global_obstacle_voxels_.find(cur);
      if (it != global_obstacle_voxels_.end() && it->second.log_odds > config_.log_odds_min) {
        OccupancyVoxel & v = it->second;
        const Eigen::Vector3f rel = v.centroid - origin;
        const float t_proj = std::clamp(rel.dot(dir) * inv_len_sq, 0.0f, 1.0f);
        if (t_proj * ray_len <= max_clear_dist) {
          const Eigen::Vector3f p_ray = origin + t_proj * dir;
          const float d_perp = (v.centroid - p_ray).norm();
          if (d_perp <= max_perp) {
            v.log_odds = std::max(config_.log_odds_min, v.log_odds - config_.log_odds_miss);
            if (v.owner_submap_id < submaps_.size()) {
              auto & owner = submaps_[v.owner_submap_id];
              const Eigen::Vector3f pt_local =
                owner.anchor_pose_map.inverse().cast<float>() * v.centroid;
              const VoxelKey lkey = pointToVoxel(pt_local.x(), pt_local.y(), pt_local.z());
              auto lit = owner.local_obstacle_voxels.find(lkey);
              if (lit != owner.local_obstacle_voxels.end()) {
                lit->second.log_odds = std::max(
                  config_.log_odds_min, lit->second.log_odds - config_.log_odds_miss);
              }
            }
            protected_or_cleared->insert(cur);
          }
        }
      }
    }

    if (t_max_x < t_max_y) {
      if (t_max_x < t_max_z) {
        t_cur = t_max_x;
        t_max_x += t_delta_x;
        cur.ix += step_x;
      } else {
        t_cur = t_max_z;
        t_max_z += t_delta_z;
        cur.iz += step_z;
      }
    } else {
      if (t_max_y < t_max_z) {
        t_cur = t_max_y;
        t_max_y += t_delta_y;
        cur.iy += step_y;
      } else {
        t_cur = t_max_z;
        t_max_z += t_delta_z;
        cur.iz += step_z;
      }
    }
  }
}

void VoxelOccupancySubmapManager::collectFallbackBlindSpotSeeds(
  const Eigen::Isometry3d & map_from_base,
  const Eigen::Vector3d & sensor_position_map,
  const std::vector<Eigen::Vector3f> & obstacle_points,
  VoxelSubmap & active_submap,
  const Eigen::Isometry3f & anchor_from_map)
{
  const float fill_r = static_cast<float>(config_.blind_spot_fill_radius_m);
  const float chassis_r = static_cast<float>(config_.chassis_footprint_radius_m);
  const float max_r = std::max(fill_r, chassis_r);
  if (max_r <= 0.05f) {
    return;
  }

  const Eigen::Vector3d body_ex = map_from_base.linear().col(0);
  const Eigen::Vector3d body_ey = map_from_base.linear().col(1);
  const Eigen::Vector3d body_up = map_from_base.linear().col(2);
  const Eigen::Vector3d contact_origin =
    map_from_base.translation() - body_up * config_.base_contact_height_m;

  constexpr int kNumSectors = 180;
  const float sector_scale = static_cast<float>(kNumSectors / kTwoPi);
  std::vector<float> sector_nearest_obs(
    static_cast<std::size_t>(kNumSectors),
    static_cast<float>(config_.max_mapping_range_m));

  const float sx = static_cast<float>(sensor_position_map.x());
  const float sy = static_cast<float>(sensor_position_map.y());
  for (const auto & pt : obstacle_points) {
    if (!pt.allFinite()) {
      continue;
    }
    const float dx = pt.x() - sx;
    const float dy = pt.y() - sy;
    const float r = std::hypot(dx, dy);
    if (r < 0.20f) {
      continue;
    }
    float ang = std::atan2(dy, dx);
    if (ang < 0.0f) {
      ang += static_cast<float>(kTwoPi);
    }
    const int s = std::clamp(
      static_cast<int>(std::floor(ang * sector_scale)), 0, kNumSectors - 1);
    sector_nearest_obs[static_cast<std::size_t>(s)] =
      std::min(sector_nearest_obs[static_cast<std::size_t>(s)], r);
  }

  const float step = static_cast<float>(std::max(0.10, config_.blind_spot_fill_step_m));
  const float obs_margin = static_cast<float>(config_.blind_spot_obstacle_margin_m);
  const int n_steps = static_cast<int>(std::ceil(max_r / step));

  for (int ix = -n_steps; ix <= n_steps; ++ix) {
    for (int iy = -n_steps; iy <= n_steps; ++iy) {
      const float lx = static_cast<float>(ix) * step;
      const float ly = static_cast<float>(iy) * step;
      const float r_base = std::hypot(lx, ly);
      if (r_base > max_r) {
        continue;
      }

      const Eigen::Vector3f pt_map = (
        contact_origin +
        body_ex * static_cast<double>(lx) +
        body_ey * static_cast<double>(ly)).cast<float>();

      if (r_base > chassis_r) {
        if (r_base > fill_r) {
          continue;
        }
        const float dx = pt_map.x() - sx;
        const float dy = pt_map.y() - sy;
        const float r_sensor = std::hypot(dx, dy);
        float ang = std::atan2(dy, dx);
        if (ang < 0.0f) {
          ang += static_cast<float>(kTwoPi);
        }
        const int s = std::clamp(
          static_cast<int>(std::floor(ang * sector_scale)), 0, kNumSectors - 1);
        bool blocked = false;
        // Wide 5-sector (10 deg) cone prevents leaking between guardrail posts.
        for (int ds = -2; ds <= 2; ++ds) {
          const int ns = (s + ds + kNumSectors) % kNumSectors;
          if (r_sensor >= sector_nearest_obs[static_cast<std::size_t>(ns)] - obs_margin) {
            blocked = true;
            break;
          }
        }
        if (blocked) {
          continue;
        }
      }

      const CellKey gcol = pointToColumn(pt_map.x(), pt_map.y());
      global_contact_seeds_[gcol] = pt_map;
      const Eigen::Vector3f pt_local = anchor_from_map * pt_map;
      const CellKey lcol = pointToColumn(pt_local.x(), pt_local.y());
      active_submap.local_contact_seeds[lcol] = pt_local;
    }
  }
}

InsertScanResult VoxelOccupancySubmapManager::insertSegmentedScan(
  std::size_t keyframe_idx,
  const Eigen::Isometry3d & keyframe_pose_map,
  const Eigen::Isometry3d & map_from_base,
  const Eigen::Vector3d & sensor_position_map,
  const std::vector<Eigen::Vector3f> & ground_points,
  const std::vector<Eigen::Vector3f> & obstacle_points)
{
  InsertScanResult result;
  if (!keyframe_pose_map.matrix().allFinite() ||
    !map_from_base.matrix().allFinite() ||
    !sensor_position_map.allFinite())
  {
    return result;
  }

  if (shouldStartNewSubmap(keyframe_pose_map)) {
    if (!submaps_.empty()) {
      submaps_.back().sealed = true;
    }
    VoxelSubmap submap;
    submap.id = submaps_.size();
    submap.anchor_keyframe_idx = keyframe_idx;
    submap.anchor_pose_map = keyframe_pose_map;
    submaps_.push_back(std::move(submap));
    result.created_new_submap = true;
  }

  VoxelSubmap & active = submaps_.back();
  if (!active.has_last_keyframe || active.last_keyframe_idx != keyframe_idx) {
    ++active.keyframe_count;
    active.last_keyframe_idx = keyframe_idx;
    active.has_last_keyframe = true;
  }

  const Eigen::Isometry3f anchor_from_map =
    active.anchor_pose_map.inverse().cast<float>();
  const Eigen::Vector3f sensor_f = sensor_position_map.cast<float>();
  const float min_r = static_cast<float>(config_.min_range_m);
  const float max_r = static_cast<float>(config_.max_mapping_range_m);

  // 1. Deduplicate intra-scan obstacle points into per-scan 3D voxels so each
  //    scan increments hit_scans by at most 1 per voxel.
  std::unordered_map<VoxelKey, ScanVoxelAccum, VoxelKeyHash> scan_obs_voxels;
  scan_obs_voxels.reserve(obstacle_points.size() / 4u + 64u);
  for (const auto & pt : obstacle_points) {
    if (!pt.allFinite()) {
      continue;
    }
    const float r_xy = (pt.head<2>() - sensor_f.head<2>()).norm();
    if (r_xy < min_r || r_xy > max_r) {
      continue;
    }
    const VoxelKey key = pointToVoxel(pt.x(), pt.y(), pt.z());
    auto & acc = scan_obs_voxels[key];
    acc.sum += pt;
    acc.z_min = std::min(acc.z_min, pt.z());
    acc.z_max = std::max(acc.z_max, pt.z());
    acc.min_range_m = std::min(acc.min_range_m, r_xy);
    ++acc.count;
  }

  // Deduplicate ray endpoints (both ground & obstacle hits) for fast 3D DDA
  // raycast clearing against existing 3D obstacle voxels.
  std::unordered_map<VoxelKey, Eigen::Vector3f, VoxelKeyHash> ray_endpoints;
  ray_endpoints.reserve(scan_obs_voxels.size() + ground_points.size() / 4u + 64u);
  std::unordered_set<VoxelKey, VoxelKeyHash> protected_or_cleared;
  protected_or_cleared.reserve(scan_obs_voxels.size() * 2u + 32u);
  for (const auto & kv : scan_obs_voxels) {
    protected_or_cleared.insert(kv.first);
    ray_endpoints.emplace(
      kv.first, kv.second.sum / static_cast<float>(kv.second.count));
  }
  for (const auto & pt : ground_points) {
    if (!pt.allFinite()) {
      continue;
    }
    const float r_xy = (pt.head<2>() - sensor_f.head<2>()).norm();
    if (r_xy < min_r || r_xy > max_r) {
      continue;
    }
    const VoxelKey key = pointToVoxel(pt.x(), pt.y(), pt.z());
    ray_endpoints.emplace(key, pt);
  }

  // 2. Raycast free-space clearing against existing 3D obstacle voxels ONLY
  //    (flat ground surfels are never eroded by grazing rays!).
  if (config_.enable_raycast_clearing && !global_obstacle_voxels_.empty()) {
    for (const auto & kv : ray_endpoints) {
      clearRayObstacles(sensor_f, kv.second, kv.first, &protected_or_cleared);
    }
  }

  // 3. Fuse deduplicated 3D obstacle voxels into global & active submap.
  const std::uint32_t owner_id = static_cast<std::uint32_t>(active.id);
  for (const auto & kv : scan_obs_voxels) {
    const ScanVoxelAccum & acc = kv.second;
    const Eigen::Vector3f centroid_map = acc.sum / static_cast<float>(acc.count);
    const float hit_delta = (acc.min_range_m <= 5.0f) ?
      config_.log_odds_hit_near :
      ((acc.min_range_m <= 8.0f) ? config_.log_odds_hit_mid : config_.log_odds_hit_far);
    const std::uint16_t samples = static_cast<std::uint16_t>(
      std::min<std::uint32_t>(config_.max_samples_per_voxel, acc.count));

    fuseObstacleVoxel(
      global_obstacle_voxels_, kv.first, centroid_map, acc.z_min, acc.z_max,
      hit_delta, 1u, samples, acc.min_range_m, owner_id);

    const Eigen::Vector3f centroid_local = anchor_from_map * centroid_map;
    const float half_span = 0.5f * std::max(0.0f, acc.z_max - acc.z_min);
    const VoxelKey lkey = pointToVoxel(
      centroid_local.x(), centroid_local.y(), centroid_local.z());
    fuseObstacleVoxel(
      active.local_obstacle_voxels, lkey, centroid_local,
      centroid_local.z() - half_span, centroid_local.z() + half_span,
      hit_delta, 1u, samples, acc.min_range_m, owner_id);
  }

  // 4. Fuse intra-scan ground points into multilayer ground surfels (immune to
  //    cross-pass SLAM Z-drift turning flat floors into false obstacle walls!).
  for (const auto & pt_map : ground_points) {
    if (!pt_map.allFinite()) {
      continue;
    }
    const float r_xy = (pt_map.head<2>() - sensor_f.head<2>()).norm();
    if (r_xy > max_r) {
      continue;
    }
    const std::uint32_t gnd_weight = (r_xy <= 4.0f) ? 4u : ((r_xy <= 7.0f) ? 2u : 1u);
    const Eigen::Vector3f pt_local = anchor_from_map * pt_map;
    fuseGroundSurfel(
      active.local_ground_layers, config_.submap_ground_resolution_m,
      pt_local, gnd_weight, r_xy);
    fuseGroundSurfel(
      global_ground_layers_, config_.column_resolution_m,
      pt_map, gnd_weight, r_xy);
  }

  // 5. Collect fallback-only blind-spot wheel-contact seeds.
  if (!ground_points.empty()) {
    collectFallbackBlindSpotSeeds(
      map_from_base, sensor_position_map, obstacle_points, active, anchor_from_map);
  }

  ++revision_;
  result.active_submap_id = active.id;
  return result;
}

InsertScanResult VoxelOccupancySubmapManager::insertRawScan(
  std::size_t keyframe_idx,
  const Eigen::Isometry3d & keyframe_pose_map,
  const Eigen::Isometry3d & map_from_base,
  const Eigen::Vector3d & sensor_position_map,
  const std::vector<Eigen::Vector3f> & map_points,
  const PolarGroundConfig & polar_config)
{
  // Disable in-segmenter blind-spot fill so fallback-only seeds are managed
  // strictly by VoxelOccupancySubmapManager without ever overwriting real ground.
  PolarGroundConfig cfg = polar_config;
  cfg.blind_spot_fill_radius_m = 0.0;
  cfg.max_ground_range_m = std::min(cfg.max_ground_range_m, config_.max_mapping_range_m);
  PolarGroundSegmenter seg_engine(cfg);
  const auto seg = seg_engine.segment(map_points, map_from_base, sensor_position_map);
  return insertSegmentedScan(
    keyframe_idx, keyframe_pose_map, map_from_base, sensor_position_map,
    seg.ground_points, seg.obstacle_points);
}

InsertScanResult VoxelOccupancySubmapManager::insertRawScan(
  std::size_t keyframe_idx,
  const Eigen::Isometry3d & keyframe_pose_map,
  const Eigen::Isometry3d & map_from_base,
  const Eigen::Vector3d & sensor_position_map,
  const std::vector<Eigen::Vector3f> & map_points)
{
  PolarGroundConfig cfg;
  cfg.min_range = config_.min_range_m;
  cfg.max_range = std::max(config_.max_mapping_range_m + 2.0, 12.0);
  cfg.max_ground_range_m = config_.max_mapping_range_m;
  cfg.base_contact_height = config_.base_contact_height_m;
  cfg.max_ground_slope_deg = 8.0;
  cfg.obstacle_min_height = config_.obstacle_min_height_m;
  cfg.obstacle_max_height = config_.obstacle_max_height_m;
  cfg.blind_spot_fill_radius_m = 0.0;
  return insertRawScan(
    keyframe_idx, keyframe_pose_map, map_from_base, sensor_position_map,
    map_points, cfg);
}

RecompositionResult VoxelOccupancySubmapManager::syncKeyframePoses(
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
    res.obstacle_surfel_count = globalObstacleVoxelCount();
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

  RecompositionResult rebuilt = recomposeGlobalVoxels();
  rebuilt.max_translation_shift_m = max_trans;
  rebuilt.max_rotation_shift_rad = max_rot;
  return rebuilt;
}

RecompositionResult VoxelOccupancySubmapManager::recomposeGlobalVoxels()
{
  const auto t0 = std::chrono::steady_clock::now();

  global_ground_layers_.clear();
  global_obstacle_voxels_.clear();
  global_contact_seeds_.clear();

  for (const auto & submap : submaps_) {
    const Eigen::Isometry3f map_from_anchor = submap.anchor_pose_map.cast<float>();
    const std::uint32_t owner_id = static_cast<std::uint32_t>(submap.id);

    for (const auto & kv : submap.local_ground_layers) {
      for (const auto & ls : kv.second) {
        const Eigen::Vector3f pt_map = map_from_anchor * ls.centroid;
        fuseGroundSurfel(
          global_ground_layers_, config_.column_resolution_m,
          pt_map, ls.count, ls.min_range_m);
      }
    }

    for (const auto & kv : submap.local_obstacle_voxels) {
      const OccupancyVoxel & lv = kv.second;
      // Drop obstacle voxels cleared by raycasting so ghosts never resurrect.
      if (lv.log_odds < config_.occupied_log_odds_threshold) {
        continue;
      }
      const Eigen::Vector3f pt_map = map_from_anchor * lv.centroid;
      const float half_span = 0.5f * std::max(0.0f, lv.z_max - lv.z_min);
      const VoxelKey gkey = pointToVoxel(pt_map.x(), pt_map.y(), pt_map.z());
      fuseObstacleVoxel(
        global_obstacle_voxels_, gkey, pt_map,
        pt_map.z() - half_span, pt_map.z() + half_span,
        lv.log_odds, lv.hit_scans, lv.sample_count, lv.min_range_m, owner_id);
    }

    for (const auto & kv : submap.local_contact_seeds) {
      const Eigen::Vector3f pt_map = map_from_anchor * kv.second;
      global_contact_seeds_[pointToColumn(pt_map.x(), pt_map.y())] = pt_map;
    }
  }

  ++revision_;
  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms =
    std::chrono::duration<double, std::milli>(t1 - t0).count();

  RecompositionResult res;
  res.recomposed = true;
  res.submap_count = submaps_.size();
  res.ground_surfel_count = globalGroundSurfelCount();
  res.obstacle_surfel_count = globalObstacleVoxelCount();
  res.elapsed_ms = elapsed_ms;
  return res;
}

bool VoxelOccupancySubmapManager::isObstacleSuppressedByGround(
  const OccupancyVoxel & v) const noexcept
{
  const CellKey col = pointToColumn(v.centroid.x(), v.centroid.y());
  const auto git = global_ground_layers_.find(col);
  if (git == global_ground_layers_.end()) {
    return false;
  }
  const float min_h = static_cast<float>(config_.obstacle_min_height_m);
  for (const auto & g : git->second) {
    const float dz = v.centroid.z() - g.centroid.z();
    if (std::fabs(dz) <= 0.05f && g.count >= 6u && g.min_range_m <= 5.5f) {
      return true;
    }
    // Suppress far-only low tilted floor ghosts once a close-range pass has
    // solidly established flat ground in the same column.
    if (dz > -0.05f && dz <= std::max(min_h + 0.02f, 0.09f) &&
      g.count >= 8u && g.min_range_m <= 5.0f &&
      std::isfinite(v.min_range_m) && v.min_range_m > g.min_range_m + 2.0f)
    {
      return true;
    }
  }
  return false;
}

std::size_t VoxelOccupancySubmapManager::globalGroundSurfelCount() const noexcept
{
  std::size_t total = 0;
  for (const auto & kv : global_ground_layers_) {
    total += kv.second.size();
  }
  return total;
}

std::size_t VoxelOccupancySubmapManager::globalObstacleVoxelCount() const noexcept
{
  std::size_t count = 0;
  for (const auto & kv : global_obstacle_voxels_) {
    const OccupancyVoxel & v = kv.second;
    if (v.log_odds >= config_.occupied_log_odds_threshold &&
      v.hit_scans >= config_.min_obstacle_hit_scans &&
      !isObstacleSuppressedByGround(v))
    {
      ++count;
    }
  }
  return count;
}

std::vector<Surfel> VoxelOccupancySubmapManager::queryGroundLayers(
  double x, double y) const
{
  const auto it = global_ground_layers_.find(pointToColumn(x, y));
  if (it == global_ground_layers_.end()) {
    return {};
  }
  return it->second;
}

std::vector<OccupancyVoxel> VoxelOccupancySubmapManager::queryObstacleColumnVoxels(
  double x, double y) const
{
  const CellKey target_col = pointToColumn(x, y);
  std::vector<OccupancyVoxel> out;
  for (const auto & kv : global_obstacle_voxels_) {
    const OccupancyVoxel & v = kv.second;
    if (v.log_odds < config_.occupied_log_odds_threshold ||
      v.hit_scans < config_.min_obstacle_hit_scans ||
      isObstacleSuppressedByGround(v))
    {
      continue;
    }
    if (pointToColumn(v.centroid.x(), v.centroid.y()) == target_col) {
      out.push_back(v);
    }
  }
  std::sort(
    out.begin(), out.end(),
    [](const OccupancyVoxel & a, const OccupancyVoxel & b) {
      return a.centroid.z() < b.centroid.z();
    });
  return out;
}

void VoxelOccupancySubmapManager::extractGlobalClouds(
  std::vector<Eigen::Vector3f> * ground_points,
  std::vector<Eigen::Vector3f> * obstacle_points) const
{
  if (ground_points != nullptr) {
    ground_points->clear();
    ground_points->reserve(globalGroundSurfelCount() + global_contact_seeds_.size());
    for (const auto & kv : global_ground_layers_) {
      for (const auto & s : kv.second) {
        ground_points->push_back(s.centroid);
      }
    }
    // Emit fallback-only blind-spot seeds ONLY where no real LiDAR ground
    // exists within +-headroom of the seed height.
    const float headroom = static_cast<float>(config_.headroom_clearance_m);
    for (const auto & kv : global_contact_seeds_) {
      const auto git = global_ground_layers_.find(kv.first);
      bool has_real_nearby = false;
      if (git != global_ground_layers_.end()) {
        for (const auto & s : git->second) {
          if (std::fabs(s.centroid.z() - kv.second.z()) < headroom) {
            has_real_nearby = true;
            break;
          }
        }
      }
      if (!has_real_nearby) {
        ground_points->push_back(kv.second);
      }
    }
  }

  if (obstacle_points != nullptr) {
    obstacle_points->clear();
    obstacle_points->reserve(global_obstacle_voxels_.size());
    for (const auto & kv : global_obstacle_voxels_) {
      const OccupancyVoxel & v = kv.second;
      if (v.log_odds < config_.occupied_log_odds_threshold ||
        v.hit_scans < config_.min_obstacle_hit_scans)
      {
        continue;
      }
      if (isObstacleSuppressedByGround(v)) {
        continue;
      }
      obstacle_points->push_back(v.centroid);
    }
  }
}

std::vector<Eigen::Vector3f> VoxelOccupancySubmapManager::extractGlobalGroundPoints() const
{
  std::vector<Eigen::Vector3f> gnd;
  extractGlobalClouds(&gnd, nullptr);
  return gnd;
}

std::vector<Eigen::Vector3f> VoxelOccupancySubmapManager::extractGlobalObstaclePoints() const
{
  std::vector<Eigen::Vector3f> obs;
  extractGlobalClouds(nullptr, &obs);
  return obs;
}

}  // namespace multilayer_exploration
