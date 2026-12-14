#include "multilayer_exploration/polar_ground_segmentation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace multilayer_exploration
{
namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;

struct PolarBin
{
  float min_z{std::numeric_limits<float>::infinity()};
  float r_at_min_z{0.0f};
  float max_z{-std::numeric_limits<float>::infinity()};
  std::uint32_t count{0};
};

struct ValidPointRecord
{
  std::size_t index{0};
  int sector{0};
  float r{0.0f};
  float dz{0.0f};
};

}  // namespace

PolarGroundSegmenter::PolarGroundSegmenter(const PolarGroundConfig & config)
{
  setConfig(config);
}

void PolarGroundSegmenter::setConfig(const PolarGroundConfig & config)
{
  config_ = config;
  config_.num_sectors = std::max(8, config_.num_sectors);
  config_.bin_size = std::max(0.02, config_.bin_size);
  config_.min_range = std::max(0.0, config_.min_range);
  config_.max_range = std::max(config_.min_range + config_.bin_size, config_.max_range);
  config_.max_ground_range_m = std::clamp(
    config_.max_ground_range_m, config_.min_range + config_.bin_size, config_.max_range);
  config_.max_ground_slope_deg = std::clamp(config_.max_ground_slope_deg, 1.0, 60.0);
  config_.ground_slope_slack = std::max(0.0, config_.ground_slope_slack);
  config_.max_step_height = std::max(0.01, config_.max_step_height);
  config_.max_gap_z_jump_m = std::max(0.05, config_.max_gap_z_jump_m);
  config_.max_ground_run_thickness = std::max(0.02, config_.max_ground_run_thickness);
  config_.obstacle_min_height = std::max(0.02, config_.obstacle_min_height);
  config_.obstacle_max_height = std::max(
    config_.obstacle_min_height + 0.05, config_.obstacle_max_height);
  config_.drop_obstacle_depth = std::max(0.05, config_.drop_obstacle_depth);
}

PolarSegmentationResult PolarGroundSegmenter::segment(
  const std::vector<Eigen::Vector3f> & map_points,
  const Eigen::Isometry3d & map_from_base,
  const Eigen::Vector3d & sensor_position_map) const
{
  PolarSegmentationResult out;
  const int num_sectors = config_.num_sectors;
  const float bin_size = static_cast<float>(config_.bin_size);
  const float inv_bin_size = 1.0f / bin_size;
  const int num_bins = std::max(1, static_cast<int>(std::ceil(config_.max_range / config_.bin_size)));
  const std::size_t total_bins =
    static_cast<std::size_t>(num_sectors) * static_cast<std::size_t>(num_bins);

  out.sector_max_free_range.assign(static_cast<std::size_t>(num_sectors), 0.0f);
  if (map_points.empty() || !map_from_base.matrix().allFinite() || !sensor_position_map.allFinite()) {
    return out;
  }

  std::vector<PolarBin> bins(total_bins);
  std::vector<ValidPointRecord> valid_points;
  valid_points.reserve(map_points.size());

  const float sx = static_cast<float>(sensor_position_map.x());
  const float sy = static_cast<float>(sensor_position_map.y());
  const float sz = static_cast<float>(sensor_position_map.z());
  const float min_range = static_cast<float>(config_.min_range);
  const float max_range = static_cast<float>(config_.max_range);
  const float sector_scale = static_cast<float>(num_sectors / kTwoPi);

  for (std::size_t i = 0; i < map_points.size(); ++i) {
    const Eigen::Vector3f & pt = map_points[i];
    if (!pt.allFinite()) {
      continue;
    }
    const float dx = pt.x() - sx;
    const float dy = pt.y() - sy;
    const float dz = pt.z() - sz;
    const float r = std::hypot(dx, dy);
    const float range3d = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (r < min_range || range3d > max_range || range3d < 1e-4f) {
      continue;
    }

    float angle = std::atan2(dy, dx);
    if (angle < 0.0f) {
      angle += static_cast<float>(kTwoPi);
    }
    int s = static_cast<int>(std::floor(angle * sector_scale));
    if (s < 0) {
      s = 0;
    } else if (s >= num_sectors) {
      s %= num_sectors;
    }

    int b = static_cast<int>(std::floor(r * inv_bin_size));
    b = std::clamp(b, 0, num_bins - 1);

    PolarBin & bin = bins[static_cast<std::size_t>(s) * static_cast<std::size_t>(num_bins) +
      static_cast<std::size_t>(b)];
    if (dz < bin.min_z) {
      bin.min_z = dz;
      bin.r_at_min_z = r;
    }
    if (dz > bin.max_z) {
      bin.max_z = dz;
    }
    ++bin.count;

    valid_points.push_back(ValidPointRecord{i, s, r, dz});
  }

  if (valid_points.empty()) {
    return out;
  }

  // Robot contact plane in sensor-relative coordinates (matching mppi_gpu_local_grid.cu).
  const Eigen::Vector3d body_up = map_from_base.linear().col(2);
  const float nx = static_cast<float>(body_up.x());
  const float ny = static_cast<float>(body_up.y());
  const float nz = static_cast<float>(body_up.z());
  const float safe_nz = (std::fabs(nz) > 0.3f) ? nz : (nz >= 0.0f ? 0.3f : -0.3f);

  const Eigen::Vector3d base_rel = map_from_base.translation() - sensor_position_map;
  const float base_dx = static_cast<float>(base_rel.x());
  const float base_dy = static_cast<float>(base_rel.y());
  const float base_dz = static_cast<float>(base_rel.z());
  const float bch = static_cast<float>(config_.base_contact_height);
  const float p0x = base_dx - bch * nx;
  const float p0y = base_dy - bch * ny;
  const float p0z = base_dz - bch * nz;

  const float tan_max_slope = static_cast<float>(
    std::tan(config_.max_ground_slope_deg * kPi / 180.0));
  const float ground_slope_slack = static_cast<float>(config_.ground_slope_slack);
  const float max_step_height = static_cast<float>(config_.max_step_height);
  const float max_gap_z_jump = static_cast<float>(config_.max_gap_z_jump_m);
  const float max_ground_run_thickness = static_cast<float>(config_.max_ground_run_thickness);
  const float ground_seed_radius = static_cast<float>(config_.ground_seed_radius);
  const float ground_seed_z_tol = static_cast<float>(config_.ground_seed_z_tol);
  const float obs_min_h_track = static_cast<float>(config_.obstacle_min_height);

  std::vector<float> polar_ground_z(total_bins, 0.0f);
  std::vector<std::uint8_t> polar_is_ground(total_bins, 0u);
  std::vector<std::uint8_t> polar_occluded(total_bins, 0u);
  std::vector<std::uint8_t> sector_has_seed(static_cast<std::size_t>(num_sectors), 0u);

  const float z_at_sensor_origin = p0z + (nx * p0x + ny * p0y) / safe_nz;
  const float sector_step_rad = static_cast<float>(kTwoPi / static_cast<double>(num_sectors));

  for (int s = 0; s < num_sectors; ++s) {
    const float theta = (static_cast<float>(s) + 0.5f) * sector_step_rad;
    const float ca = std::cos(theta);
    const float sa = std::sin(theta);

    const float contact_slope_raw = -(nx * ca + ny * sa) / safe_nz;
    const float contact_slope = std::clamp(contact_slope_raw, -tan_max_slope, tan_max_slope);

    float last_r = 0.0f;
    float last_z = z_at_sensor_origin;
    float last_slope = contact_slope;
    int last_b = -1;
    bool has_seed = false;
    bool occluded_by_obstacle = false;

    // Recent accepted ground samples in this sector to prevent bin-by-bin
    // slack accumulation from creeping up steep slopes.
    struct GroundSample
    {
      float r;
      float z;
    };
    std::vector<GroundSample> recent_ground;
    recent_ground.reserve(32);
    recent_ground.push_back(GroundSample{last_r, last_z});
    constexpr float kSlopeWindowMeters = 2.0f;

    const std::size_t base_offset =
      static_cast<std::size_t>(s) * static_cast<std::size_t>(num_bins);

    for (int b = 0; b < num_bins; ++b) {
      const std::size_t idx = base_offset + static_cast<std::size_t>(b);
      const PolarBin & bin = bins[idx];
      if (bin.count == 0u) {
        continue;
      }

      const float cur_z = bin.min_z;
      const float cur_r = bin.r_at_min_z;
      const float dr = cur_r - last_r;
      // Over long radial gaps (> 0.5 m), decay the extrapolated slope back
      // toward the robot's physical contact_slope so noisy local slopes can
      // never linearly extrapolate into mid-air and accept wall tops / ceilings.
      const float gap_decay = (dr > 0.50f) ?
        std::exp(-(dr - 0.50f) / 1.50f) : 1.0f;
      const float pred_slope = contact_slope + gap_decay * (last_slope - contact_slope);
      const float pred_z = last_z + pred_slope * std::max(dr, 0.0f);
      const float pred_z_contact = last_z + contact_slope * std::max(dr, 0.0f);
      const float span = bin.max_z - cur_z;
      if (span > max_ground_run_thickness) {
        if (bin.max_z > pred_z + obs_min_h_track) {
          occluded_by_obstacle = true;
        }
        continue;
      }

      if (dr < 0.01f) {
        continue;
      }

      const float dr_eff = std::max(dr, 0.5f * bin_size);
      const float dz = cur_z - last_z;
      const float pred_err = std::fabs(cur_z - pred_z);
      const float contact_pred_err = std::fabs(cur_z - pred_z_contact);

      // Guard against jumping across an occlusion gap (e.g. behind a wall or
      // pillar) onto a wall top (+1.5m) or guardrail (+0.25m) via large dr*tan(slope).
      if (occluded_by_obstacle) {
        polar_occluded[idx] = 1u;
        const float resume_tol = std::min(max_gap_z_jump, ground_slope_slack + 0.08f);
        if (pred_err > resume_tol || contact_pred_err > resume_tol) {
          continue;
        }
      } else if (dr > 0.50f && has_seed) {
        if (pred_err > max_gap_z_jump ||
          (dr > 1.50f && contact_pred_err > max_gap_z_jump))
        {
          if (bin.max_z > pred_z + obs_min_h_track) {
            occluded_by_obstacle = true;
          }
          continue;
        }
      }

      if (std::fabs(dz) > dr_eff * tan_max_slope + ground_slope_slack) {
        if (bin.max_z > pred_z + obs_min_h_track) {
          occluded_by_obstacle = true;
        }
        continue;
      }

      // Check cumulative slope against recent accepted ground points within
      // kSlopeWindowMeters (and always check the most recent sample even across
      // wider gaps) so steep ramps or post-gap wall tops cannot creep past tan_max_slope.
      bool violates_window_slope = false;
      std::size_t checked_samples = 0u;
      for (auto it = recent_ground.rbegin(); it != recent_ground.rend(); ++it) {
        const float win_dr = cur_r - it->r;
        if (checked_samples > 0u && win_dr > kSlopeWindowMeters) {
          break;
        }
        if (win_dr < 0.01f) {
          continue;
        }
        ++checked_samples;
        const float win_dz = cur_z - it->z;
        if (std::fabs(win_dz) > std::max(win_dr, 0.5f * bin_size) * tan_max_slope + ground_slope_slack) {
          violates_window_slope = true;
          break;
        }
      }
      if (violates_window_slope) {
        if (bin.max_z > pred_z + obs_min_h_track) {
          occluded_by_obstacle = true;
        }
        continue;
      }

      if (dr <= 0.15f && dz > max_step_height) {
        if (bin.max_z > pred_z + obs_min_h_track) {
          occluded_by_obstacle = true;
        }
        continue;
      }

      const float px = cur_r * ca;
      const float py = cur_r * sa;
      const float base_dxy = std::hypot(px - base_dx, py - base_dy);
      if (!has_seed) {
        const float z_expected = p0z - (nx * (px - p0x) + ny * (py - p0y)) / safe_nz;
        // Allow seeding anywhere in the physical transition band between the
        // robot's pitched contact plane (z_expected) and a level floor plane
        // (z_at_sensor_origin) so a robot pitched on a ramp never rejects flat
        // ground ahead/behind the ramp as a drop-off or obstacle.
        const float z_lo = std::min(z_expected, z_at_sensor_origin);
        const float z_hi = std::max(z_expected, z_at_sensor_origin);
        const float band_err = (cur_z < z_lo) ? (z_lo - cur_z) :
          ((cur_z > z_hi) ? (cur_z - z_hi) : 0.0f);
        const float seed_tol = (base_dxy <= ground_seed_radius) ?
          ground_seed_z_tol :
          std::min(max_gap_z_jump, dr_eff * tan_max_slope + ground_slope_slack);
        // Reject upward guardrail bars/curbs whose top exceeds obstacle height
        // above the transition band.
        const float max_upward_seed = std::min(
          seed_tol,
          std::max(obs_min_h_track, dr_eff * tan_max_slope + ground_slope_slack));
        if (band_err > seed_tol ||
          bin.max_z > z_hi + max_upward_seed + 0.02f)
        {
          if (bin.max_z > z_hi + obs_min_h_track) {
            occluded_by_obstacle = true;
          }
          continue;
        }
      }

      const float seg_m = dz / std::max(dr, 1e-4f);
      for (int k = last_b + 1; k <= b; ++k) {
        const float r_k = (static_cast<float>(k) + 0.5f) * bin_size;
        polar_ground_z[base_offset + static_cast<std::size_t>(k)] =
          last_z + seg_m * (r_k - last_r);
      }
      polar_is_ground[idx] = 1u;
      polar_occluded[idx] = 0u;
      occluded_by_obstacle = false;

      const float clamped_m = std::clamp(
        dz / std::max(dr, bin_size), -tan_max_slope, tan_max_slope);
      if (has_seed) {
        const float alpha = std::clamp(dr / (dr + 0.20f), 0.25f, 0.75f);
        last_slope = (1.0f - alpha) * last_slope + alpha * clamped_m;
      } else if (dr > 0.5f) {
        last_slope = clamped_m;
      }

      last_r = cur_r;
      last_z = cur_z;
      last_b = b;
      has_seed = true;
      recent_ground.push_back(GroundSample{cur_r, cur_z});
    }

    for (int k = last_b + 1; k < num_bins; ++k) {
      const float r_k = (static_cast<float>(k) + 0.5f) * bin_size;
      polar_ground_z[base_offset + static_cast<std::size_t>(k)] =
        last_z + last_slope * (r_k - last_r);
    }
    sector_has_seed[static_cast<std::size_t>(s)] = has_seed ? 1u : 0u;
  }

  // Smooth non-ground bins across adjacent sectors.
  std::vector<float> polar_ground_z_smooth(total_bins, 0.0f);
  for (int s = 0; s < num_sectors; ++s) {
    const std::size_t base_offset =
      static_cast<std::size_t>(s) * static_cast<std::size_t>(num_bins);
    for (int b = 0; b < num_bins; ++b) {
      const std::size_t idx = base_offset + static_cast<std::size_t>(b);
      if (polar_is_ground[idx] != 0u) {
        polar_ground_z_smooth[idx] = polar_ground_z[idx];
        continue;
      }
      float w_sum = 0.0f;
      float z_sum = 0.0f;
      for (int ds = -1; ds <= 1; ++ds) {
        int ns = s + ds;
        if (ns < 0) {
          ns += num_sectors;
        } else if (ns >= num_sectors) {
          ns -= num_sectors;
        }
        const std::size_t nidx =
          static_cast<std::size_t>(ns) * static_cast<std::size_t>(num_bins) +
          static_cast<std::size_t>(b);
        float w = 0.5f;
        if (polar_is_ground[nidx] != 0u) {
          w = 4.0f;
        } else if (ds == 0 && sector_has_seed[static_cast<std::size_t>(s)] != 0u) {
          w = 2.0f;
        } else if (sector_has_seed[static_cast<std::size_t>(ns)] != 0u) {
          w = 1.5f;
        }
        w_sum += w;
        z_sum += w * polar_ground_z[nidx];
      }
      polar_ground_z_smooth[idx] = (w_sum > 0.0f) ? (z_sum / w_sum) : polar_ground_z[idx];
    }
  }

  // Classify every valid point and track per-sector nearest blocking range.
  const float obs_min_h = static_cast<float>(config_.obstacle_min_height);
  const float obs_max_h = static_cast<float>(config_.obstacle_max_height);
  const float drop_depth = static_cast<float>(config_.drop_obstacle_depth);
  const float max_ground_range = static_cast<float>(config_.max_ground_range_m);

  std::vector<float> sector_nearest_block(
    static_cast<std::size_t>(num_sectors), max_range);
  std::vector<float> sector_farthest_ground(
    static_cast<std::size_t>(num_sectors), 0.0f);

  out.ground_points.reserve(valid_points.size() / 2);
  out.obstacle_points.reserve(valid_points.size() / 2);

  for (const auto & rec : valid_points) {
    const float bf = rec.r * inv_bin_size - 0.5f;
    const int b0 = std::clamp(static_cast<int>(std::floor(bf)), 0, num_bins - 1);
    const int b1 = std::min(b0 + 1, num_bins - 1);
    const float t = std::clamp(bf - static_cast<float>(b0), 0.0f, 1.0f);

    const std::size_t s_off =
      static_cast<std::size_t>(rec.sector) * static_cast<std::size_t>(num_bins);
    const float gnd_z =
      (1.0f - t) * polar_ground_z_smooth[s_off + static_cast<std::size_t>(b0)] +
      t * polar_ground_z_smooth[s_off + static_cast<std::size_t>(b1)];
    const float h = rec.dz - gnd_z;

    const Eigen::Vector3f & map_pt = map_points[rec.index];
    const auto s_idx = static_cast<std::size_t>(rec.sector);
    const int bin_idx = std::clamp(
      static_cast<int>(std::floor(rec.r * inv_bin_size)), 0, num_bins - 1);
    const bool bin_is_ground =
      polar_is_ground[s_off + static_cast<std::size_t>(bin_idx)] != 0u;
    const bool bin_occluded =
      polar_occluded[s_off + static_cast<std::size_t>(bin_idx)] != 0u;

    if (h >= obs_min_h && h <= obs_max_h) {
      if (rec.r <= max_ground_range) {
        out.obstacle_points.push_back(map_pt);
      }
      sector_nearest_block[s_idx] = std::min(sector_nearest_block[s_idx], rec.r);
    } else if (h <= -drop_depth) {
      out.drop_off_points.push_back(map_pt);
      if (config_.include_drop_off_in_obstacles && rec.r <= max_ground_range) {
        out.obstacle_points.push_back(map_pt);
      }
      sector_nearest_block[s_idx] = std::min(sector_nearest_block[s_idx], rec.r);
    } else if (!bin_is_ground && !bin_occluded && rec.r <= std::min(max_ground_range, 6.0f) &&
      h >= 0.035f && h <= obs_max_h)
    {
      // Near-field unoccluded bin explicitly rejected by slope/step tracking
      // (e.g. untraversable low 12 deg ramp): classify as obstacle without
      // turning far-range or occluded flat floor shadows into ghost obstacles.
      out.obstacle_points.push_back(map_pt);
      sector_nearest_block[s_idx] = std::min(sector_nearest_block[s_idx], rec.r);
    } else if (bin_is_ground && h > -drop_depth && h < obs_min_h) {
      if (rec.r <= max_ground_range) {
        out.ground_points.push_back(map_pt);
        sector_farthest_ground[s_idx] = std::max(sector_farthest_ground[s_idx], rec.r);
      }
    }
    // Points with h > obs_max_h are ceiling/overhead and intentionally ignored.
  }

  for (int s = 0; s < num_sectors; ++s) {
    const auto s_idx = static_cast<std::size_t>(s);
    out.sector_max_free_range[s_idx] = std::min(
      sector_farthest_ground[s_idx], sector_nearest_block[s_idx]);
  }

  // Bridge the near-field LiDAR vertical-FOV blind spot directly beneath the
  // robot (e.g. Hesai -15 deg hits the floor at ~1.7m for diff_drive, ~2.5m for
  // ackermann) using the robot's physical contact plane, strictly clamped per
  // sector before any detected obstacle or drop-off.
  if (config_.blind_spot_fill_radius_m > 0.05 && !out.ground_points.empty()) {
    const float fill_r = static_cast<float>(config_.blind_spot_fill_radius_m);
    const float step = static_cast<float>(std::max(0.10, config_.blind_spot_fill_step_m));
    const Eigen::Vector3d body_ex = map_from_base.linear().col(0);
    const Eigen::Vector3d body_ey = map_from_base.linear().col(1);
    const Eigen::Vector3d contact_origin =
      map_from_base.translation() - body_up * config_.base_contact_height;

    const int n_steps = static_cast<int>(std::ceil(fill_r / step));
    for (int ix = -n_steps; ix <= n_steps; ++ix) {
      for (int iy = -n_steps; iy <= n_steps; ++iy) {
        const float lx = static_cast<float>(ix) * step;
        const float ly = static_cast<float>(iy) * step;
        const float r_base = std::hypot(lx, ly);
        if (r_base > fill_r) {
          continue;
        }
        const Eigen::Vector3d pt_map =
          contact_origin + body_ex * static_cast<double>(lx) + body_ey * static_cast<double>(ly);
        const float dx = static_cast<float>(pt_map.x() - sensor_position_map.x());
        const float dy = static_cast<float>(pt_map.y() - sensor_position_map.y());
        const float r_sensor = std::hypot(dx, dy);

        // Always allow the robot's own chassis footprint (< 0.45m); outside it,
        // verify this sector has no closer obstacle/drop-off blocking the ray.
        if (r_base > 0.45f) {
          float angle = std::atan2(dy, dx);
          if (angle < 0.0f) {
            angle += static_cast<float>(kTwoPi);
          }
          int s = static_cast<int>(std::floor(angle * sector_scale));
          s = std::clamp(s, 0, num_sectors - 1);
          bool blocked = false;
          for (int ds = -2; ds <= 2; ++ds) {
            int ns = (s + ds + num_sectors) % num_sectors;
            if (r_sensor >= sector_nearest_block[static_cast<std::size_t>(ns)] - 0.45f) {
              blocked = true;
              break;
            }
          }
          if (blocked) {
            continue;
          }
        }
        out.ground_points.push_back(pt_map.cast<float>());
      }
    }
  }

  return out;
}

}  // namespace multilayer_exploration
