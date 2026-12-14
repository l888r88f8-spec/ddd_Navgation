#ifndef MULTILAYER_EXPLORATION__POLAR_GROUND_SEGMENTATION_HPP_
#define MULTILAYER_EXPLORATION__POLAR_GROUND_SEGMENTATION_HPP_

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstdint>
#include <vector>

namespace multilayer_exploration
{

struct PolarGroundConfig
{
  int num_sectors{180};
  double bin_size{0.10};
  double min_range{0.35};
  double max_range{15.0};
  // Max horizontal range to emit into ground_points (suppresses sparse,
  // pitch-lever-arm-tilted far-range LiDAR rings from stamping drifted seams).
  double max_ground_range_m{10.0};

  // Robot geometry & climbability (override per vehicle: diff_drive=8 deg, ackermann=30 deg)
  double base_contact_height{0.1525};
  double max_ground_slope_deg{8.0};
  double ground_slope_slack{0.05};
  double max_step_height{0.10};
  double max_gap_z_jump_m{0.20};
  double max_ground_run_thickness{0.20};
  double ground_seed_radius{2.0};
  double ground_seed_z_tol{0.18};

  // Classification vertical thresholds relative to tracked polar ground surface
  double obstacle_min_height{0.08};
  double obstacle_max_height{0.85};
  double drop_obstacle_depth{0.25};
  bool include_drop_off_in_obstacles{true};

  // Fill the near-field LiDAR vertical-FOV blind spot directly under the robot
  // along the robot's contact plane (clamped per-sector before any obstacle).
  // Set <= 0.0 to disable.
  double blind_spot_fill_radius_m{2.1};
  double blind_spot_fill_step_m{0.20};
};

struct PolarSegmentationResult
{
  std::vector<Eigen::Vector3f> ground_points;
  std::vector<Eigen::Vector3f> obstacle_points;
  std::vector<Eigen::Vector3f> drop_off_points;
  // Per-sector farthest ground-supported range before the first obstacle/drop-off.
  std::vector<float> sector_max_free_range;
};

class PolarGroundSegmenter
{
public:
  explicit PolarGroundSegmenter(const PolarGroundConfig & config = PolarGroundConfig{});

  void setConfig(const PolarGroundConfig & config);
  const PolarGroundConfig & config() const noexcept {return config_;}

  // Segment map-frame points into ground, obstacles (including untraversable
  // steep slopes), and drop-offs using the robot's contact plane as prior.
  PolarSegmentationResult segment(
    const std::vector<Eigen::Vector3f> & map_points,
    const Eigen::Isometry3d & map_from_base,
    const Eigen::Vector3d & sensor_position_map) const;

private:
  PolarGroundConfig config_;
};

}  // namespace multilayer_exploration

#endif  // MULTILAYER_EXPLORATION__POLAR_GROUND_SEGMENTATION_HPP_
