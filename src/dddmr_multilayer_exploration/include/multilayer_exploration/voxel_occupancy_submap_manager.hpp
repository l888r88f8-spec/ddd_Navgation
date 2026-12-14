#ifndef MULTILAYER_EXPLORATION__VOXEL_OCCUPANCY_SUBMAP_MANAGER_HPP_
#define MULTILAYER_EXPLORATION__VOXEL_OCCUPANCY_SUBMAP_MANAGER_HPP_

#include "multilayer_exploration/multilayer_submap_manager.hpp"
#include "multilayer_exploration/polar_ground_segmentation.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace multilayer_exploration
{

struct VoxelOccupancyConfig
{
  // 3D obstacle occupancy voxel resolution (m).
  double voxel_size_m{0.12};
  // Ground surfel resolution (global 0.20m / submap 0.14m).
  double column_resolution_m{0.20};
  double submap_ground_resolution_m{0.14};
  // Ground multilayer separation: absorbs multi-pass SLAM Z-drift (< 0.35m)
  // within one smooth ground layer while keeping ramps next to guardrails
  // (>= 0.40m separation) and upper decks cleanly separated.
  double ground_layer_gap_m{0.35};
  double max_ground_fusion_dz_m{0.08};
  std::uint32_t max_ground_samples_per_surfel{64};

  // Sensor range & vertical acceptance bounds (relative to robot base).
  double min_range_m{0.35};
  double max_mapping_range_m{10.0};
  double max_height_above_base_m{2.0};
  double max_depth_below_base_m{2.0};

  // Robot geometry & obstacle height bounds.
  double base_contact_height_m{0.1525};
  double max_ground_thickness_m{0.10};
  double vertical_segment_gap_m{0.22};
  double headroom_clearance_m{1.0};
  double min_deck_separation_m{0.40};
  double obstacle_min_height_m{0.07};
  double obstacle_max_height_m{0.85};

  // Probabilistic log-odds occupancy + 3D DDA raycast free-space clearing
  // applied exclusively to the 3D obstacle voxel map (ground rays carve away
  // ghost / dynamic obstacle voxels without ever eroding flat floors or ramps).
  bool enable_raycast_clearing{true};
  float log_odds_hit_near{1.2f};
  float log_odds_hit_mid{0.9f};
  float log_odds_hit_far{0.6f};
  float log_odds_miss{0.70f};
  float log_odds_min{-2.5f};
  float log_odds_max{3.5f};
  float occupied_log_odds_threshold{0.5f};
  double raycast_endpoint_margin_m{0.35};
  std::uint16_t min_ground_hit_scans{1};
  std::uint16_t min_obstacle_hit_scans{2};
  std::uint16_t max_samples_per_voxel{64};

  // Fallback-only near-field blind-spot seed beneath the robot (never overwrites
  // columns that already have real LiDAR observations, and strictly blocked by
  // obstacles with a conservative angular & radial clearance).
  double chassis_footprint_radius_m{0.45};
  double blind_spot_fill_radius_m{1.85};
  double blind_spot_fill_step_m{0.20};
  double blind_spot_obstacle_margin_m{0.50};

  // PGO submap lifecycle & loop-closure recomposition thresholds.
  double submap_max_distance_m{3.5};
  std::size_t submap_max_keyframes{15};
  double loop_translation_threshold_m{0.03};
  double loop_rotation_threshold_rad{0.005};
};

struct VoxelKey
{
  std::int32_t ix{0};
  std::int32_t iy{0};
  std::int32_t iz{0};

  bool operator==(const VoxelKey & other) const noexcept
  {
    return ix == other.ix && iy == other.iy && iz == other.iz;
  }
};

struct VoxelKeyHash
{
  std::size_t operator()(const VoxelKey & key) const noexcept
  {
    const std::uint64_t a = static_cast<std::uint32_t>(key.ix);
    const std::uint64_t b = static_cast<std::uint32_t>(key.iy);
    const std::uint64_t c = static_cast<std::uint32_t>(key.iz);
    std::uint64_t h = (a * 0x9e3779b97f4a7c15ULL) ^
      (b * 0xbf58476d1ce4e5b9ULL) ^
      (c * 0x94d049bb133111ebULL);
    h ^= (h >> 30);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= (h >> 27);
    h *= 0x94d049bb133111ebULL;
    h ^= (h >> 31);
    return static_cast<std::size_t>(h);
  }
};

struct OccupancyVoxel
{
  Eigen::Vector3f centroid{Eigen::Vector3f::Zero()};
  float z_min{0.0f};
  float z_max{0.0f};
  float log_odds{0.0f};
  std::uint16_t hit_scans{0};
  std::uint16_t sample_count{0};
  float min_range_m{std::numeric_limits<float>::infinity()};
  std::uint32_t owner_submap_id{0};
};

using VoxelGrid = std::unordered_map<VoxelKey, OccupancyVoxel, VoxelKeyHash>;

struct VoxelSubmap
{
  std::size_t id{0};
  std::size_t anchor_keyframe_idx{0};
  std::size_t last_keyframe_idx{0};
  bool has_last_keyframe{false};
  Eigen::Isometry3d anchor_pose_map{Eigen::Isometry3d::Identity()};
  // Local ground surfels (multi-layer, immune to cross-pass Z-drift wall false positives).
  MultilayerGrid local_ground_layers;
  // Local 3D obstacle occupancy voxels (multi-Z preserved, raycast-clearable).
  VoxelGrid local_obstacle_voxels;
  // Fallback-only wheel-contact seeds stored in anchor local frame.
  std::unordered_map<CellKey, Eigen::Vector3f, CellKeyHash> local_contact_seeds;
  std::size_t keyframe_count{0};
  bool sealed{false};
};

class VoxelOccupancySubmapManager
{
public:
  explicit VoxelOccupancySubmapManager(
    const VoxelOccupancyConfig & config = VoxelOccupancyConfig{});

  void setConfig(const VoxelOccupancyConfig & config);
  const VoxelOccupancyConfig & config() const noexcept {return config_;}

  void clear();

  // Primary drift-proof entry point: integrates intra-scan segmented ground
  // points into multilayer ground surfels and obstacle points into 3D
  // occupancy voxels, using ALL scan rays (ground + obstacle) to raycast-clear
  // ghost / departed dynamic obstacle voxels.
  InsertScanResult insertSegmentedScan(
    std::size_t keyframe_idx,
    const Eigen::Isometry3d & keyframe_pose_map,
    const Eigen::Isometry3d & map_from_base,
    const Eigen::Vector3d & sensor_position_map,
    const std::vector<Eigen::Vector3f> & ground_points,
    const std::vector<Eigen::Vector3f> & obstacle_points);

  // Convenience wrapper: runs intra-scan PolarGroundSegmenter (with blind-spot
  // fill disabled so fallback-only seeds are managed cleanly here) and calls
  // insertSegmentedScan().
  InsertScanResult insertRawScan(
    std::size_t keyframe_idx,
    const Eigen::Isometry3d & keyframe_pose_map,
    const Eigen::Isometry3d & map_from_base,
    const Eigen::Vector3d & sensor_position_map,
    const std::vector<Eigen::Vector3f> & map_points,
    const PolarGroundConfig & polar_config);

  // Overload using default PolarGroundConfig derived from VoxelOccupancyConfig.
  InsertScanResult insertRawScan(
    std::size_t keyframe_idx,
    const Eigen::Isometry3d & keyframe_pose_map,
    const Eigen::Isometry3d & map_from_base,
    const Eigen::Vector3d & sensor_position_map,
    const std::vector<Eigen::Vector3f> & map_points);

  // Sync submap anchor poses against PGO's optimized trajectory and rigidly
  // recompose ground surfels and surviving 3D obstacle voxels on loop closure.
  RecompositionResult syncKeyframePoses(
    const std::vector<Eigen::Isometry3d> & optimized_keyframe_poses);

  RecompositionResult recomposeGlobalVoxels();

  // Extract clean ground surfels and confirmed 3D multi-voxel obstacle points.
  void extractGlobalClouds(
    std::vector<Eigen::Vector3f> * ground_points,
    std::vector<Eigen::Vector3f> * obstacle_points) const;

  std::vector<Eigen::Vector3f> extractGlobalGroundPoints() const;
  std::vector<Eigen::Vector3f> extractGlobalObstaclePoints() const;

  std::vector<OccupancyVoxel> queryObstacleColumnVoxels(double x, double y) const;
  std::vector<Surfel> queryGroundLayers(double x, double y) const;

  VoxelKey pointToVoxel(double x, double y, double z) const noexcept;
  CellKey pointToCell(double x, double y, double resolution) const noexcept;
  CellKey pointToColumn(double x, double y) const noexcept;

  std::size_t submapCount() const noexcept {return submaps_.size();}
  std::size_t globalObstacleVoxelCount() const noexcept;
  std::size_t globalGroundSurfelCount() const noexcept;
  std::uint64_t revision() const noexcept {return revision_;}

private:
  bool shouldStartNewSubmap(const Eigen::Isometry3d & keyframe_pose_map) const;

  void fuseGroundSurfel(
    MultilayerGrid & grid,
    double resolution,
    const Eigen::Vector3f & point,
    std::uint32_t weight,
    float obs_range_m);

  void fuseObstacleVoxel(
    VoxelGrid & grid,
    const VoxelKey & key,
    const Eigen::Vector3f & centroid,
    float z_min,
    float z_max,
    float log_odds_delta,
    std::uint16_t hit_scan_inc,
    std::uint16_t samples,
    float obs_range_m,
    std::uint32_t owner_submap_id);

  void clearRayObstacles(
    const Eigen::Vector3f & origin,
    const Eigen::Vector3f & endpoint,
    const VoxelKey & end_key,
    std::unordered_set<VoxelKey, VoxelKeyHash> * protected_or_cleared);

  void collectFallbackBlindSpotSeeds(
    const Eigen::Isometry3d & map_from_base,
    const Eigen::Vector3d & sensor_position_map,
    const std::vector<Eigen::Vector3f> & obstacle_points,
    VoxelSubmap & active_submap,
    const Eigen::Isometry3f & anchor_from_map);

  bool isObstacleSuppressedByGround(const OccupancyVoxel & v) const noexcept;

  VoxelOccupancyConfig config_;
  std::vector<VoxelSubmap> submaps_;
  MultilayerGrid global_ground_layers_;
  VoxelGrid global_obstacle_voxels_;
  std::unordered_map<CellKey, Eigen::Vector3f, CellKeyHash> global_contact_seeds_;
  std::uint64_t revision_{0};
};

}  // namespace multilayer_exploration

#endif  // MULTILAYER_EXPLORATION__VOXEL_OCCUPANCY_SUBMAP_MANAGER_HPP_
