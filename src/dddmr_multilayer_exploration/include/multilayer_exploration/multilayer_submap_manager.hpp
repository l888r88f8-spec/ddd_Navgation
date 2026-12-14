#ifndef MULTILAYER_EXPLORATION__MULTILAYER_SUBMAP_MANAGER_HPP_
#define MULTILAYER_EXPLORATION__MULTILAYER_SUBMAP_MANAGER_HPP_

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

struct SubmapManagerConfig
{
  double cell_resolution{0.20};
  // Finer internal submap surfel resolution eliminates 0.20->0.20 Moire
  // resampling holes when submaps are rotated/translated during loop closure.
  double submap_cell_resolution{0.14};
  double layer_gap_threshold{0.35};
  // Max vertical difference to fuse a new ground observation into an already
  // well-observed ground surfel; larger same-layer offsets (0.08..0.35m) are
  // treated as Z-drift and deferred until PGO loop closure aligns the submaps.
  double max_ground_fusion_dz_m{0.08};
  // Minimum accumulated observations required before exporting an obstacle
  // surfel (suppresses single-frame tilt/jitter false obstacles).
  std::uint32_t min_obstacle_observations{1};
  double submap_max_distance_m{8.0};
  std::size_t submap_max_keyframes{15};
  std::uint32_t max_points_per_surfel{64};
  double loop_translation_threshold_m{0.05};
  double loop_rotation_threshold_rad{0.017453292519943295};  // 1 deg
  int tile_size_cells{16};
};

struct CellKey
{
  std::int32_t ix{0};
  std::int32_t iy{0};

  bool operator==(const CellKey & other) const noexcept
  {
    return ix == other.ix && iy == other.iy;
  }
};

struct CellKeyHash
{
  std::size_t operator()(const CellKey & key) const noexcept
  {
    const std::uint64_t a = static_cast<std::uint32_t>(key.ix);
    const std::uint64_t b = static_cast<std::uint32_t>(key.iy);
    std::uint64_t h = (a << 32) ^ b;
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33);
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= (h >> 33);
    return static_cast<std::size_t>(h);
  }
};

struct TileKey
{
  std::int32_t tx{0};
  std::int32_t ty{0};

  bool operator==(const TileKey & other) const noexcept
  {
    return tx == other.tx && ty == other.ty;
  }
};

struct TileKeyHash
{
  std::size_t operator()(const TileKey & key) const noexcept
  {
    return CellKeyHash{}(CellKey{key.tx, key.ty});
  }
};

struct Surfel
{
  Eigen::Vector3f centroid{Eigen::Vector3f::Zero()};
  float z_min{0.0f};
  float z_max{0.0f};
  std::uint32_t count{0};
  // Minimum horizontal observation range (m) recorded for this surfel; allows
  // accurate close-range passes to override earlier far-range tilted rings.
  float min_range_m{std::numeric_limits<float>::infinity()};
};

using MultilayerGrid = std::unordered_map<CellKey, std::vector<Surfel>, CellKeyHash>;

struct Submap
{
  std::size_t id{0};
  std::size_t anchor_keyframe_idx{0};
  std::size_t last_keyframe_idx{0};
  bool has_last_keyframe{false};
  Eigen::Isometry3d anchor_pose_map{Eigen::Isometry3d::Identity()};
  MultilayerGrid ground_layers;
  MultilayerGrid obstacle_layers;
  std::size_t keyframe_count{0};
  bool sealed{false};
};

struct InsertScanResult
{
  std::size_t active_submap_id{0};
  bool created_new_submap{false};
  std::size_t dirty_tile_count{0};
};

struct RecompositionResult
{
  bool recomposed{false};
  std::size_t submap_count{0};
  std::size_t ground_surfel_count{0};
  std::size_t obstacle_surfel_count{0};
  double max_translation_shift_m{0.0};
  double max_rotation_shift_rad{0.0};
  double elapsed_ms{0.0};
};

class MultilayerSubmapManager
{
public:
  explicit MultilayerSubmapManager(const SubmapManagerConfig & config = SubmapManagerConfig{});

  void setConfig(const SubmapManagerConfig & config);
  const SubmapManagerConfig & config() const noexcept {return config_;}

  void clear();

  // Insert segmented map-frame ground & obstacle points associated with a PGO keyframe.
  InsertScanResult insertScan(
    std::size_t keyframe_idx,
    const Eigen::Isometry3d & keyframe_pose_map,
    const PolarSegmentationResult & segmentation);

  // Sync submap anchor poses against PGO's latest optimized keyframe trajectory.
  // If any anchor shifted beyond the loop-closure thresholds, recomposes the
  // entire global multilayer grid from compressed submap surfels.
  RecompositionResult syncKeyframePoses(
    const std::vector<Eigen::Isometry3d> & optimized_keyframe_poses);

  // Force recomposition of the global multilayer grid from all stored submaps.
  RecompositionResult recomposeGlobalGrid();

  // Extract global surfel centroids (for building or refreshing TerrainSnapshot / obstacles).
  std::vector<Eigen::Vector3f> extractGlobalGroundPoints() const;
  std::vector<Eigen::Vector3f> extractGlobalObstaclePoints() const;

  // Extract surfel centroids restricted to specific dirty tiles.
  std::vector<Eigen::Vector3f> extractTileGroundPoints(
    const std::vector<TileKey> & tiles) const;
  std::vector<Eigen::Vector3f> extractTileObstaclePoints(
    const std::vector<TileKey> & tiles) const;

  // Consume dirty state for incremental downstream updates.
  std::vector<TileKey> consumeDirtyTiles();
  bool consumeFullRebuildPending() noexcept;

  // Query all vertical layers at a map (x, y) location (sorted ascending by z).
  std::vector<Surfel> queryGroundLayers(double x, double y) const;
  std::vector<Surfel> queryObstacleLayers(double x, double y) const;

  CellKey worldToCell(double x, double y) const noexcept;
  TileKey cellToTile(const CellKey & cell) const noexcept;

  std::size_t submapCount() const noexcept {return submaps_.size();}
  const std::vector<Submap> & submaps() const noexcept {return submaps_;}
  std::size_t globalGroundSurfelCount() const noexcept;
  std::size_t globalObstacleSurfelCount() const noexcept;
  std::uint64_t revision() const noexcept {return revision_;}

private:
  bool shouldStartNewSubmap(const Eigen::Isometry3d & keyframe_pose_map) const;
  CellKey pointToCell(double x, double y, double resolution) const noexcept;
  void fuseSurfelIntoGrid(
    MultilayerGrid & grid,
    double grid_resolution,
    const Eigen::Vector3f & point,
    float z_min,
    float z_max,
    std::uint32_t weight,
    bool record_dirty_tile,
    bool apply_ground_drift_gate,
    float obs_range_m = std::numeric_limits<float>::infinity());
  bool isConfirmedObstacleSurfel(
    const CellKey & cell,
    const Surfel & obs_surfel) const noexcept;

  SubmapManagerConfig config_;
  std::vector<Submap> submaps_;
  MultilayerGrid global_ground_layers_;
  MultilayerGrid global_obstacle_layers_;
  std::unordered_set<TileKey, TileKeyHash> dirty_tiles_;
  bool full_rebuild_pending_{false};
  std::uint64_t revision_{0};
};

}  // namespace multilayer_exploration

#endif  // MULTILAYER_EXPLORATION__MULTILAYER_SUBMAP_MANAGER_HPP_
