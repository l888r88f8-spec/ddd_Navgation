// Copyright 2026 DDDMobileRobot
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef GRID_GLOBAL_PLANNER__GRID_TERRAIN_CUDA_H_
#define GRID_GLOBAL_PLANNER__GRID_TERRAIN_CUDA_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "grid_global_planner/terrain_types.h"

namespace grid_global_planner
{
namespace cuda_accel
{

constexpr std::uint32_t kGpuMaxRegionRefs = 128U;

// Status flags returned per candidate cell from CUDA continuous ground fitting.
enum GpuCellFitStatus : std::uint8_t
{
  kGpuCellRejected = 0,
  kGpuCellAccepted = 1,
  kGpuCellNeedsCpuFallback = 2,
};

struct GpuContinuousCandidate
{
  std::int32_t cell_x{0};
  std::int32_t cell_y{0};
  double anchor_x{0.0};
  double anchor_y{0.0};
  double own_z_first{0.0};
  std::int32_t anchor_bin_x{0};
  std::int32_t anchor_bin_y{0};
  std::uint8_t has_own{0};
};

struct GpuContinuousFitParams
{
  double resolution{0.20};
  double origin_x{0.0};
  double origin_y{0.0};
  double regional_radius_m{0.55};
  double max_gap_fill_m{0.75};
  double max_plane_rms_m{0.065};
  double max_inlier_residual_m{0.08};
  double min_region_confidence{0.45};
  double min_angular_coverage{0.25};
  double max_step_height_m{0.045};
  double max_slope_rad{0.145};
  std::uint32_t min_region_points{5};
  std::uint32_t max_candidate_seeds{256};
  std::int32_t min_bin_x{0};
  std::int32_t min_bin_y{0};
  std::int32_t num_bins_x{0};
  std::int32_t num_bins_y{0};
};

struct GpuContinuousCellResult
{
  std::uint8_t status{kGpuCellRejected};
  std::uint8_t inferred{0};
  std::uint8_t needs_cliff_check{0};
  std::uint8_t rejected_exterior{0};
  double center_z{0.0};
  double centroid_x{0.0};
  double centroid_y{0.0};
  double centroid_z{0.0};
  double normal_x{0.0};
  double normal_y{0.0};
  double normal_z{1.0};
  double rms{0.0};
  double confidence{0.0};
  double corners_z[4]{0.0, 0.0, 0.0, 0.0};
  std::uint32_t own_count{0};
  std::uint32_t support_cells{0};
  std::uint32_t ref_count{0};
  std::uint32_t inlier_count{0};
  std::uint64_t inlier_mask[2]{0ULL, 0ULL};
  std::uint32_t ref_indices[kGpuMaxRegionRefs]{};
};

struct GpuObstacleSurfaceNode
{
  double rep_x{0.0};
  double rep_y{0.0};
  double rep_z{0.0};
  double corner_x0{0.0};
  double corner_y0{0.0};
  double corner_x1{0.0};
  double corner_y1{0.0};
  double corner_z[4]{0.0, 0.0, 0.0, 0.0};
  double plane_cx{0.0};
  double plane_cy{0.0};
  double plane_cz{0.0};
  double plane_nx{0.0};
  double plane_ny{0.0};
  double plane_nz{1.0};
  std::uint8_t supported{0};
  std::uint8_t has_corners{0};
  std::uint8_t plane_valid{0};
};

struct GpuObstacleAssocParams
{
  double origin_x{0.0};
  double origin_y{0.0};
  double resolution{0.20};
  double ground_duplicate_tolerance_m{0.07};
  double obstacle_blocking_height_m{0.80};
  double max_xy_distance_m{0.45};
  std::int32_t association_halo{2};
  std::int32_t min_cell_x{0};
  std::int32_t min_cell_y{0};
  std::int32_t num_cells_x{0};
  std::int32_t num_cells_y{0};
};

struct GpuObstacleAssocOutput
{
  std::vector<std::uint32_t> counts;
  std::vector<double> z_min;
  std::vector<double> z_max;
  std::uint64_t duplicate_ground_obstacles{0};
  std::uint64_t ignored_overhead_obstacles{0};
};

// Returns true if a usable CUDA GPU is available and not disabled by
// GRID_DISABLE_CUDA=1.
bool IsCudaTerrainAvailable() noexcept;

// Returns the runtime backend mode: "cuda-zero-copy" on integrated/unified
// memory GPUs, "cuda-staged-dma" on discrete PCIe GPUs, or "cpu" when disabled.
const char * CudaTerrainExecutionMode() noexcept;

// Batch-fits continuous ground planes on GPU for all candidate cells using
// persistent host/device buffers (auto-selected zero-copy or async DMA) on a
// single CUDA stream.
bool CudaFitContinuousGroundBatch(
  const std::vector<Point3> & points,
  const std::vector<std::int32_t> & point_cell_x,
  const std::vector<std::int32_t> & point_cell_y,
  const std::vector<std::uint32_t> & bin_offsets,
  const std::vector<std::uint32_t> & bin_point_indices,
  const std::vector<GpuContinuousCandidate> & candidates,
  const GpuContinuousFitParams & params,
  std::vector<GpuContinuousCellResult> * out_results);

// Batch-associates explicit obstacle points to nearest supported terrain nodes
// on GPU using persistent mapped pinned buffers and a single CUDA stream.
bool CudaAssociateStaticObstacles(
  const std::vector<GpuObstacleSurfaceNode> & nodes,
  const std::vector<std::uint32_t> & cell_node_offsets,
  const std::vector<std::uint32_t> & cell_node_indices,
  const std::vector<Point3> & obstacle_points,
  const GpuObstacleAssocParams & params,
  GpuObstacleAssocOutput * output);

// Computes two bounded multi-source shortest-path distance fields (e.g.
// occupied & unknown-boundary) simultaneously on a CSR terrain graph on GPU
// using deterministic pull-based relaxation with zero atomics and a single
// stream synchronization.
bool CudaBoundedMultiSourceDistancesDual(
  std::size_t node_count,
  const std::vector<std::uint32_t> & row_offsets,
  const std::vector<std::uint32_t> & col_indices,
  const std::vector<double> & edge_weights,
  const std::vector<std::uint32_t> & seeds_a,
  const std::vector<std::uint32_t> & seeds_b,
  double truncation_distance_m,
  double min_edge_weight_m,
  std::vector<double> * out_dist_a,
  std::vector<double> * out_dist_b);

}  // namespace cuda_accel
}  // namespace grid_global_planner

#endif  // GRID_GLOBAL_PLANNER__GRID_TERRAIN_CUDA_H_
