// Copyright 2026 DDDMobileRobot
//
// Fallback stub compiled when CUDA / nvcc is unavailable.

#include "grid_global_planner/grid_terrain_cuda.h"

namespace grid_global_planner
{
namespace cuda_accel
{

bool IsCudaTerrainAvailable() noexcept
{
  return false;
}

const char * CudaTerrainExecutionMode() noexcept
{
  return "cpu";
}

bool CudaFitContinuousGroundBatch(
  const std::vector<Point3> &,
  const std::vector<std::int32_t> &,
  const std::vector<std::int32_t> &,
  const std::vector<std::uint32_t> &,
  const std::vector<std::uint32_t> &,
  const std::vector<GpuContinuousCandidate> &,
  const GpuContinuousFitParams &,
  std::vector<GpuContinuousCellResult> *)
{
  return false;
}

bool CudaAssociateStaticObstacles(
  const std::vector<GpuObstacleSurfaceNode> &,
  const std::vector<std::uint32_t> &,
  const std::vector<std::uint32_t> &,
  const std::vector<Point3> &,
  const GpuObstacleAssocParams &,
  GpuObstacleAssocOutput *)
{
  return false;
}

bool CudaBoundedMultiSourceDistancesDual(
  std::size_t,
  const std::vector<std::uint32_t> &,
  const std::vector<std::uint32_t> &,
  const std::vector<double> &,
  const std::vector<std::uint32_t> &,
  const std::vector<std::uint32_t> &,
  double,
  double,
  std::vector<double> *,
  std::vector<double> *)
{
  return false;
}

}  // namespace cuda_accel
}  // namespace grid_global_planner
