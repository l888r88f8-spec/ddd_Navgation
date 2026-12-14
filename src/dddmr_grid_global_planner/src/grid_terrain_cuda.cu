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

#include "grid_global_planner/grid_terrain_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

namespace grid_global_planner
{
namespace cuda_accel
{
namespace
{

constexpr double kEps = 1.0e-9;
constexpr double kGeomEps = 1.0e-12;
constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;
constexpr int kBlockSize = 256;

template<typename T>
struct HybridBuffer
{
  T * host{nullptr};
  T * dev{nullptr};
  std::size_t capacity{0};
  bool zero_copy{false};

  ~HybridBuffer()
  {
    release();
  }

  void release() noexcept
  {
    if (!zero_copy && dev != nullptr) {
      cudaFree(dev);
    }
    if (host != nullptr) {
      cudaFreeHost(host);
    }
    host = nullptr;
    dev = nullptr;
    capacity = 0;
    zero_copy = false;
  }

  bool ensure(std::size_t count, bool want_zero_copy) noexcept
  {
    if (count == 0U) {
      return true;
    }
    if (count <= capacity && host != nullptr && dev != nullptr && zero_copy == want_zero_copy) {
      return true;
    }
    const std::size_t new_cap = std::max(count, capacity + capacity / 2U + 64U);
    T * new_host = nullptr;
    T * new_dev = nullptr;
    if (want_zero_copy) {
      if (cudaHostAlloc(
          reinterpret_cast<void **>(&new_host),
          new_cap * sizeof(T),
          cudaHostAllocMapped) != cudaSuccess)
      {
        return false;
      }
      if (cudaHostGetDevicePointer(
          reinterpret_cast<void **>(&new_dev), new_host, 0) != cudaSuccess)
      {
        cudaFreeHost(new_host);
        return false;
      }
    } else {
      if (cudaHostAlloc(
          reinterpret_cast<void **>(&new_host),
          new_cap * sizeof(T),
          cudaHostAllocDefault) != cudaSuccess)
      {
        return false;
      }
      if (cudaMalloc(
          reinterpret_cast<void **>(&new_dev),
          new_cap * sizeof(T)) != cudaSuccess)
      {
        cudaFreeHost(new_host);
        return false;
      }
    }
    release();
    host = new_host;
    dev = new_dev;
    capacity = new_cap;
    zero_copy = want_zero_copy;
    return true;
  }

  bool uploadAsync(std::size_t count, cudaStream_t stream) const noexcept
  {
    if (zero_copy || count == 0U) {
      return true;
    }
    return cudaMemcpyAsync(
      dev, host, count * sizeof(T), cudaMemcpyHostToDevice, stream) == cudaSuccess;
  }

  bool downloadAsync(std::size_t count, cudaStream_t stream) const noexcept
  {
    if (zero_copy || count == 0U) {
      return true;
    }
    return cudaMemcpyAsync(
      host, dev, count * sizeof(T), cudaMemcpyDeviceToHost, stream) == cudaSuccess;
  }
};

struct CudaTerrainWorkspace
{
  std::mutex mutex;
  bool initialized{false};
  bool available{false};
  bool use_zero_copy{false};
  cudaStream_t stream{nullptr};

  // Kernel 1 (Continuous ground regional fitting) buffers
  HybridBuffer<double> pts_x;
  HybridBuffer<double> pts_y;
  HybridBuffer<double> pts_z;
  HybridBuffer<std::int32_t> pts_cx;
  HybridBuffer<std::int32_t> pts_cy;
  HybridBuffer<std::uint32_t> bin_offsets;
  HybridBuffer<std::uint32_t> bin_pt_indices;
  HybridBuffer<GpuContinuousCandidate> candidates;
  HybridBuffer<GpuContinuousCellResult> cell_results;

  // Kernel 2 (Static obstacle association) buffers
  HybridBuffer<GpuObstacleSurfaceNode> obs_nodes;
  HybridBuffer<std::uint32_t> cell_node_offsets;
  HybridBuffer<std::uint32_t> cell_node_indices;
  HybridBuffer<double> obs_px;
  HybridBuffer<double> obs_py;
  HybridBuffer<double> obs_pz;
  HybridBuffer<std::uint32_t> obs_counts;
  HybridBuffer<double> obs_z_min;
  HybridBuffer<double> obs_z_max;
  HybridBuffer<unsigned long long> obs_metrics;  // [0]=dup, [1]=overhead

  // Kernel 3 (Dual bounded graph distance relaxation) buffers
  HybridBuffer<std::uint32_t> csr_row_offsets;
  HybridBuffer<std::uint32_t> csr_col_indices;
  HybridBuffer<double> csr_edge_weights;
  HybridBuffer<double> dist_a_buf0;
  HybridBuffer<double> dist_a_buf1;
  HybridBuffer<double> dist_b_buf0;
  HybridBuffer<double> dist_b_buf1;

  bool initLocked() noexcept
  {
    if (initialized) {
      return available;
    }
    initialized = true;
    const char * disable_env = std::getenv("GRID_DISABLE_CUDA");
    if (disable_env != nullptr && disable_env[0] == '1') {
      available = false;
      return false;
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
      available = false;
      return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
      available = false;
      return false;
    }
    // Auto-select memory transfer strategy from standard CUDA device properties:
    // - Integrated SoC / unified-memory GPUs: zero-copy mapped pinned buffers.
    // - Discrete PCIe GPUs: persistent pinned host staging + VRAM async DMA so
    //   kernels run at full VRAM bandwidth rather than crossing PCIe per load.
    const char * force_staged_env = std::getenv("GRID_CUDA_FORCE_STAGED");
    const bool force_staged = (force_staged_env != nullptr && force_staged_env[0] == '1');
    use_zero_copy = !force_staged && (prop.integrated != 0) && (prop.canMapHostMemory != 0);
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
      stream = nullptr;
      available = false;
      return false;
    }
    available = true;
    return true;
  }

  ~CudaTerrainWorkspace()
  {
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }
};

CudaTerrainWorkspace & Workspace()
{
  static CudaTerrainWorkspace ws;
  return ws;
}

__device__ inline void atomicMinDouble(double * addr, double val)
{
  auto * addr_ull = reinterpret_cast<unsigned long long *>(addr);
  unsigned long long old_ull = *addr_ull;
  unsigned long long assumed;
  do {
    assumed = old_ull;
    if (__longlong_as_double(static_cast<long long>(assumed)) <= val) {
      break;
    }
    old_ull = atomicCAS(
      addr_ull, assumed,
      static_cast<unsigned long long>(__double_as_longlong(val)));
  } while (assumed != old_ull);
}

__device__ inline void atomicMaxDouble(double * addr, double val)
{
  auto * addr_ull = reinterpret_cast<unsigned long long *>(addr);
  unsigned long long old_ull = *addr_ull;
  unsigned long long assumed;
  do {
    assumed = old_ull;
    if (__longlong_as_double(static_cast<long long>(assumed)) >= val) {
      break;
    }
    old_ull = atomicCAS(
      addr_ull, assumed,
      static_cast<unsigned long long>(__double_as_longlong(val)));
  } while (assumed != old_ull);
}

struct DevicePlaneFit
{
  double cx, cy, cz;
  double a, b;
  double nx, ny, nz;
  double rms;
  bool valid;
};

struct DeviceMask128
{
  std::uint64_t lo{0ULL};
  std::uint64_t hi{0ULL};

  __device__ inline bool test(std::uint32_t i) const
  {
    return (i < 64U) ? (((lo >> i) & 1ULL) != 0ULL) : (((hi >> (i - 64U)) & 1ULL) != 0ULL);
  }
  __device__ inline void set(std::uint32_t i)
  {
    if (i < 64U) {lo |= (1ULL << i);} else {hi |= (1ULL << (i - 64U));}
  }
  __device__ inline bool equals(const DeviceMask128 & o) const
  {
    return lo == o.lo && hi == o.hi;
  }
};

__device__ inline DeviceMask128 makeFullMask128(std::uint32_t count)
{
  DeviceMask128 m;
  if (count >= 64U) {
    m.lo = ~0ULL;
    const std::uint32_t rem = count - 64U;
    m.hi = (rem >= 64U) ? ~0ULL : ((rem == 0U) ? 0ULL : ((1ULL << rem) - 1ULL));
  } else {
    m.lo = (count == 0U) ? 0ULL : ((1ULL << count) - 1ULL);
    m.hi = 0ULL;
  }
  return m;
}

__device__ inline bool deviceFitPlaneMasked(
  const double * __restrict__ pts_x,
  const double * __restrict__ pts_y,
  const double * __restrict__ pts_z,
  const std::uint32_t * reg_idx,
  std::uint32_t reg_count,
  DeviceMask128 mask,
  DevicePlaneFit * out)
{
  std::uint32_t n = 0;
  double cx = 0.0, cy = 0.0, cz = 0.0;
  double min_x = 1.0e300, max_x = -1.0e300;
  double min_y = 1.0e300, max_y = -1.0e300;
  for (std::uint32_t i = 0; i < reg_count; ++i) {
    if (!mask.test(i)) {continue;}
    const std::uint32_t idx = reg_idx[i];
    const double x = pts_x[idx];
    const double y = pts_y[idx];
    const double z = pts_z[idx];
    cx += x;
    cy += y;
    cz += z;
    if (x < min_x) {min_x = x;}
    if (x > max_x) {max_x = x;}
    if (y < min_y) {min_y = y;}
    if (y > max_y) {max_y = y;}
    ++n;
  }
  if (n < 3U || (max_x - min_x) < 1.0e-6 || (max_y - min_y) < 1.0e-6) {
    out->valid = false;
    return false;
  }
  const double inv_n = 1.0 / static_cast<double>(n);
  cx *= inv_n;
  cy *= inv_n;
  cz *= inv_n;

  double sxx = 0.0, sxy = 0.0, syy = 0.0, sxz = 0.0, syz = 0.0;
  for (std::uint32_t i = 0; i < reg_count; ++i) {
    if (!mask.test(i)) {continue;}
    const std::uint32_t idx = reg_idx[i];
    const double dx = pts_x[idx] - cx;
    const double dy = pts_y[idx] - cy;
    const double dz = pts_z[idx] - cz;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
    sxz += dx * dz;
    syz += dy * dz;
  }
  const double xy_scale = sxx * syy;
  if (!isfinite(xy_scale) || xy_scale <= 0.0) {
    out->valid = false;
    return false;
  }
  const double det = xy_scale - sxy * sxy;
  if (!isfinite(det) || det / xy_scale <= kGeomEps) {
    out->valid = false;
    return false;
  }
  const double a = (sxz * syy - syz * sxy) / det;
  const double b = (syz * sxx - sxz * sxy) / det;
  const double c = cz - a * cx - b * cy;
  if (!isfinite(a) || !isfinite(b) || !isfinite(c)) {
    out->valid = false;
    return false;
  }

  double sq = 0.0;
  for (std::uint32_t i = 0; i < reg_count; ++i) {
    if (!mask.test(i)) {continue;}
    const std::uint32_t idx = reg_idx[i];
    const double r = (pts_z[idx] - cz) - a * (pts_x[idx] - cx) - b * (pts_y[idx] - cy);
    sq += r * r;
  }
  const double rms = sqrt(sq * inv_n);
  const double norm = sqrt(a * a + b * b + 1.0);
  if (!isfinite(rms) || rms < 0.0 || !isfinite(norm) || norm <= 0.0) {
    out->valid = false;
    return false;
  }
  out->cx = cx;
  out->cy = cy;
  out->cz = cz;
  out->a = a;
  out->b = b;
  out->nx = -a / norm;
  out->ny = -b / norm;
  out->nz = 1.0 / norm;
  out->rms = rms;
  out->valid = true;
  return true;
}

__device__ inline double deviceCross2D(
  double ax, double ay, double bx, double by, double cx, double cy)
{
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

__device__ inline bool deviceInsideConvexHull(
  const double * __restrict__ pts_x,
  const double * __restrict__ pts_y,
  const std::uint32_t * reg_idx,
  std::uint32_t reg_count,
  DeviceMask128 inlier_mask,
  double qx,
  double qy)
{
  double hx[kGpuMaxRegionRefs];
  double hy[kGpuMaxRegionRefs];
  std::uint32_t m = 0;
  for (std::uint32_t i = 0; i < reg_count; ++i) {
    if (!inlier_mask.test(i)) {continue;}
    hx[m] = pts_x[reg_idx[i]];
    hy[m] = pts_y[reg_idx[i]];
    ++m;
  }
  if (m < 3U) {return false;}

  // Insertion sort lexicographically by (x, y)
  for (std::uint32_t i = 1; i < m; ++i) {
    const double vx = hx[i];
    const double vy = hy[i];
    std::uint32_t j = i;
    while (j > 0U && (hx[j - 1U] > vx || (hx[j - 1U] == vx && hy[j - 1U] > vy))) {
      hx[j] = hx[j - 1U];
      hy[j] = hy[j - 1U];
      --j;
    }
    hx[j] = vx;
    hy[j] = vy;
  }
  // Deduplicate identical XY
  std::uint32_t u = 1;
  for (std::uint32_t i = 1; i < m; ++i) {
    if (hx[i] != hx[u - 1U] || hy[i] != hy[u - 1U]) {
      hx[u] = hx[i];
      hy[u] = hy[i];
      ++u;
    }
  }
  if (u < 3U) {return false;}

  // Andrew's monotone chain (hull indices into hx/hy)
  std::uint8_t hull[2U * kGpuMaxRegionRefs];
  std::uint32_t k = 0;
  for (std::uint32_t i = 0; i < u; ++i) {
    while (k >= 2U &&
      deviceCross2D(
        hx[hull[k - 2U]], hy[hull[k - 2U]],
        hx[hull[k - 1U]], hy[hull[k - 1U]],
        hx[i], hy[i]) <= 0.0)
    {
      --k;
    }
    hull[k++] = static_cast<std::uint8_t>(i);
  }
  const std::uint32_t lower_sz = k;
  for (int i = static_cast<int>(u) - 2; i >= 0; --i) {
    while (k > lower_sz &&
      deviceCross2D(
        hx[hull[k - 2U]], hy[hull[k - 2U]],
        hx[hull[k - 1U]], hy[hull[k - 1U]],
        hx[i], hy[i]) <= 0.0)
    {
      --k;
    }
    hull[k++] = static_cast<std::uint8_t>(i);
  }
  if (k < 4U) {return false;}
  const std::uint32_t hull_n = k - 1U;
  for (std::uint32_t i = 0; i < hull_n; ++i) {
    const std::uint8_t a = hull[i];
    const std::uint8_t b = hull[(i + 1U) % hull_n];
    if (deviceCross2D(hx[a], hy[a], hx[b], hy[b], qx, qy) < -kEps) {
      return false;
    }
  }
  return true;
}

__global__ void kFitContinuousGroundKernel(
  const double * __restrict__ pts_x,
  const double * __restrict__ pts_y,
  const double * __restrict__ pts_z,
  const std::int32_t * __restrict__ pts_cx,
  const std::int32_t * __restrict__ pts_cy,
  const std::uint32_t * __restrict__ bin_offsets,
  const std::uint32_t * __restrict__ bin_pt_indices,
  const GpuContinuousCandidate * __restrict__ candidates,
  std::uint32_t num_candidates,
  GpuContinuousFitParams params,
  GpuContinuousCellResult * __restrict__ out_results)
{
  const std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_candidates) {return;}

  const GpuContinuousCandidate cand = candidates[tid];
  GpuContinuousCellResult res{};
  res.status = kGpuCellRejected;
  res.inferred = 0;
  res.needs_cliff_check = 0;
  res.rejected_exterior = 0;

  // Gather regional points within params.regional_radius_m from the 3x3 bin neighborhood.
  std::uint32_t reg_idx[kGpuMaxRegionRefs];
  double reg_z[kGpuMaxRegionRefs];
  std::uint32_t reg_count = 0;
  double z_min = 1.0e300;
  double z_max = -1.0e300;
  bool overflow = false;

  const double rad_limit = params.regional_radius_m + kEps;
  for (int dx = -1; dx <= 1 && !overflow; ++dx) {
    const int bx = cand.anchor_bin_x + dx - params.min_bin_x;
    if (bx < 0 || bx >= params.num_bins_x) {continue;}
    for (int dy = -1; dy <= 1 && !overflow; ++dy) {
      const int by = cand.anchor_bin_y + dy - params.min_bin_y;
      if (by < 0 || by >= params.num_bins_y) {continue;}
      const std::uint32_t flat_bin =
        static_cast<std::uint32_t>(bx * params.num_bins_y + by);
      const std::uint32_t start = bin_offsets[flat_bin];
      const std::uint32_t end = bin_offsets[flat_bin + 1U];
      for (std::uint32_t k = start; k < end; ++k) {
        const std::uint32_t pid = bin_pt_indices[k];
        const double d = hypot(pts_x[pid] - cand.anchor_x, pts_y[pid] - cand.anchor_y);
        if (d <= rad_limit) {
          if (reg_count >= kGpuMaxRegionRefs) {
            overflow = true;
            break;
          }
          const double pz = pts_z[pid];
          reg_idx[reg_count] = pid;
          reg_z[reg_count] = pz;
          if (pz < z_min) {z_min = pz;}
          if (pz > z_max) {z_max = pz;}
          ++reg_count;
        }
      }
    }
  }

  if (overflow) {
    res.status = kGpuCellNeedsCpuFallback;
    out_results[tid] = res;
    return;
  }
  if (reg_count < params.min_region_points) {
    res.status = kGpuCellRejected;
    out_results[tid] = res;
    return;
  }

  // Exact single-layer certification: if any valid split gap in sorted Z exceeds
  // max_step_height_m, defer to CPU SeparateLayers + cliff-edge recovery so
  // multi-layer overlapping decks / steps stay 100% identical.
  if (z_max - z_min > params.max_step_height_m + kEps) {
    for (std::uint32_t i = 1; i < reg_count; ++i) {
      const double zv = reg_z[i];
      std::uint32_t j = i;
      while (j > 0U && reg_z[j - 1U] > zv) {
        reg_z[j] = reg_z[j - 1U];
        --j;
      }
      reg_z[j] = zv;
    }
    const std::uint32_t min_p = params.min_region_points;
    for (std::uint32_t s = min_p; s + min_p <= reg_count; ++s) {
      if (reg_z[s] - reg_z[s - 1U] > params.max_step_height_m + kEps) {
        res.status = kGpuCellNeedsCpuFallback;
        out_results[tid] = res;
        return;
      }
    }
  }

  // Sort reg_idx ascending to match canonical CPU provenance ordering.
  for (std::uint32_t i = 1; i < reg_count; ++i) {
    const std::uint32_t v = reg_idx[i];
    std::uint32_t j = i;
    while (j > 0U && reg_idx[j - 1U] > v) {
      reg_idx[j] = reg_idx[j - 1U];
      --j;
    }
    reg_idx[j] = v;
  }

  // Exact 4-iteration RegionalFit in double precision.
  const DeviceMask128 all_mask = makeFullMask128(reg_count);
  DevicePlaneFit fit{};
  if (!deviceFitPlaneMasked(pts_x, pts_y, pts_z, reg_idx, reg_count, all_mask, &fit)) {
    res.status = cand.has_own ? kGpuCellNeedsCpuFallback : kGpuCellRejected;
    out_results[tid] = res;
    return;
  }

  DeviceMask128 inlier_mask = all_mask;
  std::uint32_t inlier_count = reg_count;
  for (int iter = 0; iter < 4; ++iter) {
    DeviceMask128 next_mask{};
    std::uint32_t next_count = 0;
    for (std::uint32_t i = 0; i < reg_count; ++i) {
      const std::uint32_t pid = reg_idx[i];
      const double pred_z = fit.cz + fit.a * (pts_x[pid] - fit.cx) + fit.b * (pts_y[pid] - fit.cy);
      if (fabs(pts_z[pid] - pred_z) <= params.max_inlier_residual_m) {
        next_mask.set(i);
        ++next_count;
      }
    }
    if (next_count < params.min_region_points) {
      res.status = cand.has_own ? kGpuCellNeedsCpuFallback : kGpuCellRejected;
      out_results[tid] = res;
      return;
    }
    if (next_mask.equals(inlier_mask)) {break;}
    if (!deviceFitPlaneMasked(pts_x, pts_y, pts_z, reg_idx, reg_count, next_mask, &fit)) {
      res.status = cand.has_own ? kGpuCellNeedsCpuFallback : kGpuCellRejected;
      out_results[tid] = res;
      return;
    }
    inlier_mask = next_mask;
    inlier_count = next_count;
  }

  if (!fit.valid || fit.rms > params.max_plane_rms_m ||
    atan(hypot(fit.a, fit.b)) > params.max_slope_rad + kEps)
  {
    res.status = cand.has_own ? kGpuCellNeedsCpuFallback : kGpuCellRejected;
    out_results[tid] = res;
    return;
  }

  const double centre_x = params.origin_x + (static_cast<double>(cand.cell_x) + 0.5) * params.resolution;
  const double centre_y = params.origin_y + (static_cast<double>(cand.cell_y) + 0.5) * params.resolution;
  const double centre_z = fit.cz + fit.a * (centre_x - fit.cx) + fit.b * (centre_y - fit.cy);

  std::uint32_t own_count = 0;
  for (std::uint32_t i = 0; i < reg_count; ++i) {
    const std::uint32_t pid = reg_idx[i];
    if (pts_cx[pid] == cand.cell_x && pts_cy[pid] == cand.cell_y) {
      ++own_count;
    }
  }

  // Unique support cell count + nearest distance + 8-sector angular coverage among inliers.
  std::uint64_t unique_cells[kGpuMaxRegionRefs];
  std::uint32_t support_cells = 0;
  double nearest = 1.0e300;
  unsigned int sectors = 0U;
  for (std::uint32_t i = 0; i < reg_count; ++i) {
    if (!inlier_mask.test(i)) {continue;}
    const std::uint32_t pid = reg_idx[i];
    const std::uint64_t key =
      (static_cast<std::uint64_t>(static_cast<std::uint32_t>(pts_cx[pid])) << 32) |
      static_cast<std::uint64_t>(static_cast<std::uint32_t>(pts_cy[pid]));
    bool seen = false;
    for (std::uint32_t u = 0; u < support_cells; ++u) {
      if (unique_cells[u] == key) {seen = true; break;}
    }
    if (!seen) {
      unique_cells[support_cells++] = key;
    }
    const double dx = pts_x[pid] - centre_x;
    const double dy = pts_y[pid] - centre_y;
    const double d = hypot(dx, dy);
    if (d < nearest) {nearest = d;}
    const double angle = atan2(dy, dx) + kPi;
    unsigned int sec = static_cast<unsigned int>(angle * 8.0 / kTwoPi);
    if (sec > 7U) {sec = 7U;}
    sectors |= (1U << sec);
  }
  const unsigned int covered = __popc(sectors);
  const double coverage = static_cast<double>(covered) * 0.125;
  const double confidence =
    (static_cast<double>(inlier_count) / static_cast<double>(reg_count)) *
    (1.0 - 0.5 * fit.rms / params.max_plane_rms_m);

  if (support_cells > params.max_candidate_seeds ||
    confidence < params.min_region_confidence ||
    coverage < params.min_angular_coverage)
  {
    res.status = cand.has_own ? kGpuCellNeedsCpuFallback : kGpuCellRejected;
    out_results[tid] = res;
    return;
  }

  const bool inferred = (own_count == 0U);
  if (inferred) {
    if (support_cells < 2U || nearest > params.max_gap_fill_m + kEps ||
      !deviceInsideConvexHull(pts_x, pts_y, reg_idx, reg_count, inlier_mask, centre_x, centre_y))
    {
      res.status = kGpuCellRejected;
      res.rejected_exterior = 1;
      out_results[tid] = res;
      return;
    }
  }

  // Compute 4 corner Z values matching PlaneHeight(output.plane, corner.x, corner.y).
  const double x0 = params.origin_x + static_cast<double>(cand.cell_x) * params.resolution;
  const double y0 = params.origin_y + static_cast<double>(cand.cell_y) * params.resolution;
  const double x1 = params.origin_x + static_cast<double>(cand.cell_x + 1) * params.resolution;
  const double y1 = params.origin_y + static_cast<double>(cand.cell_y + 1) * params.resolution;
  auto plane_z = [&](double px, double py) {
      return fit.cz - (fit.nx * (px - fit.cx) + fit.ny * (py - fit.cy)) / fit.nz;
    };

  res.status = kGpuCellAccepted;
  res.inferred = inferred ? 1 : 0;
  res.needs_cliff_check =
    (cand.has_own && (fit.rms > 0.035 || fabs(centre_z - cand.own_z_first) > 0.035)) ? 1 : 0;
  res.center_z = centre_z;
  res.centroid_x = fit.cx;
  res.centroid_y = fit.cy;
  res.centroid_z = fit.cz;
  res.normal_x = fit.nx;
  res.normal_y = fit.ny;
  res.normal_z = fit.nz;
  res.rms = fit.rms;
  res.confidence = confidence;
  res.corners_z[0] = plane_z(x0, y0);
  res.corners_z[1] = plane_z(x1, y0);
  res.corners_z[2] = plane_z(x1, y1);
  res.corners_z[3] = plane_z(x0, y1);
  res.own_count = own_count;
  res.support_cells = support_cells;
  res.ref_count = reg_count;
  res.inlier_count = inlier_count;
  res.inlier_mask[0] = inlier_mask.lo;
  res.inlier_mask[1] = inlier_mask.hi;
  for (std::uint32_t i = 0; i < reg_count; ++i) {
    res.ref_indices[i] = reg_idx[i];
  }
  out_results[tid] = res;
}

__device__ inline double deviceNodeSurfaceHeight(
  const GpuObstacleSurfaceNode & node, double x, double y)
{
  if (node.has_corners) {
    const double u = (x - node.corner_x0) / (node.corner_x1 - node.corner_x0);
    const double v = (y - node.corner_y0) / (node.corner_y1 - node.corner_y0);
    return (v <= u) ?
      (node.corner_z[0] + u * (node.corner_z[1] - node.corner_z[0]) +
       v * (node.corner_z[2] - node.corner_z[1])) :
      (node.corner_z[0] + u * (node.corner_z[2] - node.corner_z[3]) +
       v * (node.corner_z[3] - node.corner_z[0]));
  }
  if (node.plane_valid && fabs(node.plane_nz) > kGeomEps) {
    const double z = node.plane_cz -
      (node.plane_nx * (x - node.plane_cx) + node.plane_ny * (y - node.plane_cy)) /
      node.plane_nz;
    if (isfinite(z)) {return z;}
  }
  return node.rep_z;
}

__global__ void kAssociateStaticObstaclesKernel(
  const GpuObstacleSurfaceNode * __restrict__ nodes,
  const std::uint32_t * __restrict__ cell_node_offsets,
  const std::uint32_t * __restrict__ cell_node_indices,
  const double * __restrict__ obs_px,
  const double * __restrict__ obs_py,
  const double * __restrict__ obs_pz,
  std::uint32_t num_obs,
  GpuObstacleAssocParams params,
  std::uint32_t * __restrict__ out_counts,
  double * __restrict__ out_z_min,
  double * __restrict__ out_z_max,
  unsigned long long * __restrict__ out_metrics)
{
  const std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_obs) {return;}

  const double px = obs_px[tid];
  const double py = obs_py[tid];
  const double pz = obs_pz[tid];
  if (!isfinite(px) || !isfinite(py) || !isfinite(pz)) {return;}

  const int pcx = static_cast<int>(floor((px - params.origin_x) / params.resolution));
  const int pcy = static_cast<int>(floor((py - params.origin_y) / params.resolution));

  std::uint32_t best_idx = 0xFFFFFFFFU;
  double best_xy = 1.0e300;
  double best_delta = 1.0e300;
  double best_signed_delta = 0.0;

  const int halo = params.association_halo;
  for (int dx = -halo; dx <= halo; ++dx) {
    const int gx = pcx + dx - params.min_cell_x;
    if (gx < 0 || gx >= params.num_cells_x) {continue;}
    for (int dy = -halo; dy <= halo; ++dy) {
      const int gy = pcy + dy - params.min_cell_y;
      if (gy < 0 || gy >= params.num_cells_y) {continue;}
      const std::uint32_t flat = static_cast<std::uint32_t>(gx * params.num_cells_y + gy);
      const std::uint32_t start = cell_node_offsets[flat];
      const std::uint32_t end = cell_node_offsets[flat + 1U];
      for (std::uint32_t k = start; k < end; ++k) {
        const std::uint32_t nidx = cell_node_indices[k];
        const GpuObstacleSurfaceNode & node = nodes[nidx];
        if (!node.supported) {continue;}
        const double ground_z = deviceNodeSurfaceHeight(node, px, py);
        if (!isfinite(ground_z)) {continue;}
        const double signed_delta = pz - ground_z;
        if (signed_delta < -params.ground_duplicate_tolerance_m) {continue;}
        const double xy_dist = hypot(px - node.rep_x, py - node.rep_y);
        if (xy_dist > params.max_xy_distance_m) {continue;}
        const double abs_delta = fabs(signed_delta);
        if (xy_dist < best_xy || (xy_dist == best_xy && abs_delta < best_delta)) {
          best_xy = xy_dist;
          best_delta = abs_delta;
          best_signed_delta = signed_delta;
          best_idx = nidx;
        }
      }
    }
  }

  if (best_idx == 0xFFFFFFFFU) {return;}
  if (fabs(best_signed_delta) <= params.ground_duplicate_tolerance_m) {
    atomicAdd(&out_metrics[0], 1ULL);
    return;
  }
  if (best_signed_delta <= 0.0) {return;}
  if (best_signed_delta > params.obstacle_blocking_height_m) {
    atomicAdd(&out_metrics[1], 1ULL);
    return;
  }
  atomicAdd(&out_counts[best_idx], 1U);
  atomicMinDouble(&out_z_min[best_idx], pz);
  atomicMaxDouble(&out_z_max[best_idx], pz);
}

__global__ void kRelaxDualDistancesPullKernel(
  std::uint32_t node_count,
  const std::uint32_t * __restrict__ row_offsets,
  const std::uint32_t * __restrict__ col_indices,
  const double * __restrict__ edge_weights,
  const double * __restrict__ in_a,
  double * __restrict__ out_a,
  const double * __restrict__ in_b,
  double * __restrict__ out_b,
  double trunc_limit)
{
  const std::uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= node_count) {return;}

  double best_a = in_a[u];
  double best_b = in_b[u];
  const std::uint32_t start = row_offsets[u];
  const std::uint32_t end = row_offsets[u + 1U];
  for (std::uint32_t e = start; e < end; ++e) {
    const std::uint32_t v = col_indices[e];
    const double w = edge_weights[e];
    const double cand_a = in_a[v] + w;
    if (cand_a <= trunc_limit && cand_a < best_a) {
      best_a = cand_a;
    }
    const double cand_b = in_b[v] + w;
    if (cand_b <= trunc_limit && cand_b < best_b) {
      best_b = cand_b;
    }
  }
  out_a[u] = best_a;
  out_b[u] = best_b;
}

}  // namespace

bool IsCudaTerrainAvailable() noexcept
{
  auto & ws = Workspace();
  std::lock_guard<std::mutex> lock(ws.mutex);
  return ws.initLocked();
}

const char * CudaTerrainExecutionMode() noexcept
{
  auto & ws = Workspace();
  std::lock_guard<std::mutex> lock(ws.mutex);
  if (!ws.initLocked()) {
    return "cpu";
  }
  return ws.use_zero_copy ? "cuda-zero-copy" : "cuda-staged-dma";
}

bool CudaFitContinuousGroundBatch(
  const std::vector<Point3> & points,
  const std::vector<std::int32_t> & point_cell_x,
  const std::vector<std::int32_t> & point_cell_y,
  const std::vector<std::uint32_t> & bin_offsets,
  const std::vector<std::uint32_t> & bin_point_indices,
  const std::vector<GpuContinuousCandidate> & candidates,
  const GpuContinuousFitParams & params,
  std::vector<GpuContinuousCellResult> * out_results)
{
  if (out_results == nullptr || points.empty() || candidates.empty()) {
    return false;
  }
  auto & ws = Workspace();
  std::lock_guard<std::mutex> lock(ws.mutex);
  if (!ws.initLocked()) {
    return false;
  }

  const bool zc = ws.use_zero_copy;
  const std::size_t n_pts = points.size();
  const std::size_t n_cands = candidates.size();
  if (!ws.pts_x.ensure(n_pts, zc) || !ws.pts_y.ensure(n_pts, zc) || !ws.pts_z.ensure(n_pts, zc) ||
    !ws.pts_cx.ensure(n_pts, zc) || !ws.pts_cy.ensure(n_pts, zc) ||
    !ws.bin_offsets.ensure(bin_offsets.size(), zc) ||
    !ws.bin_pt_indices.ensure(bin_point_indices.size(), zc) ||
    !ws.candidates.ensure(n_cands, zc) ||
    !ws.cell_results.ensure(n_cands, zc))
  {
    return false;
  }

  for (std::size_t i = 0; i < n_pts; ++i) {
    ws.pts_x.host[i] = points[i].x;
    ws.pts_y.host[i] = points[i].y;
    ws.pts_z.host[i] = points[i].z;
  }
  std::memcpy(ws.pts_cx.host, point_cell_x.data(), n_pts * sizeof(std::int32_t));
  std::memcpy(ws.pts_cy.host, point_cell_y.data(), n_pts * sizeof(std::int32_t));
  std::memcpy(
    ws.bin_offsets.host, bin_offsets.data(), bin_offsets.size() * sizeof(std::uint32_t));
  std::memcpy(
    ws.bin_pt_indices.host, bin_point_indices.data(),
    bin_point_indices.size() * sizeof(std::uint32_t));
  std::memcpy(
    ws.candidates.host, candidates.data(), n_cands * sizeof(GpuContinuousCandidate));

  if (!ws.pts_x.uploadAsync(n_pts, ws.stream) ||
    !ws.pts_y.uploadAsync(n_pts, ws.stream) ||
    !ws.pts_z.uploadAsync(n_pts, ws.stream) ||
    !ws.pts_cx.uploadAsync(n_pts, ws.stream) ||
    !ws.pts_cy.uploadAsync(n_pts, ws.stream) ||
    !ws.bin_offsets.uploadAsync(bin_offsets.size(), ws.stream) ||
    !ws.bin_pt_indices.uploadAsync(bin_point_indices.size(), ws.stream) ||
    !ws.candidates.uploadAsync(n_cands, ws.stream))
  {
    return false;
  }

  const std::uint32_t grid_dim =
    static_cast<std::uint32_t>((n_cands + kBlockSize - 1U) / kBlockSize);
  kFitContinuousGroundKernel<<<grid_dim, kBlockSize, 0, ws.stream>>>(
    ws.pts_x.dev, ws.pts_y.dev, ws.pts_z.dev,
    ws.pts_cx.dev, ws.pts_cy.dev,
    ws.bin_offsets.dev, ws.bin_pt_indices.dev,
    ws.candidates.dev, static_cast<std::uint32_t>(n_cands),
    params, ws.cell_results.dev);

  if (cudaGetLastError() != cudaSuccess ||
    !ws.cell_results.downloadAsync(n_cands, ws.stream) ||
    cudaStreamSynchronize(ws.stream) != cudaSuccess)
  {
    return false;
  }

  out_results->resize(n_cands);
  std::memcpy(
    out_results->data(), ws.cell_results.host,
    n_cands * sizeof(GpuContinuousCellResult));
  return true;
}

bool CudaAssociateStaticObstacles(
  const std::vector<GpuObstacleSurfaceNode> & nodes,
  const std::vector<std::uint32_t> & cell_node_offsets,
  const std::vector<std::uint32_t> & cell_node_indices,
  const std::vector<Point3> & obstacle_points,
  const GpuObstacleAssocParams & params,
  GpuObstacleAssocOutput * output)
{
  if (output == nullptr || nodes.empty() || obstacle_points.empty()) {
    return false;
  }
  auto & ws = Workspace();
  std::lock_guard<std::mutex> lock(ws.mutex);
  if (!ws.initLocked()) {
    return false;
  }

  const bool zc = ws.use_zero_copy;
  const std::size_t n_nodes = nodes.size();
  const std::size_t n_obs = obstacle_points.size();
  if (!ws.obs_nodes.ensure(n_nodes, zc) ||
    !ws.cell_node_offsets.ensure(cell_node_offsets.size(), zc) ||
    !ws.cell_node_indices.ensure(cell_node_indices.size(), zc) ||
    !ws.obs_px.ensure(n_obs, zc) || !ws.obs_py.ensure(n_obs, zc) || !ws.obs_pz.ensure(n_obs, zc) ||
    !ws.obs_counts.ensure(n_nodes, zc) || !ws.obs_z_min.ensure(n_nodes, zc) ||
    !ws.obs_z_max.ensure(n_nodes, zc) || !ws.obs_metrics.ensure(2U, zc))
  {
    return false;
  }

  std::memcpy(ws.obs_nodes.host, nodes.data(), n_nodes * sizeof(GpuObstacleSurfaceNode));
  std::memcpy(
    ws.cell_node_offsets.host, cell_node_offsets.data(),
    cell_node_offsets.size() * sizeof(std::uint32_t));
  std::memcpy(
    ws.cell_node_indices.host, cell_node_indices.data(),
    cell_node_indices.size() * sizeof(std::uint32_t));
  for (std::size_t i = 0; i < n_obs; ++i) {
    ws.obs_px.host[i] = obstacle_points[i].x;
    ws.obs_py.host[i] = obstacle_points[i].y;
    ws.obs_pz.host[i] = obstacle_points[i].z;
  }
  const double pos_inf = std::numeric_limits<double>::infinity();
  const double neg_inf = -std::numeric_limits<double>::infinity();
  std::memset(ws.obs_counts.host, 0, n_nodes * sizeof(std::uint32_t));
  for (std::size_t i = 0; i < n_nodes; ++i) {
    ws.obs_z_min.host[i] = pos_inf;
    ws.obs_z_max.host[i] = neg_inf;
  }
  ws.obs_metrics.host[0] = 0ULL;
  ws.obs_metrics.host[1] = 0ULL;

  if (!ws.obs_nodes.uploadAsync(n_nodes, ws.stream) ||
    !ws.cell_node_offsets.uploadAsync(cell_node_offsets.size(), ws.stream) ||
    !ws.cell_node_indices.uploadAsync(cell_node_indices.size(), ws.stream) ||
    !ws.obs_px.uploadAsync(n_obs, ws.stream) ||
    !ws.obs_py.uploadAsync(n_obs, ws.stream) ||
    !ws.obs_pz.uploadAsync(n_obs, ws.stream) ||
    !ws.obs_counts.uploadAsync(n_nodes, ws.stream) ||
    !ws.obs_z_min.uploadAsync(n_nodes, ws.stream) ||
    !ws.obs_z_max.uploadAsync(n_nodes, ws.stream) ||
    !ws.obs_metrics.uploadAsync(2U, ws.stream))
  {
    return false;
  }

  const std::uint32_t grid_dim =
    static_cast<std::uint32_t>((n_obs + kBlockSize - 1U) / kBlockSize);
  kAssociateStaticObstaclesKernel<<<grid_dim, kBlockSize, 0, ws.stream>>>(
    ws.obs_nodes.dev, ws.cell_node_offsets.dev, ws.cell_node_indices.dev,
    ws.obs_px.dev, ws.obs_py.dev, ws.obs_pz.dev,
    static_cast<std::uint32_t>(n_obs), params,
    ws.obs_counts.dev, ws.obs_z_min.dev, ws.obs_z_max.dev, ws.obs_metrics.dev);

  if (cudaGetLastError() != cudaSuccess ||
    !ws.obs_counts.downloadAsync(n_nodes, ws.stream) ||
    !ws.obs_z_min.downloadAsync(n_nodes, ws.stream) ||
    !ws.obs_z_max.downloadAsync(n_nodes, ws.stream) ||
    !ws.obs_metrics.downloadAsync(2U, ws.stream) ||
    cudaStreamSynchronize(ws.stream) != cudaSuccess)
  {
    return false;
  }

  output->counts.assign(ws.obs_counts.host, ws.obs_counts.host + n_nodes);
  output->z_min.assign(ws.obs_z_min.host, ws.obs_z_min.host + n_nodes);
  output->z_max.assign(ws.obs_z_max.host, ws.obs_z_max.host + n_nodes);
  output->duplicate_ground_obstacles = static_cast<std::uint64_t>(ws.obs_metrics.host[0]);
  output->ignored_overhead_obstacles = static_cast<std::uint64_t>(ws.obs_metrics.host[1]);
  return true;
}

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
  std::vector<double> * out_dist_b)
{
  if (out_dist_a == nullptr || out_dist_b == nullptr || node_count == 0U ||
    row_offsets.size() != node_count + 1U ||
    !std::isfinite(truncation_distance_m) || truncation_distance_m <= 0.0 ||
    !std::isfinite(min_edge_weight_m) || min_edge_weight_m <= 1.0e-6)
  {
    return false;
  }
  const int max_iters = static_cast<int>(
    std::ceil(truncation_distance_m / min_edge_weight_m)) + 2;
  if (max_iters <= 0 || max_iters > 64) {
    // Only use bounded pull-relaxation when hop bound is tight.
    return false;
  }

  auto & ws = Workspace();
  std::lock_guard<std::mutex> lock(ws.mutex);
  if (!ws.initLocked()) {
    return false;
  }

  const bool zc = ws.use_zero_copy;
  const std::size_t n_edges = col_indices.size();
  if (!ws.csr_row_offsets.ensure(row_offsets.size(), zc) ||
    !ws.csr_col_indices.ensure(std::max<std::size_t>(1U, n_edges), zc) ||
    !ws.csr_edge_weights.ensure(std::max<std::size_t>(1U, n_edges), zc) ||
    !ws.dist_a_buf0.ensure(node_count, zc) || !ws.dist_a_buf1.ensure(node_count, zc) ||
    !ws.dist_b_buf0.ensure(node_count, zc) || !ws.dist_b_buf1.ensure(node_count, zc))
  {
    return false;
  }

  std::memcpy(
    ws.csr_row_offsets.host, row_offsets.data(),
    row_offsets.size() * sizeof(std::uint32_t));
  if (n_edges > 0U) {
    std::memcpy(
      ws.csr_col_indices.host, col_indices.data(), n_edges * sizeof(std::uint32_t));
    std::memcpy(
      ws.csr_edge_weights.host, edge_weights.data(), n_edges * sizeof(double));
  }

  const double pos_inf = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < node_count; ++i) {
    ws.dist_a_buf0.host[i] = pos_inf;
    ws.dist_b_buf0.host[i] = pos_inf;
  }
  for (const std::uint32_t s : seeds_a) {
    if (s < node_count) {ws.dist_a_buf0.host[s] = 0.0;}
  }
  for (const std::uint32_t s : seeds_b) {
    if (s < node_count) {ws.dist_b_buf0.host[s] = 0.0;}
  }

  if (!ws.csr_row_offsets.uploadAsync(row_offsets.size(), ws.stream) ||
    (n_edges > 0U && !ws.csr_col_indices.uploadAsync(n_edges, ws.stream)) ||
    (n_edges > 0U && !ws.csr_edge_weights.uploadAsync(n_edges, ws.stream)) ||
    !ws.dist_a_buf0.uploadAsync(node_count, ws.stream) ||
    !ws.dist_b_buf0.uploadAsync(node_count, ws.stream))
  {
    return false;
  }

  const std::uint32_t grid_dim =
    static_cast<std::uint32_t>((node_count + kBlockSize - 1U) / kBlockSize);
  const double trunc_limit = truncation_distance_m + kGeomEps;

  HybridBuffer<double> * cur_a = &ws.dist_a_buf0;
  HybridBuffer<double> * nxt_a = &ws.dist_a_buf1;
  HybridBuffer<double> * cur_b = &ws.dist_b_buf0;
  HybridBuffer<double> * nxt_b = &ws.dist_b_buf1;

  for (int iter = 0; iter < max_iters; ++iter) {
    kRelaxDualDistancesPullKernel<<<grid_dim, kBlockSize, 0, ws.stream>>>(
      static_cast<std::uint32_t>(node_count),
      ws.csr_row_offsets.dev, ws.csr_col_indices.dev, ws.csr_edge_weights.dev,
      cur_a->dev, nxt_a->dev, cur_b->dev, nxt_b->dev, trunc_limit);
    std::swap(cur_a, nxt_a);
    std::swap(cur_b, nxt_b);
  }

  if (cudaGetLastError() != cudaSuccess ||
    !cur_a->downloadAsync(node_count, ws.stream) ||
    !cur_b->downloadAsync(node_count, ws.stream) ||
    cudaStreamSynchronize(ws.stream) != cudaSuccess)
  {
    return false;
  }

  out_dist_a->assign(cur_a->host, cur_a->host + node_count);
  out_dist_b->assign(cur_b->host, cur_b->host + node_count);
  return true;
}

}  // namespace cuda_accel
}  // namespace grid_global_planner
