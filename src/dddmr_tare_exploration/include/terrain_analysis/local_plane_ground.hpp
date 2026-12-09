#ifndef TERRAIN_ANALYSIS_LOCAL_PLANE_GROUND_HPP_
#define TERRAIN_ANALYSIS_LOCAL_PLANE_GROUND_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace terrain_analysis
{

struct Point3f
{
  float x;
  float y;
  float z;
};

struct LocalPlaneConfig
{
  double max_ground_slope_deg = 38.0;
  double inlier_margin = 0.06;
  double cell_rep_z_band = 0.04;
  double cell_rep_quantile = 0.25;
  double cell_rep_lower_band = 0.02;
  double cell_rep_smear_gap = 0.08;
  double ridge = 1e-3;
  double min_2d_eig_per_point = 0.004;
  int min_block_point_num = 4;
  double prior_a = 0.0;
  double prior_b = 0.0;
};

struct LocalPlane
{
  float a = 0.0f;
  float b = 0.0f;
  float c = 0.0f;
  bool valid = false;
};

namespace detail
{

inline double maxSlopeTan(const double max_ground_slope_deg)
{
  constexpr double kPi = 3.14159265358979323846;
  const double clamped_deg = std::max(1.0, std::min(85.0, max_ground_slope_deg));
  return std::tan(clamped_deg * kPi / 180.0);
}

}  // namespace detail

inline void computeSlopePriorFromRPY(
  const double roll,
  const double pitch,
  const double yaw,
  const double max_ground_slope_deg,
  double & out_a,
  double & out_b)
{
  out_a = 0.0;
  out_b = 0.0;
  if (!std::isfinite(roll) || !std::isfinite(pitch) || !std::isfinite(yaw)) {
    return;
  }
  const double cr = std::cos(roll);
  const double sr = std::sin(roll);
  const double cp = std::cos(pitch);
  const double sp = std::sin(pitch);
  const double cy = std::cos(yaw);
  const double sy = std::sin(yaw);
  const double nx = cy * sp * cr + sy * sr;
  const double ny = sy * sp * cr - cy * sr;
  const double nz = cp * cr;
  if (nz <= 0.25) {
    return;
  }
  const double a = -nx / nz;
  const double b = -ny / nz;
  const double max_tan = detail::maxSlopeTan(max_ground_slope_deg);
  if (std::isfinite(a) && std::isfinite(b) && std::hypot(a, b) <= max_tan) {
    out_a = a;
    out_b = b;
  }
}

namespace detail
{

struct CellRepresentative
{
  Point3f point{0.0f, 0.0f, 0.0f};
  bool valid = false;
};

struct FitWorkspace
{
  std::vector<Point3f> reps;
  std::vector<double> residuals;
  std::vector<double> sorted_residuals;
  std::vector<Point3f> inliers;

  void reserve(const std::size_t n)
  {
    reps.reserve(n);
    residuals.reserve(n);
    sorted_residuals.reserve(n);
    inliers.reserve(n);
  }
};

inline bool fitPlaneRegularized(
  const std::vector<Point3f> & pts,
  const double ridge,
  const double max_slope_tan,
  LocalPlane & out,
  const double prior_a = 0.0,
  const double prior_b = 0.0)
{
  out = LocalPlane{};
  if (pts.size() < 2U) {
    return false;
  }

  double mx = 0.0;
  double my = 0.0;
  double mz = 0.0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    const Point3f & p = pts[i];
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      return false;
    }
    mx += static_cast<double>(p.x);
    my += static_cast<double>(p.y);
    mz += static_cast<double>(p.z);
  }
  const double inv_n = 1.0 / static_cast<double>(pts.size());
  mx *= inv_n;
  my *= inv_n;
  mz *= inv_n;

  double sxx = ridge;
  double sxy = 0.0;
  double syy = ridge;
  double sxz = ridge * prior_a;
  double syz = ridge * prior_b;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    const double dx = static_cast<double>(pts[i].x) - mx;
    const double dy = static_cast<double>(pts[i].y) - my;
    const double dz = static_cast<double>(pts[i].z) - mz;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
    sxz += dx * dz;
    syz += dy * dz;
  }

  const double det = sxx * syy - sxy * sxy;
  if (!std::isfinite(det) || det <= 1e-12) {
    return false;
  }

  const double a = (syy * sxz - sxy * syz) / det;
  const double b = (sxx * syz - sxy * sxz) / det;
  if (!std::isfinite(a) || !std::isfinite(b) || std::hypot(a, b) > max_slope_tan) {
    return false;
  }

  const double c = mz - a * mx - b * my;
  if (!std::isfinite(c)) {
    return false;
  }

  out.a = static_cast<float>(a);
  out.b = static_cast<float>(b);
  out.c = static_cast<float>(c);
  out.valid = true;
  return true;
}

inline bool has2DSupport(
  const std::vector<Point3f> & pts,
  const double min_2d_eig_per_point)
{
  if (pts.size() < 3U) {
    return false;
  }
  double mx = 0.0;
  double my = 0.0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    mx += static_cast<double>(pts[i].x);
    my += static_cast<double>(pts[i].y);
  }
  const double inv_n = 1.0 / static_cast<double>(pts.size());
  mx *= inv_n;
  my *= inv_n;

  double sxx = 0.0;
  double sxy = 0.0;
  double syy = 0.0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    const double dx = static_cast<double>(pts[i].x) - mx;
    const double dy = static_cast<double>(pts[i].y) - my;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }

  const double diff = sxx - syy;
  const double disc = std::max(0.0, diff * diff + 4.0 * sxy * sxy);
  const double eig_min = 0.5 * ((sxx + syy) - std::sqrt(disc));
  return (eig_min * inv_n) >= min_2d_eig_per_point;
}

inline bool fitRobustPlaneInRadius(
  const int width,
  const int ix,
  const int iy,
  const int radius,
  const std::vector<CellRepresentative> & cell_reps,
  const LocalPlaneConfig & cfg,
  const double max_slope_tan,
  FitWorkspace & work,
  LocalPlane & out_plane,
  bool & out_well_2d,
  bool * out_slope_rejected = nullptr)
{
  out_plane = LocalPlane{};
  out_well_2d = false;
  if (out_slope_rejected != nullptr) {
    *out_slope_rejected = false;
  }

  work.reps.clear();

  for (int dx = -radius; dx <= radius; ++dx) {
    const int nx = ix + dx;
    if (nx < 0 || nx >= width) {
      continue;
    }
    for (int dy = -radius; dy <= radius; ++dy) {
      const int ny = iy + dy;
      if (ny < 0 || ny >= width) {
        continue;
      }
      const CellRepresentative & rep = cell_reps[static_cast<std::size_t>(width * nx + ny)];
      if (rep.valid) {
        work.reps.push_back(rep.point);
      }
    }
  }

  const std::vector<Point3f> & reps = work.reps;
  if (reps.size() < 3U) {
    return false;
  }

  out_well_2d = has2DSupport(reps, cfg.min_2d_eig_per_point);

  // Pass 1 uses an unbounded slope so elevated obstacle cells do not reject
  // the neighborhood before lower-envelope outlier filtering runs.
  LocalPlane coef;
  if (!fitPlaneRegularized(reps, cfg.ridge, 1e9, coef, cfg.prior_a, cfg.prior_b)) {
    return false;
  }

  work.residuals.resize(reps.size());
  work.sorted_residuals.resize(reps.size());

  for (int iter = 0; iter < 2; ++iter) {
    for (std::size_t i = 0; i < reps.size(); ++i) {
      const double pred_z =
        static_cast<double>(coef.a) * static_cast<double>(reps[i].x) +
        static_cast<double>(coef.b) * static_cast<double>(reps[i].y) +
        static_cast<double>(coef.c);
      work.residuals[i] = static_cast<double>(reps[i].z) - pred_z;
    }
    std::copy(
      work.residuals.begin(), work.residuals.end(),
      work.sorted_residuals.begin());
    const std::size_t p35_idx = std::min(
      work.sorted_residuals.size() - 1U,
      static_cast<std::size_t>(0.35 * static_cast<double>(work.sorted_residuals.size())));
    std::nth_element(
      work.sorted_residuals.begin(),
      work.sorted_residuals.begin() + static_cast<std::ptrdiff_t>(p35_idx),
      work.sorted_residuals.end());
    const double cutoff = work.sorted_residuals[p35_idx] + cfg.inlier_margin;

    work.inliers.clear();
    for (std::size_t i = 0; i < reps.size(); ++i) {
      if (work.residuals[i] <= cutoff) {
        work.inliers.push_back(reps[i]);
      }
    }
    if (work.inliers.size() < 3U) {
      break;
    }
    LocalPlane refined;
    if (!fitPlaneRegularized(
        work.inliers, cfg.ridge, 1e9, refined, cfg.prior_a, cfg.prior_b))
    {
      break;
    }
    coef = refined;
  }

  if (std::hypot(static_cast<double>(coef.a), static_cast<double>(coef.b)) > max_slope_tan) {
    if (out_slope_rejected != nullptr) {
      *out_slope_rejected = true;
    }
    return false;
  }
  out_plane = coef;
  return true;
}

}  // namespace detail

inline void computeLocalGroundPlanes(
  const int width,
  const std::vector<std::vector<Point3f>> & cell_points,
  const std::vector<int> & block_point_counts,
  const LocalPlaneConfig & cfg,
  std::vector<LocalPlane> & out_planes)
{
  const std::size_t num_cells = static_cast<std::size_t>(width) * static_cast<std::size_t>(width);
  out_planes.assign(num_cells, LocalPlane{});
  if (width <= 0 || cell_points.size() != num_cells || block_point_counts.size() != num_cells) {
    return;
  }

  std::vector<detail::CellRepresentative> cell_reps(num_cells);
  std::vector<float> z_vals;
  for (std::size_t i = 0; i < num_cells; ++i) {
    const std::vector<Point3f> & pts = cell_points[i];
    if (pts.empty()) {
      continue;
    }
    z_vals.clear();
    z_vals.reserve(pts.size());
    for (std::size_t j = 0; j < pts.size(); ++j) {
      if (std::isfinite(pts[j].x) && std::isfinite(pts[j].y) && std::isfinite(pts[j].z)) {
        z_vals.push_back(pts[j].z);
      }
    }
    if (z_vals.empty()) {
      continue;
    }
    float band_min = 0.0f;
    float band_max = 0.0f;
    const float min_z = *std::min_element(z_vals.begin(), z_vals.end());
    if (z_vals.size() >= 4U) {
      const double q = std::max(0.0, std::min(1.0, cfg.cell_rep_quantile));
      const std::size_t q_idx = std::min(
        z_vals.size() - 1U,
        static_cast<std::size_t>(q * static_cast<double>(z_vals.size())));
      std::nth_element(
        z_vals.begin(),
        z_vals.begin() + static_cast<std::ptrdiff_t>(q_idx),
        z_vals.end());
      const float ref_z = z_vals[q_idx];
      if ((ref_z - min_z) >= static_cast<float>(cfg.cell_rep_smear_gap)) {
        band_min = ref_z - static_cast<float>(cfg.cell_rep_lower_band);
        band_max = ref_z + static_cast<float>(cfg.cell_rep_z_band);
      } else {
        band_min = min_z;
        band_max = min_z + static_cast<float>(cfg.cell_rep_z_band);
      }
    } else {
      band_min = min_z;
      band_max = min_z + static_cast<float>(cfg.cell_rep_z_band);
    }
    double sx = 0.0;
    double sy = 0.0;
    double sz = 0.0;
    std::size_t count = 0U;
    for (std::size_t j = 0; j < pts.size(); ++j) {
      if (std::isfinite(pts[j].x) && std::isfinite(pts[j].y) && std::isfinite(pts[j].z) &&
        pts[j].z >= band_min && pts[j].z <= band_max)
      {
        sx += static_cast<double>(pts[j].x);
        sy += static_cast<double>(pts[j].y);
        sz += static_cast<double>(pts[j].z);
        ++count;
      }
    }
    if (count > 0U) {
      const double inv = 1.0 / static_cast<double>(count);
      cell_reps[i].point = Point3f{
        static_cast<float>(sx * inv),
        static_cast<float>(sy * inv),
        static_cast<float>(sz * inv)};
      cell_reps[i].valid = true;
    }
  }

  const double max_slope_tan = detail::maxSlopeTan(cfg.max_ground_slope_deg);
  detail::FitWorkspace work;
  work.reserve(49U);

  for (int ix = 0; ix < width; ++ix) {
    for (int iy = 0; iy < width; ++iy) {
      const std::size_t idx = static_cast<std::size_t>(width * ix + iy);
      if (cell_points[idx].empty() || block_point_counts[idx] < cfg.min_block_point_num) {
        continue;
      }

      LocalPlane plane1;
      bool well_2d_1 = false;
      const bool ok1 = detail::fitRobustPlaneInRadius(
        width, ix, iy, 1, cell_reps, cfg, max_slope_tan, work,
        plane1, well_2d_1);
      if (ok1 && well_2d_1) {
        out_planes[idx] = plane1;
        continue;
      }

      LocalPlane plane2;
      bool well_2d_2 = false;
      bool slope_rejected_2 = false;
      const bool ok2 = detail::fitRobustPlaneInRadius(
        width, ix, iy, 2, cell_reps, cfg, max_slope_tan, work,
        plane2, well_2d_2, &slope_rejected_2);
      if (ok2 && well_2d_2) {
        out_planes[idx] = plane2;
        continue;
      }

      if (!well_2d_2 && !slope_rejected_2) {
        LocalPlane plane3;
        bool well_2d_3 = false;
        bool slope_rejected_3 = false;
        const bool ok3 = detail::fitRobustPlaneInRadius(
          width, ix, iy, 3, cell_reps, cfg, max_slope_tan, work,
          plane3, well_2d_3, &slope_rejected_3);
        if (ok3) {
          out_planes[idx] = plane3;
        } else if (ok2 && !(well_2d_3 && slope_rejected_3)) {
          out_planes[idx] = plane2;
        } else if (ok1 && !(well_2d_3 && slope_rejected_3)) {
          out_planes[idx] = plane1;
        }
      } else if (ok2) {
        out_planes[idx] = plane2;
      } else if (ok1 && !(well_2d_2 && slope_rejected_2)) {
        out_planes[idx] = plane1;
      }
    }
  }
}

inline bool evaluateElevationResidual(
  const float x,
  const float y,
  const float z,
  const LocalPlane & plane,
  const float fallback_elev,
  const bool consider_drop,
  const double inlier_margin,
  float & out_dis_z)
{
  const float dz = plane.valid ?
    (z - (plane.a * x + plane.b * y + plane.c)) :
    (z - fallback_elev);

  if (consider_drop) {
    out_dis_z = std::fabs(dz);
    return true;
  }

  if (plane.valid && dz < 0.0f && dz >= -static_cast<float>(inlier_margin)) {
    out_dis_z = 0.0f;
    return true;
  }

  out_dis_z = dz;
  return dz >= 0.0f;
}

}  // namespace terrain_analysis

#endif  // TERRAIN_ANALYSIS_LOCAL_PLANE_GROUND_HPP_
