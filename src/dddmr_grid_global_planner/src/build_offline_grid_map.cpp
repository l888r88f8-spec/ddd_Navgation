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

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "grid_global_planner/offline_static_map.h"
#include "grid_global_planner/offline_static_map_io.h"
#include "grid_global_planner/terrain_types.h"

namespace
{

using grid_global_planner::OfflineStaticMapOptions;
using grid_global_planner::Point3;

void PrintUsage(const char * argv0)
{
  std::cout
    << "Usage: " << argv0 << " --map-dir <dir> [options]\n"
    << "  --map-dir <dir>               Map directory containing GroundMap.pcd (and GlobalMap.pcd)\n"
    << "  --ground-pcd <path>           Override input GroundMap.pcd path\n"
    << "  --global-pcd <path>           Override input GlobalMap.pcd path\n"
    << "  --output <path>               Output GridMap.bin path (default: <map-dir>/GridMap.bin)\n"
    << "  --mesh-output <path>          Output GridMapMesh.wcb1 path (default: <map-dir>/GridMapMesh.wcb1)\n"
    << "  --frame-id <frame>            Global frame id (default: map)\n"
    << "  --downsample <m>              Voxel downsample leaf size matching pcl_publisher (default: 0.2)\n"
    << "  --resolution <m>              Grid fine resolution (default: 0.2)\n"
    << "  --max-step <m>                Max traversable step height (default: 0.05)\n"
    << "  --max-slope <rad>             Max traversable slope rad (default: 0.26)\n"
    << "  --layer-gap <m>               Vertical layer gap threshold (default: 0.2)\n"
    << "  --max-normal-angle <rad>      Max neighbor normal angle rad (default: 0.35)\n"
    << "  --regional-radius <m>         continuous_ground regional radius (default: 0.6)\n"
    << "  --max-rms <m>                 continuous_ground max_plane_rms_m (default: 0.15)\n"
    << "  --max-inlier <m>              continuous_ground max_inlier_residual_m (default: 0.18)\n"
    << "  --boundary-range <m>          Mesh boundary highlight distance (default: 1.0)\n"
    << "  --boundary-weight <w>         Mesh boundary highlight weight (default: 15.0)\n"
    << "  --use-global-obstacles <0|1>  Inject GlobalMap.pcd as static obstacles (default: 1)\n"
    << "  --global-cloud-mode <0|1>     Build terrain+obstacles directly from GlobalMap.pcd (default: 0)\n"
    << "  --no-ground-hint              In global-cloud mode, do not pass GroundMap.pcd as hint\n"
    << "  --global-downsample <m>       Voxel leaf size for GlobalMap.pcd (default: 0.0)\n"
    << "  --ground-duplicate-tol <m>    Ground duplicate height tolerance for static obstacles (default: 0.20)\n"
    << "  --min-obs-points <n>          Min obstacle points per cell to mark occupied (default: 3)\n"
    << "  --min-obs-z-span <m>          Min obstacle vertical span per cell (default: 0.15)\n";
}

bool LoadPcdPoints(
  const std::string & path,
  double downsample_leaf_m,
  std::vector<Point3> * out_points)
{
  pcl::PointCloud<pcl::PointXYZ>::Ptr raw(new pcl::PointCloud<pcl::PointXYZ>());
  if (pcl::io::loadPCDFile<pcl::PointXYZ>(path, *raw) != 0) {
    std::cerr << "ERROR: failed to load PCD: " << path << "\n";
    return false;
  }
  pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = raw;
  if (downsample_leaf_m > 0.0 && std::isfinite(downsample_leaf_m)) {
    pcl::PointCloud<pcl::PointXYZ>::Ptr filtered(new pcl::PointCloud<pcl::PointXYZ>());
    pcl::VoxelGrid<pcl::PointXYZ> voxel;
    voxel.setInputCloud(raw);
    const float leaf = static_cast<float>(downsample_leaf_m);
    voxel.setLeafSize(leaf, leaf, leaf);
    voxel.filter(*filtered);
    cloud = filtered;
  }
  out_points->clear();
  out_points->reserve(cloud->points.size());
  for (const auto & pt : cloud->points) {
    if (std::isfinite(pt.x) && std::isfinite(pt.y) && std::isfinite(pt.z)) {
      out_points->push_back(Point3{
        static_cast<double>(pt.x),
        static_cast<double>(pt.y),
        static_cast<double>(pt.z),
      });
    }
  }
  std::cout << "Loaded " << path << ": raw=" << raw->points.size()
            << " filtered=" << out_points->size()
            << " (leaf=" << downsample_leaf_m << " m)\n";
  return true;
}

}  // namespace

int main(int argc, char ** argv)
{
  std::string map_dir;
  std::string ground_pcd;
  std::string global_pcd;
  std::string output_bin;
  std::string output_mesh;
  std::string frame_id = "map";
  double downsample_leaf_m = 0.2;
  double global_downsample_leaf_m = 0.0;
  double boundary_range_m = 1.0;
  double boundary_weight = 15.0;
  bool use_global_obstacles = true;
  bool global_cloud_mode = false;
  bool no_ground_hint = false;
  bool zero_config_hash = false;

  bool mesh_output_specified = false;
  // Defaults match p2p_move_base_grid_localization.yaml so the generated
  // GridMap.bin config hash matches the runtime planner out of the box.
  OfflineStaticMapOptions options;
  options.resolution = 0.2;
  options.max_step_height_m = 0.05;
  options.max_slope_rad = 0.524;
  options.layer_gap_threshold_m = 0.2;
  options.max_normal_angle_rad = 0.35;
  options.ground_duplicate_tolerance_m = 0.20;
  options.obstacle_blocking_height_m = 1.20;
  options.min_static_obstacle_points_per_node = 3;
  options.min_static_obstacle_z_span_m = 0.15;
  options.ground_surface.enabled = true;
  options.continuous_ground.enabled = true;
  options.continuous_ground.regional_radius_m = 0.6;
  options.continuous_ground.max_gap_fill_m = 1.0;
  options.continuous_ground.max_plane_rms_m = 0.15;
  options.continuous_ground.max_inlier_residual_m = 0.18;
  options.continuous_ground.min_region_confidence = 0.35;
  options.continuous_ground.min_angular_coverage = 0.35;
  options.continuous_ground.min_region_points = 6;
  options.continuous_ground.max_layers_per_cell = 2;
  options.continuous_ground.max_support_refs_per_cell = 24;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto need_value = [&](const std::string & name) -> std::string {
        if (i + 1 >= argc) {
          std::cerr << "ERROR: missing value for " << name << "\n";
          std::exit(2);
        }
        return argv[++i];
      };
    if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0]);
      return 0;
    } else if (arg == "--map-dir") {
      map_dir = need_value(arg);
    } else if (arg == "--ground-pcd") {
      ground_pcd = need_value(arg);
    } else if (arg == "--global-pcd") {
      global_pcd = need_value(arg);
    } else if (arg == "--output") {
      output_bin = need_value(arg);
    } else if (arg == "--mesh-output") {
      output_mesh = need_value(arg);
      mesh_output_specified = true;
    } else if (arg == "--frame-id") {
      frame_id = need_value(arg);
    } else if (arg == "--downsample") {
      downsample_leaf_m = std::stod(need_value(arg));
    } else if (arg == "--resolution") {
      options.resolution = std::stod(need_value(arg));
    } else if (arg == "--max-step") {
      options.max_step_height_m = std::stod(need_value(arg));
    } else if (arg == "--max-slope") {
      options.max_slope_rad = std::stod(need_value(arg));
    } else if (arg == "--layer-gap") {
      options.layer_gap_threshold_m = std::stod(need_value(arg));
    } else if (arg == "--max-normal-angle") {
      options.max_normal_angle_rad = std::stod(need_value(arg));
    } else if (arg == "--regional-radius") {
      options.continuous_ground.regional_radius_m = std::stod(need_value(arg));
    } else if (arg == "--max-rms") {
      options.continuous_ground.max_plane_rms_m = std::stod(need_value(arg));
    } else if (arg == "--max-inlier") {
      options.continuous_ground.max_inlier_residual_m = std::stod(need_value(arg));
    } else if (arg == "--boundary-range") {
      boundary_range_m = std::stod(need_value(arg));
    } else if (arg == "--boundary-weight") {
      boundary_weight = std::stod(need_value(arg));
    } else if (arg == "--use-global-obstacles") {
      use_global_obstacles = (std::stoi(need_value(arg)) != 0);
    } else if (arg == "--global-cloud-mode") {
      global_cloud_mode = (std::stoi(need_value(arg)) != 0);
    } else if (arg == "--no-ground-hint") {
      no_ground_hint = true;
    } else if (arg == "--global-downsample") {
      global_downsample_leaf_m = std::stod(need_value(arg));
    } else if (arg == "--ground-duplicate-tol") {
      options.ground_duplicate_tolerance_m = std::stod(need_value(arg));
    } else if (arg == "--min-obs-points") {
      options.min_static_obstacle_points_per_node =
        static_cast<std::size_t>(std::max(1, std::stoi(need_value(arg))));
    } else if (arg == "--min-obs-z-span") {
      options.min_static_obstacle_z_span_m = std::stod(need_value(arg));
    } else if (arg == "--zero-config-hash") {
      zero_config_hash = true;
    } else {
      std::cerr << "ERROR: unknown argument: " << arg << "\n";
      PrintUsage(argv[0]);
      return 2;
    }
  }

  if (!map_dir.empty()) {
    const std::filesystem::path dir(map_dir);
    if (ground_pcd.empty()) {
      ground_pcd = (dir / "GroundMap.pcd").string();
    }
    if (global_pcd.empty()) {
      global_pcd = (dir / "GlobalMap.pcd").string();
    }
    if (output_bin.empty()) {
      output_bin = (dir / "GridMap.bin").string();
    }
    if (!mesh_output_specified && output_mesh.empty()) {
      output_mesh = (dir / "GridMapMesh.wcb1").string();
    }
  }

  if (output_bin.empty() || (!global_cloud_mode && ground_pcd.empty()) ||
    (global_cloud_mode && global_pcd.empty()))
  {
    std::cerr << "ERROR: specify --map-dir <dir> (or explicit input PCD + --output)\n";
    PrintUsage(argv[0]);
    return 2;
  }

  std::vector<Point3> ground_points;
  if ((!global_cloud_mode || (!no_ground_hint && !ground_pcd.empty() && std::filesystem::exists(ground_pcd)))) {
    if (!LoadPcdPoints(ground_pcd, downsample_leaf_m, &ground_points) ||
      (!global_cloud_mode && ground_points.empty()))
    {
      return 1;
    }
  }

  std::vector<Point3> global_points;
  if ((global_cloud_mode || use_global_obstacles) && !global_pcd.empty() &&
    std::filesystem::exists(global_pcd))
  {
    if (!LoadPcdPoints(global_pcd, global_downsample_leaf_m, &global_points)) {
      return 1;
    }
  }
  if (global_cloud_mode && global_points.empty()) {
    std::cerr << "ERROR: global_cloud_mode requires non-empty GlobalMap.pcd\n";
    return 1;
  }

  const auto t0 = std::chrono::steady_clock::now();
  grid_global_planner::OfflineStaticMapResult result;
  if (global_cloud_mode) {
    const std::vector<Point3> no_extra_obstacles;
    result = grid_global_planner::BuildOfflineGlobalCloudMap(
      global_points, ground_points, no_extra_obstacles, options, frame_id);
  } else {
    result = grid_global_planner::BuildOfflineStaticMap(
      ground_points, global_points, options, frame_id);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double build_ms =
    std::chrono::duration<double, std::milli>(t1 - t0).count();

  if (!result.ok()) {
    std::cerr << "ERROR: offline build failed: status="
              << grid_global_planner::OfflineStaticMapStatusToString(result.status)
              << " detail=" << result.detail << "\n";
    return 1;
  }

  const std::uint64_t config_hash = zero_config_hash ?
    0ULL :
    grid_global_planner::ComputeOfflineGridConfigHash(
      options, global_cloud_mode, !global_cloud_mode && use_global_obstacles);

  std::string io_error;
  if (!grid_global_planner::SaveOfflineGridMap(
      output_bin, *result.snapshot, config_hash, &io_error))
  {
    std::cerr << "ERROR: SaveOfflineGridMap failed: " << io_error << "\n";
    return 1;
  }

  std::cout << "Built & saved " << output_bin << " in " << build_ms << " ms\n"
            << "  nodes=" << result.snapshot->fine_terrain()->nodes().size()
            << " supported=" << result.metrics.supported_nodes
            << " prohibited=" << result.metrics.prohibited_nodes
            << " connections=" << result.snapshot->fine_terrain()->connections().size()
            << " obstacle_records=" << result.metrics.obstacle_records
            << " config_hash=0x" << std::hex << config_hash << std::dec << "\n";

  if (!output_mesh.empty()) {
    if (!grid_global_planner::SaveTerrainWcb1Mesh(
        output_mesh, *result.snapshot, boundary_range_m, boundary_weight, &io_error))
    {
      std::cerr << "ERROR: SaveTerrainWcb1Mesh failed: " << io_error << "\n";
      return 1;
    }
    const auto mesh_bytes = std::filesystem::file_size(output_mesh);
    std::cout << "Exported Web mesh " << output_mesh << " (" << mesh_bytes << " bytes)\n";
  }

  // Round-trip verification so we guarantee the saved file reloads cleanly.
  grid_global_planner::ObstacleDistanceOptions dist_opts;
  dist_opts.truncation_distance_m = 2.0;
  dist_opts.reject_unknown = false;
  dist_opts.reject_prohibited = true;
  const auto t2 = std::chrono::steady_clock::now();
  const auto reloaded = grid_global_planner::LoadOfflineGridMap(
    output_bin, dist_opts, options.obstacle_tile_size_m, config_hash, true);
  const auto t3 = std::chrono::steady_clock::now();
  const double load_ms =
    std::chrono::duration<double, std::milli>(t3 - t2).count();
  if (!reloaded.ok) {
    std::cerr << "ERROR: round-trip reload failed: " << reloaded.detail << "\n";
    return 1;
  }
  const auto bin_bytes = std::filesystem::file_size(output_bin);
  std::cout << "Verified reload of " << output_bin << " (" << bin_bytes
            << " bytes) in " << load_ms << " ms: nodes="
            << reloaded.snapshot->fine_terrain()->nodes().size()
            << " connections=" << reloaded.snapshot->fine_terrain()->connections().size()
            << "\n";
  return 0;
}
