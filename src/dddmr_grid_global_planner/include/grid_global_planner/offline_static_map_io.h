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

#ifndef GRID_GLOBAL_PLANNER__OFFLINE_STATIC_MAP_IO_H_
#define GRID_GLOBAL_PLANNER__OFFLINE_STATIC_MAP_IO_H_

#include <cstdint>
#include <memory>
#include <string>

#include "grid_global_planner/map_snapshot.h"
#include "grid_global_planner/offline_static_map.h"

namespace grid_global_planner
{

struct OfflineGridMapLoadResult
{
  bool ok{false};
  bool file_missing{false};
  bool config_mismatch{false};
  std::uint64_t file_config_hash{0};
  std::shared_ptr<const MapSnapshot> snapshot;
  std::string detail;
};

// Computes a deterministic 64-bit FNV-1a fingerprint over the offline map
// geometry/reconstruction options so stale cached GridMap.bin files are
// automatically invalidated when terrain parameters change.
std::uint64_t ComputeOfflineGridConfigHash(
  const OfflineStaticMapOptions & options,
  bool global_cloud_mode,
  bool use_global_as_static_obstacles) noexcept;

// Atomically writes a built offline MapSnapshot to a compact binary file
// ("GGM1" format).
bool SaveOfflineGridMap(
  const std::string & path,
  const MapSnapshot & snapshot,
  std::uint64_t config_hash,
  std::string * error);

// Loads an offline MapSnapshot from a "GGM1" binary file and reconstructs the
// TerrainSnapshot, static ObstacleTileLayer, and pinned ObstacleDistanceField.
// When vehicle_max_slope_rad > 0, nodes and connections steeper than that limit
// are projected to prohibited/discontinuous in memory without modifying the file,
// allowing heterogeneous vehicles (e.g. 15 deg diff_drive, 30 deg ackermann) to
// share a single unified GridMap.bin cleanly.
OfflineGridMapLoadResult LoadOfflineGridMap(
  const std::string & path,
  const ObstacleDistanceOptions & distance_options,
  double obstacle_tile_size_m,
  std::uint64_t expected_config_hash,
  bool verify_config_hash,
  double vehicle_max_slope_rad = 0.0);

// Atomically exports the terrain cells as a web-control compatible "WCB1"
// triangle+color mesh binary so the Web UI can display the Grid terrain map
// immediately without waiting for navigation to publish MarkerArrays.
bool SaveTerrainWcb1Mesh(
  const std::string & path,
  const MapSnapshot & snapshot,
  double boundary_penalty_distance_m,
  double boundary_penalty_weight,
  std::string * error);

// Serializes a built MapSnapshot (fine terrain, connections, and precomputed
// obstacle distance records) into a compact binary buffer ("GMS1") for sharing
// with consumer nodes such as multilayer_explorer without duplicate map builds.
bool SerializeCompactMapSnapshot(
  const MapSnapshot & snapshot,
  std::vector<std::uint8_t> * out_bytes);

// Reconstructs a MapSnapshot with a precomputed ObstacleDistanceField from a
// "GMS1" binary buffer (pure CPU, no graph propagation or CUDA initialization).
bool DeserializeCompactMapSnapshot(
  const std::uint8_t * data,
  std::size_t size,
  std::shared_ptr<const MapSnapshot> * out_snapshot);

}  // namespace grid_global_planner

#endif  // GRID_GLOBAL_PLANNER__OFFLINE_STATIC_MAP_IO_H_
