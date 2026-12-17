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

#include "grid_global_planner/offline_static_map_io.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <unistd.h>

#include "grid_global_planner/continuous_ground_surface.h"
#include "grid_global_planner/distance_field.h"
#include "grid_global_planner/terrain_boundary_cost.h"

namespace grid_global_planner
{
namespace
{

constexpr char kMagic[4] = {'G', 'G', 'M', '1'};
constexpr std::uint32_t kFormatVersion = 1U;
constexpr std::uint64_t kMaxSerializedNodes = 10'000'000ULL;
constexpr std::uint64_t kMaxSerializedConnections = 100'000'000ULL;
constexpr std::uint32_t kMaxFrameIdLength = 1024U;

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

void HashBytes(std::uint64_t * hash, const void * data, std::size_t size) noexcept
{
  const auto * bytes = static_cast<const std::uint8_t *>(data);
  for (std::size_t i = 0; i < size; ++i) {
    *hash ^= static_cast<std::uint64_t>(bytes[i]);
    *hash *= kFnvPrime;
  }
}

void HashDouble(std::uint64_t * hash, double value) noexcept
{
  // Canonicalize -0.0 and NaN so equal logical configs always hash identically.
  std::uint64_t bits = 0ULL;
  if (std::isnan(value)) {
    bits = 0x7ff8000000000000ULL;
  } else {
    const double normalized = (value == 0.0) ? 0.0 : value;
    std::memcpy(&bits, &normalized, sizeof(bits));
  }
  HashBytes(hash, &bits, sizeof(bits));
}

void HashU64(std::uint64_t * hash, std::uint64_t value) noexcept
{
  HashBytes(hash, &value, sizeof(value));
}

void HashBool(std::uint64_t * hash, bool value) noexcept
{
  const std::uint8_t byte = value ? 1U : 0U;
  HashBytes(hash, &byte, sizeof(byte));
}

template<typename T>
bool WritePod(std::ostream & out, const T & value)
{
  out.write(reinterpret_cast<const char *>(&value), static_cast<std::streamsize>(sizeof(T)));
  return static_cast<bool>(out);
}

template<typename T>
bool ReadPod(std::istream & in, T * value)
{
  in.read(reinterpret_cast<char *>(value), static_cast<std::streamsize>(sizeof(T)));
  return static_cast<bool>(in);
}

bool WritePoint3(std::ostream & out, const Point3 & p)
{
  return WritePod(out, p.x) && WritePod(out, p.y) && WritePod(out, p.z);
}

bool ReadPoint3(std::istream & in, Point3 * p)
{
  return ReadPod(in, &p->x) && ReadPod(in, &p->y) && ReadPod(in, &p->z);
}

bool WriteVector3(std::ostream & out, const Vector3 & v)
{
  return WritePod(out, v.x) && WritePod(out, v.y) && WritePod(out, v.z);
}

bool ReadVector3(std::istream & in, Vector3 * v)
{
  return ReadPod(in, &v->x) && ReadPod(in, &v->y) && ReadPod(in, &v->z);
}

std::string MakeTempPath(const std::string & path)
{
  return path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
}

void AppendLeU32(std::string * out, std::uint32_t value)
{
  for (unsigned int shift = 0; shift < 32U; shift += 8U) {
    out->push_back(static_cast<char>((value >> shift) & 0xFFU));
  }
}

void AppendLeFloat(std::string * out, float value)
{
  std::uint32_t bits = 0U;
  std::memcpy(&bits, &value, sizeof(bits));
  AppendLeU32(out, bits);
}

bool ComputeCellCorners(
  const TerrainSnapshot & terrain,
  const TerrainNode & node,
  std::array<Point3, 4> * corners)
{
  if (TerrainSurfaceCorners(node, corners)) {
    for (const Point3 & c : *corners) {
      if (!c.IsFinite()) {
        return false;
      }
    }
    return true;
  }
  const auto & plane = node.plane;
  const auto & normal = plane.normal;
  const double normal_length = std::hypot(normal.x, normal.y, normal.z);
  if (!plane.valid || !plane.centroid.IsFinite() ||
    !std::isfinite(normal_length) || normal_length <= 0.0 ||
    std::abs(normal.z) <= 1e-8 * normal_length)
  {
    return false;
  }
  const double resolution = terrain.resolution();
  const double x0 = terrain.origin_x() + static_cast<double>(node.cell.x) * resolution;
  const double y0 = terrain.origin_y() + static_cast<double>(node.cell.y) * resolution;
  const double x1 = x0 + resolution;
  const double y1 = y0 + resolution;
  if (!std::isfinite(x0) || !std::isfinite(y0) ||
    !std::isfinite(x1) || !std::isfinite(y1) || x1 <= x0 || y1 <= y0)
  {
    return false;
  }
  const std::array<double, 4> xs{x0, x1, x1, x0};
  const std::array<double, 4> ys{y0, y0, y1, y1};
  const bool stable_height_field =
    std::abs(normal.z) >= std::sqrt(0.5) * normal_length;
  const bool has_support_range =
    std::isfinite(node.support.z_min) && std::isfinite(node.support.z_max) &&
    node.support.z_min <= node.support.z_max;
  if (!stable_height_field && !has_support_range) {
    return false;
  }
  for (std::size_t i = 0; i < 4U; ++i) {
    Point3 & corner = (*corners)[i];
    corner.x = xs[i];
    corner.y = ys[i];
    corner.z = plane.centroid.z -
      (normal.x * (corner.x - plane.centroid.x) +
      normal.y * (corner.y - plane.centroid.y)) / normal.z;
    if (!std::isfinite(corner.z)) {
      return false;
    }
    if (!stable_height_field) {
      if (corner.z < node.support.z_min - resolution ||
        corner.z > node.support.z_max + resolution)
      {
        return false;
      }
    }
  }
  return true;
}

std::array<float, 3> ComputeCellRgb(
  const MapSnapshot & snapshot,
  const TerrainNode & node,
  double boundary_penalty_distance_m,
  double boundary_penalty_weight)
{
  if (node.status == TerrainStatus::kUnknown &&
    node.reason == ProhibitedReason::kUnconfirmedComponent)
  {
    return {0.55F, 0.55F, 0.55F};
  }
  const ObstacleAttributes * static_record = snapshot.static_obstacles().Find(node.id);
  const ObstacleState occupancy =
    static_record == nullptr ? ObstacleState::kUnknown : static_record->static_state;
  if (occupancy == ObstacleState::kOccupied) {
    return {0.90F, 0.12F, 0.10F};
  }
  if (node.status == TerrainStatus::kProhibited) {
    return {1.0F, 0.55F, 0.05F};
  }
  if (!node.IsSupported() || occupancy != ObstacleState::kClear) {
    return {0.55F, 0.55F, 0.55F};
  }
  const TerrainSnapshot * terrain = snapshot.fine_terrain().get();
  if (terrain == nullptr) {
    return {0.55F, 0.55F, 0.55F};
  }
  const bool heat_disabled =
    !std::isfinite(boundary_penalty_distance_m) ||
    !std::isfinite(boundary_penalty_weight) ||
    boundary_penalty_distance_m <= 0.0 ||
    boundary_penalty_weight <= 0.0;
  const SupportBoundaryClassification classification =
    terrain->SupportBoundaryClassificationAt(node.id);
  const double measured_distance =
    terrain->MeasuredSupportBoundaryDistanceM(node.id);
  const double insufficient_distance =
    terrain->InsufficientConnectionDistanceM(node.id);
  const bool uncertainty_in_range =
    !heat_disabled &&
    std::isfinite(insufficient_distance) &&
    insufficient_distance <= boundary_penalty_distance_m;
  if (classification.insufficient_connection_evidence || uncertainty_in_range) {
    double uncertainty_fraction = 1.0;
    if (!heat_disabled) {
      uncertainty_fraction = std::clamp(
        TerrainBoundaryEvidencePenalty(
          measured_distance, insufficient_distance,
          boundary_penalty_distance_m, boundary_penalty_weight) /
        boundary_penalty_weight, 0.0, 1.0);
    }
    return {
      static_cast<float>(0.20 + 0.55 * uncertainty_fraction),
      static_cast<float>(0.72 - 0.45 * uncertainty_fraction),
      static_cast<float>(0.55 + 0.40 * uncertainty_fraction),
    };
  }
  double normalized_risk = 0.0;
  if (!heat_disabled) {
    const double penalty = TerrainBoundaryEvidencePenalty(
      measured_distance, insufficient_distance,
      boundary_penalty_distance_m, boundary_penalty_weight);
    normalized_risk = std::clamp(penalty / boundary_penalty_weight, 0.0, 1.0);
  }
  return {
    static_cast<float>(0.18 + 0.82 * normalized_risk),
    static_cast<float>(0.72 + 0.28 * normalized_risk),
    static_cast<float>(0.40 * (1.0 - normalized_risk)),
  };
}

}  // namespace

std::uint64_t ComputeOfflineGridConfigHash(
  const OfflineStaticMapOptions & options,
  bool global_cloud_mode,
  bool use_global_as_static_obstacles) noexcept
{
  std::uint64_t hash = kFnvOffset;
  HashU64(&hash, static_cast<std::uint64_t>(kFormatVersion));
  HashBool(&hash, global_cloud_mode);
  HashBool(&hash, use_global_as_static_obstacles);
  HashDouble(&hash, options.resolution);
  HashDouble(&hash, options.origin_x);
  HashDouble(&hash, options.origin_y);
  HashDouble(&hash, options.neighborhood_radius_m);
  HashDouble(&hash, options.max_sampling_gap_m);
  HashDouble(&hash, options.max_plane_rms_m);
  HashDouble(&hash, options.max_normal_angle_rad);
  HashDouble(&hash, options.max_slope_rad);
  HashDouble(&hash, options.max_step_height_m);
  HashDouble(&hash, options.layer_gap_threshold_m);
  HashDouble(&hash, options.min_boundary_coverage);
  HashU64(&hash, static_cast<std::uint64_t>(options.min_neighborhood_points));
  HashBool(&hash, options.mark_excessive_slope_prohibited);
  if (use_global_as_static_obstacles || global_cloud_mode) {
    HashDouble(&hash, options.ground_duplicate_tolerance_m);
    HashDouble(&hash, options.obstacle_blocking_height_m);
    HashU64(&hash, static_cast<std::uint64_t>(options.min_static_obstacle_points_per_node));
    HashDouble(&hash, options.min_static_obstacle_z_span_m);
  }
  HashBool(&hash, options.continuous_ground.enabled);
  if (options.continuous_ground.enabled) {
    const auto & cg = options.continuous_ground;
    HashDouble(&hash, cg.regional_radius_m);
    HashDouble(&hash, cg.max_gap_fill_m);
    HashDouble(&hash, cg.max_plane_rms_m);
    HashDouble(&hash, cg.max_inlier_residual_m);
    HashDouble(&hash, cg.robust_noise_floor_m);
    HashDouble(&hash, cg.min_region_confidence);
    HashDouble(&hash, cg.min_angular_coverage);
    HashDouble(&hash, cg.corner_association_tolerance_m);
    HashDouble(&hash, cg.max_association_normal_rad);
    HashU64(&hash, static_cast<std::uint64_t>(cg.min_region_points));
    HashU64(&hash, static_cast<std::uint64_t>(cg.max_layers_per_cell));
  } else {
    HashBool(&hash, options.ground_surface.enabled);
  }
  return hash;
}

bool SaveOfflineGridMap(
  const std::string & path,
  const MapSnapshot & snapshot,
  std::uint64_t config_hash,
  std::string * error)
{
  const auto set_error = [error](const std::string & msg) {
      if (error != nullptr) {
        *error = msg;
      }
    };
  if (path.empty()) {
    set_error("cache path is empty");
    return false;
  }
  const auto & terrain = snapshot.fine_terrain();
  if (!terrain || !terrain->IsUsable()) {
    set_error("snapshot has no usable fine terrain");
    return false;
  }

  const std::filesystem::path target_path(path);
  const std::filesystem::path temp_path(MakeTempPath(path));
  try {
    if (target_path.has_parent_path()) {
      std::filesystem::create_directories(target_path.parent_path());
    }
  } catch (const std::exception & ex) {
    set_error(std::string("failed to create cache directory: ") + ex.what());
    return false;
  }

  std::ofstream out(temp_path, std::ios::binary | std::ios::trunc);
  if (!out) {
    set_error("failed to open temp cache file for writing: " + temp_path.string());
    return false;
  }

  const auto cleanup_fail = [&](const std::string & msg) {
      out.close();
      std::error_code ec;
      std::filesystem::remove(temp_path, ec);
      set_error(msg);
      return false;
    };

  out.write(kMagic, sizeof(kMagic));
  if (!WritePod(out, kFormatVersion) || !WritePod(out, config_hash)) {
    return cleanup_fail("failed to write header");
  }

  const TerrainSnapshotMetadata & meta = terrain->metadata();
  if (meta.frame_id.size() > kMaxFrameIdLength) {
    return cleanup_fail("frame_id exceeds maximum length");
  }
  const std::uint32_t frame_len = static_cast<std::uint32_t>(meta.frame_id.size());
  if (!WritePod(out, frame_len)) {
    return cleanup_fail("failed to write frame_id length");
  }
  out.write(meta.frame_id.data(), static_cast<std::streamsize>(frame_len));
  if (!WritePod(out, meta.resolution) ||
    !WritePod(out, meta.origin_x) ||
    !WritePod(out, meta.origin_y) ||
    !WritePod(out, meta.revision) ||
    !WritePod(out, meta.content_hash) ||
    !WritePod(out, meta.observation_sequence) ||
    !WritePod(out, meta.sensor_stamp_ns) ||
    !WritePod(out, meta.received_steady_ns))
  {
    return cleanup_fail("failed to write terrain metadata");
  }

  const auto & nodes = terrain->nodes();
  const std::uint64_t node_count = static_cast<std::uint64_t>(nodes.size());
  if (!WritePod(out, node_count)) {
    return cleanup_fail("failed to write node count");
  }
  for (const TerrainNode & node : nodes) {
    const std::int32_t local_idx = static_cast<std::int32_t>(node.local_surface_index);
    const std::uint8_t status_byte = static_cast<std::uint8_t>(node.status);
    const std::uint8_t reason_byte = static_cast<std::uint8_t>(node.reason);
    const std::uint8_t plane_valid_byte = node.plane.valid ? 1U : 0U;
    std::uint8_t recon_flags = 0U;
    if (node.surface_reconstruction.attempted) {
      recon_flags |= 1U << 0U;
    }
    if (node.surface_reconstruction.applied) {
      recon_flags |= 1U << 1U;
    }
    if (node.surface_reconstruction.inferred) {
      recon_flags |= 1U << 2U;
    }
    if (node.surface_reconstruction.shared_corners_valid) {
      recon_flags |= 1U << 3U;
    }
    std::uint8_t sectors_mask = 0U;
    for (std::size_t s = 0; s < kSupportSectorCount; ++s) {
      if (node.support.supported_sectors[s]) {
        sectors_mask = static_cast<std::uint8_t>(sectors_mask | (1U << s));
      }
    }
    const std::uint64_t plane_inliers = static_cast<std::uint64_t>(node.plane.inlier_count);
    const std::uint64_t plane_samples = static_cast<std::uint64_t>(node.plane.sample_count);
    const std::uint64_t support_samples = static_cast<std::uint64_t>(node.support.sample_count);
    const std::uint8_t recon_status = static_cast<std::uint8_t>(node.surface_reconstruction.status);
    const std::uint64_t regional_cells =
      static_cast<std::uint64_t>(node.surface_reconstruction.regional_support_cells);

    if (!WritePod(out, node.id) ||
      !WritePod(out, node.cell.x) ||
      !WritePod(out, node.cell.y) ||
      !WritePod(out, local_idx) ||
      !WritePod(out, status_byte) ||
      !WritePod(out, reason_byte) ||
      !WritePod(out, plane_valid_byte) ||
      !WritePod(out, recon_flags) ||
      !WritePoint3(out, node.representative) ||
      !WritePoint3(out, node.plane.centroid) ||
      !WriteVector3(out, node.plane.normal) ||
      !WritePod(out, node.plane.offset) ||
      !WritePod(out, node.plane.rms_residual) ||
      !WritePod(out, plane_inliers) ||
      !WritePod(out, plane_samples) ||
      !WritePod(out, node.support.z_min) ||
      !WritePod(out, node.support.z_max) ||
      !WritePod(out, node.support.edge_support_coverage) ||
      !WritePod(out, support_samples) ||
      !WritePod(out, sectors_mask) ||
      !WritePod(out, recon_status) ||
      !WritePod(out, regional_cells) ||
      !WritePod(out, node.surface_reconstruction.confidence))
    {
      return cleanup_fail("failed to write terrain node");
    }
    if (node.surface_reconstruction.shared_corners_valid) {
      for (const Point3 & corner : node.surface_reconstruction.shared_corners) {
        if (!WritePoint3(out, corner)) {
          return cleanup_fail("failed to write shared corners");
        }
      }
    }
  }

  const auto & connections = terrain->connections();
  const std::uint64_t connection_count = static_cast<std::uint64_t>(connections.size());
  if (!WritePod(out, connection_count)) {
    return cleanup_fail("failed to write connection count");
  }
  for (const TerrainConnection & conn : connections) {
    const std::uint8_t cstatus = static_cast<std::uint8_t>(conn.status);
    const std::uint8_t creason = static_cast<std::uint8_t>(conn.reason);
    if (!WritePod(out, conn.source) ||
      !WritePod(out, conn.target) ||
      !WritePod(out, cstatus) ||
      !WritePod(out, creason) ||
      !WritePod(out, conn.height_delta) ||
      !WritePod(out, conn.horizontal_distance) ||
      !WritePod(out, conn.slope) ||
      !WritePod(out, conn.boundary_coverage) ||
      !WritePod(out, conn.normal_dot))
    {
      return cleanup_fail("failed to write terrain connection");
    }
  }

  // Static obstacle layer.
  const ObstacleLayer & static_layer = snapshot.static_obstacles();
  const std::uint8_t static_observed = static_layer.observed() ? 1U : 0U;
  std::uint64_t record_count = 0ULL;
  for (const auto & tile_entry : static_layer.tiles()) {
    if (tile_entry.second) {
      record_count += static_cast<std::uint64_t>(tile_entry.second->attributes.size());
    }
  }
  if (!WritePod(out, static_observed) ||
    !WritePod(out, static_layer.observation_stamp_ns()) ||
    !WritePod(out, static_layer.received_steady_ns()) ||
    !WritePod(out, static_layer.version()) ||
    !WritePod(out, record_count))
  {
    return cleanup_fail("failed to write static obstacle header");
  }
  for (const auto & tile_entry : static_layer.tiles()) {
    if (!tile_entry.second) {
      continue;
    }
    for (const auto & attr_entry : tile_entry.second->attributes) {
      const TerrainNodeId node_id = attr_entry.first;
      const ObstacleAttributes & attr = attr_entry.second;
      const std::uint8_t s_state = static_cast<std::uint8_t>(attr.static_state);
      const std::uint8_t d_state = static_cast<std::uint8_t>(attr.dynamic_state);
      std::uint8_t attr_flags = 0U;
      if (attr.clearance_known) {
        attr_flags |= 1U << 0U;
      }
      if (attr.occupied_vertical_extent_known) {
        attr_flags |= 1U << 1U;
      }
      if (attr.observed_vertical_extent_known) {
        attr_flags |= 1U << 2U;
      }
      if (!WritePod(out, node_id) ||
        !WritePod(out, s_state) ||
        !WritePod(out, d_state) ||
        !WritePod(out, attr_flags) ||
        !WritePod(out, attr.static_distance_m) ||
        !WritePod(out, attr.dynamic_distance_m) ||
        !WritePod(out, attr.clearance_above_m) ||
        !WritePod(out, attr.occupied_min_z) ||
        !WritePod(out, attr.occupied_max_z) ||
        !WritePod(out, attr.observed_min_z) ||
        !WritePod(out, attr.observed_max_z) ||
        !WritePod(out, attr.observation_stamp_ns) ||
        !WritePod(out, attr.received_steady_ns))
      {
        return cleanup_fail("failed to write static obstacle record");
      }
    }
  }

  out.flush();
  if (!out) {
    return cleanup_fail("flush failed while writing cache file");
  }
  out.close();

  std::error_code rename_ec;
  std::filesystem::rename(temp_path, target_path, rename_ec);
  if (rename_ec) {
    std::error_code remove_ec;
    std::filesystem::remove(temp_path, remove_ec);
    set_error("atomic rename failed: " + rename_ec.message());
    return false;
  }
  return true;
}

OfflineGridMapLoadResult LoadOfflineGridMap(
  const std::string & path,
  const ObstacleDistanceOptions & distance_options,
  double obstacle_tile_size_m,
  std::uint64_t expected_config_hash,
  bool verify_config_hash,
  double vehicle_max_slope_rad)
{
  OfflineGridMapLoadResult result;
  if (path.empty()) {
    result.file_missing = true;
    result.detail = "cache path is empty";
    return result;
  }
  std::error_code exists_ec;
  if (!std::filesystem::exists(path, exists_ec)) {
    result.file_missing = true;
    result.detail = "cache file does not exist: " + path;
    return result;
  }

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    result.detail = "failed to open cache file: " + path;
    return result;
  }

  char magic[4] = {};
  in.read(magic, sizeof(magic));
  if (!in || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
    result.detail = "invalid cache file magic (expected GGM1)";
    return result;
  }
  std::uint32_t version = 0U;
  std::uint64_t file_hash = 0ULL;
  if (!ReadPod(in, &version) || !ReadPod(in, &file_hash)) {
    result.detail = "truncated cache file header";
    return result;
  }
  result.file_config_hash = file_hash;
  if (version != kFormatVersion) {
    result.detail = "unsupported cache format version: " + std::to_string(version);
    return result;
  }
  if (verify_config_hash && expected_config_hash != 0ULL && file_hash != 0ULL &&
    file_hash != expected_config_hash)
  {
    result.config_mismatch = true;
    result.detail = "cache config hash mismatch (offline YAML parameters changed)";
    return result;
  }

  std::uint32_t frame_len = 0U;
  if (!ReadPod(in, &frame_len) || frame_len == 0U || frame_len > kMaxFrameIdLength) {
    result.detail = "invalid frame_id length in cache";
    return result;
  }
  TerrainSnapshotMetadata meta;
  meta.frame_id.resize(frame_len);
  in.read(&meta.frame_id[0], static_cast<std::streamsize>(frame_len));
  if (!in ||
    !ReadPod(in, &meta.resolution) ||
    !ReadPod(in, &meta.origin_x) ||
    !ReadPod(in, &meta.origin_y) ||
    !ReadPod(in, &meta.revision) ||
    !ReadPod(in, &meta.content_hash) ||
    !ReadPod(in, &meta.observation_sequence) ||
    !ReadPod(in, &meta.sensor_stamp_ns) ||
    !ReadPod(in, &meta.received_steady_ns))
  {
    result.detail = "failed to read terrain metadata";
    return result;
  }

  std::uint64_t node_count = 0ULL;
  if (!ReadPod(in, &node_count) || node_count == 0ULL || node_count > kMaxSerializedNodes) {
    result.detail = "invalid node count in cache";
    return result;
  }
  std::vector<TerrainNode> nodes;
  nodes.resize(static_cast<std::size_t>(node_count));
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    TerrainNode & node = nodes[i];
    std::int32_t local_idx = -1;
    std::uint8_t status_byte = 0U;
    std::uint8_t reason_byte = 0U;
    std::uint8_t plane_valid_byte = 0U;
    std::uint8_t recon_flags = 0U;
    std::uint64_t plane_inliers = 0ULL;
    std::uint64_t plane_samples = 0ULL;
    std::uint64_t support_samples = 0ULL;
    std::uint8_t sectors_mask = 0U;
    std::uint8_t recon_status = 0U;
    std::uint64_t regional_cells = 0ULL;

    if (!ReadPod(in, &node.id) ||
      !ReadPod(in, &node.cell.x) ||
      !ReadPod(in, &node.cell.y) ||
      !ReadPod(in, &local_idx) ||
      !ReadPod(in, &status_byte) ||
      !ReadPod(in, &reason_byte) ||
      !ReadPod(in, &plane_valid_byte) ||
      !ReadPod(in, &recon_flags) ||
      !ReadPoint3(in, &node.representative) ||
      !ReadPoint3(in, &node.plane.centroid) ||
      !ReadVector3(in, &node.plane.normal) ||
      !ReadPod(in, &node.plane.offset) ||
      !ReadPod(in, &node.plane.rms_residual) ||
      !ReadPod(in, &plane_inliers) ||
      !ReadPod(in, &plane_samples) ||
      !ReadPod(in, &node.support.z_min) ||
      !ReadPod(in, &node.support.z_max) ||
      !ReadPod(in, &node.support.edge_support_coverage) ||
      !ReadPod(in, &support_samples) ||
      !ReadPod(in, &sectors_mask) ||
      !ReadPod(in, &recon_status) ||
      !ReadPod(in, &regional_cells) ||
      !ReadPod(in, &node.surface_reconstruction.confidence))
    {
      result.detail = "truncated terrain node data";
      return result;
    }

    node.local_surface_index = static_cast<int>(local_idx);
    node.status = static_cast<TerrainStatus>(status_byte);
    node.reason = static_cast<ProhibitedReason>(reason_byte);
    node.plane.valid = (plane_valid_byte != 0U);
    node.plane.inlier_count = static_cast<std::size_t>(plane_inliers);
    node.plane.sample_count = static_cast<std::size_t>(plane_samples);
    node.support.sample_count = static_cast<std::size_t>(support_samples);
    for (std::size_t s = 0; s < kSupportSectorCount; ++s) {
      node.support.supported_sectors[s] = ((sectors_mask & (1U << s)) != 0U);
    }
    node.surface_reconstruction.attempted = ((recon_flags & (1U << 0U)) != 0U);
    node.surface_reconstruction.applied = ((recon_flags & (1U << 1U)) != 0U);
    node.surface_reconstruction.inferred = ((recon_flags & (1U << 2U)) != 0U);
    node.surface_reconstruction.shared_corners_valid = ((recon_flags & (1U << 3U)) != 0U);
    node.surface_reconstruction.status = static_cast<SurfaceReconstructionStatus>(recon_status);
    node.surface_reconstruction.regional_support_cells = static_cast<std::size_t>(regional_cells);

    if (node.surface_reconstruction.shared_corners_valid) {
      for (Point3 & corner : node.surface_reconstruction.shared_corners) {
        if (!ReadPoint3(in, &corner)) {
          result.detail = "truncated shared corners data";
          return result;
        }
      }
    }
  }

  std::uint64_t connection_count = 0ULL;
  if (!ReadPod(in, &connection_count) || connection_count > kMaxSerializedConnections) {
    result.detail = "invalid connection count in cache";
    return result;
  }
  std::vector<TerrainConnection> connections;
  connections.resize(static_cast<std::size_t>(connection_count));
  for (std::size_t i = 0; i < connections.size(); ++i) {
    TerrainConnection & conn = connections[i];
    std::uint8_t cstatus = 0U;
    std::uint8_t creason = 0U;
    if (!ReadPod(in, &conn.source) ||
      !ReadPod(in, &conn.target) ||
      !ReadPod(in, &cstatus) ||
      !ReadPod(in, &creason) ||
      !ReadPod(in, &conn.height_delta) ||
      !ReadPod(in, &conn.horizontal_distance) ||
      !ReadPod(in, &conn.slope) ||
      !ReadPod(in, &conn.boundary_coverage) ||
      !ReadPod(in, &conn.normal_dot))
    {
      result.detail = "truncated terrain connection data";
      return result;
    }
    conn.status = static_cast<ConnectionStatus>(cstatus);
    conn.reason = static_cast<ConnectionReason>(creason);
  }

  std::uint8_t static_observed_byte = 0U;
  std::int64_t static_obs_stamp = 0;
  std::int64_t static_recv_stamp = 0;
  std::uint64_t static_version = 1ULL;
  std::uint64_t record_count = 0ULL;
  if (!ReadPod(in, &static_observed_byte) ||
    !ReadPod(in, &static_obs_stamp) ||
    !ReadPod(in, &static_recv_stamp) ||
    !ReadPod(in, &static_version) ||
    !ReadPod(in, &record_count) ||
    record_count > kMaxSerializedNodes)
  {
    result.detail = "truncated static obstacle header";
    return result;
  }
  std::unordered_map<TerrainNodeId, ObstacleAttributes> attributes;
  attributes.reserve(static_cast<std::size_t>(record_count));
  for (std::uint64_t i = 0; i < record_count; ++i) {
    TerrainNodeId node_id = kInvalidTerrainNodeId;
    std::uint8_t s_state = 0U;
    std::uint8_t d_state = 0U;
    std::uint8_t attr_flags = 0U;
    ObstacleAttributes attr;
    if (!ReadPod(in, &node_id) ||
      !ReadPod(in, &s_state) ||
      !ReadPod(in, &d_state) ||
      !ReadPod(in, &attr_flags) ||
      !ReadPod(in, &attr.static_distance_m) ||
      !ReadPod(in, &attr.dynamic_distance_m) ||
      !ReadPod(in, &attr.clearance_above_m) ||
      !ReadPod(in, &attr.occupied_min_z) ||
      !ReadPod(in, &attr.occupied_max_z) ||
      !ReadPod(in, &attr.observed_min_z) ||
      !ReadPod(in, &attr.observed_max_z) ||
      !ReadPod(in, &attr.observation_stamp_ns) ||
      !ReadPod(in, &attr.received_steady_ns))
    {
      result.detail = "truncated static obstacle record";
      return result;
    }
    attr.static_state = static_cast<ObstacleState>(s_state);
    attr.dynamic_state = static_cast<ObstacleState>(d_state);
    attr.clearance_known = ((attr_flags & (1U << 0U)) != 0U);
    attr.occupied_vertical_extent_known = ((attr_flags & (1U << 1U)) != 0U);
    attr.observed_vertical_extent_known = ((attr_flags & (1U << 2U)) != 0U);
    attributes.emplace(node_id, attr);
  }

  // Apply per-vehicle slope projection in memory so heterogeneous robots can
  // share one unified 30-deg geometry GridMap.bin while each enforces its own
  // climbing limit (e.g. diff_drive 15 deg, ackermann 30 deg).
  if (std::isfinite(vehicle_max_slope_rad) && vehicle_max_slope_rad > 0.0 &&
    vehicle_max_slope_rad < 1.5707963267948966)
  {
    constexpr double kSlopeEps = 1e-6;
    std::unordered_set<TerrainNodeId> prohibited_ids;
    prohibited_ids.reserve(nodes.size() / 8U + 16U);
    for (TerrainNode & node : nodes) {
      if (node.status == TerrainStatus::kProhibited) {
        prohibited_ids.insert(node.id);
        continue;
      }
      if (node.status == TerrainStatus::kSupported && node.plane.valid) {
        const double nz = std::clamp(std::abs(node.plane.normal.z), 0.0, 1.0);
        const double node_slope_rad = std::acos(nz);
        if (node_slope_rad > vehicle_max_slope_rad + kSlopeEps) {
          node.status = TerrainStatus::kProhibited;
          node.reason = ProhibitedReason::kExcessiveSlope;
          prohibited_ids.insert(node.id);
        }
      }
    }
    for (TerrainConnection & conn : connections) {
      if (conn.status != ConnectionStatus::kConnected) {
        continue;
      }
      if (prohibited_ids.count(conn.source) > 0U || prohibited_ids.count(conn.target) > 0U) {
        conn.status = ConnectionStatus::kDiscontinuous;
        conn.reason = ConnectionReason::kProhibitedSurface;
      } else if (std::isfinite(conn.slope) &&
        std::abs(conn.slope) > vehicle_max_slope_rad + kSlopeEps)
      {
        conn.status = ConnectionStatus::kDiscontinuous;
        conn.reason = ConnectionReason::kSlopeLimit;
      }
    }
  }

  try {
    auto terrain = std::make_shared<const TerrainSnapshot>(
      std::move(nodes), std::move(connections), std::move(meta));
    ObstacleTileLayer static_tiles = ObstacleTileLayer::FromFlat(
      *terrain, attributes,
      ObstacleTileOptions{obstacle_tile_size_m, false},
      static_obs_stamp, static_recv_stamp,
      static_version == 0ULL ? 1ULL : static_version,
      static_observed_byte != 0U);
    result.snapshot = MapSnapshot::Create(
      terrain, nullptr, ObstacleLayer(std::move(static_tiles)),
      ObstacleLayer(), 1U, distance_options);
    result.ok = (result.snapshot != nullptr && result.snapshot->IsReady());
    result.detail = result.ok ? "ok" : "reconstructed snapshot not ready";
  } catch (const std::exception & ex) {
    result.detail = std::string("failed to reconstruct snapshot from cache: ") + ex.what();
  }
  return result;
}

bool SaveTerrainWcb1Mesh(
  const std::string & path,
  const MapSnapshot & snapshot,
  double boundary_penalty_distance_m,
  double boundary_penalty_weight,
  std::string * error)
{
  const auto set_error = [error](const std::string & msg) {
      if (error != nullptr) {
        *error = msg;
      }
    };
  if (path.empty()) {
    set_error("mesh output path is empty");
    return false;
  }
  const auto & terrain = snapshot.fine_terrain();
  if (!terrain || !terrain->IsUsable()) {
    set_error("snapshot has no usable fine terrain");
    return false;
  }

  const auto & nodes = terrain->nodes();
  std::vector<float> positions;
  std::vector<float> colors;
  positions.reserve(nodes.size() * 18U);
  colors.reserve(nodes.size() * 18U);

  for (const TerrainNode & node : nodes) {
    std::array<Point3, 4> corners;
    if (!ComputeCellCorners(*terrain, node, &corners)) {
      continue;
    }
    const std::array<float, 3> rgb = ComputeCellRgb(
      snapshot, node, boundary_penalty_distance_m, boundary_penalty_weight);
    constexpr std::array<std::size_t, 6> kTriIndices{0U, 1U, 2U, 0U, 2U, 3U};
    for (const std::size_t idx : kTriIndices) {
      const Point3 & p = corners[idx];
      positions.push_back(static_cast<float>(p.x));
      positions.push_back(static_cast<float>(p.y));
      positions.push_back(static_cast<float>(p.z));
      colors.push_back(rgb[0]);
      colors.push_back(rgb[1]);
      colors.push_back(rgb[2]);
    }
  }

  const std::size_t vertex_count = positions.size() / 3U;
  std::ostringstream hdr;
  hdr << "{\"layer\":\"grid_terrain\",\"format\":\"triangles\",\"frame_id\":\""
      << terrain->frame_id() << "\",\"count\":" << vertex_count << "}";
  const std::string header = hdr.str();
  if (header.size() > std::numeric_limits<std::uint32_t>::max()) {
    set_error("WCB1 header exceeds uint32 size");
    return false;
  }

  std::string payload;
  payload.reserve(8U + header.size() + (positions.size() + colors.size()) * sizeof(float));
  payload.append("WCB1", 4U);
  AppendLeU32(&payload, static_cast<std::uint32_t>(header.size()));
  payload.append(header);
  for (const float v : positions) {
    AppendLeFloat(&payload, v);
  }
  for (const float v : colors) {
    AppendLeFloat(&payload, v);
  }

  const std::filesystem::path target_path(path);
  const std::filesystem::path temp_path(MakeTempPath(path));
  try {
    if (target_path.has_parent_path()) {
      std::filesystem::create_directories(target_path.parent_path());
    }
  } catch (const std::exception & ex) {
    set_error(std::string("failed to create mesh directory: ") + ex.what());
    return false;
  }

  std::ofstream out(temp_path, std::ios::binary | std::ios::trunc);
  if (!out) {
    set_error("failed to open temp mesh file: " + temp_path.string());
    return false;
  }
  out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  out.flush();
  if (!out) {
    out.close();
    std::error_code ec;
    std::filesystem::remove(temp_path, ec);
    set_error("failed to write WCB1 mesh payload");
    return false;
  }
  out.close();

  std::error_code rename_ec;
  std::filesystem::rename(temp_path, target_path, rename_ec);
  if (rename_ec) {
    std::error_code ec;
    std::filesystem::remove(temp_path, ec);
    set_error("atomic rename failed for mesh: " + rename_ec.message());
    return false;
  }
  return true;
}

bool SerializeCompactMapSnapshot(
  const MapSnapshot & snapshot,
  std::vector<std::uint8_t> * out_bytes)
{
  if (out_bytes == nullptr || !snapshot.IsReady() || snapshot.fine_terrain() == nullptr) {
    return false;
  }
  const TerrainSnapshot & terrain = *snapshot.fine_terrain();
  const ObstacleDistanceField * field = snapshot.distance_field().get();
  const auto & nodes = terrain.nodes();
  const auto & conns = terrain.connections();
  const auto & meta = terrain.metadata();
  if (meta.frame_id.size() > kMaxFrameIdLength ||
    nodes.size() > kMaxSerializedNodes ||
    conns.size() > kMaxSerializedConnections)
  {
    return false;
  }

  // Map node ID -> dense index for compact 4-byte connection endpoints.
  bool contiguous_ids = true;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i].id != static_cast<TerrainNodeId>(i + 1U)) {
      contiguous_ids = false;
      break;
    }
  }
  std::unordered_map<TerrainNodeId, std::uint32_t> id_to_idx;
  if (!contiguous_ids) {
    id_to_idx.reserve(nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      id_to_idx.emplace(nodes[i].id, static_cast<std::uint32_t>(i));
    }
  }

  constexpr std::size_t kNodeWireBytes = 64U;
  constexpr std::size_t kConnWireBytes = 9U;
  out_bytes->clear();
  out_bytes->reserve(
    128U + meta.frame_id.size() + nodes.size() * kNodeWireBytes + conns.size() * kConnWireBytes);

  auto append_raw = [out_bytes](const void * ptr, std::size_t len) {
      const auto * p = static_cast<const std::uint8_t *>(ptr);
      out_bytes->insert(out_bytes->end(), p, p + len);
    };
  auto append_pod = [&append_raw](const auto & v) {
      append_raw(&v, sizeof(v));
    };

  const char magic[4] = {'G', 'M', 'S', '1'};
  const std::uint32_t version = 1U;
  append_raw(magic, 4U);
  append_pod(version);
  const std::uint32_t frame_len = static_cast<std::uint32_t>(meta.frame_id.size());
  append_pod(frame_len);
  append_raw(meta.frame_id.data(), frame_len);
  append_pod(meta.resolution);
  append_pod(meta.origin_x);
  append_pod(meta.origin_y);
  append_pod(meta.revision);
  append_pod(meta.content_hash);
  const std::uint64_t obs_ver = snapshot.obstacle_version();
  append_pod(obs_ver);

  ObstacleDistanceOptions dist_opts;
  if (field != nullptr) {
    dist_opts = field->options();
  }
  append_pod(dist_opts.truncation_distance_m);
  const std::uint8_t dist_flags =
    static_cast<std::uint8_t>(
    (dist_opts.reject_unknown ? 1U : 0U) |
    (dist_opts.reject_prohibited ? 2U : 0U));
  append_pod(dist_flags);

  const std::uint32_t n_nodes = static_cast<std::uint32_t>(nodes.size());
  const std::uint32_t n_conns = static_cast<std::uint32_t>(conns.size());
  append_pod(n_nodes);
  append_pod(n_conns);

  for (const TerrainNode & node : nodes) {
    append_pod(node.id);
    const std::int32_t cx = static_cast<std::int32_t>(node.cell.x);
    const std::int32_t cy = static_cast<std::int32_t>(node.cell.y);
    append_pod(cx);
    append_pod(cy);
    append_pod(node.representative.x);
    append_pod(node.representative.y);
    append_pod(node.representative.z);
    const std::uint8_t status_b = static_cast<std::uint8_t>(node.status);
    const std::uint8_t reason_b = static_cast<std::uint8_t>(node.reason);
    append_pod(status_b);
    append_pod(reason_b);

    const ObstacleDistanceRecord * rec = (field != nullptr) ? field->FindRecord(node.id) : nullptr;
    std::uint8_t static_state_b = static_cast<std::uint8_t>(ObstacleState::kUnknown);
    std::uint8_t dyn_state_b = static_cast<std::uint8_t>(ObstacleState::kUnknown);
    std::uint8_t rec_flags = 0U;
    double dist_m = std::numeric_limits<double>::quiet_NaN();
    double unk_dist_m = std::numeric_limits<double>::infinity();
    if (rec != nullptr) {
      static_state_b = static_cast<std::uint8_t>(rec->attributes.static_state);
      dyn_state_b = static_cast<std::uint8_t>(rec->attributes.dynamic_state);
      if (rec->distance_known) {rec_flags |= 1U << 0U;}
      if (rec->nearest_known) {rec_flags |= 1U << 1U;}
      if (rec->truncated) {rec_flags |= 1U << 2U;}
      if (rec->clearance_guaranteed) {rec_flags |= 1U << 3U;}
      if (rec->adjacent_unknown) {rec_flags |= 1U << 4U;}
      if (rec->unknown_boundary) {rec_flags |= 1U << 5U;}
      if (rec->local_unknown_influence) {rec_flags |= 1U << 6U;}
      dist_m = rec->nearest_observed_distance_m;
      unk_dist_m = rec->unknown_boundary_distance_m;
    } else if (const auto * st = snapshot.static_obstacles().Find(node.id)) {
      static_state_b = static_cast<std::uint8_t>(st->static_state);
    }
    append_pod(static_state_b);
    append_pod(dyn_state_b);
    append_pod(rec_flags);
    append_pod(dist_m);
    append_pod(unk_dist_m);
  }

  for (const TerrainConnection & conn : conns) {
    std::uint32_t s_idx = 0U;
    std::uint32_t t_idx = 0U;
    if (contiguous_ids) {
      s_idx = static_cast<std::uint32_t>(conn.source - 1U);
      t_idx = static_cast<std::uint32_t>(conn.target - 1U);
    } else {
      const auto si = id_to_idx.find(conn.source);
      const auto ti = id_to_idx.find(conn.target);
      if (si == id_to_idx.end() || ti == id_to_idx.end()) {
        return false;
      }
      s_idx = si->second;
      t_idx = ti->second;
    }
    const std::uint8_t st_b = static_cast<std::uint8_t>(conn.status);
    append_pod(s_idx);
    append_pod(t_idx);
    append_pod(st_b);
  }
  return true;
}

bool DeserializeCompactMapSnapshot(
  const std::uint8_t * data,
  std::size_t size,
  std::shared_ptr<const MapSnapshot> * out_snapshot)
{
  if (data == nullptr || out_snapshot == nullptr || size < 16U) {
    return false;
  }
  out_snapshot->reset();
  std::size_t pos = 0U;
  auto read_raw = [data, size, &pos](void * dst, std::size_t len) -> bool {
      if (len > size - pos) {
        return false;
      }
      std::memcpy(dst, data + pos, len);
      pos += len;
      return true;
    };
  auto read_pod = [&read_raw](auto * v) -> bool {
      return read_raw(v, sizeof(*v));
    };

  char magic[4]{};
  std::uint32_t version = 0U;
  if (!read_raw(magic, 4U) || std::memcmp(magic, "GMS1", 4U) != 0 ||
    !read_pod(&version) || version != 1U)
  {
    return false;
  }

  std::uint32_t frame_len = 0U;
  if (!read_pod(&frame_len) || frame_len == 0U || frame_len > kMaxFrameIdLength) {
    return false;
  }
  TerrainSnapshotMetadata meta;
  meta.frame_id.resize(frame_len);
  if (!read_raw(&meta.frame_id[0], frame_len) ||
    !read_pod(&meta.resolution) ||
    !read_pod(&meta.origin_x) ||
    !read_pod(&meta.origin_y) ||
    !read_pod(&meta.revision) ||
    !read_pod(&meta.content_hash))
  {
    return false;
  }
  std::uint64_t obs_ver = 1U;
  ObstacleDistanceOptions dist_opts;
  std::uint8_t dist_flags = 0U;
  std::uint32_t n_nodes = 0U;
  std::uint32_t n_conns = 0U;
  if (!read_pod(&obs_ver) ||
    !read_pod(&dist_opts.truncation_distance_m) ||
    !read_pod(&dist_flags) ||
    !read_pod(&n_nodes) ||
    !read_pod(&n_conns) ||
    n_nodes == 0U || n_nodes > kMaxSerializedNodes ||
    n_conns > kMaxSerializedConnections)
  {
    return false;
  }
  dist_opts.reject_unknown = (dist_flags & 1U) != 0U;
  dist_opts.reject_prohibited = (dist_flags & 2U) != 0U;

  std::vector<TerrainNode> nodes;
  nodes.resize(n_nodes);
  std::vector<ObstacleDistanceRecord> records;
  records.resize(n_nodes);

  for (std::uint32_t i = 0; i < n_nodes; ++i) {
    TerrainNode & node = nodes[i];
    std::int32_t cx = 0;
    std::int32_t cy = 0;
    std::uint8_t status_b = 0U;
    std::uint8_t reason_b = 0U;
    std::uint8_t static_state_b = 0U;
    std::uint8_t dyn_state_b = 0U;
    std::uint8_t rec_flags = 0U;
    double dist_m = std::numeric_limits<double>::quiet_NaN();
    double unk_dist_m = std::numeric_limits<double>::infinity();
    if (!read_pod(&node.id) || !read_pod(&cx) || !read_pod(&cy) ||
      !read_pod(&node.representative.x) ||
      !read_pod(&node.representative.y) ||
      !read_pod(&node.representative.z) ||
      !read_pod(&status_b) || !read_pod(&reason_b) ||
      !read_pod(&static_state_b) || !read_pod(&dyn_state_b) ||
      !read_pod(&rec_flags) || !read_pod(&dist_m) || !read_pod(&unk_dist_m))
    {
      return false;
    }
    node.cell = FineCellIndex{static_cast<std::int64_t>(cx), static_cast<std::int64_t>(cy)};
    node.status = static_cast<TerrainStatus>(status_b);
    node.reason = static_cast<ProhibitedReason>(reason_b);
    node.local_surface_index = 0;
    if (node.status == TerrainStatus::kSupported) {
      node.plane.valid = true;
      node.plane.centroid = node.representative;
      node.plane.normal = Vector3{0.0, 0.0, 1.0};
      node.plane.offset = node.representative.z;
      node.support.sample_count = 1U;
    }

    ObstacleDistanceRecord & rec = records[i];
    rec.attributes.static_state = static_cast<ObstacleState>(static_state_b);
    rec.attributes.dynamic_state = static_cast<ObstacleState>(dyn_state_b);
    rec.distance_known = (rec_flags & (1U << 0U)) != 0U;
    rec.nearest_known = (rec_flags & (1U << 1U)) != 0U;
    rec.truncated = (rec_flags & (1U << 2U)) != 0U;
    rec.clearance_guaranteed = (rec_flags & (1U << 3U)) != 0U;
    rec.adjacent_unknown = (rec_flags & (1U << 4U)) != 0U;
    rec.unknown_boundary = (rec_flags & (1U << 5U)) != 0U;
    rec.local_unknown_influence = (rec_flags & (1U << 6U)) != 0U;
    rec.distance_m = dist_m;
    rec.nearest_observed_distance_m = dist_m;
    rec.unknown_boundary_distance_m = unk_dist_m;
  }

  std::vector<TerrainConnection> conns;
  conns.resize(n_conns);
  for (std::uint32_t i = 0; i < n_conns; ++i) {
    std::uint32_t s_idx = 0U;
    std::uint32_t t_idx = 0U;
    std::uint8_t st_b = 0U;
    if (!read_pod(&s_idx) || !read_pod(&t_idx) || !read_pod(&st_b) ||
      s_idx >= n_nodes || t_idx >= n_nodes)
    {
      return false;
    }
    conns[i].source = nodes[s_idx].id;
    conns[i].target = nodes[t_idx].id;
    conns[i].status = static_cast<ConnectionStatus>(st_b);
  }

  try {
    auto terrain = std::make_shared<const TerrainSnapshot>(
      std::move(nodes), std::move(conns), std::move(meta));
    auto field = ObstacleDistanceField::CreatePrecomputed(
      terrain, ObstacleLayer(), dist_opts, std::move(records));
    if (!field || !field->ready()) {
      return false;
    }
    *out_snapshot = MapSnapshot::CreateWithPinnedField(
      std::move(terrain), nullptr, ObstacleLayer(), ObstacleLayer(),
      obs_ver, std::move(field));
    return (*out_snapshot != nullptr && (*out_snapshot)->IsReady());
  } catch (...) {
    return false;
  }
}

}  // namespace grid_global_planner
