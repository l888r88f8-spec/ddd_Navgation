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

#include "grid_global_planner/map_snapshot.h"
#include <cstdint>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#include "grid_global_planner/distance_field.h"
#include "grid_global_planner/multiresolution_map.h"

namespace grid_global_planner
{
namespace
{

// Returns the finite minimum, preferring the known value when only one exists.
double KnownMinimum(double first, double second) noexcept
{
  const bool first_known = std::isfinite(first);
  const bool second_known = std::isfinite(second);
  if (first_known && second_known) {
    return std::min(first, second);
  }
  if (first_known) {
    return first;
  }
  if (second_known) {
    return second;
  }
  return std::numeric_limits<double>::quiet_NaN();
}

// Rejects a structural snapshot contract violation with one diagnostic.
[[noreturn]] void RejectSnapshot(const std::string & detail)
{
  throw std::invalid_argument("TerrainSnapshot: " + detail);
}

}  // namespace

TerrainSnapshot::TerrainSnapshot(
  std::vector<TerrainNode> nodes,
  std::vector<TerrainConnection> connections,
  TerrainSnapshotMetadata metadata)
: TerrainSnapshot(
    std::move(nodes), std::move(connections), std::move(metadata),
    MeasurementEvidence{})
{
}

TerrainSnapshot::TerrainSnapshot(
  std::vector<TerrainNode> nodes,
  std::vector<TerrainConnection> connections,
  TerrainSnapshotMetadata metadata,
  MeasurementEvidence measurement_evidence)
: nodes_(std::move(nodes)),
  connections_(std::move(connections)),
  metadata_(std::move(metadata)),
  measurement_evidence_(std::move(measurement_evidence))
{
  if (metadata_.frame_id.empty()) {
    RejectSnapshot("frame_id is empty");
  }
  if (!IsValidResolution(metadata_.resolution)) {
    RejectSnapshot("resolution must be finite and positive");
  }
  if (!IsSafeWorldCoordinate(metadata_.origin_x) ||
    !IsSafeWorldCoordinate(metadata_.origin_y))
  {
    RejectSnapshot("origin is outside the safe world coordinate bound");
  }

  const std::size_t n_nodes = nodes_.size();
  dense_ids_ = true;
  std::int64_t min_cx = std::numeric_limits<std::int64_t>::max();
  std::int64_t max_cx = std::numeric_limits<std::int64_t>::min();
  std::int64_t min_cy = std::numeric_limits<std::int64_t>::max();
  std::int64_t max_cy = std::numeric_limits<std::int64_t>::min();
  for (std::size_t index = 0; index < n_nodes; ++index) {
    const TerrainNode & node = nodes_[index];
    if (node.id == kInvalidTerrainNodeId) {
      RejectSnapshot("node ID zero is reserved");
    }
    if (node.id != static_cast<TerrainNodeId>(index + 1U)) {
      dense_ids_ = false;
    }
    if (!IsSafeFineCell(node.cell)) {
      RejectSnapshot(
        "node " + std::to_string(node.id) +
        " has an unsafe cell index");
    }
    if (!node.representative.IsFinite()) {
      RejectSnapshot(
        "node " + std::to_string(node.id) +
        " has a non-finite representative point");
    }
    if (node.local_surface_index < 0) {
      RejectSnapshot(
        "node " + std::to_string(node.id) +
        " has a negative local surface index");
    }
    if (node.status == TerrainStatus::kSupported &&
      (!node.plane.valid || node.support.sample_count == 0))
    {
      RejectSnapshot(
        "supported node " + std::to_string(node.id) +
        " has no fitted plane/support evidence");
    }
    if (node.status == TerrainStatus::kSupported &&
      node.reason != ProhibitedReason::kNone)
    {
      RejectSnapshot(
        "supported node " + std::to_string(node.id) +
        " has a prohibited reason");
    }
    if (node.cell.x < min_cx) {min_cx = node.cell.x;}
    if (node.cell.x > max_cx) {max_cx = node.cell.x;}
    if (node.cell.y < min_cy) {min_cy = node.cell.y;}
    if (node.cell.y > max_cy) {max_cy = node.cell.y;}
  }

  if (!dense_ids_) {
    id_to_index_.reserve(n_nodes);
    for (std::size_t index = 0; index < n_nodes; ++index) {
      if (!id_to_index_.emplace(nodes_[index].id, index).second) {
        RejectSnapshot("duplicate node ID " + std::to_string(nodes_[index].id));
      }
    }
  }

  if (n_nodes > 0U) {
    const std::int64_t span_x = max_cx - min_cx + 1;
    const std::int64_t span_y = max_cy - min_cy + 1;
    constexpr std::int64_t kMaxFlatCellGrid = 2'000'000;
    if (span_x > 0 && span_y > 0 &&
      span_x <= kMaxFlatCellGrid / std::max<std::int64_t>(1, span_y))
    {
      use_cell_grid_ = true;
      cell_min_x_ = min_cx;
      cell_max_x_ = max_cx;
      cell_min_y_ = min_cy;
      cell_max_y_ = max_cy;
      cell_span_y_ = span_y;
      cell_grid_.resize(static_cast<std::size_t>(span_x * span_y));
      for (const TerrainNode & node : nodes_) {
        const std::size_t flat = static_cast<std::size_t>(
          (node.cell.x - min_cx) * span_y + (node.cell.y - min_cy));
        cell_grid_[flat].push_back(node.id);
      }
    } else {
      cell_to_nodes_.reserve(n_nodes);
      for (const TerrainNode & node : nodes_) {
        cell_to_nodes_[node.cell].push_back(node.id);
      }
    }
  }

  node_to_connections_.resize(n_nodes);
  connected_neighbors_.resize(n_nodes);
  // Pre-count degrees in one pass to avoid repeated reallocations.
  std::vector<std::uint32_t> conn_deg(n_nodes, 0U);
  std::vector<std::uint32_t> nbr_deg(n_nodes, 0U);
  for (std::size_t index = 0; index < connections_.size(); ++index) {
    const TerrainConnection & connection = connections_[index];
    if (connection.source == kInvalidTerrainNodeId ||
      connection.target == kInvalidTerrainNodeId)
    {
      RejectSnapshot("connection has an invalid endpoint ID");
    }
    if (connection.source == connection.target) {
      RejectSnapshot("connection links a node to itself");
    }
    const std::size_t src_idx = NodeIndex(connection.source);
    const std::size_t dst_idx = NodeIndex(connection.target);
    if (src_idx == kInvalidNodeIndex || dst_idx == kInvalidNodeIndex) {
      RejectSnapshot("connection references an unknown node ID");
    }
    ++conn_deg[src_idx];
    ++conn_deg[dst_idx];
    if (connection.IsConnected()) {
      ++nbr_deg[src_idx];
      ++nbr_deg[dst_idx];
    }
  }
  for (std::size_t i = 0; i < n_nodes; ++i) {
    if (conn_deg[i] > 0U) {node_to_connections_[i].reserve(conn_deg[i]);}
    if (nbr_deg[i] > 0U) {connected_neighbors_[i].reserve(nbr_deg[i]);}
  }
  for (std::size_t index = 0; index < connections_.size(); ++index) {
    const TerrainConnection & connection = connections_[index];
    const std::size_t src_idx = NodeIndex(connection.source);
    const std::size_t dst_idx = NodeIndex(connection.target);
    node_to_connections_[src_idx].push_back(index);
    node_to_connections_[dst_idx].push_back(index);
    if (connection.IsConnected()) {
      connected_neighbors_[src_idx].push_back(connection.target);
      connected_neighbors_[dst_idx].push_back(connection.source);
    }
  }
  // Sort and deduplicate once so connectivity checks see a stable, read-only
  // adjacency list even if duplicate candidate connections were supplied.
  for (std::vector<TerrainNodeId> & neighbors : connected_neighbors_) {
    if (neighbors.size() <= 1U) {continue;}
    std::sort(neighbors.begin(), neighbors.end());
    neighbors.erase(
      std::unique(neighbors.begin(), neighbors.end()),
      neighbors.end());
  }

  // Assign one stable label per connected component while the snapshot is
  // still being built. Indexed directly by dense node order (zero hash maps).
  component_label_.assign(n_nodes, kInvalidTerrainNodeId);
  std::vector<std::size_t> members;
  std::vector<std::size_t> component_stack;
  for (std::size_t start_idx = 0; start_idx < n_nodes; ++start_idx) {
    if (component_label_[start_idx] != kInvalidTerrainNodeId) {
      continue;
    }
    const TerrainNodeId start_id = nodes_[start_idx].id;
    members.clear();
    component_stack.clear();
    component_stack.push_back(start_idx);
    component_label_[start_idx] = start_id;
    TerrainNodeId label = start_id;
    while (!component_stack.empty()) {
      const std::size_t current_idx = component_stack.back();
      component_stack.pop_back();
      members.push_back(current_idx);
      const TerrainNodeId cur_id = nodes_[current_idx].id;
      if (cur_id < label) {label = cur_id;}
      for (const TerrainNodeId next_id : connected_neighbors_[current_idx]) {
        const std::size_t next_idx = NodeIndex(next_id);
        if (next_idx != kInvalidNodeIndex &&
          component_label_[next_idx] == kInvalidTerrainNodeId)
        {
          component_label_[next_idx] = start_id;
          component_stack.push_back(next_idx);
        }
      }
    }
    for (const std::size_t member_idx : members) {
      component_label_[member_idx] = label;
    }
  }

  // Validate measurement evidence after node identity/cell maps exist. When
  // empty (e.g., online mapping fast-path or compact snapshots), skip directly.
  if (!measurement_evidence_.points.empty() || !measurement_evidence_.patches.empty()) {
    std::string measurement_detail;
    if (!ValidateMeasurementEvidence(
        measurement_evidence_, nodes_,
        metadata_.origin_x, metadata_.origin_y, metadata_.resolution,
        &measurement_detail))
    {
      RejectSnapshot("invalid measurement evidence: " + measurement_detail);
    }
    measurement_hash_ = HashMeasurementEvidence(measurement_evidence_);
    patch_id_to_index_.reserve(measurement_evidence_.patches.size());
    node_to_patch_id_.reserve(measurement_evidence_.patches.size());
    cell_to_patch_ids_.reserve(measurement_evidence_.patches.size());
    for (std::size_t index = 0;
      index < measurement_evidence_.patches.size(); ++index)
    {
      const MeasurementPatch & patch = measurement_evidence_.patches[index];
      patch_id_to_index_.emplace(patch.id, index);
      cell_to_patch_ids_[patch.cell].push_back(patch.id);
      if (patch.node_id != kInvalidTerrainNodeId) {
        node_to_patch_id_.emplace(patch.node_id, patch.id);
      }
    }
    for (auto & entry : cell_to_patch_ids_) {
      std::sort(entry.second.begin(), entry.second.end());
    }
  } else {
    measurement_hash_ = 0U;
  }

  // Adjacency, component labels and all structural validation are complete.
  // Build the immutable boundary-distance cache exactly once; obstacle-only
  // snapshots share this TerrainSnapshot, so they share the cache too.
  BuildSupportBoundaryDistances();
}

const MeasurementPatch * TerrainSnapshot::FindMeasurementPatch(
  std::uint64_t id) const noexcept
{
  const auto iterator = patch_id_to_index_.find(id);
  if (iterator == patch_id_to_index_.end()) {
    return nullptr;
  }
  return &measurement_evidence_.patches[iterator->second];
}

const std::vector<std::uint64_t> *
TerrainSnapshot::FindMeasurementPatchesInCell(
  const FineCellIndex & cell) const noexcept
{
  const auto iterator = cell_to_patch_ids_.find(cell);
  if (iterator == cell_to_patch_ids_.end()) {
    return nullptr;
  }
  return &iterator->second;
}

const MeasurementPatch * TerrainSnapshot::FindMeasurementPatchForNode(
  TerrainNodeId id) const noexcept
{
  const auto iterator = node_to_patch_id_.find(id);
  if (iterator == node_to_patch_id_.end()) {
    return nullptr;
  }
  return FindMeasurementPatch(iterator->second);
}

std::size_t TerrainSnapshot::NodeIndex(TerrainNodeId id) const noexcept
{
  if (dense_ids_) {
    if (id >= 1U && id <= nodes_.size()) {
      return static_cast<std::size_t>(id - 1U);
    }
    return kInvalidNodeIndex;
  }
  const auto iterator = id_to_index_.find(id);
  if (iterator == id_to_index_.end()) {
    return kInvalidNodeIndex;
  }
  return iterator->second;
}

const TerrainNode * TerrainSnapshot::FindNode(TerrainNodeId id) const noexcept
{
  const std::size_t idx = NodeIndex(id);
  if (idx == kInvalidNodeIndex) {
    return nullptr;
  }
  return &nodes_[idx];
}

const TerrainNode * TerrainSnapshot::FindNodeForPoint(
  const Point3 & point) const noexcept
{
  if (!point.IsFinite()) {
    return nullptr;
  }
  const auto cell = FineCellOf(
    point, metadata_.origin_x, metadata_.origin_y,
    metadata_.resolution);
  if (!cell.has_value()) {
    return nullptr;
  }
  const auto * ids = FindNodesInCell(*cell);
  if (ids == nullptr || ids->size() != 1U) {
    return nullptr;
  }
  return FindNode(ids->front());
}

const std::vector<TerrainNodeId> * TerrainSnapshot::FindNodesInCell(
  const FineCellIndex & cell) const noexcept
{
  if (use_cell_grid_) {
    if (cell.x < cell_min_x_ || cell.x > cell_max_x_ ||
      cell.y < cell_min_y_ || cell.y > cell_max_y_)
    {
      return nullptr;
    }
    const std::size_t flat = static_cast<std::size_t>(
      (cell.x - cell_min_x_) * cell_span_y_ + (cell.y - cell_min_y_));
    const auto & bucket = cell_grid_[flat];
    return bucket.empty() ? nullptr : &bucket;
  }
  const auto iterator = cell_to_nodes_.find(cell);
  if (iterator == cell_to_nodes_.end()) {
    return nullptr;
  }
  return &iterator->second;
}

std::vector<TerrainNodeId> TerrainSnapshot::NodesInCell(
  const FineCellIndex & cell) const
{
  const auto * nodes = FindNodesInCell(cell);
  return nodes == nullptr ? std::vector<TerrainNodeId>{} : *nodes;
}

const std::vector<TerrainNodeId> * TerrainSnapshot::ConnectedNeighbors(
  TerrainNodeId id) const noexcept
{
  const std::size_t idx = NodeIndex(id);
  if (idx == kInvalidNodeIndex) {
    return nullptr;
  }
  return &connected_neighbors_[idx];
}

const TerrainConnection * TerrainSnapshot::FindConnection(
  TerrainNodeId first, TerrainNodeId second) const noexcept
{
  const std::size_t idx = NodeIndex(first);
  if (idx == kInvalidNodeIndex) {
    return nullptr;
  }
  for (const std::size_t index : node_to_connections_[idx]) {
    const TerrainConnection & connection = connections_[index];
    if ((connection.source == first && connection.target == second) ||
      (connection.source == second && connection.target == first))
    {
      return &connection;
    }
  }
  return nullptr;
}

ConnectionStatus TerrainSnapshot::ConnectionStatusBetween(
  TerrainNodeId first, TerrainNodeId second) const noexcept
{
  const TerrainConnection * connection = FindConnection(first, second);
  return connection == nullptr ? ConnectionStatus::kUnknown :
         connection->status;
}

bool TerrainSnapshot::IsUsable() const noexcept
{
  return !nodes_.empty() && IsValidResolution(metadata_.resolution) &&
         IsSafeWorldCoordinate(metadata_.origin_x) &&
         IsSafeWorldCoordinate(metadata_.origin_y);
}

bool TerrainSnapshot::AreConnected(
  TerrainNodeId first, TerrainNodeId second,
  std::size_t max_nodes) const noexcept
{
  // The labels are precomputed in the constructor, so this is an exact
  // component query rather than a traversal that can exhaust a budget on a
  // large but genuinely connected road. max_nodes is retained for callers that
  // pass the configured bound; zero still means "do not answer".
  if (max_nodes == 0) {
    return false;
  }
  const std::size_t first_idx = NodeIndex(first);
  if (first == second) {
    return first_idx != kInvalidNodeIndex;
  }
  const std::size_t second_idx = NodeIndex(second);
  if (first_idx == kInvalidNodeIndex || second_idx == kInvalidNodeIndex) {
    return false;
  }
  return component_label_[first_idx] == component_label_[second_idx];
}

ObstacleLayer::ObstacleLayer(
  std::unordered_map<TerrainNodeId, ObstacleAttributes> attributes,
  std::int64_t observation_stamp_ns, std::int64_t received_steady_ns,
  std::uint64_t version, bool observed)
{
  // The compatibility constructor has no terrain cell information. Store every
  // record in tile {0,0} and index each node to that tile; Find() remains an
  // O(1) node lookup and never scans the map.
  auto tile = std::make_shared<ObstacleTile>();
  tile->key = ObstacleTileKey{};
  tile->attributes = std::move(attributes);
  std::unordered_map<TerrainNodeId, ObstacleTileKey> id_tiles;
  id_tiles.reserve(tile->attributes.size());
  for (const auto & entry : tile->attributes) {
    id_tiles.emplace(entry.first, ObstacleTileKey{});
  }
  ObstacleTileMap tiles;
  tiles.emplace(tile->key, std::move(tile));
  tiles_ = ObstacleTileLayer(
    std::move(tiles), std::move(id_tiles),
    observation_stamp_ns, received_steady_ns, version,
    observed);
}

ObstacleLayer::ObstacleLayer(ObstacleTileLayer tiles)
: tiles_(std::move(tiles)) {}

const ObstacleAttributes * ObstacleLayer::Find(TerrainNodeId id) const noexcept
{
  return tiles_.Find(id);
}

// Legacy constructor. It deliberately leaves distance_field_ and the coarse
// obstacle overlay empty so callers that still build a standalone snapshot keep
// compiling; new code must use Create() to pin precomputed inputs.
MapSnapshot::MapSnapshot(
  std::shared_ptr<const TerrainSnapshot> fine_terrain,
  std::shared_ptr<const CoarseTerrainMap> coarse_terrain,
  ObstacleLayer static_obstacles, ObstacleLayer dynamic_obstacles,
  std::uint64_t obstacle_version,
  std::shared_ptr<const CoarseObstacleOverlay> coarse_obstacle_overlay)
: MapSnapshot(std::move(fine_terrain), std::move(coarse_terrain),
    std::move(static_obstacles), std::move(dynamic_obstacles),
    obstacle_version, nullptr,
    std::move(coarse_obstacle_overlay)) {}

// Shared construction path. It validates the same coarse/fine identity checks
// for every construction route and additionally validates a pinned field and
// coarse obstacle overlay when supplied.
MapSnapshot::MapSnapshot(
  std::shared_ptr<const TerrainSnapshot> fine_terrain,
  std::shared_ptr<const CoarseTerrainMap> coarse_terrain,
  ObstacleLayer static_obstacles, ObstacleLayer dynamic_obstacles,
  std::uint64_t obstacle_version,
  std::shared_ptr<const ObstacleDistanceField> pinned_distance_field,
  std::shared_ptr<const CoarseObstacleOverlay> coarse_obstacle_overlay)
: fine_terrain_(std::move(fine_terrain)),
  coarse_terrain_(std::move(coarse_terrain)),
  static_obstacles_(std::move(static_obstacles)),
  dynamic_obstacles_(std::move(dynamic_obstacles)),
  obstacle_version_(obstacle_version),
  distance_field_(std::move(pinned_distance_field)),
  coarse_obstacle_overlay_(std::move(coarse_obstacle_overlay))
{
  if (fine_terrain_ == nullptr) {
    throw std::invalid_argument("MapSnapshot: fine terrain is null");
  }
  if (coarse_terrain_ != nullptr) {
    if (coarse_terrain_->frame_id() != fine_terrain_->frame_id()) {
      throw std::invalid_argument("MapSnapshot: coarse/fine frame mismatch");
    }
    if (coarse_terrain_->origin_x() != fine_terrain_->origin_x() ||
      coarse_terrain_->origin_y() != fine_terrain_->origin_y())
    {
      throw std::invalid_argument("MapSnapshot: coarse/fine origin mismatch");
    }
    if (coarse_terrain_->fine_resolution() != fine_terrain_->resolution()) {
      throw std::invalid_argument(
              "MapSnapshot: coarse map was built from a different fine resolution");
    }
    if (coarse_terrain_->metadata().revision != fine_terrain_->revision() ||
      coarse_terrain_->metadata().fine_content_hash !=
      fine_terrain_->content_hash())
    {
      throw std::invalid_argument(
              "MapSnapshot: coarse summary does not match the fine revision");
    }
    if (coarse_terrain_->resolution_ratio() < 2) {
      throw std::invalid_argument(
              "MapSnapshot: coarse resolution must be an integer multiple greater "
              "than the fine resolution");
    }
  }
  if (distance_field_ != nullptr) {
    if (!distance_field_->ready()) {
      throw std::invalid_argument(
              "MapSnapshot: pinned distance field is not ready: " +
              distance_field_->validation_detail());
    }
    if (distance_field_->terrain().get() != fine_terrain_.get()) {
      throw std::invalid_argument(
              "MapSnapshot: pinned distance field is not bound to the fine "
              "terrain snapshot");
    }
  }
  if (coarse_obstacle_overlay_ != nullptr) {
    if (coarse_terrain_ == nullptr) {
      throw std::invalid_argument(
              "MapSnapshot: coarse obstacle overlay requires a coarse terrain map");
    }
    const CoarseObstacleOverlayMetadata & overlay_metadata =
      coarse_obstacle_overlay_->metadata();
    if (overlay_metadata.fine_revision != fine_terrain_->revision() ||
      overlay_metadata.fine_content_hash != fine_terrain_->content_hash())
    {
      throw std::invalid_argument(
              "MapSnapshot: coarse obstacle overlay does not match the fine "
              "revision");
    }
    if (overlay_metadata.coarse_revision != coarse_terrain_->revision() ||
      overlay_metadata.coarse_content_hash != coarse_terrain_->content_hash())
    {
      throw std::invalid_argument(
              "MapSnapshot: coarse obstacle overlay does not match the coarse "
              "revision");
    }
    if (overlay_metadata.obstacle_layer_version != obstacle_version_) {
      throw std::invalid_argument(
              "MapSnapshot: coarse obstacle overlay was built for a different "
              "obstacle layer version");
    }
  }
}

// Builds the field once from the supplied immutable inputs and pins it to the
// returned snapshot. Failure is reported as std::invalid_argument so a
// partially ready snapshot is never published.
std::shared_ptr<const MapSnapshot> MapSnapshot::Create(
  std::shared_ptr<const TerrainSnapshot> fine,
  std::shared_ptr<const CoarseTerrainMap> coarse,
  ObstacleLayer static_obstacles, ObstacleLayer dynamic_obstacles,
  std::uint64_t obstacle_version,
  ObstacleDistanceOptions distance_options,
  std::shared_ptr<const CoarseObstacleOverlay> coarse_obstacle_overlay)
{
  if (fine == nullptr) {
    throw std::invalid_argument("MapSnapshot::Create: fine terrain is null");
  }
  std::shared_ptr<const ObstacleDistanceField> field =
    std::make_shared<ObstacleDistanceField>(
    fine, static_obstacles, dynamic_obstacles, distance_options);
  if (!field->ready()) {
    throw std::invalid_argument(
            "MapSnapshot::Create: distance field is not ready: " +
            field->validation_detail());
  }
  if (field->terrain().get() != fine.get()) {
    throw std::invalid_argument(
            "MapSnapshot::Create: distance field is not bound to the pinned fine "
            "terrain snapshot");
  }
  return std::shared_ptr<const MapSnapshot>(
    new MapSnapshot(
      std::move(fine), std::move(coarse), std::move(static_obstacles),
      std::move(dynamic_obstacles), obstacle_version, std::move(field),
      std::move(coarse_obstacle_overlay)));
}

// Pins an already-built field. The shared constructor below validates readiness
// and pointer identity, so a stale or mismatched field or overlay can never be
// published.
std::shared_ptr<const MapSnapshot> MapSnapshot::CreateWithPinnedField(
  std::shared_ptr<const TerrainSnapshot> fine,
  std::shared_ptr<const CoarseTerrainMap> coarse,
  ObstacleLayer static_obstacles, ObstacleLayer dynamic_obstacles,
  std::uint64_t obstacle_version,
  std::shared_ptr<const ObstacleDistanceField> field,
  std::shared_ptr<const CoarseObstacleOverlay> coarse_obstacle_overlay)
{
  if (fine == nullptr) {
    throw std::invalid_argument(
            "MapSnapshot::CreateWithPinnedField: fine terrain is null");
  }
  if (field == nullptr) {
    throw std::invalid_argument(
            "MapSnapshot::CreateWithPinnedField: distance field is null");
  }
  return std::shared_ptr<const MapSnapshot>(
    new MapSnapshot(
      std::move(fine), std::move(coarse), std::move(static_obstacles),
      std::move(dynamic_obstacles), obstacle_version, std::move(field),
      std::move(coarse_obstacle_overlay)));
}

ObstacleAttributes MapSnapshot::MergedObstacle(TerrainNodeId id) const
{
  ObstacleAttributes merged;
  const ObstacleAttributes * static_attributes = static_obstacles_.Find(id);
  const ObstacleAttributes * dynamic_attributes = dynamic_obstacles_.Find(id);
  if (static_attributes == nullptr && dynamic_attributes == nullptr) {
    return merged;
  }
  if (static_attributes != nullptr) {
    merged.static_state = static_attributes->static_state;
    merged.static_distance_m = static_attributes->static_distance_m;
    merged.clearance_above_m = static_attributes->clearance_above_m;
    merged.clearance_known = static_attributes->clearance_known;
    merged.occupied_vertical_extent_known =
      static_attributes->occupied_vertical_extent_known;
    merged.occupied_min_z = static_attributes->occupied_min_z;
    merged.occupied_max_z = static_attributes->occupied_max_z;
    merged.observed_vertical_extent_known =
      static_attributes->observed_vertical_extent_known;
    merged.observed_min_z = static_attributes->observed_min_z;
    merged.observed_max_z = static_attributes->observed_max_z;
    merged.observation_stamp_ns = static_attributes->observation_stamp_ns;
    merged.received_steady_ns = static_attributes->received_steady_ns;
  }
  if (dynamic_attributes != nullptr) {
    merged.dynamic_state = dynamic_attributes->dynamic_state;
    merged.dynamic_distance_m = dynamic_attributes->dynamic_distance_m;
    if (dynamic_attributes->clearance_known) {
      merged.clearance_above_m =
        KnownMinimum(
        merged.clearance_above_m,
        dynamic_attributes->clearance_above_m);
      merged.clearance_known = true;
    }
    // A union of occupied slabs is conservative: a body test must consider
    // every vertical interval that either layer observed.
    if (dynamic_attributes->occupied_vertical_extent_known) {
      if (merged.occupied_vertical_extent_known) {
        merged.occupied_min_z = std::min(
          merged.occupied_min_z, dynamic_attributes->occupied_min_z);
        merged.occupied_max_z = std::max(
          merged.occupied_max_z, dynamic_attributes->occupied_max_z);
      } else {
        merged.occupied_vertical_extent_known = true;
        merged.occupied_min_z = dynamic_attributes->occupied_min_z;
        merged.occupied_max_z = dynamic_attributes->occupied_max_z;
      }
    }
    // Observed free extents intersect: merging two layers can only reduce the
    // vertical range that both explicitly observed as clear.
    if (dynamic_attributes->observed_vertical_extent_known) {
      if (merged.observed_vertical_extent_known) {
        const double intersection_min = std::max(
          merged.observed_min_z, dynamic_attributes->observed_min_z);
        const double intersection_max = std::min(
          merged.observed_max_z, dynamic_attributes->observed_max_z);
        if (intersection_min <= intersection_max) {
          merged.observed_min_z = intersection_min;
          merged.observed_max_z = intersection_max;
        } else {
          merged.observed_vertical_extent_known = false;
          merged.observed_min_z = std::numeric_limits<double>::quiet_NaN();
          merged.observed_max_z = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        merged.observed_vertical_extent_known = true;
        merged.observed_min_z = dynamic_attributes->observed_min_z;
        merged.observed_max_z = dynamic_attributes->observed_max_z;
      }
    }
    merged.observation_stamp_ns =
      std::max(
      merged.observation_stamp_ns,
      dynamic_attributes->observation_stamp_ns);
    merged.received_steady_ns =
      std::max(
      merged.received_steady_ns,
      dynamic_attributes->received_steady_ns);
  }
  return merged;
}

bool MapSnapshot::IsReady() const noexcept
{
  return fine_terrain_ != nullptr && fine_terrain_->IsUsable();
}

bool MapSnapshot::CoarseMatchesFine() const noexcept
{
  if (fine_terrain_ == nullptr || coarse_terrain_ == nullptr) {
    return false;
  }
  return coarse_terrain_->frame_id() == fine_terrain_->frame_id() &&
         coarse_terrain_->origin_x() == fine_terrain_->origin_x() &&
         coarse_terrain_->origin_y() == fine_terrain_->origin_y() &&
         coarse_terrain_->fine_resolution() == fine_terrain_->resolution() &&
         coarse_terrain_->metadata().revision == fine_terrain_->revision() &&
         coarse_terrain_->metadata().fine_content_hash ==
         fine_terrain_->content_hash();
}

bool MapSnapshot::HasReadyDistanceField() const noexcept
{
  return distance_field_ != nullptr && distance_field_->ready() &&
         fine_terrain_ != nullptr &&
         distance_field_->terrain().get() == fine_terrain_.get();
}

CorridorView::CorridorView(
  std::shared_ptr<const TerrainSnapshot> fine_terrain,
  std::shared_ptr<const CoarseTerrainMap> coarse_terrain,
  std::vector<FineCellIndex> cells)
: fine_terrain_(std::move(fine_terrain)),
  coarse_terrain_(std::move(coarse_terrain)),
  cells_(std::move(cells))
{
  if (fine_terrain_ == nullptr) {
    throw std::invalid_argument("CorridorView: fine terrain is null");
  }
  if (coarse_terrain_ != nullptr &&
    coarse_terrain_->metadata().revision != fine_terrain_->revision())
  {
    throw std::invalid_argument(
            "CorridorView: coarse/fine revisions do not match");
  }
  cell_index_.reserve(cells_.size());
  for (std::size_t index = 0; index < cells_.size(); ++index) {
    if (!IsSafeFineCell(cells_[index])) {
      throw std::invalid_argument("CorridorView: unsafe fine cell index");
    }
    cell_index_.emplace(cells_[index], index);
  }
}

bool CorridorView::ContainsFineCell(const FineCellIndex & cell) const noexcept
{
  return cell_index_.find(cell) != cell_index_.end();
}

std::vector<TerrainNodeId> CorridorView::FineNodesInCell(
  const FineCellIndex & cell) const
{
  if (fine_terrain_ == nullptr || !ContainsFineCell(cell)) {
    return {};
  }
  return fine_terrain_->NodesInCell(cell);
}

}  // namespace grid_global_planner
