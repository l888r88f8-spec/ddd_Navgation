#!/usr/bin/env python3
"""
M03 Heterogeneous Dual-Robot Frontier Allocator & Frozen-Map Exporter (coop_frontier_coordinator).

Core responsibilities (Roadmap Section 3.1 M03):
  1) Aggregate vehicle-specific reachable frontier candidates from
     /{robot}/multilayer_explorer/frontier_candidates (each already filtered by that
     robot's chassis footprint, clearance, slope limit, and local failure blacklist).
  2) Deduplicate overlapping frontiers across vehicles into a unified frontier pool,
     preserving per-vehicle reachability (exclusive frontiers for narrow C-zone vs steep D-ramp).
  3) Jointly assign frontiers maximizing information gain minus graph path length,
     heterogeneous kinematic turning/reorientation cost, and inter-robot overlap penalty,
     with an exclusive-reachability priority bonus and assignment hysteresis.
  4) Track live 2D explored coverage area & duplicate-coverage ratio.
  5) Provide /coop_explore/freeze_map (Trigger) to atomically export GlobalMap.pcd,
     GroundMap.pcd, GridMap.bin, GridMapMesh.wcb1, and frozen_map_manifest.yaml with SHA-256 hashes.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import rclpy
from geometry_msgs.msg import Point, PoseStamped
from interface.srv import SaveMapOptions
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(repo: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


@dataclass
class CandidateOption:
    robot: str
    cluster_id: int
    gain: float
    graph_dist: float
    score: float
    centroid: Tuple[float, float, float]
    goal: Tuple[float, float, float, float]  # x, y, z, yaw


@dataclass
class UnifiedFrontier:
    uid: int
    centroid: Tuple[float, float, float]
    max_gain: float
    options: Dict[str, CandidateOption] = field(default_factory=dict)
    verified_exclusive: bool = False

    @property
    def is_exclusive(self) -> bool:
        return len(self.options) == 1 and self.verified_exclusive


class CoopFrontierCoordinator(Node):
    def __init__(self) -> None:
        super().__init__("coop_frontier_coordinator")

        self.robots: List[str] = list(
            self.declare_parameter("robots", ["diff_drive", "ackermann"]).value
        )
        self.global_frame: str = str(self.declare_parameter("global_frame", "map").value)
        self.rate_hz: float = max(0.2, float(self.declare_parameter("rate_hz", 1.5).value))
        self.dedup_radius_m: float = float(self.declare_parameter("dedup_radius_m", 2.4).value)
        self.dedup_dz_m: float = float(self.declare_parameter("dedup_dz_m", 0.60).value)
        self.same_layer_dz_m: float = float(self.declare_parameter("same_layer_dz_m", 0.80).value)
        self.exclusive_verify_radius_m: float = float(
            self.declare_parameter("exclusive_verify_radius_m", 4.5).value
        )
        self.min_separation_m: float = float(self.declare_parameter("min_separation_m", 9.0).value)
        self.enable_goal_locking: bool = bool(
            self.declare_parameter("enable_goal_locking", True).value
        )
        self.goal_lock_radius_m: float = float(
            self.declare_parameter("goal_lock_radius_m", 3.5).value
        )
        self.lock_conflict_separation_m: float = float(
            self.declare_parameter("lock_conflict_separation_m", 6.0).value
        )
        self.sensor_discount_radius_m: float = float(
            self.declare_parameter("sensor_discount_radius_m", 9.0).value
        )
        self.voronoi_margin_m: float = float(self.declare_parameter("voronoi_margin_m", 2.0).value)
        self.w_voronoi: float = float(self.declare_parameter("w_voronoi", 0.30).value)
        self.w_peer_prox: float = float(self.declare_parameter("w_peer_prox", 3.0).value)
        self.pool_cell_xy_m: float = max(1.0, float(self.declare_parameter("pool_cell_xy_m", 6.0).value))
        self.pool_cell_z_m: float = max(0.5, float(self.declare_parameter("pool_cell_z_m", 1.5).value))
        self.max_candidate_pool: int = max(8, int(self.declare_parameter("max_candidate_pool", 24).value))
        self.w_gain: float = float(self.declare_parameter("w_gain", 2.2).value)
        self.w_dist: float = float(self.declare_parameter("w_dist", 0.22).value)
        self.w_turn_diff: float = float(self.declare_parameter("w_turn_diff", 0.25).value)
        self.w_turn_ack: float = float(self.declare_parameter("w_turn_ack", 1.00).value)
        self.ack_reorient_penalty: float = float(
            self.declare_parameter("ack_reorient_penalty", 1.00).value
        )
        self.w_exclusive: float = float(self.declare_parameter("w_exclusive", 3.50).value)
        self.w_overlap: float = float(self.declare_parameter("w_overlap", 10.0).value)
        self.sep_sigma_m: float = max(1.0, float(self.declare_parameter("sep_sigma_m", 10.0).value))
        self.hysteresis_bonus: float = float(self.declare_parameter("hysteresis_bonus", 2.50).value)
        self.finish_empty_cycles: int = int(self.declare_parameter("finish_empty_cycles", 8).value)
        self.coverage_radius_m: float = float(self.declare_parameter("coverage_radius_m", 5.0).value)
        self.coverage_cell_m: float = float(self.declare_parameter("coverage_cell_m", 0.50).value)
        self.frozen_export_dir: str = str(self.declare_parameter("frozen_export_dir", "").value)
        self.auto_freeze_on_finish: bool = bool(
            self.declare_parameter("auto_freeze_on_finish", False).value
        )
        self.grid_export_robot: str = str(
            self.declare_parameter("grid_export_robot", "ackermann").value
        )

        # Latest candidate payload per robot
        self.latest_candidates: Dict[str, Dict[str, Any]] = {}
        self.latest_candidate_wall: Dict[str, float] = {}
        self.last_assigned_goal: Dict[str, Optional[Tuple[float, float, float]]] = {
            r: None for r in self.robots
        }
        self.ever_assigned: bool = False
        self.empty_cycles: int = 0
        self.finished: bool = False
        self.latest_merger_status: Dict[str, Any] = {}

        # Per-robot 2D coverage cell sets for online coverage & duplicate-coverage ratio
        self.visited_cells: Dict[str, Set[Tuple[int, int]]] = {r: set() for r in self.robots}

        latched_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.assign_pubs: Dict[str, Any] = {}
        self.grid_export_pubs: Dict[str, Any] = {}
        self._subs: List[Any] = []
        for r in self.robots:
            self._subs.append(
                self.create_subscription(
                    String,
                    f"/{r}/multilayer_explorer/frontier_candidates",
                    lambda msg, name=r: self._on_candidates(name, msg),
                    10,
                )
            )
            self.assign_pubs[r] = self.create_publisher(
                PoseStamped, f"/{r}/coop/assigned_frontier", 10
            )
            self.grid_export_pubs[r] = self.create_publisher(
                String, f"/{r}/grid_global_planner/export_grid_map", 10
            )

        self._subs.append(
            self.create_subscription(
                String, "/coop_map/status", self._on_merger_status, latched_qos
            )
        )

        self.cb_group = ReentrantCallbackGroup()
        self.save_maps_cli = self.create_client(
            SaveMapOptions, "/coop_map/save_maps", callback_group=self.cb_group
        )
        self.status_pub = self.create_publisher(String, "/coop_explore/status", latched_qos)
        self.markers_pub = self.create_publisher(MarkerArray, "/coop_explore/markers", 10)
        self.freeze_srv = self.create_service(
            Trigger, "/coop_explore/freeze_map", self._on_freeze_map, callback_group=self.cb_group
        )

        self.timer = self.create_timer(
            1.0 / self.rate_hz, self._on_tick, callback_group=self.cb_group
        )
        self.get_logger().info(
            f"coop_frontier_coordinator started for robots={self.robots}, frame={self.global_frame}"
        )

    def _on_merger_status(self, msg: String) -> None:
        try:
            self.latest_merger_status = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def _on_candidates(self, robot: str, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        self.latest_candidates[robot] = data
        self.latest_candidate_wall[robot] = time.monotonic()

        # Update 2D explored coverage footprint around robot pose
        rpose = data.get("robot_pose")
        if isinstance(rpose, list) and len(rpose) >= 2:
            rx, ry = float(rpose[0]), float(rpose[1])
            cell = self.coverage_cell_m
            rad = self.coverage_radius_m
            r_cells = int(math.ceil(rad / cell))
            cx0 = int(math.floor(rx / cell))
            cy0 = int(math.floor(ry / cell))
            r2 = rad * rad
            vis = self.visited_cells[robot]
            for dx in range(-r_cells, r_cells + 1):
                for dy in range(-r_cells, r_cells + 1):
                    if (dx * cell) ** 2 + (dy * cell) ** 2 <= r2:
                        vis.add((cx0 + dx, cy0 + dy))

    def _deduplicate_frontiers(self, now_wall: float) -> List[UnifiedFrontier]:
        unified: List[UnifiedFrontier] = []
        active_robots: Set[str] = set()
        per_robot_opts: Dict[str, List[CandidateOption]] = {}

        for r in self.robots:
            if r not in self.latest_candidates:
                continue
            if (now_wall - self.latest_candidate_wall.get(r, 0.0)) > 6.0:
                continue
            payload = self.latest_candidates[r]
            if not payload.get("localized", False):
                continue
            active_robots.add(r)
            opts: List[CandidateOption] = []
            for c in payload.get("clusters", []):
                cent = c.get("centroid", [0.0, 0.0, 0.0])
                goal = c.get("goal", [0.0, 0.0, 0.0, 0.0])
                opt = CandidateOption(
                    robot=r,
                    cluster_id=int(c.get("id", 0)),
                    gain=float(c.get("gain", 1.0)),
                    graph_dist=float(c.get("graph_dist", 0.0)),
                    score=float(c.get("score", 0.0)),
                    centroid=(float(cent[0]), float(cent[1]), float(cent[2])),
                    goal=(float(goal[0]), float(goal[1]), float(goal[2]), float(goal[3])),
                )
                opts.append(opt)
                # Merge with existing unified frontier if within dedup_radius_m on same layer
                matched: Optional[UnifiedFrontier] = None
                best_d = self.dedup_radius_m
                for uf in unified:
                    if r in uf.options:
                        continue
                    dxy = math.hypot(opt.centroid[0] - uf.centroid[0], opt.centroid[1] - uf.centroid[1])
                    dz = abs(opt.centroid[2] - uf.centroid[2])
                    if dxy <= best_d and dz <= self.dedup_dz_m:
                        best_d = dxy
                        matched = uf
                if matched is not None:
                    matched.options[r] = opt
                    matched.max_gain = max(matched.max_gain, opt.gain)
                    # Update average centroid
                    n = len(matched.options)
                    mx = sum(o.centroid[0] for o in matched.options.values()) / n
                    my = sum(o.centroid[1] for o in matched.options.values()) / n
                    mz = sum(o.centroid[2] for o in matched.options.values()) / n
                    matched.centroid = (mx, my, mz)
                else:
                    unified.append(
                        UnifiedFrontier(
                            uid=len(unified),
                            centroid=opt.centroid,
                            max_gain=opt.gain,
                            options={r: opt},
                        )
                    )
            per_robot_opts[r] = opts

        # Two-stage exclusive verification: only mark a frontier as genuinely exclusive
        # (e.g. steep ramp or narrow passage) when at least one peer is active & localized
        # AND that peer has no reachable frontier on the same layer within exclusive_verify_radius_m.
        if len(active_robots) >= 2:
            for uf in unified:
                if len(uf.options) != 1:
                    uf.verified_exclusive = False
                    continue
                owner = next(iter(uf.options))
                peer_has_nearby = False
                for peer in active_robots:
                    if peer == owner:
                        continue
                    for p_opt in per_robot_opts.get(peer, ()):
                        if abs(p_opt.centroid[2] - uf.centroid[2]) > self.same_layer_dz_m:
                            continue
                        d_cent = math.hypot(
                            p_opt.centroid[0] - uf.centroid[0],
                            p_opt.centroid[1] - uf.centroid[1],
                        )
                        d_goal = math.hypot(
                            p_opt.goal[0] - uf.options[owner].goal[0],
                            p_opt.goal[1] - uf.options[owner].goal[1],
                        )
                        if min(d_cent, d_goal) <= self.exclusive_verify_radius_m:
                            peer_has_nearby = True
                            break
                    if peer_has_nearby:
                        break
                uf.verified_exclusive = not peer_has_nearby
        return unified

    def _is_committed_goal(self, robot: str, opt: CandidateOption) -> bool:
        payload = self.latest_candidates.get(robot, {})
        if payload.get("has_active_goal", False):
            ag = payload.get("active_goal")
            if isinstance(ag, list) and len(ag) >= 3:
                if (
                    math.hypot(opt.goal[0] - float(ag[0]), opt.goal[1] - float(ag[1])) <= 2.5
                    and abs(opt.goal[2] - float(ag[2])) <= self.same_layer_dz_m
                ):
                    return True
        prev = self.last_assigned_goal.get(robot)
        if prev is not None:
            if (
                math.hypot(opt.goal[0] - prev[0], opt.goal[1] - prev[1]) <= 2.5
                and abs(opt.goal[2] - prev[2]) <= self.same_layer_dz_m
            ):
                return True
        return False

    def _single_utility(self, robot: str, uf: UnifiedFrontier) -> float:
        opt = uf.options[robot]
        rpose = self.latest_candidates[robot].get("robot_pose", [0.0, 0.0, 0.0, 0.0])
        rx, ry, _, ryaw = float(rpose[0]), float(rpose[1]), float(rpose[2]), float(rpose[3])

        heading_to_goal = math.atan2(opt.goal[1] - ry, opt.goal[0] - rx)
        dtheta = abs(wrap_angle(heading_to_goal - ryaw))
        if robot == "ackermann":
            turn_cost = self.w_turn_ack * dtheta
            if dtheta > math.radians(110.0):
                turn_cost += self.ack_reorient_penalty
        else:
            turn_cost = self.w_turn_diff * dtheta

        # Sensor-coverage gain discount & proximity penalty near an active peer on the same layer
        # (skip for genuinely exclusive heterogeneous frontiers such as steep ramps).
        eff_gain = max(0.0, opt.gain)
        peer_prox_pen = 0.0
        if not uf.is_exclusive and self.sensor_discount_radius_m > 0.5:
            for peer in self.robots:
                if peer == robot or peer not in self.latest_candidates:
                    continue
                ppose = self.latest_candidates[peer].get("robot_pose")
                if not isinstance(ppose, list) or len(ppose) < 3:
                    continue
                if abs(opt.goal[2] - float(ppose[2])) > self.same_layer_dz_m:
                    continue
                d_peer = math.hypot(opt.goal[0] - float(ppose[0]), opt.goal[1] - float(ppose[1]))
                if d_peer < self.sensor_discount_radius_m:
                    overlap_frac = 1.0 - (d_peer / self.sensor_discount_radius_m)
                    eff_gain *= max(0.15, 1.0 - 0.85 * overlap_frac)
                    peer_prox_pen += self.w_peer_prox * overlap_frac

        # Graph-distance Voronoi preference for shared frontiers: discourage stealing territory
        # that is significantly closer (in navigable graph distance) to the peer robot.
        voronoi_pen = 0.0
        if len(uf.options) >= 2 and self.w_voronoi > 0.0:
            peer_dists = [o.graph_dist for r_name, o in uf.options.items() if r_name != robot]
            if peer_dists:
                dist_disadvantage = opt.graph_dist - min(peer_dists)
                if dist_disadvantage > self.voronoi_margin_m:
                    voronoi_pen = self.w_voronoi * min(
                        dist_disadvantage - self.voronoi_margin_m, 15.0
                    )

        util = (
            self.w_gain * math.log1p(eff_gain)
            - self.w_dist * opt.graph_dist
            - turn_cost
            - peer_prox_pen
            - voronoi_pen
            + (self.w_exclusive if uf.is_exclusive else 0.0)
        )

        if self._is_committed_goal(robot, opt):
            util += self.hysteresis_bonus
        return util

    def _select_candidate_pool(
        self,
        robot: str,
        cands: List[UnifiedFrontier],
        utilities: Dict[int, float],
    ) -> List[UnifiedFrontier]:
        if len(cands) <= self.max_candidate_pool:
            return sorted(cands, key=lambda u: utilities[u.uid], reverse=True)

        selected: Dict[int, UnifiedFrontier] = {}

        # 1) Always retain committed active goal and verified exclusive heterogeneous frontiers.
        for uf in cands:
            if uf.is_exclusive or self._is_committed_goal(robot, uf.options[robot]):
                selected[uf.uid] = uf

        # 2) Retain spatial representatives across coarse 3D regions so distant large unexplored
        #    zones are never crowded out by many tiny local frontiers.
        buckets: Dict[Tuple[int, int, int], UnifiedFrontier] = {}
        for uf in cands:
            cx, cy, cz = uf.centroid
            key = (
                int(math.floor(cx / self.pool_cell_xy_m)),
                int(math.floor(cy / self.pool_cell_xy_m)),
                int(math.floor(cz / self.pool_cell_z_m)),
            )
            cur = buckets.get(key)
            if cur is None or (uf.max_gain, utilities[uf.uid]) > (cur.max_gain, utilities[cur.uid]):
                buckets[key] = uf

        spatial_reps = sorted(
            buckets.values(),
            key=lambda u: (u.max_gain, utilities[u.uid]),
            reverse=True,
        )
        spatial_budget = max(8, (self.max_candidate_pool * 2) // 3)
        for uf in spatial_reps:
            if len(selected) >= spatial_budget:
                break
            selected[uf.uid] = uf

        # 3) Fill remaining slots by highest single-robot utility.
        for uf in sorted(cands, key=lambda u: utilities[u.uid], reverse=True):
            if len(selected) >= self.max_candidate_pool:
                break
            selected[uf.uid] = uf

        return sorted(selected.values(), key=lambda u: utilities[u.uid], reverse=True)

    def _pair_separation(
        self, r0: str, f0: UnifiedFrontier, r1: str, f1: UnifiedFrontier
    ) -> Tuple[bool, float]:
        g0 = f0.options[r0].goal
        g1 = f1.options[r1].goal
        dz = min(abs(g0[2] - g1[2]), abs(f0.centroid[2] - f1.centroid[2]))
        same_layer = dz <= self.same_layer_dz_m
        d_goal = math.hypot(g0[0] - g1[0], g0[1] - g1[1])
        d_cent = math.hypot(f0.centroid[0] - f1.centroid[0], f0.centroid[1] - f1.centroid[1])
        return same_layer, min(d_goal, d_cent)

    def _find_locked_frontier(
        self, robot: str, cands: List[UnifiedFrontier]
    ) -> Optional[UnifiedFrontier]:
        if not self.enable_goal_locking or not cands:
            return None
        payload = self.latest_candidates.get(robot, {})
        if not payload.get("has_active_goal", False):
            return None
        ag = payload.get("active_goal")
        if not isinstance(ag, list) or len(ag) < 3:
            return None
        ax, ay, az = float(ag[0]), float(ag[1]), float(ag[2])
        best_uf: Optional[UnifiedFrontier] = None
        best_d = self.goal_lock_radius_m
        for uf in cands:
            opt = uf.options[robot]
            dz = min(abs(opt.goal[2] - az), abs(uf.centroid[2] - az))
            if dz > self.same_layer_dz_m:
                continue
            d_goal = math.hypot(opt.goal[0] - ax, opt.goal[1] - ay)
            d_cent = math.hypot(uf.centroid[0] - ax, uf.centroid[1] - ay)
            d = min(d_goal, d_cent)
            if d <= best_d:
                best_d = d
                best_uf = uf
        return best_uf

    def _solve_joint_assignment(
        self, unified: List[UnifiedFrontier]
    ) -> Tuple[Dict[str, Optional[UnifiedFrontier]], Set[str]]:
        locked_robots: Set[str] = set()
        if not unified:
            return {r: None for r in self.robots}, locked_robots

        if len(self.robots) == 1:
            r0 = self.robots[0]
            cands = [uf for uf in unified if r0 in uf.options]
            locked0 = self._find_locked_frontier(r0, cands)
            if locked0 is not None:
                locked_robots.add(r0)
                return {r0: locked0}, locked_robots
            best = max(cands, key=lambda u: self._single_utility(r0, u)) if cands else None
            return {r0: best}, locked_robots

        r0, r1 = self.robots[0], self.robots[1]
        c0_all = [uf for uf in unified if r0 in uf.options]
        c1_all = [uf for uf in unified if r1 in uf.options]

        u0 = {uf.uid: self._single_utility(r0, uf) for uf in c0_all}
        u1 = {uf.uid: self._single_utility(r1, uf) for uf in c1_all}
        c0 = self._select_candidate_pool(r0, c0_all, u0)
        c1 = self._select_candidate_pool(r1, c1_all, u1)

        if not c0 and not c1:
            return {r0: None, r1: None}, locked_robots
        if not c0:
            l1 = self._find_locked_frontier(r1, c1_all)
            if l1 is not None:
                locked_robots.add(r1)
                return {r0: None, r1: l1}, locked_robots
            return {r0: None, r1: c1[0]}, locked_robots
        if not c1:
            l0 = self._find_locked_frontier(r0, c0_all)
            if l0 is not None:
                locked_robots.add(r0)
                return {r0: l0, r1: None}, locked_robots
            return {r0: c0[0], r1: None}, locked_robots

        # Event-driven goal locking: keep a robot locked to its active frontier as long as
        # unexplored frontier cells remain within goal_lock_radius_m, preventing mid-transit
        # direction ping-pong. Only unlock if the frontier is swept clear, reached, stalled,
        # or both robots' locked goals conflict in the same small area.
        lock0 = self._find_locked_frontier(r0, c0_all)
        lock1 = self._find_locked_frontier(r1, c1_all)
        if lock0 is not None and lock1 is not None:
            same_layer, d_xy = self._pair_separation(r0, lock0, r1, lock1)
            if lock0.uid == lock1.uid or (same_layer and d_xy < self.lock_conflict_separation_m):
                # Conflict in same area: keep the closer robot locked, unlock the peer to re-route.
                if lock0.options[r0].graph_dist <= lock1.options[r1].graph_dist:
                    lock1 = None
                else:
                    lock0 = None
            else:
                locked_robots.update((r0, r1))
                return {r0: lock0, r1: lock1}, locked_robots

        inv_2s2 = 1.0 / (2.0 * self.sep_sigma_m * self.sep_sigma_m)

        # If exactly one robot is locked, optimize the free robot against the locked target
        # (requiring hard same-layer separation >= min_separation_m; otherwise free robot yields).
        if lock0 is not None or lock1 is not None:
            r_lock, f_lock = (r0, lock0) if lock0 is not None else (r1, lock1)
            r_free = r1 if lock0 is not None else r0
            c_free = c1 if lock0 is not None else c0
            u_free = u1 if lock0 is not None else u0
            locked_robots.add(r_lock)

            best_free: Optional[UnifiedFrontier] = None
            best_free_val = -1e18
            for f_cand in c_free:
                if f_cand.uid == f_lock.uid:
                    continue
                same_layer, d_xy = self._pair_separation(r_lock, f_lock, r_free, f_cand)
                if same_layer and d_xy < self.min_separation_m:
                    continue
                overlap_pen = (
                    self.w_overlap * math.exp(-(d_xy * d_xy) * inv_2s2) if same_layer else 0.0
                )
                val = u_free[f_cand.uid] - overlap_pen
                if val > best_free_val:
                    best_free_val = val
                    best_free = f_cand
            return {r_lock: f_lock, r_free: best_free}, locked_robots

        # Two-stage joint optimization (both robots unlocked):
        #   Stage 1 (preferred): enforce hard same-layer spatial separation >= min_separation_m
        #     (different layers, e.g. ramp top vs ground floor, are naturally separated).
        #   Stage 2 (endgame yield): if no pair satisfies min_separation_m (only one small
        #     corner/narrow corridor remains), assign only the higher-utility robot to finish it
        #     and let the peer yield (None -> __IDLE__) instead of deadlocking head-on.
        best_sep_val = -1e18
        best_sep_pair: Tuple[Optional[UnifiedFrontier], Optional[UnifiedFrontier]] = (None, None)

        for f0 in c0:
            for f1 in c1:
                if f0.uid == f1.uid:
                    continue
                same_layer, d_xy = self._pair_separation(r0, f0, r1, f1)
                if same_layer and d_xy < self.min_separation_m:
                    continue
                overlap_pen = (
                    self.w_overlap * math.exp(-(d_xy * d_xy) * inv_2s2) if same_layer else 0.0
                )
                val = u0[f0.uid] + u1[f1.uid] - overlap_pen
                if val > best_sep_val:
                    best_sep_val = val
                    best_sep_pair = (f0, f1)

        if best_sep_pair != (None, None):
            return {r0: best_sep_pair[0], r1: best_sep_pair[1]}, locked_robots

        # Endgame single-robot finish: pick the single best robot-frontier assignment so the
        # other robot yields cleanly instead of crowding into the same narrow corridor.
        best_f0 = c0[0]
        best_f1 = c1[0]
        if u0[best_f0.uid] >= u1[best_f1.uid]:
            return {r0: best_f0, r1: None}, locked_robots
        return {r0: None, r1: best_f1}, locked_robots

    def _coverage_stats(self) -> Dict[str, float]:
        cell_area = self.coverage_cell_m * self.coverage_cell_m
        union: Set[Tuple[int, int]] = set()
        per_robot = {}
        for r in self.robots:
            per_robot[r] = round(len(self.visited_cells[r]) * cell_area, 2)
            union |= self.visited_cells[r]
        overlap = set()
        if len(self.robots) >= 2:
            overlap = self.visited_cells[self.robots[0]] & self.visited_cells[self.robots[1]]
        total_area = len(union) * cell_area
        overlap_area = len(overlap) * cell_area
        dup_ratio = (overlap_area / total_area) if total_area > 1e-6 else 0.0
        return {
            "total_m2": round(total_area, 2),
            "overlap_m2": round(overlap_area, 2),
            "duplicate_ratio": round(dup_ratio, 4),
            "per_robot_m2": per_robot,
        }

    def _publish_assignment(self, robot: str, uf: UnifiedFrontier) -> None:
        opt = uf.options[robot]
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.global_frame
        msg.pose.position.x = opt.goal[0]
        msg.pose.position.y = opt.goal[1]
        msg.pose.position.z = opt.goal[2]
        msg.pose.orientation.z = math.sin(0.5 * opt.goal[3])
        msg.pose.orientation.w = math.cos(0.5 * opt.goal[3])
        self.assign_pubs[robot].publish(msg)
        self.last_assigned_goal[robot] = (opt.goal[0], opt.goal[1], opt.goal[2])
        self.ever_assigned = True

    def _publish_idle(self, robot: str) -> None:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "__IDLE__"
        self.assign_pubs[robot].publish(msg)
        self.last_assigned_goal[robot] = None

    def _publish_finish(self) -> None:
        stamp = self.get_clock().now().to_msg()
        for r in self.robots:
            msg = PoseStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = "__FINISH__"
            self.assign_pubs[r].publish(msg)

    def _publish_markers(
        self, unified: List[UnifiedFrontier], assignments: Dict[str, Optional[UnifiedFrontier]]
    ) -> None:
        if self.markers_pub.get_subscription_count() == 0:
            return
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        mid = 1
        for uf in unified:
            m = Marker()
            m.header.frame_id = self.global_frame
            m.header.stamp = stamp
            m.ns = "unified_frontiers"
            m.id = mid
            mid += 1
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = uf.centroid[0]
            m.pose.position.y = uf.centroid[1]
            m.pose.position.z = uf.centroid[2] + 0.25
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.40 if uf.is_exclusive else 0.30
            if uf.is_exclusive:
                # Orange for exclusive heterogeneous frontier
                m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.5, 0.0, 0.95
            else:
                # Cyan for shared frontier
                m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.85, 0.95, 0.75
            arr.markers.append(m)

        for idx, r in enumerate(self.robots):
            uf = assignments.get(r)
            if uf is None or r not in self.latest_candidates:
                continue
            rpose = self.latest_candidates[r].get("robot_pose", [0.0, 0.0, 0.0, 0.0])
            opt = uf.options[r]
            arrow = Marker()
            arrow.header.frame_id = self.global_frame
            arrow.header.stamp = stamp
            arrow.ns = "assigned_links"
            arrow.id = mid
            mid += 1
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            arrow.scale.x = 0.10
            arrow.scale.y = 0.22
            arrow.scale.z = 0.30
            if idx == 0:
                arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 0.2, 0.95, 0.3, 0.95
            else:
                arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 0.95, 0.25, 0.8, 0.95
            p0 = Point(x=float(rpose[0]), y=float(rpose[1]), z=float(rpose[2]) + 0.3)
            p1 = Point(x=opt.goal[0], y=opt.goal[1], z=opt.goal[2] + 0.3)
            arrow.points = [p0, p1]
            arr.markers.append(arrow)

        self.markers_pub.publish(arr)

    def _on_tick(self) -> None:
        now_wall = time.monotonic()
        unified = self._deduplicate_frontiers(now_wall)
        assignments: Dict[str, Optional[UnifiedFrontier]] = {r: None for r in self.robots}

        if not self.finished:
            if not unified:
                any_moving = any(
                    bool(self.latest_candidates.get(r, {}).get("has_active_goal", False))
                    for r in self.robots
                )
                if self.ever_assigned and not any_moving:
                    self.empty_cycles += 1
                    if self.empty_cycles >= self.finish_empty_cycles:
                        self.finished = True
                        self._publish_finish()
                        self.get_logger().info("Cooperative heterogeneous exploration COMPLETE!")
                        if self.auto_freeze_on_finish and self.frozen_export_dir:
                            ok, msg = self._freeze_map_to_dir(Path(self.frozen_export_dir))
                            self.get_logger().info(f"Auto-freeze map: ok={ok}, msg={msg}")
            else:
                self.empty_cycles = 0
                assignments, locked_robots = self._solve_joint_assignment(unified)
                for r, uf in assignments.items():
                    if uf is not None:
                        if r in locked_robots:
                            # Keep robot tracking its active goal smoothly without jittery micro-replanning.
                            ag = self.latest_candidates.get(r, {}).get("active_goal")
                            if isinstance(ag, list) and len(ag) >= 3:
                                self.last_assigned_goal[r] = (float(ag[0]), float(ag[1]), float(ag[2]))
                            self.ever_assigned = True
                        else:
                            self._publish_assignment(r, uf)
                    else:
                        has_active = bool(
                            self.latest_candidates.get(r, {}).get("has_active_goal", False)
                        )
                        if has_active or self.last_assigned_goal.get(r) is not None:
                            self._publish_idle(r)

        self._publish_markers(unified, assignments)

        assign_summary = {}
        for r, uf in assignments.items():
            if uf is None:
                assign_summary[r] = None
            else:
                opt = uf.options[r]
                assign_summary[r] = {
                    "uid": uf.uid,
                    "exclusive": uf.is_exclusive,
                    "goal": [round(x, 3) for x in opt.goal],
                    "graph_dist": round(opt.graph_dist, 2),
                    "gain": int(opt.gain),
                }

        status_obj = {
            "global_frame": self.global_frame,
            "finished": self.finished,
            "unified_frontiers": len(unified),
            "exclusive_frontiers": sum(1 for u in unified if u.is_exclusive),
            "assignments": assign_summary,
            "coverage": self._coverage_stats(),
        }
        st = String()
        st.data = json.dumps(status_obj, separators=(",", ":"))
        self.status_pub.publish(st)

    def _freeze_map_to_dir(self, out_dir: Path) -> Tuple[bool, str]:
        """Atomically export GlobalMap.pcd + GroundMap.pcd + GridMap.bin + GridMapMesh.wcb1 + SHA-256 manifest."""
        out_dir = out_dir.expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1) Save merged GlobalMap.pcd & GroundMap.pcd from coop_map_merger
        if not self.save_maps_cli.wait_for_service(timeout_sec=5.0):
            return False, "/coop_map/save_maps service unavailable"
        req = SaveMapOptions.Request()
        req.destination = str(out_dir)
        req.resolution = 0.15
        req.ground_resolution = 0.10
        fut = self.save_maps_cli.call_async(req)
        deadline = time.monotonic() + 20.0
        while not fut.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        if not fut.done():
            return False, "/coop_map/save_maps timed out"
        res = fut.result()
        if res is None or not res.success:
            return False, f"/coop_map/save_maps failed: {res.message if res else 'null'}"

        # 2) Trigger GridMap.bin + GridMapMesh.wcb1 export from online grid_global_planner
        #    Prefer the 30-deg ackermann superset snapshot; fall back to any active robot.
        grid_bin_path = out_dir / "GridMap.bin"
        grid_mesh_path = out_dir / "GridMapMesh.wcb1"
        export_candidates = [self.grid_export_robot] + [
            r for r in self.robots if r != self.grid_export_robot
        ]
        export_pub = None
        for cand_r in export_candidates:
            pub = self.grid_export_pubs.get(cand_r)
            if pub is not None and pub.get_subscription_count() > 0:
                export_pub = pub
                break
        if export_pub is None:
            export_pub = self.grid_export_pubs.get(self.grid_export_robot)
        if export_pub is not None:
            for p in (grid_bin_path, grid_mesh_path):
                if p.exists():
                    p.unlink()
            exp_msg = String()
            exp_msg.data = str(grid_bin_path)
            export_pub.publish(exp_msg)
            t_grid = time.monotonic() + 20.0
            prev_sizes = (-1, -1)
            stable_ticks = 0
            while time.monotonic() < t_grid:
                if grid_bin_path.is_file() and grid_mesh_path.is_file():
                    cur_sizes = (grid_bin_path.stat().st_size, grid_mesh_path.stat().st_size)
                    if cur_sizes[0] > 0 and cur_sizes[1] > 0 and cur_sizes == prev_sizes:
                        stable_ticks += 1
                        if stable_ticks >= 2:
                            break
                    else:
                        stable_ticks = 0
                    prev_sizes = cur_sizes
                time.sleep(0.1)

        # 3) Write SHA-256 frozen_map_manifest.yaml
        artifacts = ["GlobalMap.pcd", "GroundMap.pcd", "GridMap.bin", "GridMapMesh.wcb1"]
        hashes = {name: sha256_file(out_dir / name) for name in artifacts}
        manifest = {
            "version": "M03-frozen-v1",
            "global_frame": self.global_frame,
            "origin_xyzyaw": [0.0, 0.0, 0.0, 0.0],
            "robots": self.robots,
            "coverage": self._coverage_stats(),
            "merger_status": self.latest_merger_status,
            "git_commits": {
                "FASTLIO2_ROS2": git_head(Path("/home/nvidia/slam_ws/src/FASTLIO2_ROS2")),
                "ddd_Navgation": git_head(Path("/home/nvidia/navigation_ws/src/ddd_Navgation")),
            },
            "sha256": hashes,
        }
        import yaml

        (out_dir / "frozen_map_manifest.yaml").write_text(
            yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
        )
        ok_all = all(bool(hashes[a]) for a in artifacts)
        return ok_all, (
            f"frozen map exported to {out_dir} "
            f"(grid_bin={'yes' if hashes['GridMap.bin'] else 'no'}, "
            f"mesh={'yes' if hashes['GridMapMesh.wcb1'] else 'no'})"
        )

    def _on_freeze_map(self, _req: Trigger.Request, res: Trigger.Response) -> Trigger.Response:
        target = self.frozen_export_dir or str(Path.home() / "eval_results/m03_frozen_map")
        ok, msg = self._freeze_map_to_dir(Path(target))
        res.success = ok
        res.message = msg
        return res


def main() -> int:
    rclpy.init()
    node = CoopFrontierCoordinator()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
