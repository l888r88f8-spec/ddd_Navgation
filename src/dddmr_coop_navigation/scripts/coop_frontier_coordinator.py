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

    @property
    def is_exclusive(self) -> bool:
        return len(self.options) == 1


class CoopFrontierCoordinator(Node):
    def __init__(self) -> None:
        super().__init__("coop_frontier_coordinator")

        self.robots: List[str] = list(
            self.declare_parameter("robots", ["diff_drive", "ackermann"]).value
        )
        self.global_frame: str = str(self.declare_parameter("global_frame", "map").value)
        self.rate_hz: float = max(0.2, float(self.declare_parameter("rate_hz", 1.5).value))
        self.dedup_radius_m: float = float(self.declare_parameter("dedup_radius_m", 2.0).value)
        self.dedup_dz_m: float = float(self.declare_parameter("dedup_dz_m", 0.50).value)
        self.w_gain: float = float(self.declare_parameter("w_gain", 2.0).value)
        self.w_dist: float = float(self.declare_parameter("w_dist", 0.25).value)
        self.w_turn_diff: float = float(self.declare_parameter("w_turn_diff", 0.25).value)
        self.w_turn_ack: float = float(self.declare_parameter("w_turn_ack", 1.40).value)
        self.ack_reorient_penalty: float = float(
            self.declare_parameter("ack_reorient_penalty", 1.50).value
        )
        self.w_exclusive: float = float(self.declare_parameter("w_exclusive", 3.50).value)
        self.w_overlap: float = float(self.declare_parameter("w_overlap", 4.00).value)
        self.sep_sigma_m: float = max(0.5, float(self.declare_parameter("sep_sigma_m", 5.0).value))
        self.hysteresis_bonus: float = float(self.declare_parameter("hysteresis_bonus", 1.20).value)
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
        for r in self.robots:
            if r not in self.latest_candidates:
                continue
            if (now_wall - self.latest_candidate_wall.get(r, 0.0)) > 6.0:
                continue
            payload = self.latest_candidates[r]
            if not payload.get("localized", False):
                continue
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
        return unified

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

        util = (
            self.w_gain * math.log1p(max(0.0, opt.gain))
            - self.w_dist * opt.graph_dist
            - turn_cost
            + (self.w_exclusive if uf.is_exclusive else 0.0)
        )

        prev = self.last_assigned_goal.get(robot)
        if prev is not None:
            if math.hypot(opt.goal[0] - prev[0], opt.goal[1] - prev[1]) <= 2.2:
                util += self.hysteresis_bonus
        return util

    def _solve_joint_assignment(
        self, unified: List[UnifiedFrontier]
    ) -> Dict[str, Optional[UnifiedFrontier]]:
        if not unified:
            return {r: None for r in self.robots}

        if len(self.robots) == 1:
            r0 = self.robots[0]
            cands = [uf for uf in unified if r0 in uf.options]
            best = max(cands, key=lambda u: self._single_utility(r0, u)) if cands else None
            return {r0: best}

        r0, r1 = self.robots[0], self.robots[1]
        c0 = [uf for uf in unified if r0 in uf.options]
        c1 = [uf for uf in unified if r1 in uf.options]

        # Precompute individual utilities and cap candidate pools to top-16 for fast O(N^2) exact search
        u0 = {uf.uid: self._single_utility(r0, uf) for uf in c0}
        u1 = {uf.uid: self._single_utility(r1, uf) for uf in c1}
        c0 = sorted(c0, key=lambda u: u0[u.uid], reverse=True)[:16]
        c1 = sorted(c1, key=lambda u: u1[u.uid], reverse=True)[:16]

        if not c0 and not c1:
            return {r0: None, r1: None}
        if not c0:
            return {r0: None, r1: c1[0]}
        if not c1:
            return {r0: c0[0], r1: None}

        best_val = -1e18
        best_pair: Tuple[Optional[UnifiedFrontier], Optional[UnifiedFrontier]] = (None, None)
        inv_2s2 = 1.0 / (2.0 * self.sep_sigma_m * self.sep_sigma_m)

        for f0 in c0:
            for f1 in c1:
                if f0.uid == f1.uid:
                    continue
                d2 = (f0.centroid[0] - f1.centroid[0]) ** 2 + (f0.centroid[1] - f1.centroid[1]) ** 2
                overlap_pen = self.w_overlap * math.exp(-d2 * inv_2s2)
                val = u0[f0.uid] + u1[f1.uid] - overlap_pen
                if val > best_val:
                    best_val = val
                    best_pair = (f0, f1)

        # Edge case: only 1 shared frontier exists in the entire map -> assign to the higher-utility robot
        if best_pair == (None, None):
            only = c0[0]
            if u0[only.uid] >= u1[only.uid]:
                return {r0: only, r1: None}
            return {r0: None, r1: only}

        return {r0: best_pair[0], r1: best_pair[1]}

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
                assignments = self._solve_joint_assignment(unified)
                for r, uf in assignments.items():
                    if uf is not None:
                        self._publish_assignment(r, uf)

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
