#!/usr/bin/env python3
"""
Single-run multi-robot cooperative evaluation recorder for ROS 2.

Collects and summarizes all Stage-0 benchmark metrics:
  - ATE (2D XY / 3D XYZ / Yaw RMSE, Mean, P95, Max against ground truth)
  - Task completion rate, mission duration, reassignment & takeover latency
  - Collision events, binary collision flag, min obstacle & inter-robot clearance
  - Cooperative communication bandwidth (mean/peak KB/s, pkt rate, ext cloud pts/frame)
  - Forward safety-sector FOV coverage (own-sensor & combined own+external, overall & fault window)
  - MPPI compute latency (parsed from /rosout timing windows: med/p95/max total, scoring, gpu_grid)
  - Longitudinal deceleration & jerk (peak decel, RMS/P95/Max |jerk|, overall & fault window)

Outputs:
  - <output_dir>/summary.json
  - <output_dir>/timeseries.csv
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import os
import re
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import rclpy
from dddmr_coop_msgs.msg import (
    CoopRoleCommand,
    MissionState,
    MissionTask,
    MotionState,
    MppiSafetyScale,
    RobotHealthStatus,
)
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import Log
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Bool, String

MPPI_TIMING_RE = re.compile(
    r"MPPI timing \([^)]*\):\s*"
    r"total=(?P<total_med>-?\d+(?:\.\d+)?)/(?P<total_p95>-?\d+(?:\.\d+)?)/(?P<total_max>-?\d+(?:\.\d+)?)ms.*?"
    r"scoring=(?P<scoring_med>-?\d+(?:\.\d+)?)/(?P<scoring_p95>-?\d+(?:\.\d+)?)/(?P<scoring_max>-?\d+(?:\.\d+)?)ms.*?"
    r"gpu_grid=(?P<gpu_med>-?\d+(?:\.\d+)?)/(?P<gpu_max>-?\d+(?:\.\d+)?)ms"
)


def sensor_qos() -> QoSProfile:
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=5,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )


def state_qos() -> QoSProfile:
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )


def stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def yaw_from_quat(q) -> float:
    norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    if not math.isfinite(norm) or norm < 1e-8:
        return 0.0
    x, y, z, w = q.x / norm, q.y / norm, q.z / norm, q.w / norm
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def extract_xyz_numpy(cloud: PointCloud2) -> np.ndarray:
    """Fast vectorized extraction of finite float32 (N, 3) XYZ points from PointCloud2."""
    n_pts = int(cloud.width) * int(cloud.height)
    if n_pts <= 0 or cloud.point_step <= 0 or len(cloud.data) < n_pts * cloud.point_step:
        return np.empty((0, 3), dtype=np.float32)

    offsets = {}
    for f in cloud.fields:
        if f.datatype == PointField.FLOAT32 and f.count >= 1 and f.name in ("x", "y", "z"):
            offsets[f.name] = int(f.offset)
    if len(offsets) < 3:
        return np.empty((0, 3), dtype=np.float32)

    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": ["<f4", "<f4", "<f4"],
            "offsets": [offsets["x"], offsets["y"], offsets["z"]],
            "itemsize": int(cloud.point_step),
        }
    )
    arr = np.frombuffer(cloud.data, dtype=dtype, count=n_pts)
    pts = np.column_stack((arr["x"], arr["y"], arr["z"]))
    mask = np.isfinite(pts).all(axis=1)
    return pts[mask]


def cloud_to_robot_xy(
    pts: np.ndarray,
    frame_id: str,
    robot_pose: Optional[Tuple[float, float, float, float]],
) -> np.ndarray:
    """Return (N, 2) XY points in the robot's local base frame."""
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)
    fid = (frame_id or "").strip().lstrip("/")
    if fid == "map" or fid == "":
        if robot_pose is None:
            return np.empty((0, 2), dtype=np.float32)
        rx, ry, _, ryaw = robot_pose
        dx = pts[:, 0] - rx
        dy = pts[:, 1] - ry
        c = math.cos(-ryaw)
        s = math.sin(-ryaw)
        lx = c * dx - s * dy
        ly = s * dx + c * dy
        return np.column_stack((lx, ly))
    # Already in robot-local frame (base_link / lidar_link / fastlio_imu)
    return pts[:, :2]


def sector_coverage_ratio(
    local_xy: np.ndarray,
    half_angle_rad: float,
    min_range: float,
    max_range: float,
    num_bins: int,
) -> float:
    if local_xy.shape[0] == 0 or num_bins <= 0:
        return 0.0
    x = local_xy[:, 0]
    y = local_xy[:, 1]
    r = np.hypot(x, y)
    ang = np.arctan2(y, x)
    mask = (r >= min_range) & (r <= max_range) & (np.abs(ang) <= half_angle_rad)
    if not np.any(mask):
        return 0.0
    ang_in = ang[mask]
    bin_idx = np.floor((ang_in + half_angle_rad) / (2.0 * half_angle_rad) * num_bins).astype(np.int32)
    bin_idx = np.clip(bin_idx, 0, num_bins - 1)
    covered = np.unique(bin_idx).size
    return float(covered) / float(num_bins)


def safe_stats(values: List[float]) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return {"count": 0, "mean": None, "std": None, "min": None, "p95": None, "max": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def rmse(values: List[float]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    return float(np.sqrt(np.mean(arr * arr)))


@dataclass
class RobotTracker:
    name: str
    collision_radius_m: float
    # Poses: (stamp, x, y, z, yaw)
    est_poses: List[Tuple[float, float, float, float, float]] = field(default_factory=list)
    gt_stamps: List[float] = field(default_factory=list)
    gt_poses: List[Tuple[float, float, float, float]] = field(default_factory=list)
    latest_est: Optional[Tuple[float, float, float, float]] = None
    latest_gt: Optional[Tuple[float, float, float, float]] = None

    # Kinematics & jerk
    prev_odom_t: Optional[float] = None
    ema_vx: Optional[float] = None
    prev_vx: Optional[float] = None
    prev_ax: Optional[float] = None
    accels_all: List[float] = field(default_factory=list)
    jerks_all: List[float] = field(default_factory=list)
    accels_fault: List[float] = field(default_factory=list)
    jerks_fault: List[float] = field(default_factory=list)
    latest_vx: float = 0.0
    latest_wz: float = 0.0
    latest_ax: float = 0.0
    latest_jerk: float = 0.0

    # Local & external point clouds for clearance + FOV coverage
    latest_own_obs_xy: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float32))
    latest_own_obs_t: float = -1e9
    latest_own_gnd_xy: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float32))
    latest_own_gnd_t: float = -1e9
    latest_ext_obs_xy: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float32))
    latest_ext_obs_t: float = -1e9

    own_cov_all: List[float] = field(default_factory=list)
    comb_cov_all: List[float] = field(default_factory=list)
    own_cov_fault: List[float] = field(default_factory=list)
    comb_cov_fault: List[float] = field(default_factory=list)
    latest_own_cov: float = 0.0
    latest_comb_cov: float = 0.0

    # Clearance & collision
    min_obstacle_clearance_m: float = math.inf
    collision_events: int = 0
    in_collision: bool = False
    last_collision_t: float = -1e9

    # External obstacle cloud stats
    ext_cloud_pts: List[int] = field(default_factory=list)

    # MPPI timing
    mppi_total_med_ms: List[float] = field(default_factory=list)
    mppi_total_p95_ms: List[float] = field(default_factory=list)
    mppi_total_max_ms: List[float] = field(default_factory=list)
    mppi_scoring_med_ms: List[float] = field(default_factory=list)
    mppi_gpu_grid_med_ms: List[float] = field(default_factory=list)

    # Fault injector status
    fault_active: bool = False
    fault_mode: str = "none"
    fault_first_onset_t: Optional[float] = None
    fault_last_end_t: Optional[float] = None
    fault_active_sec: float = 0.0
    last_fault_status_t: Optional[float] = None

    # Coop role / health / safety scale
    latest_role: int = 0
    latest_health_state: int = 0
    latest_confidence: float = 1.0
    latest_speed_scale: float = 1.0
    latest_locked: bool = False
    degraded_stop_onset_t: Optional[float] = None

    def active_pose(self) -> Optional[Tuple[float, float, float, float]]:
        return self.latest_gt if self.latest_gt is not None else self.latest_est


class CoopEvalRecorder(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("coop_eval_recorder")
        self.args = args
        self.robots: List[str] = [r.strip() for r in args.robots.split(",") if r.strip()]
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.start_wall = time.monotonic()
        self.start_ros: Optional[float] = None
        self.finished = False
        self.finish_reason = "interrupted"

        self.sector_half_rad = math.radians(args.sector_half_angle_deg)
        self.sector_min_r = float(args.sector_min_range_m)
        self.sector_max_r = float(args.sector_max_range_m)
        self.sector_bins = int(args.sector_bins)
        self.cloud_stale_sec = float(args.cloud_stale_sec)

        radii = {
            "ackermann": float(args.ackermann_collision_radius_m),
            "diff_drive": float(args.diff_drive_collision_radius_m),
        }
        self.trackers: Dict[str, RobotTracker] = {
            r: RobotTracker(name=r, collision_radius_m=radii.get(r, 0.32))
            for r in self.robots
        }

        # Inter-robot clearance
        self.min_peer_distance_m: float = math.inf
        self.peer_collision_events: int = 0
        self.in_peer_collision: bool = False

        # Bandwidth tracking: deque of (mono_sec, bytes)
        self.bw_window: Deque[Tuple[float, int]] = deque()
        self.bw_samples_kbps: List[float] = []
        self.bw_total_bytes: int = 0
        self.bw_total_msgs: int = 0
        self.bw_by_topic: Dict[str, Dict[str, int]] = {}

        # Mission tracking
        self.mission_seen: bool = False
        self.mission_start_t: Optional[float] = None
        self.mission_end_t: Optional[float] = None
        self.mission_status: int = MissionState.IDLE
        self.mission_total_tasks: int = 0
        self.mission_completed: int = 0
        self.mission_failed: int = 0
        self.mission_canceled: int = 0
        self.mission_reassigned: int = 0
        self.mission_reassigned_first_t: Optional[float] = None
        self.robot_completed_counts: Dict[str, int] = {r: 0 for r in self.robots}

        # Timeseries CSV
        self.ts_path = self.output_dir / "timeseries.csv"
        self.ts_file = self.ts_path.open("w", newline="", encoding="utf-8")
        self.ts_writer = csv.writer(self.ts_file)
        header = ["t_sec", "mission_status", "completed_tasks", "total_tasks", "bw_kbps", "peer_dist_m"]
        for r in self.robots:
            header.extend(
                [
                    f"{r}_vx",
                    f"{r}_ax",
                    f"{r}_jerk",
                    f"{r}_own_cov",
                    f"{r}_comb_cov",
                    f"{r}_fault_active",
                    f"{r}_role",
                    f"{r}_confidence",
                    f"{r}_speed_scale",
                ]
            )
        self.ts_writer.writerow(header)

        # Subscriptions
        self._subs = []
        self._subs.append(
            self.create_subscription(
                MissionState, "/coop/mission_state", self._on_mission_state, state_qos()
            )
        )
        self._subs.append(
            self.create_subscription(Log, "/rosout", self._on_rosout, 50)
        )

        for r in self.robots:
            prefix = f"/{r}"
            self._subs.append(
                self.create_subscription(
                    Odometry,
                    f"{prefix}/localization/odometry",
                    lambda msg, name=r: self._on_loc_odom(name, msg),
                    sensor_qos(),
                )
            )
            self._subs.append(
                self.create_subscription(
                    Odometry,
                    f"{prefix}/odom",
                    lambda msg, name=r: self._on_chassis_odom(name, msg),
                    sensor_qos(),
                )
            )
            if args.gt_topic_template:
                gt_topic = args.gt_topic_template.format(robot=r)
                self._subs.append(
                    self.create_subscription(
                        Odometry,
                        gt_topic,
                        lambda msg, name=r: self._on_gt_odom(name, msg),
                        sensor_qos(),
                    )
                )
            if args.collision_topic_template:
                col_topic = args.collision_topic_template.format(robot=r)
                self._subs.append(
                    self.create_subscription(
                        Bool,
                        col_topic,
                        lambda msg, name=r: self._on_sim_collision(name, msg),
                        sensor_qos(),
                    )
                )
            self._subs.append(
                self.create_subscription(
                    PointCloud2,
                    f"{prefix}/local_grid/obstacle_cloud",
                    lambda msg, name=r: self._on_own_obs_cloud(name, msg),
                    sensor_qos(),
                )
            )
            self._subs.append(
                self.create_subscription(
                    PointCloud2,
                    f"{prefix}/local_grid/ground_cloud",
                    lambda msg, name=r: self._on_own_gnd_cloud(name, msg),
                    sensor_qos(),
                )
            )
            self._subs.append(
                self.create_subscription(
                    PointCloud2,
                    f"{prefix}/coop/external_obstacles",
                    lambda msg, name=r: self._on_ext_obs_cloud(name, msg),
                    sensor_qos(),
                )
            )
            self._subs.append(
                self.create_subscription(
                    CoopRoleCommand,
                    f"{prefix}/coop/assist_command",
                    lambda msg, name=r: self._on_role_cmd(name, msg),
                    10,
                )
            )
            self._subs.append(
                self.create_subscription(
                    MppiSafetyScale,
                    f"{prefix}/coop/mppi_safety_scale",
                    lambda msg, name=r: self._on_safety_scale(name, msg),
                    10,
                )
            )
            self._subs.append(
                self.create_subscription(
                    RobotHealthStatus,
                    f"{prefix}/coop/health_status",
                    lambda msg, name=r: self._on_health(name, msg),
                    sensor_qos(),
                )
            )
            self._subs.append(
                self.create_subscription(
                    MotionState,
                    f"{prefix}/coop/motion_state",
                    lambda msg, name=r: self._on_motion_state(name, msg),
                    sensor_qos(),
                )
            )
            self._subs.append(
                self.create_subscription(
                    String,
                    f"{prefix}/coop/fault_injector/status",
                    lambda msg, name=r: self._on_fault_status(name, msg),
                    state_qos(),
                )
            )

        self.sample_timer = self.create_timer(0.1, self._on_sample_tick)
        self.get_logger().info(
            f"coop_eval_recorder started: robots={self.robots}, out={self.output_dir}, "
            f"duration={args.duration}s, stop_on_mission_done={args.stop_on_mission_done}"
        )

    def _now_sec(self) -> float:
        ros_ns = self.get_clock().now().nanoseconds
        if ros_ns > 0:
            t = float(ros_ns) * 1e-9
            if self.start_ros is None:
                self.start_ros = t
            return t
        return time.monotonic()

    def _elapsed_sec(self) -> float:
        if self.start_ros is not None:
            return max(0.0, self._now_sec() - self.start_ros)
        return max(0.0, time.monotonic() - self.start_wall)

    def _record_bw(self, topic: str, nbytes: int) -> None:
        now = time.monotonic()
        self.bw_total_bytes += nbytes
        self.bw_total_msgs += 1
        self.bw_window.append((now, nbytes))
        entry = self.bw_by_topic.setdefault(topic, {"bytes": 0, "msgs": 0})
        entry["bytes"] += nbytes
        entry["msgs"] += 1

    def _current_bw_kbps(self) -> float:
        now = time.monotonic()
        cutoff = now - 1.0
        while self.bw_window and self.bw_window[0][0] < cutoff:
            self.bw_window.popleft()
        window_bytes = sum(b for _, b in self.bw_window)
        return float(window_bytes) / 1024.0

    def _on_loc_odom(self, name: str, msg: Odometry) -> None:
        tr = self.trackers[name]
        t = stamp_to_sec(msg.header.stamp)
        if t <= 0.0:
            t = self._now_sec()
        p = msg.pose.pose.position
        yaw = yaw_from_quat(msg.pose.pose.orientation)
        if not (math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z)):
            return
        tr.latest_est = (p.x, p.y, p.z, yaw)
        tr.est_poses.append((t, p.x, p.y, p.z, yaw))

    def _on_gt_odom(self, name: str, msg: Odometry) -> None:
        tr = self.trackers[name]
        t = stamp_to_sec(msg.header.stamp)
        if t <= 0.0:
            t = self._now_sec()
        p = msg.pose.pose.position
        yaw = yaw_from_quat(msg.pose.pose.orientation)
        if not (math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z)):
            return
        tr.latest_gt = (p.x, p.y, p.z, yaw)
        if not tr.gt_stamps or t >= tr.gt_stamps[-1]:
            tr.gt_stamps.append(t)
            tr.gt_poses.append((p.x, p.y, p.z, yaw))

    def _on_chassis_odom(self, name: str, msg: Odometry) -> None:
        tr = self.trackers[name]
        t = stamp_to_sec(msg.header.stamp)
        if t <= 0.0:
            t = self._now_sec()
        vx = float(msg.twist.twist.linear.x)
        wz = float(msg.twist.twist.angular.z)
        if not (math.isfinite(vx) and math.isfinite(wz)):
            return
        tr.latest_vx = vx
        tr.latest_wz = wz

        # Mild EMA on vx suppresses simulation/encoder timestamp jitter in jerk
        alpha = float(self.args.vel_ema_alpha)
        if tr.ema_vx is None:
            tr.ema_vx = vx
            tr.prev_vx = vx
            tr.prev_odom_t = t
            return

        dt = t - (tr.prev_odom_t or t)
        if dt < 0.015 or dt > 0.5:
            tr.ema_vx = vx
            tr.prev_vx = vx
            tr.prev_ax = None
            tr.prev_odom_t = t
            return

        smoothed_vx = alpha * vx + (1.0 - alpha) * tr.ema_vx
        ax = (smoothed_vx - tr.ema_vx) / dt
        tr.ema_vx = smoothed_vx
        tr.prev_odom_t = t
        tr.latest_ax = ax
        tr.accels_all.append(ax)
        if tr.fault_active:
            tr.accels_fault.append(ax)

        if tr.prev_ax is not None:
            jerk = (ax - tr.prev_ax) / dt
            if math.isfinite(jerk):
                tr.latest_jerk = jerk
                tr.jerks_all.append(jerk)
                if tr.fault_active:
                    tr.jerks_fault.append(jerk)
        tr.prev_ax = ax

    def _check_obstacle_clearance(self, tr: RobotTracker, local_xy: np.ndarray, now: float) -> None:
        if local_xy.shape[0] == 0:
            return
        dists = np.hypot(local_xy[:, 0], local_xy[:, 1])
        # Ignore tiny self-hit noise < 0.05m if any sensor origin points exist
        valid = dists[dists > 0.05]
        if valid.size == 0:
            return
        min_d = float(np.min(valid))
        if min_d < tr.min_obstacle_clearance_m:
            tr.min_obstacle_clearance_m = min_d
        if min_d <= tr.collision_radius_m:
            if not tr.in_collision and (now - tr.last_collision_t) >= 1.0:
                tr.collision_events += 1
                tr.last_collision_t = now
            tr.in_collision = True
        elif min_d >= tr.collision_radius_m + 0.08:
            tr.in_collision = False

    def _on_sim_collision(self, name: str, msg: Bool) -> None:
        tr = self.trackers[name]
        now = self._now_sec()
        if msg.data:
            if not tr.in_collision and (now - tr.last_collision_t) >= 1.0:
                tr.collision_events += 1
                tr.last_collision_t = now
            tr.in_collision = True
        else:
            tr.in_collision = False

    def _on_own_obs_cloud(self, name: str, msg: PointCloud2) -> None:
        tr = self.trackers[name]
        now = self._now_sec()
        pts = extract_xyz_numpy(msg)
        local_xy = cloud_to_robot_xy(pts, msg.header.frame_id, tr.active_pose())
        tr.latest_own_obs_xy = local_xy
        tr.latest_own_obs_t = now
        self._check_obstacle_clearance(tr, local_xy, now)

    def _on_own_gnd_cloud(self, name: str, msg: PointCloud2) -> None:
        tr = self.trackers[name]
        now = self._now_sec()
        pts = extract_xyz_numpy(msg)
        local_xy = cloud_to_robot_xy(pts, msg.header.frame_id, tr.active_pose())
        tr.latest_own_gnd_xy = local_xy
        tr.latest_own_gnd_t = now

    def _on_ext_obs_cloud(self, name: str, msg: PointCloud2) -> None:
        tr = self.trackers[name]
        now = self._now_sec()
        nbytes = 64 + len(msg.fields) * 24 + len(msg.data)
        self._record_bw(f"/{name}/coop/external_obstacles", nbytes)
        n_pts = int(msg.width) * int(msg.height)
        tr.ext_cloud_pts.append(n_pts)
        pts = extract_xyz_numpy(msg)
        local_xy = cloud_to_robot_xy(pts, msg.header.frame_id, tr.active_pose())
        tr.latest_ext_obs_xy = local_xy
        tr.latest_ext_obs_t = now
        self._check_obstacle_clearance(tr, local_xy, now)

    def _on_role_cmd(self, name: str, msg: CoopRoleCommand) -> None:
        self._record_bw(f"/{name}/coop/assist_command", 128)
        tr = self.trackers[name]
        tr.latest_role = int(msg.role)
        if msg.role == CoopRoleCommand.DEGRADED_STOP and tr.degraded_stop_onset_t is None:
            tr.degraded_stop_onset_t = self._now_sec()

    def _on_safety_scale(self, name: str, msg: MppiSafetyScale) -> None:
        self._record_bw(f"/{name}/coop/mppi_safety_scale", 32)
        self.trackers[name].latest_speed_scale = float(msg.speed_limit_scale)

    def _on_health(self, name: str, msg: RobotHealthStatus) -> None:
        self._record_bw(f"/{name}/coop/health_status", 64 + len(msg.reason))
        tr = self.trackers[name]
        tr.latest_health_state = int(msg.health_state)
        tr.latest_confidence = float(msg.confidence)

    def _on_motion_state(self, name: str, msg: MotionState) -> None:
        self._record_bw(f"/{name}/coop/motion_state", 32)
        self.trackers[name].latest_locked = bool(msg.locked)

    def _on_fault_status(self, name: str, msg: String) -> None:
        tr = self.trackers[name]
        now = self._now_sec()
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        active = bool(data.get("active", False))
        mode = str(data.get("fault_mode", "none"))
        if tr.last_fault_status_t is not None and tr.fault_active:
            tr.fault_active_sec += max(0.0, now - tr.last_fault_status_t)
        tr.last_fault_status_t = now
        if active and not tr.fault_active:
            if tr.fault_first_onset_t is None:
                tr.fault_first_onset_t = now
        elif not active and tr.fault_active:
            tr.fault_last_end_t = now
        tr.fault_active = active
        tr.fault_mode = mode

    def _on_mission_state(self, msg: MissionState) -> None:
        nbytes = 64 + len(msg.vehicles) * 96 + len(msg.tasks) * 96
        self._record_bw("/coop/mission_state", nbytes)
        now = self._now_sec()
        self.mission_seen = True
        self.mission_status = int(msg.mission_status)
        self.mission_total_tasks = len(msg.tasks)

        completed = 0
        failed = 0
        canceled = 0
        reassigned = 0
        for t in msg.tasks:
            if t.status == MissionTask.COMPLETED:
                completed += 1
            elif t.status == MissionTask.FAILED:
                failed += 1
            elif t.status == MissionTask.CANCELED:
                canceled += 1
            elif t.status == MissionTask.REASSIGNED:
                reassigned += 1
            if len(t.failed_robots) > 0 and self.mission_reassigned_first_t is None:
                self.mission_reassigned_first_t = now

        self.mission_completed = completed
        self.mission_failed = failed
        self.mission_canceled = canceled
        self.mission_reassigned = max(self.mission_reassigned, reassigned)

        for v in msg.vehicles:
            if v.robot_id in self.robot_completed_counts:
                self.robot_completed_counts[v.robot_id] = int(v.completed_count)

        if msg.mission_status == MissionState.RUNNING and self.mission_start_t is None:
            self.mission_start_t = now
        if (
            self.mission_start_t is not None
            and msg.mission_status
            in (MissionState.COMPLETED, MissionState.FAILED, MissionState.CANCELED)
            and self.mission_end_t is None
        ):
            self.mission_end_t = now
            if self.args.stop_on_mission_done:
                self.finished = True
                self.finish_reason = f"mission_terminal_{msg.mission_status}"

    def _on_rosout(self, msg: Log) -> None:
        if "MPPI timing (" not in msg.msg:
            return
        m = MPPI_TIMING_RE.search(msg.msg)
        if not m:
            return
        target = None
        for r in self.robots:
            if r in msg.name:
                target = r
                break
        if target is None and len(self.robots) == 1:
            target = self.robots[0]
        if target is None:
            return
        tr = self.trackers[target]
        tr.mppi_total_med_ms.append(float(m.group("total_med")))
        tr.mppi_total_p95_ms.append(float(m.group("total_p95")))
        tr.mppi_total_max_ms.append(float(m.group("total_max")))
        tr.mppi_scoring_med_ms.append(float(m.group("scoring_med")))
        gpu_med = float(m.group("gpu_med"))
        if gpu_med >= 0.0:
            tr.mppi_gpu_grid_med_ms.append(gpu_med)

    def _on_sample_tick(self) -> None:
        now = self._now_sec()
        elapsed = self._elapsed_sec()
        bw_kbps = self._current_bw_kbps()
        self.bw_samples_kbps.append(bw_kbps)

        # Inter-robot distance
        peer_dist = math.nan
        if len(self.robots) >= 2:
            p0 = self.trackers[self.robots[0]].active_pose()
            p1 = self.trackers[self.robots[1]].active_pose()
            if p0 is not None and p1 is not None:
                peer_dist = math.hypot(p0[0] - p1[0], p0[1] - p1[1])
                if peer_dist < self.min_peer_distance_m:
                    self.min_peer_distance_m = peer_dist
                min_safe = (
                    self.trackers[self.robots[0]].collision_radius_m
                    + self.trackers[self.robots[1]].collision_radius_m
                )
                if peer_dist <= min_safe:
                    if not self.in_peer_collision:
                        self.peer_collision_events += 1
                    self.in_peer_collision = True
                elif peer_dist >= min_safe + 0.10:
                    self.in_peer_collision = False

        row: List[Any] = [
            f"{elapsed:.3f}",
            self.mission_status,
            self.mission_completed,
            self.mission_total_tasks,
            f"{bw_kbps:.3f}",
            f"{peer_dist:.3f}" if math.isfinite(peer_dist) else "",
        ]

        for r in self.robots:
            tr = self.trackers[r]
            own_parts = []
            if (now - tr.latest_own_obs_t) <= self.cloud_stale_sec and tr.latest_own_obs_xy.size > 0:
                own_parts.append(tr.latest_own_obs_xy)
            if (now - tr.latest_own_gnd_t) <= self.cloud_stale_sec and tr.latest_own_gnd_xy.size > 0:
                own_parts.append(tr.latest_own_gnd_xy)
            own_xy = np.vstack(own_parts) if own_parts else np.empty((0, 2), dtype=np.float32)

            comb_parts = list(own_parts)
            if (now - tr.latest_ext_obs_t) <= self.cloud_stale_sec and tr.latest_ext_obs_xy.size > 0:
                comb_parts.append(tr.latest_ext_obs_xy)
            comb_xy = np.vstack(comb_parts) if comb_parts else np.empty((0, 2), dtype=np.float32)

            own_cov = sector_coverage_ratio(
                own_xy, self.sector_half_rad, self.sector_min_r, self.sector_max_r, self.sector_bins
            )
            comb_cov = sector_coverage_ratio(
                comb_xy, self.sector_half_rad, self.sector_min_r, self.sector_max_r, self.sector_bins
            )
            tr.latest_own_cov = own_cov
            tr.latest_comb_cov = comb_cov
            tr.own_cov_all.append(own_cov)
            tr.comb_cov_all.append(comb_cov)
            if tr.fault_active:
                tr.own_cov_fault.append(own_cov)
                tr.comb_cov_fault.append(comb_cov)

            row.extend(
                [
                    f"{tr.latest_vx:.4f}",
                    f"{tr.latest_ax:.4f}",
                    f"{tr.latest_jerk:.4f}",
                    f"{own_cov:.4f}",
                    f"{comb_cov:.4f}",
                    int(tr.fault_active),
                    tr.latest_role,
                    f"{tr.latest_confidence:.4f}",
                    f"{tr.latest_speed_scale:.4f}",
                ]
            )
        self.ts_writer.writerow(row)

        if self.args.duration > 0.0 and elapsed >= self.args.duration:
            self.finished = True
            self.finish_reason = "duration_reached"

    @staticmethod
    def _compute_ate(tr: RobotTracker, max_sync_dt: float = 0.1) -> Dict[str, Optional[float]]:
        if not tr.est_poses or not tr.gt_stamps:
            return {
                "matched_samples": 0,
                "xy_rmse_m": None,
                "xy_mean_m": None,
                "xy_p95_m": None,
                "xy_max_m": None,
                "xyz_rmse_m": None,
                "yaw_rmse_rad": None,
            }
        xy_errs: List[float] = []
        xyz_errs: List[float] = []
        yaw_errs: List[float] = []

        stamps = tr.gt_stamps
        gts = tr.gt_poses
        n_gt = len(stamps)
        for t, ex, ey, ez, eyaw in tr.est_poses:
            idx = bisect.bisect_left(stamps, t)
            if idx == 0:
                if abs(stamps[0] - t) > max_sync_dt:
                    continue
                gx, gy, gz, gyaw = gts[0]
            elif idx >= n_gt:
                if abs(t - stamps[-1]) > max_sync_dt:
                    continue
                gx, gy, gz, gyaw = gts[-1]
            else:
                t0, t1 = stamps[idx - 1], stamps[idx]
                if (t1 - t0) > 2.0 * max_sync_dt or min(abs(t - t0), abs(t1 - t)) > max_sync_dt:
                    continue
                frac = (t - t0) / max(1e-9, t1 - t0)
                p0, p1 = gts[idx - 1], gts[idx]
                gx = p0[0] + frac * (p1[0] - p0[0])
                gy = p0[1] + frac * (p1[1] - p0[1])
                gz = p0[2] + frac * (p1[2] - p0[2])
                gyaw = wrap_angle(p0[3] + frac * wrap_angle(p1[3] - p0[3]))

            dx = ex - gx
            dy = ey - gy
            dz = ez - gz
            xy_errs.append(math.hypot(dx, dy))
            xyz_errs.append(math.sqrt(dx * dx + dy * dy + dz * dz))
            yaw_errs.append(abs(wrap_angle(eyaw - gyaw)))

        xy_st = safe_stats(xy_errs)
        return {
            "matched_samples": len(xy_errs),
            "xy_rmse_m": rmse(xy_errs),
            "xy_mean_m": xy_st["mean"],
            "xy_p95_m": xy_st["p95"],
            "xy_max_m": xy_st["max"],
            "xyz_rmse_m": rmse(xyz_errs),
            "yaw_rmse_rad": rmse(yaw_errs),
        }

    def finalize_and_save(self) -> Dict[str, Any]:
        self.ts_file.flush()
        self.ts_file.close()

        elapsed = self._elapsed_sec()
        mission_duration = None
        if self.mission_start_t is not None:
            end_t = self.mission_end_t if self.mission_end_t is not None else self._now_sec()
            mission_duration = max(0.0, end_t - self.mission_start_t)

        completion_rate = (
            float(self.mission_completed) / float(self.mission_total_tasks)
            if self.mission_total_tasks > 0
            else None
        )

        # Takeover latency: earliest fault/degraded_stop onset -> first reassigned task
        onset_candidates = []
        for tr in self.trackers.values():
            if tr.fault_first_onset_t is not None:
                onset_candidates.append(tr.fault_first_onset_t)
            if tr.degraded_stop_onset_t is not None:
                onset_candidates.append(tr.degraded_stop_onset_t)
        takeover_latency_sec = None
        if onset_candidates and self.mission_reassigned_first_t is not None:
            delta = self.mission_reassigned_first_t - min(onset_candidates)
            if delta >= 0.0:
                takeover_latency_sec = delta

        robots_summary: Dict[str, Any] = {}
        any_collision = self.peer_collision_events > 0
        total_collision_events = self.peer_collision_events

        for r, tr in self.trackers.items():
            abs_jerks_all = [abs(j) for j in tr.jerks_all]
            abs_jerks_fault = [abs(j) for j in tr.jerks_fault]
            accel_all_st = safe_stats(tr.accels_all)
            accel_fault_st = safe_stats(tr.accels_fault)
            jerk_all_st = safe_stats(abs_jerks_all)
            jerk_fault_st = safe_stats(abs_jerks_fault)
            mppi_p95_st = safe_stats(tr.mppi_total_p95_ms)
            mppi_max_st = safe_stats(tr.mppi_total_max_ms)
            mppi_budget_ok = (
                sum(1 for v in tr.mppi_total_p95_ms if v <= 35.0) / len(tr.mppi_total_p95_ms)
                if tr.mppi_total_p95_ms
                else None
            )

            if tr.collision_events > 0:
                any_collision = True
            total_collision_events += tr.collision_events

            robots_summary[r] = {
                "ate": self._compute_ate(tr),
                "collision": {
                    "events": tr.collision_events,
                    "collided": tr.collision_events > 0,
                    "min_obstacle_clearance_m": (
                        tr.min_obstacle_clearance_m
                        if math.isfinite(tr.min_obstacle_clearance_m)
                        else None
                    ),
                },
                "fov_coverage": {
                    "own_overall": safe_stats(tr.own_cov_all),
                    "combined_overall": safe_stats(tr.comb_cov_all),
                    "own_fault_window": safe_stats(tr.own_cov_fault),
                    "combined_fault_window": safe_stats(tr.comb_cov_fault),
                },
                "kinematics_smoothness": {
                    "peak_decel_mps2": accel_all_st["min"],
                    "fault_window_peak_decel_mps2": accel_fault_st["min"],
                    "jerk_rms_mps3": rmse(tr.jerks_all),
                    "jerk_p95_abs_mps3": jerk_all_st["p95"],
                    "jerk_max_abs_mps3": jerk_all_st["max"],
                    "fault_window_jerk_rms_mps3": rmse(tr.jerks_fault),
                    "fault_window_jerk_max_abs_mps3": jerk_fault_st["max"],
                },
                "mppi_timing_ms": {
                    "windows": len(tr.mppi_total_med_ms),
                    "total_med_mean": safe_stats(tr.mppi_total_med_ms)["mean"],
                    "total_p95_mean": mppi_p95_st["mean"],
                    "total_p95_max": mppi_p95_st["max"],
                    "total_max": mppi_max_st["max"],
                    "scoring_med_mean": safe_stats(tr.mppi_scoring_med_ms)["mean"],
                    "gpu_grid_med_mean": safe_stats(tr.mppi_gpu_grid_med_ms)["mean"],
                    "orin_35ms_budget_ratio": mppi_budget_ok,
                },
                "external_obstacle_cloud": {
                    "frames": len(tr.ext_cloud_pts),
                    "mean_points": safe_stats([float(x) for x in tr.ext_cloud_pts])["mean"],
                    "max_points": max(tr.ext_cloud_pts) if tr.ext_cloud_pts else 0,
                    "within_256_budget": all(x <= 256 for x in tr.ext_cloud_pts),
                },
                "fault_injector": {
                    "last_mode": tr.fault_mode,
                    "active_duration_sec": tr.fault_active_sec,
                    "first_onset_sec": tr.fault_first_onset_t,
                },
                "completed_tasks": self.robot_completed_counts.get(r, 0),
            }

        bw_st = safe_stats(self.bw_samples_kbps)
        mean_bw_kbps = (self.bw_total_bytes / 1024.0 / elapsed) if elapsed > 1e-3 else 0.0

        summary = {
            "meta": {
                "scenario": self.args.scenario,
                "run_id": self.args.run_id,
                "robots": self.robots,
                "elapsed_sec": elapsed,
                "finish_reason": self.finish_reason,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            "mission": {
                "seen": self.mission_seen,
                "status": self.mission_status,
                "total_tasks": self.mission_total_tasks,
                "completed_tasks": self.mission_completed,
                "failed_tasks": self.mission_failed,
                "canceled_tasks": self.mission_canceled,
                "reassigned_tasks": self.mission_reassigned,
                "completion_rate": completion_rate,
                "duration_sec": mission_duration,
                "takeover_latency_sec": takeover_latency_sec,
            },
            "safety": {
                "collided": any_collision,
                "total_collision_events": total_collision_events,
                "peer_collision_events": self.peer_collision_events,
                "min_peer_distance_m": (
                    self.min_peer_distance_m if math.isfinite(self.min_peer_distance_m) else None
                ),
            },
            "comms": {
                "total_bytes": self.bw_total_bytes,
                "total_msgs": self.bw_total_msgs,
                "mean_bandwidth_kbps": mean_bw_kbps,
                "peak_1s_bandwidth_kbps": bw_st["max"],
                "p95_1s_bandwidth_kbps": bw_st["p95"],
                "by_topic": self.bw_by_topic,
            },
            "robots": robots_summary,
        }

        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Record cooperative navigation benchmark metrics.")
    p.add_argument("--scenario", default="default", help="Scenario label recorded in summary.json")
    p.add_argument("--run-id", default="run_0", help="Run identifier recorded in summary.json")
    p.add_argument("--robots", default="diff_drive,ackermann", help="Comma-separated robot namespaces")
    p.add_argument("--output-dir", required=True, help="Output directory for summary.json & timeseries.csv")
    p.add_argument("--duration", type=float, default=0.0, help="Max record duration in seconds (0 = until Ctrl+C / mission done)")
    p.add_argument("--stop-on-mission-done", action="store_true", help="Exit automatically when /coop/mission_state reaches COMPLETED/FAILED/CANCELED")
    p.add_argument("--gt-topic-template", default="/{robot}/ground_truth/odom", help="Ground truth Odometry topic template (empty to disable)")
    p.add_argument("--collision-topic-template", default="", help="Optional Bool collision topic template")
    p.add_argument("--sector-half-angle-deg", type=float, default=60.0, help="Forward safety sector half-angle in degrees")
    p.add_argument("--sector-min-range-m", type=float, default=0.5, help="Forward safety sector min range (m)")
    p.add_argument("--sector-max-range-m", type=float, default=6.5, help="Forward safety sector max range (m)")
    p.add_argument("--sector-bins", type=int, default=24, help="Angular bins for FOV coverage")
    p.add_argument("--cloud-stale-sec", type=float, default=0.8, help="Max age for obstacle/ground cloud to count as live")
    p.add_argument("--ackermann-collision-radius-m", type=float, default=0.34)
    p.add_argument("--diff-drive-collision-radius-m", type=float, default=0.28)
    p.add_argument("--vel-ema-alpha", type=float, default=0.35, help="EMA smoothing factor on odom linear.x for acceleration/jerk")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    # Filter out ROS 2 remap/params arguments passed via --ros-args
    args, _ = parser.parse_known_args(argv)

    rclpy.init(args=argv)
    node = CoopEvalRecorder(args)

    def _handle_sig(_signum, _frame):
        node.finished = True
        node.finish_reason = "signal_stop"

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        summary = node.finalize_and_save()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    m = summary["mission"]
    s = summary["safety"]
    c = summary["comms"]
    print(
        f"[coop_eval_recorder] saved {Path(args.output_dir) / 'summary.json'} | "
        f"elapsed={summary['meta']['elapsed_sec']:.1f}s reason={summary['meta']['finish_reason']} | "
        f"completion={m['completion_rate']} ({m['completed_tasks']}/{m['total_tasks']}) | "
        f"collided={s['collided']} (events={s['total_collision_events']}) | "
        f"bw_mean={c['mean_bandwidth_kbps']:.2f} KB/s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
