#!/usr/bin/env python3
"""
Single-run multi-robot cooperative evaluation recorder for ROS 2 (E00–E07).

Upgraded to paper-grade ground-truth metrics:
  - ATE (2D XY / 3D XYZ / longitudinal / yaw RMSE, mean, P95, max, matched ratio)
    using known MuJoCo world -> ROS map transform from scene_meta.json
  - MuJoCo contact ground-truth collisions (/{robot}/sim/collision + collision_detail)
    separated from point-cloud proximity diagnostics
  - Independent 2D geometric raycast visibility + runtime unknown obstacle first-seen
    distance/time from MuJoCo scene XML, separated from point-cloud angular bin hit ratio
  - Geometric contour clearance to static/unknown obstacles and peer vehicle
  - E00a/E00b/E00c navigation & takeover metrics: path length, reverse count, waiting time,
    per-task assignment/reassignment/goal-pose error ledger, cmd-zero vs chassis-stop latency
  - Cooperative payload bandwidth + real OS network interface bytes (/proc/net/dev),
    both overall and fault-window splits
  - Unified sim-clock timeline (events.csv) and ground_truth/ raw exports

Outputs:
  - <output_dir>/summary.json
  - <output_dir>/timeseries.csv
  - <output_dir>/events.csv
  - <output_dir>/ground_truth/trajectories.csv
  - <output_dir>/ground_truth/collision_events.json
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import re
import signal
import sys
import time
import xml.etree.ElementTree as ET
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
from geometry_msgs.msg import Twist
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


def reliable_qos(depth: int = 10) -> QoSProfile:
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
        reliability=ReliabilityPolicy.RELIABLE,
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


def quat_xyzw_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not math.isfinite(n) or n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def read_proc_net_dev(ifaces: List[str]) -> Dict[str, Tuple[int, int]]:
    """Return {iface: (rx_bytes, tx_bytes)} from /proc/net/dev."""
    result: Dict[str, Tuple[int, int]] = {}
    wanted = set(ifaces)
    try:
        lines = Path("/proc/net/dev").read_text(encoding="utf-8").splitlines()
    except OSError:
        return result
    for line in lines[2:]:
        if ":" not in line:
            continue
        name, rest = line.split(":", 1)
        name = name.strip()
        if wanted and name not in wanted:
            continue
        cols = rest.split()
        if len(cols) >= 9:
            try:
                result[name] = (int(cols[0]), int(cols[8]))
            except ValueError:
                continue
    return result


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


class SceneTransform:
    """Rigid SE(3) transform from MuJoCo world -> ROS map (loaded from scene_meta.json)."""

    def __init__(self, transform_dict: Dict[str, float]) -> None:
        self.raw = dict(transform_dict)
        self.t = np.array(
            [
                float(transform_dict.get("x", 0.0)),
                float(transform_dict.get("y", 0.0)),
                float(transform_dict.get("z", 0.0)),
            ],
            dtype=np.float64,
        )
        self.R = rpy_to_matrix(
            float(transform_dict.get("roll", 0.0)),
            float(transform_dict.get("pitch", 0.0)),
            float(transform_dict.get("yaw", 0.0)),
        )
        self.R_inv = self.R.T
        self.yaw_offset = float(transform_dict.get("yaw", 0.0))

    def world_to_map(
        self, x: float, y: float, z: float, qx: float, qy: float, qz: float, qw: float
    ) -> Tuple[float, float, float, float]:
        pw = np.array([x, y, z], dtype=np.float64)
        pm = self.R @ pw + self.t
        R_pose_map = self.R @ quat_xyzw_to_matrix(qx, qy, qz, qw)
        yaw_map = math.atan2(float(R_pose_map[1, 0]), float(R_pose_map[0, 0]))
        return float(pm[0]), float(pm[1]), float(pm[2]), yaw_map

    def map_to_world_pose(
        self, mx: float, my: float, mz: float, myaw: float
    ) -> Tuple[float, float, float, float]:
        pm = np.array([mx, my, mz], dtype=np.float64)
        pw = self.R_inv @ (pm - self.t)
        wyaw = wrap_angle(myaw - self.yaw_offset)
        return float(pw[0]), float(pw[1]), float(pw[2]), wyaw


@dataclass
class ObstacleGeom2D:
    name: str
    gtype: str  # "box" or "cylinder"
    cx: float
    cy: float
    hx: float  # box half-x or cylinder radius
    hy: float  # box half-y or cylinder radius
    z_top: float
    is_unknown: bool
    cos_yaw: float = 1.0
    sin_yaw: float = 0.0


class SceneGeometry:
    """Independent 2D/2.5D obstacle geometry parsed from MuJoCo XML for raycasting & clearance."""

    def __init__(self, xml_path: Path) -> None:
        self.xml_path = xml_path
        self.obstacles: List[ObstacleGeom2D] = []
        self.unknown_obstacles: List[ObstacleGeom2D] = []
        self._load_recursive(xml_path)

        # Pre-pack numpy arrays for fast vectorized raycasting & distance checks
        boxes = [g for g in self.obstacles if g.gtype == "box"]
        cyls = [g for g in self.obstacles if g.gtype == "cylinder"]
        self.box_c = np.array([[g.cx, g.cy] for g in boxes], dtype=np.float64) if boxes else np.empty((0, 2))
        self.box_h = np.array([[g.hx, g.hy] for g in boxes], dtype=np.float64) if boxes else np.empty((0, 2))
        self.box_cos = np.array([g.cos_yaw for g in boxes], dtype=np.float64) if boxes else np.empty((0,))
        self.box_sin = np.array([g.sin_yaw for g in boxes], dtype=np.float64) if boxes else np.empty((0,))
        self.box_names = [g.name for g in boxes]

        self.cyl_c = np.array([[g.cx, g.cy] for g in cyls], dtype=np.float64) if cyls else np.empty((0, 2))
        self.cyl_r = np.array([g.hx for g in cyls], dtype=np.float64) if cyls else np.empty((0,))
        self.cyl_names = [g.name for g in cyls]

    def _load_recursive(self, xml_path: Path) -> None:
        if not xml_path.is_file():
            return
        root = ET.parse(xml_path).getroot()
        for inc in root.findall("include"):
            rel = inc.attrib.get("file", "")
            if rel:
                self._load_recursive(xml_path.parent / rel)
        for g in root.findall("geom"):
            name = g.attrib.get("name", "")
            if (
                name == "ground_plane"
                or name.startswith("d_ramp_")
                or name == "d_deck_platform"
            ):
                continue
            gtype = g.attrib.get("type", "box")
            if gtype not in ("box", "cylinder"):
                continue
            pos = np.fromstring(g.attrib.get("pos", "0 0 0"), sep=" ")
            size = np.fromstring(g.attrib.get("size", "0 0 0"), sep=" ")
            if pos.size < 3 or size.size < 2:
                continue
            yaw = 0.0
            if "quat" in g.attrib:
                q = np.fromstring(g.attrib["quat"], sep=" ")
                if q.size == 4:
                    # MuJoCo quat is w x y z
                    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
                    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            if gtype == "box" and size.size >= 3:
                hx, hy, hz = float(size[0]), float(size[1]), float(size[2])
            else:
                hx, hy, hz = float(size[0]), float(size[0]), float(size[1])
            geom = ObstacleGeom2D(
                name=name,
                gtype=gtype,
                cx=float(pos[0]),
                cy=float(pos[1]),
                hx=hx,
                hy=hy,
                z_top=float(pos[2]) + hz,
                is_unknown=name.startswith("unk_"),
                cos_yaw=math.cos(yaw),
                sin_yaw=math.sin(yaw),
            )
            self.obstacles.append(geom)
            if geom.is_unknown:
                self.unknown_obstacles.append(geom)

    def min_surface_distance_xy(self, wx: float, wy: float) -> Tuple[float, str]:
        """Exact Euclidean distance from point (wx, wy) to nearest obstacle surface (0 if inside)."""
        best_d = math.inf
        best_name = ""
        if self.box_c.shape[0] > 0:
            dx = wx - self.box_c[:, 0]
            dy = wy - self.box_c[:, 1]
            lx = self.box_cos * dx + self.box_sin * dy
            ly = -self.box_sin * dx + self.box_cos * dy
            ox = np.maximum(0.0, np.abs(lx) - self.box_h[:, 0])
            oy = np.maximum(0.0, np.abs(ly) - self.box_h[:, 1])
            ds = np.hypot(ox, oy)
            idx = int(np.argmin(ds))
            if float(ds[idx]) < best_d:
                best_d = float(ds[idx])
                best_name = self.box_names[idx]
        if self.cyl_c.shape[0] > 0:
            ds = np.maximum(0.0, np.hypot(wx - self.cyl_c[:, 0], wy - self.cyl_c[:, 1]) - self.cyl_r)
            idx = int(np.argmin(ds))
            if float(ds[idx]) < best_d:
                best_d = float(ds[idx])
                best_name = self.cyl_names[idx]
        return best_d, best_name

    def points_inside_obstacles(self, pts_xy: np.ndarray) -> np.ndarray:
        """Boolean mask (N,) True where points fall inside any obstacle."""
        n = pts_xy.shape[0]
        inside = np.zeros(n, dtype=bool)
        if n == 0:
            return inside
        if self.box_c.shape[0] > 0:
            dx = pts_xy[:, None, 0] - self.box_c[None, :, 0]
            dy = pts_xy[:, None, 1] - self.box_c[None, :, 1]
            lx = dx * self.box_cos[None, :] + dy * self.box_sin[None, :]
            ly = -dx * self.box_sin[None, :] + dy * self.box_cos[None, :]
            hit = (np.abs(lx) <= self.box_h[None, :, 0]) & (np.abs(ly) <= self.box_h[None, :, 1])
            inside |= np.any(hit, axis=1)
        if self.cyl_c.shape[0] > 0:
            dx = pts_xy[:, None, 0] - self.cyl_c[None, :, 0]
            dy = pts_xy[:, None, 1] - self.cyl_c[None, :, 1]
            hit = (dx * dx + dy * dy) <= (self.cyl_r[None, :] ** 2)
            inside |= np.any(hit, axis=1)
        return inside

    def raycast_2d(
        self, ox: float, oy: float, dirs_xy: np.ndarray, max_range: float
    ) -> np.ndarray:
        """Vectorized 2D raycast from (ox, oy) along unit directions (M, 2). Returns hit dists (M,)."""
        m = dirs_xy.shape[0]
        best = np.full(m, float(max_range), dtype=np.float64)
        if m == 0:
            return best

        # Ray-vs-OBB (slab method)
        if self.box_c.shape[0] > 0:
            # Origin relative to each box center, rotated into box local frame -> (B,)
            rel_x = ox - self.box_c[:, 0]
            rel_y = oy - self.box_c[:, 1]
            lo_x = self.box_cos * rel_x + self.box_sin * rel_y  # (B,)
            lo_y = -self.box_sin * rel_x + self.box_cos * rel_y  # (B,)

            # Directions rotated into each box local frame -> (M, B)
            dx = dirs_xy[:, 0:1]
            dy = dirs_xy[:, 1:2]
            ld_x = dx * self.box_cos[None, :] + dy * self.box_sin[None, :]
            ld_y = -dx * self.box_sin[None, :] + dy * self.box_cos[None, :]

            eps = 1e-12
            safe_x = np.where(np.abs(ld_x) < eps, np.where(ld_x >= 0.0, eps, -eps), ld_x)
            safe_y = np.where(np.abs(ld_y) < eps, np.where(ld_y >= 0.0, eps, -eps), ld_y)

            tx1 = (-self.box_h[None, :, 0] - lo_x[None, :]) / safe_x
            tx2 = (self.box_h[None, :, 0] - lo_x[None, :]) / safe_x
            ty1 = (-self.box_h[None, :, 1] - lo_y[None, :]) / safe_y
            ty2 = (self.box_h[None, :, 1] - lo_y[None, :]) / safe_y

            tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
            tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
            valid = (tmax >= np.maximum(tmin, 0.0)) & (tmin >= 0.0) & (tmin < max_range)
            t_hit = np.where(valid, tmin, max_range)
            best = np.minimum(best, np.min(t_hit, axis=1))

        # Ray-vs-Cylinder (circle in 2D)
        if self.cyl_c.shape[0] > 0:
            oc_x = ox - self.cyl_c[:, 0]  # (C,)
            oc_y = oy - self.cyl_c[:, 1]  # (C,)
            b = dirs_xy[:, 0:1] * oc_x[None, :] + dirs_xy[:, 1:2] * oc_y[None, :]  # (M, C)
            c = (oc_x * oc_x + oc_y * oc_y - self.cyl_r * self.cyl_r)[None, :]  # (1, C)
            disc = b * b - c
            valid_d = disc >= 0.0
            sqrt_d = np.sqrt(np.maximum(disc, 0.0))
            t_cand = -b - sqrt_d
            valid = valid_d & (t_cand >= 0.0) & (t_cand < max_range)
            t_hit = np.where(valid, t_cand, max_range)
            best = np.minimum(best, np.min(t_hit, axis=1))

        return best

    def sector_raycast_visibility(
        self,
        origin_world: Tuple[float, float, float, float],
        half_angle_rad: float,
        min_range: float,
        max_range: float,
        num_angles: int,
        num_rings: int,
        own_sensor_live: bool,
        peer_world: Optional[Tuple[float, float, float, float]] = None,
        peer_sensor_live: bool = False,
        sensor_max_range: float = 20.0,
    ) -> Tuple[float, float, float]:
        """
        Compute reference-grid forward-sector visibility via independent 2D raycasting.
        Returns: (geo_los_own, geo_eff_own, geo_eff_combined).
        """
        ox, oy, _, oyaw = origin_world
        angles = np.linspace(-half_angle_rad, half_angle_rad, num_angles, dtype=np.float64)
        rings = np.linspace(min_range, max_range, num_rings, dtype=np.float64)

        world_ang = oyaw + angles
        dirs = np.column_stack((np.cos(world_ang), np.sin(world_ang)))  # (A, 2)
        own_hits = self.raycast_2d(ox, oy, dirs, max_range=max_range + 0.5)  # (A,)

        # Build (A * R, 2) reference cell centers
        pts_x = ox + dirs[:, 0:1] * rings[None, :]  # (A, R)
        pts_y = oy + dirs[:, 1:2] * rings[None, :]  # (A, R)
        pts_xy = np.column_stack((pts_x.ravel(), pts_y.ravel()))

        free_mask = ~self.points_inside_obstacles(pts_xy)
        n_free = int(np.count_nonzero(free_mask))
        if n_free == 0:
            return 0.0, 0.0, 0.0

        # Own geometric LOS: cell visible if ring <= hit_dist + small surface tolerance
        own_vis_2d = rings[None, :] <= (own_hits[:, None] + 0.15)
        own_los_mask = own_vis_2d.ravel() & free_mask
        geo_los_own = float(np.count_nonzero(own_los_mask)) / float(n_free)

        own_eff_mask = own_los_mask if own_sensor_live else np.zeros_like(own_los_mask)
        geo_eff_own = geo_los_own if own_sensor_live else 0.0

        comb_mask = own_eff_mask.copy()
        if peer_world is not None and peer_sensor_live:
            px, py, _, _ = peer_world
            # Only cast rays from peer to free cells not yet covered by own_eff_mask
            need_idx = np.flatnonzero(free_mask & (~comb_mask))
            if need_idx.size > 0:
                targets = pts_xy[need_idx]
                vx = targets[:, 0] - px
                vy = targets[:, 1] - py
                dists = np.hypot(vx, vy)
                in_rng = (dists > 1e-4) & (dists <= sensor_max_range)
                if np.any(in_rng):
                    sub_idx = need_idx[in_rng]
                    sub_dists = dists[in_rng]
                    pdirs = np.column_stack((vx[in_rng] / sub_dists, vy[in_rng] / sub_dists))
                    phits = self.raycast_2d(px, py, pdirs, max_range=sensor_max_range)
                    seen_by_peer = sub_dists <= (phits + 0.15)
                    comb_mask[sub_idx[seen_by_peer]] = True

        geo_eff_combined = float(np.count_nonzero(comb_mask)) / float(n_free)
        return geo_los_own, geo_eff_own, geo_eff_combined

    def check_visible_unknown_obstacles(
        self,
        origin_world: Tuple[float, float, float, float],
        max_range: float,
    ) -> List[Tuple[str, float]]:
        """Return list of (unk_geom_name, center_dist_m) within max_range with clear LOS."""
        if not self.unknown_obstacles:
            return []
        ox, oy, _, _ = origin_world
        cands = []
        dirs = []
        dists = []
        for g in self.unknown_obstacles:
            dx = g.cx - ox
            dy = g.cy - oy
            d = math.hypot(dx, dy)
            if 0.05 < d <= max_range:
                cands.append((g, d))
                dirs.append((dx / d, dy / d))
                dists.append(d)
        if not cands:
            return []
        hits = self.raycast_2d(ox, oy, np.asarray(dirs, dtype=np.float64), max_range=max_range + 0.5)
        visible: List[Tuple[str, float]] = []
        for (g, d), hit_d in zip(cands, hits):
            margin = max(g.hx, g.hy) + 0.15
            if hit_d >= max(0.0, d - margin):
                visible.append((g.name, d))
        return visible


@dataclass
class TaskLedgerEntry:
    task_id: int
    preferred_robot: str = ""
    initial_assigned_robot: str = ""
    final_assigned_robot: str = ""
    failed_robots: List[str] = field(default_factory=list)
    last_status: int = MissionTask.PENDING
    target_xy: Tuple[float, float] = (0.0, 0.0)
    target_yaw: float = 0.0
    assigned_t: Optional[float] = None
    reassigned_t: Optional[float] = None
    completed_t: Optional[float] = None
    completion_count: int = 0
    goal_pos_err_m: Optional[float] = None
    goal_yaw_err_rad: Optional[float] = None


@dataclass
class RobotTracker:
    name: str
    collision_radius_m: float
    # Poses in map frame: (stamp, x, y, z, yaw)
    est_poses: List[Tuple[float, float, float, float, float]] = field(default_factory=list)
    gt_stamps: List[float] = field(default_factory=list)
    gt_poses: List[Tuple[float, float, float, float]] = field(default_factory=list)
    latest_est: Optional[Tuple[float, float, float, float]] = None
    latest_gt: Optional[Tuple[float, float, float, float]] = None
    latest_gt_world: Optional[Tuple[float, float, float, float]] = None
    gt_frame_id: str = ""
    gt_scene_transform_applied: bool = False

    # Path length & E00a/b kinematics
    gt_path_length_m: float = 0.0
    est_path_length_m: float = 0.0
    prev_gt_xy: Optional[Tuple[float, float]] = None
    prev_est_xy: Optional[Tuple[float, float]] = None
    motion_dir: int = 0  # -1 reverse, 0 idle, +1 forward
    reverse_count: int = 0
    waiting_time_sec: float = 0.0
    active_task_id: int = 0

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
    latest_cmd_vx: float = 0.0
    latest_cmd_wz: float = 0.0

    # Stop tracking (cmd zero vs chassis measured stop)
    cmd_zero_after_fault_t: Optional[float] = None
    chassis_stop_after_fault_t: Optional[float] = None
    fault_start_gt_xy: Optional[Tuple[float, float]] = None
    stopping_distance_m: Optional[float] = None
    still_since_t: Optional[float] = None
    latest_motion_stopped: bool = False

    # Local & external point clouds for diagnostics + angular bin hit ratio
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

    # Independent geometric raycast visibility
    geo_los_own_all: List[float] = field(default_factory=list)
    geo_eff_own_all: List[float] = field(default_factory=list)
    geo_eff_comb_all: List[float] = field(default_factory=list)
    geo_eff_own_fault: List[float] = field(default_factory=list)
    geo_eff_comb_fault: List[float] = field(default_factory=list)
    latest_geo_eff_own: float = 0.0
    latest_geo_eff_comb: float = 0.0
    first_seen_unk_own: Dict[str, Dict[str, float]] = field(default_factory=dict)
    first_seen_unk_comb: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # MuJoCo contact ground-truth collisions
    sim_collision_seen: bool = False
    sim_collision_events: int = 0
    in_sim_collision: bool = False
    last_sim_collision_t: float = -1e9
    sim_collision_details: List[Dict[str, Any]] = field(default_factory=list)
    last_sim_collision_detail_t: float = -1e9
    last_sim_collision_detail_sig: Optional[Tuple[Any, ...]] = None

    # Geometric contour clearance (from MuJoCo XML + GT pose)
    min_geo_obstacle_clearance_m: float = math.inf
    min_geo_obstacle_name: str = ""

    # Point-cloud proximity diagnostics (kept separate from MuJoCo GT collisions)
    min_pc_obstacle_clearance_m: float = math.inf
    pc_proximity_events: int = 0
    in_pc_proximity: bool = False
    last_pc_proximity_t: float = -1e9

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
        self.gt_dir = self.output_dir / "ground_truth"
        self.gt_dir.mkdir(parents=True, exist_ok=True)

        self.start_wall = time.monotonic()
        self.start_ros: Optional[float] = None
        self.finished = False
        self.finish_reason = "interrupted"

        self.sector_half_rad = math.radians(args.sector_half_angle_deg)
        self.sector_min_r = float(args.sector_min_range_m)
        self.sector_max_r = float(args.sector_max_range_m)
        self.sector_bins = int(args.sector_bins)
        self.sector_rings = int(args.sector_rings)
        self.cloud_stale_sec = float(args.cloud_stale_sec)

        # Load scene_meta.json (world -> map transform) and MuJoCo XML geometry
        self.scene_transform: Optional[SceneTransform] = None
        self.scene_geometry: Optional[SceneGeometry] = None
        self.scene_meta_path: Optional[Path] = Path(args.scene_meta) if args.scene_meta else None
        xml_path: Optional[Path] = Path(args.scene_xml) if args.scene_xml else None
        if self.scene_meta_path and self.scene_meta_path.is_file():
            meta = json.loads(self.scene_meta_path.read_text(encoding="utf-8"))
            if isinstance(meta.get("transform"), dict):
                self.scene_transform = SceneTransform(meta["transform"])
            if xml_path is None and meta.get("xml"):
                cand = self.scene_meta_path.parent / str(meta["xml"])
                if cand.is_file():
                    xml_path = cand
        if xml_path and xml_path.is_file():
            self.scene_geometry = SceneGeometry(xml_path)

        radii = {
            "ackermann": float(args.ackermann_collision_radius_m),
            "diff_drive": float(args.diff_drive_collision_radius_m),
        }
        self.trackers: Dict[str, RobotTracker] = {
            r: RobotTracker(name=r, collision_radius_m=radii.get(r, 0.465))
            for r in self.robots
        }

        # Inter-robot clearance
        self.min_peer_distance_m: float = math.inf
        self.min_peer_contour_clearance_m: float = math.inf
        self.peer_geo_overlap_events: int = 0
        self.in_peer_geo_overlap: bool = False

        # Cooperative payload bandwidth tracking (overall & fault window)
        self.bw_window: Deque[Tuple[float, int]] = deque()
        self.bw_samples_kbps: List[float] = []
        self.bw_samples_fault_kbps: List[float] = []
        self.bw_total_bytes: int = 0
        self.bw_total_msgs: int = 0
        self.bw_fault_bytes: int = 0
        self.bw_fault_msgs: int = 0
        self.bw_by_topic: Dict[str, Dict[str, int]] = {}
        self.bw_fault_by_topic: Dict[str, Dict[str, int]] = {}

        # Real OS network interface traffic (/proc/net/dev)
        self.net_ifaces = [x.strip() for x in args.net_ifaces.split(",") if x.strip()]
        self.net_prev_snapshot: Dict[str, Tuple[int, int]] = read_proc_net_dev(self.net_ifaces)
        self.net_overall: Dict[str, Dict[str, int]] = {
            i: {"rx_bytes": 0, "tx_bytes": 0} for i in self.net_prev_snapshot
        }
        self.net_fault: Dict[str, Dict[str, int]] = {
            i: {"rx_bytes": 0, "tx_bytes": 0} for i in self.net_prev_snapshot
        }
        self.net_1s_window: Deque[Tuple[float, int]] = deque()
        self.net_samples_kbps: List[float] = []
        self.net_samples_fault_kbps: List[float] = []
        self.any_fault_active_sec: float = 0.0
        self.last_sample_t: Optional[float] = None

        # Mission & per-task ledger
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
        self.task_ledger: Dict[int, TaskLedgerEntry] = {}

        # Events CSV (unified sim clock)
        self.events_path = self.output_dir / "events.csv"
        self.events_file = self.events_path.open("w", newline="", encoding="utf-8")
        self.events_writer = csv.writer(self.events_file)
        self.events_writer.writerow(["t_sim_sec", "t_elapsed_sec", "robot", "event_type", "detail_json"])

        # Timeseries CSV
        self.ts_path = self.output_dir / "timeseries.csv"
        self.ts_file = self.ts_path.open("w", newline="", encoding="utf-8")
        self.ts_writer = csv.writer(self.ts_file)
        header = [
            "t_sec",
            "t_sim_sec",
            "mission_status",
            "completed_tasks",
            "total_tasks",
            "bw_kbps",
            "net_kbps",
            "peer_dist_m",
            "peer_clearance_m",
        ]
        for r in self.robots:
            header.extend(
                [
                    f"{r}_vx",
                    f"{r}_ax",
                    f"{r}_jerk",
                    f"{r}_own_cov",
                    f"{r}_comb_cov",
                    f"{r}_geo_eff_own",
                    f"{r}_geo_eff_comb",
                    f"{r}_sim_collision",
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
        self._subs.append(self.create_subscription(Log, "/rosout", self._on_rosout, 50))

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
            self._subs.append(
                self.create_subscription(
                    Twist,
                    f"{prefix}/cmd_vel",
                    lambda msg, name=r: self._on_cmd_vel(name, msg),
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
                        reliable_qos(10),
                    )
                )
            if args.collision_detail_topic_template:
                det_topic = args.collision_detail_topic_template.format(robot=r)
                self._subs.append(
                    self.create_subscription(
                        String,
                        det_topic,
                        lambda msg, name=r: self._on_sim_collision_detail(name, msg),
                        reliable_qos(20),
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

        self._start_event_logged = False
        self._start_event_detail = {"scenario": args.scenario, "run_id": args.run_id}
        self.sample_timer = self.create_timer(0.1, self._on_sample_tick)
        self.get_logger().info(
            f"coop_eval_recorder started: robots={self.robots}, out={self.output_dir}, "
            f"gt_tpl={args.gt_topic_template}, col_tpl={args.collision_topic_template}, "
            f"scene_tf={'yes' if self.scene_transform else 'no'}, "
            f"scene_xml={'yes' if self.scene_geometry else 'no'}"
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

    def _any_fault_active(self) -> bool:
        return any(tr.fault_active for tr in self.trackers.values())

    def _log_event(self, robot: str, event_type: str, detail: Optional[Dict[str, Any]] = None) -> None:
        now = self._now_sec()
        elapsed = self._elapsed_sec()
        if not self._start_event_logged and event_type != "recorder_start":
            self._start_event_logged = True
            self.events_writer.writerow(
                [
                    f"{now:.4f}",
                    f"{elapsed:.4f}",
                    "system",
                    "recorder_start",
                    json.dumps(self._start_event_detail, ensure_ascii=False, separators=(",", ":")),
                ]
            )
        if event_type == "recorder_start":
            self._start_event_logged = True
        self.events_writer.writerow(
            [
                f"{now:.4f}",
                f"{elapsed:.4f}",
                robot,
                event_type,
                json.dumps(detail or {}, ensure_ascii=False, separators=(",", ":")),
            ]
        )

    def _record_bw(self, topic: str, nbytes: int) -> None:
        now = self._now_sec()
        self.bw_total_bytes += nbytes
        self.bw_total_msgs += 1
        self.bw_window.append((now, nbytes))
        entry = self.bw_by_topic.setdefault(topic, {"bytes": 0, "msgs": 0})
        entry["bytes"] += nbytes
        entry["msgs"] += 1
        if self._any_fault_active():
            self.bw_fault_bytes += nbytes
            self.bw_fault_msgs += 1
            fentry = self.bw_fault_by_topic.setdefault(topic, {"bytes": 0, "msgs": 0})
            fentry["bytes"] += nbytes
            fentry["msgs"] += 1

    def _current_bw_kbps(self) -> float:
        now = self._now_sec()
        cutoff = now - 1.0
        while self.bw_window and self.bw_window[0][0] < cutoff:
            self.bw_window.popleft()
        window_bytes = sum(b for _, b in self.bw_window)
        return float(window_bytes) / 1024.0

    def _sample_net_dev(self, now: float, fault_active: bool) -> float:
        snap = read_proc_net_dev(self.net_ifaces)
        step_bytes = 0
        for iface, (rx, tx) in snap.items():
            prev = self.net_prev_snapshot.get(iface)
            if prev is not None:
                drx = max(0, rx - prev[0])
                dtx = max(0, tx - prev[1])
                ov = self.net_overall.setdefault(iface, {"rx_bytes": 0, "tx_bytes": 0})
                ov["rx_bytes"] += drx
                ov["tx_bytes"] += dtx
                step_bytes += drx + dtx
                if fault_active:
                    fv = self.net_fault.setdefault(iface, {"rx_bytes": 0, "tx_bytes": 0})
                    fv["rx_bytes"] += drx
                    fv["tx_bytes"] += dtx
        self.net_prev_snapshot = snap
        self.net_1s_window.append((now, step_bytes))
        cutoff = now - 1.0
        while self.net_1s_window and self.net_1s_window[0][0] < cutoff:
            self.net_1s_window.popleft()
        return float(sum(b for _, b in self.net_1s_window)) / 1024.0

    def _on_loc_odom(self, name: str, msg: Odometry) -> None:
        tr = self.trackers[name]
        t = stamp_to_sec(msg.header.stamp)
        if t <= 0.0:
            t = self._now_sec()
        p = msg.pose.pose.position
        yaw = yaw_from_quat(msg.pose.pose.orientation)
        if not (math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z)):
            return
        if tr.prev_est_xy is not None:
            ds = math.hypot(p.x - tr.prev_est_xy[0], p.y - tr.prev_est_xy[1])
            if ds < 2.0:
                tr.est_path_length_m += ds
        tr.prev_est_xy = (p.x, p.y)
        tr.latest_est = (p.x, p.y, p.z, yaw)
        tr.est_poses.append((t, p.x, p.y, p.z, yaw))

    def _on_gt_odom(self, name: str, msg: Odometry) -> None:
        tr = self.trackers[name]
        t = stamp_to_sec(msg.header.stamp)
        if t <= 0.0:
            t = self._now_sec()
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        if not (math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z)):
            return
        fid = (msg.header.frame_id or "").strip().lstrip("/")
        tr.gt_frame_id = fid
        raw_yaw = yaw_from_quat(q)

        if fid != "map" and self.scene_transform is not None:
            mx, my, mz, myaw = self.scene_transform.world_to_map(
                p.x, p.y, p.z, q.x, q.y, q.z, q.w
            )
            tr.latest_gt_world = (p.x, p.y, p.z, raw_yaw)
            tr.gt_scene_transform_applied = True
        else:
            mx, my, mz, myaw = float(p.x), float(p.y), float(p.z), raw_yaw
            if self.scene_transform is not None:
                tr.latest_gt_world = self.scene_transform.map_to_world_pose(mx, my, mz, myaw)
            else:
                tr.latest_gt_world = (mx, my, mz, myaw)

        if tr.prev_gt_xy is not None:
            ds = math.hypot(mx - tr.prev_gt_xy[0], my - tr.prev_gt_xy[1])
            if ds < 2.0:
                tr.gt_path_length_m += ds
        tr.prev_gt_xy = (mx, my)
        tr.latest_gt = (mx, my, mz, myaw)
        if not tr.gt_stamps or t >= tr.gt_stamps[-1]:
            tr.gt_stamps.append(t)
            tr.gt_poses.append((mx, my, mz, myaw))

        # Exact geometric obstacle clearance in world frame
        if self.scene_geometry is not None and tr.latest_gt_world is not None:
            surf_d, obs_name = self.scene_geometry.min_surface_distance_xy(
                tr.latest_gt_world[0], tr.latest_gt_world[1]
            )
            contour_clear = surf_d - tr.collision_radius_m
            if contour_clear < tr.min_geo_obstacle_clearance_m:
                tr.min_geo_obstacle_clearance_m = contour_clear
                tr.min_geo_obstacle_name = obs_name

    def _on_cmd_vel(self, name: str, msg: Twist) -> None:
        tr = self.trackers[name]
        tr.latest_cmd_vx = float(msg.linear.x)
        tr.latest_cmd_wz = float(msg.angular.z)
        onset = tr.fault_first_onset_t or tr.degraded_stop_onset_t
        if (
            onset is not None
            and tr.cmd_zero_after_fault_t is None
            and abs(tr.latest_cmd_vx) < 1e-3
            and abs(tr.latest_cmd_wz) < 1e-3
        ):
            now = self._now_sec()
            if now >= onset:
                tr.cmd_zero_after_fault_t = now
                self._log_event(name, "cmd_vel_zero", {"since_onset_sec": round(now - onset, 4)})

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

        # Track forward/reverse gear changes with hysteresis (E00a reverse count)
        if vx > 0.08:
            if tr.motion_dir == -1:
                tr.reverse_count += 1
            tr.motion_dir = 1
        elif vx < -0.08:
            if tr.motion_dir == 1:
                tr.reverse_count += 1
            tr.motion_dir = -1

        # Track measured chassis stop after fault/degraded stop
        onset = tr.fault_first_onset_t or tr.degraded_stop_onset_t
        if onset is not None and tr.chassis_stop_after_fault_t is None and t >= onset:
            if abs(vx) < 0.02 and abs(wz) < 0.03:
                if tr.still_since_t is None:
                    tr.still_since_t = t
                elif (t - tr.still_since_t) >= 0.30:
                    tr.chassis_stop_after_fault_t = tr.still_since_t
                    if tr.fault_start_gt_xy is not None and tr.latest_gt is not None:
                        tr.stopping_distance_m = math.hypot(
                            tr.latest_gt[0] - tr.fault_start_gt_xy[0],
                            tr.latest_gt[1] - tr.fault_start_gt_xy[1],
                        )
                    self._log_event(
                        name,
                        "chassis_stopped",
                        {
                            "since_onset_sec": round(tr.chassis_stop_after_fault_t - onset, 4),
                            "stopping_distance_m": (
                                round(tr.stopping_distance_m, 4)
                                if tr.stopping_distance_m is not None
                                else None
                            ),
                        },
                    )
            else:
                tr.still_since_t = None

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

    def _check_pc_proximity(self, tr: RobotTracker, local_xy: np.ndarray, now: float) -> None:
        """Diagnostic near-point-cloud proximity (never mixed with MuJoCo contact GT)."""
        if local_xy.shape[0] == 0:
            return
        dists = np.hypot(local_xy[:, 0], local_xy[:, 1])
        valid = dists[dists > 0.05]
        if valid.size == 0:
            return
        min_d = float(np.min(valid))
        if min_d < tr.min_pc_obstacle_clearance_m:
            tr.min_pc_obstacle_clearance_m = min_d
        if min_d <= tr.collision_radius_m:
            if not tr.in_pc_proximity and (now - tr.last_pc_proximity_t) >= 1.0:
                tr.pc_proximity_events += 1
                tr.last_pc_proximity_t = now
            tr.in_pc_proximity = True
        elif min_d >= tr.collision_radius_m + 0.08:
            tr.in_pc_proximity = False

    def _on_sim_collision(self, name: str, msg: Bool) -> None:
        tr = self.trackers[name]
        tr.sim_collision_seen = True
        now = self._now_sec()
        if msg.data:
            if not tr.in_sim_collision:
                if (now - tr.last_sim_collision_t) >= 0.5:
                    tr.sim_collision_events += 1
                    tr.last_sim_collision_t = now
                self._log_event(name, "sim_collision_start", {"events": tr.sim_collision_events})
            tr.in_sim_collision = True
        else:
            if tr.in_sim_collision:
                self._log_event(name, "sim_collision_end", {})
            tr.in_sim_collision = False

    def _on_sim_collision_detail(self, name: str, msg: String) -> None:
        tr = self.trackers[name]
        tr.sim_collision_seen = True
        now = self._now_sec()
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            payload = {"raw": msg.data}
        sig = (
            (payload.get("type"), payload.get("geom1"), payload.get("geom2"))
            if isinstance(payload, dict)
            else (msg.data,)
        )
        changed = sig != tr.last_sim_collision_detail_sig
        if not changed and (now - tr.last_sim_collision_detail_t) < 0.5:
            return
        tr.last_sim_collision_detail_t = now
        tr.last_sim_collision_detail_sig = sig
        record = {
            "t_sim_sec": now,
            "t_elapsed_sec": self._elapsed_sec(),
            "robot": name,
            "detail": payload,
        }
        tr.sim_collision_details.append(record)
        self._log_event(name, "sim_collision_detail", payload if isinstance(payload, dict) else {"raw": msg.data})

    def _on_own_obs_cloud(self, name: str, msg: PointCloud2) -> None:
        tr = self.trackers[name]
        now = self._now_sec()
        pts = extract_xyz_numpy(msg)
        local_xy = cloud_to_robot_xy(pts, msg.header.frame_id, tr.active_pose())
        tr.latest_own_obs_xy = local_xy
        tr.latest_own_obs_t = now
        self._check_pc_proximity(tr, local_xy, now)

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
        self._check_pc_proximity(tr, local_xy, now)

    def _on_role_cmd(self, name: str, msg: CoopRoleCommand) -> None:
        self._record_bw(f"/{name}/coop/assist_command", 128)
        tr = self.trackers[name]
        new_role = int(msg.role)
        if new_role != tr.latest_role:
            self._log_event(
                name, "role_change", {"from": tr.latest_role, "to": new_role, "peer": msg.peer_robot_id}
            )
        tr.latest_role = new_role
        if new_role == CoopRoleCommand.DEGRADED_STOP and tr.degraded_stop_onset_t is None:
            tr.degraded_stop_onset_t = self._now_sec()
            if tr.fault_start_gt_xy is None and tr.latest_gt is not None:
                tr.fault_start_gt_xy = (tr.latest_gt[0], tr.latest_gt[1])

    def _on_safety_scale(self, name: str, msg: MppiSafetyScale) -> None:
        self._record_bw(f"/{name}/coop/mppi_safety_scale", 32)
        self.trackers[name].latest_speed_scale = float(msg.speed_limit_scale)

    def _on_health(self, name: str, msg: RobotHealthStatus) -> None:
        self._record_bw(f"/{name}/coop/health_status", 64 + len(msg.reason))
        tr = self.trackers[name]
        new_state = int(msg.health_state)
        if new_state != tr.latest_health_state:
            self._log_event(
                name,
                "health_state_change",
                {
                    "from": tr.latest_health_state,
                    "to": new_state,
                    "confidence": round(float(msg.confidence), 4),
                    "reason": msg.reason,
                },
            )
        tr.latest_health_state = new_state
        tr.latest_confidence = float(msg.confidence)

    def _on_motion_state(self, name: str, msg: MotionState) -> None:
        self._record_bw(f"/{name}/coop/motion_state", 32)
        tr = self.trackers[name]
        locked = bool(msg.locked)
        if locked != tr.latest_locked:
            self._log_event(
                name,
                "motion_locked" if locked else "motion_unlocked",
                {"stopped": bool(msg.stopped), "nav_permitted": bool(msg.nav_permitted)},
            )
        tr.latest_locked = locked
        tr.latest_motion_stopped = bool(msg.stopped)

    def _on_fault_status(self, name: str, msg: String) -> None:
        tr = self.trackers[name]
        now = self._now_sec()
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        mode = str(data.get("fault_mode", "none"))
        comms_deg = bool(data.get("comms_degrade_enabled", False))
        active = bool(data.get("active", False)) and (mode != "none" or comms_deg)
        if tr.last_fault_status_t is not None and tr.fault_active:
            tr.fault_active_sec += max(0.0, now - tr.last_fault_status_t)
        tr.last_fault_status_t = now
        if active and not tr.fault_active:
            if tr.fault_first_onset_t is None:
                tr.fault_first_onset_t = now
                if tr.latest_gt is not None:
                    tr.fault_start_gt_xy = (tr.latest_gt[0], tr.latest_gt[1])
            self._log_event(name, "fault_onset", {"fault_mode": mode})
        elif not active and tr.fault_active:
            tr.fault_last_end_t = now
            self._log_event(name, "fault_end", {"fault_mode": tr.fault_mode})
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
            tid = int(t.task_id)
            st = int(t.status)
            tx = float(t.target_pose.pose.position.x)
            ty = float(t.target_pose.pose.position.y)
            tyaw = yaw_from_quat(t.target_pose.pose.orientation)
            entry = self.task_ledger.get(tid)
            if entry is None:
                entry = TaskLedgerEntry(
                    task_id=tid,
                    preferred_robot=str(t.preferred_robot),
                    target_xy=(tx, ty),
                    target_yaw=tyaw,
                )
                self.task_ledger[tid] = entry

            assigned = str(t.assigned_robot)
            if assigned and not entry.initial_assigned_robot:
                entry.initial_assigned_robot = assigned
                entry.assigned_t = now
                self._log_event(assigned, "task_assigned", {"task_id": tid, "preferred": entry.preferred_robot})
            if assigned:
                entry.final_assigned_robot = assigned
            entry.failed_robots = list(t.failed_robots)

            if st != entry.last_status:
                if st == MissionTask.COMPLETED:
                    entry.completed_t = now
                    entry.completion_count += 1
                    assignee = entry.final_assigned_robot
                    if assignee in self.trackers:
                        pose = self.trackers[assignee].active_pose()
                        if pose is not None:
                            entry.goal_pos_err_m = math.hypot(pose[0] - tx, pose[1] - ty)
                            entry.goal_yaw_err_rad = abs(wrap_angle(pose[3] - tyaw))
                    self._log_event(
                        assignee or "unknown",
                        "task_completed",
                        {
                            "task_id": tid,
                            "pos_err_m": round(entry.goal_pos_err_m, 4) if entry.goal_pos_err_m is not None else None,
                            "yaw_err_rad": round(entry.goal_yaw_err_rad, 4) if entry.goal_yaw_err_rad is not None else None,
                        },
                    )
                elif st == MissionTask.REASSIGNED or (len(t.failed_robots) > 0 and entry.reassigned_t is None):
                    if entry.reassigned_t is None:
                        entry.reassigned_t = now
                        self._log_event(
                            assigned or "coordinator",
                            "task_reassigned",
                            {"task_id": tid, "failed_robots": list(t.failed_robots)},
                        )
                elif st == MissionTask.FAILED:
                    self._log_event(assigned or "coordinator", "task_failed", {"task_id": tid})
                entry.last_status = st

            if st == MissionTask.COMPLETED:
                completed += 1
            elif st == MissionTask.FAILED:
                failed += 1
            elif st == MissionTask.CANCELED:
                canceled += 1
            elif st == MissionTask.REASSIGNED:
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
                self.trackers[v.robot_id].active_task_id = int(v.active_task_id)

        if msg.mission_status == MissionState.RUNNING and self.mission_start_t is None:
            self.mission_start_t = now
            self._log_event("coordinator", "mission_start", {"total_tasks": len(msg.tasks)})
        if (
            self.mission_start_t is not None
            and msg.mission_status
            in (MissionState.COMPLETED, MissionState.FAILED, MissionState.CANCELED)
            and self.mission_end_t is None
        ):
            self.mission_end_t = now
            self._log_event(
                "coordinator",
                "mission_terminal",
                {"status": int(msg.mission_status), "completed": completed, "total": len(msg.tasks)},
            )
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
        if not self._start_event_logged and self.get_clock().now().nanoseconds > 0:
            self._log_event("system", "recorder_start", self._start_event_detail)
        dt_tick = 0.1 if self.last_sample_t is None else max(0.0, min(1.0, now - self.last_sample_t))
        self.last_sample_t = now

        any_fault = self._any_fault_active()
        if any_fault:
            self.any_fault_active_sec += dt_tick

        bw_kbps = self._current_bw_kbps()
        self.bw_samples_kbps.append(bw_kbps)
        if any_fault:
            self.bw_samples_fault_kbps.append(bw_kbps)

        net_kbps = self._sample_net_dev(now, any_fault)
        self.net_samples_kbps.append(net_kbps)
        if any_fault:
            self.net_samples_fault_kbps.append(net_kbps)

        # Inter-robot center distance & contour clearance
        peer_dist = math.nan
        peer_clear = math.nan
        if len(self.robots) >= 2:
            p0 = self.trackers[self.robots[0]].active_pose()
            p1 = self.trackers[self.robots[1]].active_pose()
            if p0 is not None and p1 is not None:
                peer_dist = math.hypot(p0[0] - p1[0], p0[1] - p1[1])
                min_safe = (
                    self.trackers[self.robots[0]].collision_radius_m
                    + self.trackers[self.robots[1]].collision_radius_m
                )
                peer_clear = peer_dist - min_safe
                if peer_dist < self.min_peer_distance_m:
                    self.min_peer_distance_m = peer_dist
                if peer_clear < self.min_peer_contour_clearance_m:
                    self.min_peer_contour_clearance_m = peer_clear
                if peer_clear <= 0.0:
                    if not self.in_peer_geo_overlap:
                        self.peer_geo_overlap_events += 1
                    self.in_peer_geo_overlap = True
                elif peer_clear >= 0.10:
                    self.in_peer_geo_overlap = False

        row: List[Any] = [
            f"{elapsed:.3f}",
            f"{now:.3f}",
            self.mission_status,
            self.mission_completed,
            self.mission_total_tasks,
            f"{bw_kbps:.3f}",
            f"{net_kbps:.3f}",
            f"{peer_dist:.3f}" if math.isfinite(peer_dist) else "",
            f"{peer_clear:.3f}" if math.isfinite(peer_clear) else "",
        ]

        # Precompute sensor live flags for each robot
        own_live_map: Dict[str, bool] = {}
        for r in self.robots:
            tr = self.trackers[r]
            own_live_map[r] = (
                ((now - tr.latest_own_obs_t) <= self.cloud_stale_sec and tr.latest_own_obs_xy.size > 0)
                or ((now - tr.latest_own_gnd_t) <= self.cloud_stale_sec and tr.latest_own_gnd_xy.size > 0)
            )

        for r in self.robots:
            tr = self.trackers[r]

            # Waiting time accumulation (E00b)
            if (
                self.mission_status == MissionState.RUNNING
                and tr.active_task_id > 0
                and abs(tr.latest_vx) < 0.03
                and abs(tr.latest_wz) < 0.05
            ):
                tr.waiting_time_sec += dt_tick

            # 1) Point-cloud angular-bin hit ratio (diagnostic)
            own_parts = []
            if (now - tr.latest_own_obs_t) <= self.cloud_stale_sec and tr.latest_own_obs_xy.size > 0:
                own_parts.append(tr.latest_own_obs_xy)
            if (now - tr.latest_own_gnd_t) <= self.cloud_stale_sec and tr.latest_own_gnd_xy.size > 0:
                own_parts.append(tr.latest_own_gnd_xy)
            own_xy = np.vstack(own_parts) if own_parts else np.empty((0, 2), dtype=np.float32)

            comb_parts = list(own_parts)
            ext_live = (now - tr.latest_ext_obs_t) <= self.cloud_stale_sec and tr.latest_ext_obs_xy.size > 0
            if ext_live:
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

            # 2) Independent 2D geometric raycast visibility (paper-grade reference)
            geo_eff_own = 0.0
            geo_eff_comb = 0.0
            if self.scene_geometry is not None and tr.latest_gt_world is not None:
                peer_name = next((p for p in self.robots if p != r), None)
                peer_world = self.trackers[peer_name].latest_gt_world if peer_name else None
                peer_live = bool(peer_name and own_live_map.get(peer_name, False))
                geo_los_own, geo_eff_own, geo_eff_comb = self.scene_geometry.sector_raycast_visibility(
                    tr.latest_gt_world,
                    self.sector_half_rad,
                    self.sector_min_r,
                    self.sector_max_r,
                    self.sector_bins,
                    self.sector_rings,
                    own_sensor_live=own_live_map[r],
                    peer_world=peer_world,
                    peer_sensor_live=peer_live,
                )
                tr.geo_los_own_all.append(geo_los_own)
                tr.geo_eff_own_all.append(geo_eff_own)
                tr.geo_eff_comb_all.append(geo_eff_comb)
                if tr.fault_active:
                    tr.geo_eff_own_fault.append(geo_eff_own)
                    tr.geo_eff_comb_fault.append(geo_eff_comb)

                # First-seen distance/time of runtime unknown obstacles
                if own_live_map[r]:
                    for oname, odist in self.scene_geometry.check_visible_unknown_obstacles(
                        tr.latest_gt_world, max_range=12.0
                    ):
                        if oname not in tr.first_seen_unk_own:
                            tr.first_seen_unk_own[oname] = {
                                "t_sim_sec": now,
                                "t_elapsed_sec": elapsed,
                                "dist_m": odist,
                            }
                            self._log_event(
                                r,
                                "first_unk_obstacle_seen_own",
                                {"obstacle": oname, "dist_m": round(odist, 3)},
                            )
                        if oname not in tr.first_seen_unk_comb:
                            tr.first_seen_unk_comb[oname] = {
                                "t_sim_sec": now,
                                "t_elapsed_sec": elapsed,
                                "dist_m": odist,
                                "observer": r,
                            }
                if peer_world is not None and peer_live and peer_name is not None:
                    for oname, _ in self.scene_geometry.check_visible_unknown_obstacles(
                        peer_world, max_range=12.0
                    ):
                        if oname not in tr.first_seen_unk_comb:
                            # Distance measured from assisted robot to obstacle
                            g = next((x for x in self.scene_geometry.unknown_obstacles if x.name == oname), None)
                            if g is not None:
                                rdist = math.hypot(
                                    g.cx - tr.latest_gt_world[0], g.cy - tr.latest_gt_world[1]
                                )
                                tr.first_seen_unk_comb[oname] = {
                                    "t_sim_sec": now,
                                    "t_elapsed_sec": elapsed,
                                    "dist_m": rdist,
                                    "observer": peer_name,
                                }
                                self._log_event(
                                    r,
                                    "first_unk_obstacle_seen_peer",
                                    {"obstacle": oname, "observer": peer_name, "dist_from_robot_m": round(rdist, 3)},
                                )

            tr.latest_geo_eff_own = geo_eff_own
            tr.latest_geo_eff_comb = geo_eff_comb

            row.extend(
                [
                    f"{tr.latest_vx:.4f}",
                    f"{tr.latest_ax:.4f}",
                    f"{tr.latest_jerk:.4f}",
                    f"{own_cov:.4f}",
                    f"{comb_cov:.4f}",
                    f"{geo_eff_own:.4f}",
                    f"{geo_eff_comb:.4f}",
                    int(tr.in_sim_collision),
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

    def _compute_ate(self, tr: RobotTracker, max_sync_dt: float = 0.1) -> Dict[str, Any]:
        total_est = len(tr.est_poses)
        total_gt = len(tr.gt_stamps)
        gt_coverage = (tr.gt_stamps[-1] - tr.gt_stamps[0]) if total_gt >= 2 else 0.0
        base = {
            "alignment_mode": "known_scene_meta" if tr.gt_scene_transform_applied else "identity",
            "gt_frame_id": tr.gt_frame_id,
            "max_sync_dt_sec": max_sync_dt,
            "est_samples": total_est,
            "gt_samples": total_gt,
            "gt_coverage_sec": gt_coverage,
            "matched_samples": 0,
            "matched_ratio": 0.0,
            "xy_rmse_m": None,
            "xy_mean_m": None,
            "xy_p95_m": None,
            "xy_max_m": None,
            "longitudinal_rmse_m": None,
            "xyz_rmse_m": None,
            "yaw_rmse_rad": None,
        }
        if not tr.est_poses or not tr.gt_stamps:
            return base

        xy_errs: List[float] = []
        long_errs: List[float] = []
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
            long_errs.append(abs(dx * math.cos(gyaw) + dy * math.sin(gyaw)))
            xyz_errs.append(math.sqrt(dx * dx + dy * dy + dz * dz))
            yaw_errs.append(abs(wrap_angle(eyaw - gyaw)))

        xy_st = safe_stats(xy_errs)
        base.update(
            {
                "matched_samples": len(xy_errs),
                "matched_ratio": float(len(xy_errs)) / float(total_est) if total_est > 0 else 0.0,
                "xy_rmse_m": rmse(xy_errs),
                "xy_mean_m": xy_st["mean"],
                "xy_p95_m": xy_st["p95"],
                "xy_max_m": xy_st["max"],
                "longitudinal_rmse_m": rmse(long_errs),
                "xyz_rmse_m": rmse(xyz_errs),
                "yaw_rmse_rad": rmse(yaw_errs),
            }
        )
        return base

    def _save_ground_truth_exports(self) -> None:
        # 1) Save aligned GT & estimated trajectories for offline replay/plotting
        traj_path = self.gt_dir / "trajectories.csv"
        with traj_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["robot", "source", "t_sim_sec", "x", "y", "z", "yaw"])
            for r, tr in self.trackers.items():
                for t, (x, y, z, yaw) in zip(tr.gt_stamps, tr.gt_poses):
                    w.writerow([r, "gt_map", f"{t:.4f}", f"{x:.5f}", f"{y:.5f}", f"{z:.5f}", f"{yaw:.5f}"])
                for t, x, y, z, yaw in tr.est_poses:
                    w.writerow([r, "est_map", f"{t:.4f}", f"{x:.5f}", f"{y:.5f}", f"{z:.5f}", f"{yaw:.5f}"])

        # 2) Save detailed MuJoCo collision event log
        col_path = self.gt_dir / "collision_events.json"
        all_details = {
            r: {
                "sim_collision_seen": tr.sim_collision_seen,
                "sim_collision_events": tr.sim_collision_events,
                "details": tr.sim_collision_details,
            }
            for r, tr in self.trackers.items()
        }
        col_path.write_text(json.dumps(all_details, indent=2, ensure_ascii=False), encoding="utf-8")

    def finalize_and_save(self) -> Dict[str, Any]:
        self._log_event("system", "recorder_stop", {"finish_reason": self.finish_reason})
        self.ts_file.flush()
        self.ts_file.close()
        self.events_file.flush()
        self.events_file.close()
        self._save_ground_truth_exports()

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

        # Determine collision ground-truth source
        use_sim_gt = any(tr.sim_collision_seen for tr in self.trackers.values())
        collision_source = "mujoco_contact_gt" if use_sim_gt else "pointcloud_fallback"

        robots_summary: Dict[str, Any] = {}
        any_collision = False
        total_collision_events = 0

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

            eff_col_events = tr.sim_collision_events if use_sim_gt else tr.pc_proximity_events
            if eff_col_events > 0:
                any_collision = True
            total_collision_events += eff_col_events

            onset = tr.fault_first_onset_t or tr.degraded_stop_onset_t
            cmd_zero_delay = (
                tr.cmd_zero_after_fault_t - onset
                if (onset is not None and tr.cmd_zero_after_fault_t is not None)
                else None
            )
            chassis_stop_delay = (
                tr.chassis_stop_after_fault_t - onset
                if (onset is not None and tr.chassis_stop_after_fault_t is not None)
                else None
            )

            robots_summary[r] = {
                "ate": self._compute_ate(tr),
                "collision": {
                    "source": collision_source,
                    "events": eff_col_events,
                    "collided": eff_col_events > 0,
                    "sim_collision_seen": tr.sim_collision_seen,
                    "sim_collision_events": tr.sim_collision_events,
                    "sim_collision_detail_count": len(tr.sim_collision_details),
                    "min_geo_obstacle_clearance_m": (
                        tr.min_geo_obstacle_clearance_m
                        if math.isfinite(tr.min_geo_obstacle_clearance_m)
                        else None
                    ),
                    "min_geo_obstacle_name": tr.min_geo_obstacle_name or None,
                    "min_obstacle_clearance_m": (
                        tr.min_geo_obstacle_clearance_m
                        if math.isfinite(tr.min_geo_obstacle_clearance_m)
                        else (
                            tr.min_pc_obstacle_clearance_m
                            if math.isfinite(tr.min_pc_obstacle_clearance_m)
                            else None
                        )
                    ),
                    "pointcloud_diagnostics": {
                        "proximity_events": tr.pc_proximity_events,
                        "min_clearance_m": (
                            tr.min_pc_obstacle_clearance_m
                            if math.isfinite(tr.min_pc_obstacle_clearance_m)
                            else None
                        ),
                    },
                },
                "navigation": {
                    "gt_path_length_m": tr.gt_path_length_m,
                    "est_path_length_m": tr.est_path_length_m,
                    "reverse_count": tr.reverse_count,
                    "waiting_time_sec": tr.waiting_time_sec,
                    "cmd_zero_after_fault_sec": cmd_zero_delay,
                    "chassis_stop_after_fault_sec": chassis_stop_delay,
                    "stopping_distance_m": tr.stopping_distance_m,
                },
                "fov_coverage": {
                    "metric_type": "pointcloud_angular_bin_hit_ratio",
                    "own_overall": safe_stats(tr.own_cov_all),
                    "combined_overall": safe_stats(tr.comb_cov_all),
                    "own_fault_window": safe_stats(tr.own_cov_fault),
                    "combined_fault_window": safe_stats(tr.comb_cov_fault),
                },
                "geo_raycast_visibility": {
                    "enabled": self.scene_geometry is not None,
                    "own_los_overall": safe_stats(tr.geo_los_own_all),
                    "own_effective_overall": safe_stats(tr.geo_eff_own_all),
                    "combined_effective_overall": safe_stats(tr.geo_eff_comb_all),
                    "own_effective_fault_window": safe_stats(tr.geo_eff_own_fault),
                    "combined_effective_fault_window": safe_stats(tr.geo_eff_comb_fault),
                    "first_seen_unknown_obstacles_own": tr.first_seen_unk_own,
                    "first_seen_unknown_obstacles_combined": tr.first_seen_unk_comb,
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

        if not use_sim_gt and self.peer_geo_overlap_events > 0:
            any_collision = True
            total_collision_events += self.peer_geo_overlap_events

        bw_st = safe_stats(self.bw_samples_kbps)
        bw_fault_st = safe_stats(self.bw_samples_fault_kbps)
        mean_bw_kbps = (self.bw_total_bytes / 1024.0 / elapsed) if elapsed > 1e-3 else 0.0
        fault_bw_kbps = (
            (self.bw_fault_bytes / 1024.0 / self.any_fault_active_sec)
            if self.any_fault_active_sec > 1e-3
            else None
        )

        net_total_bytes = sum(v["rx_bytes"] + v["tx_bytes"] for v in self.net_overall.values())
        net_fault_bytes = sum(v["rx_bytes"] + v["tx_bytes"] for v in self.net_fault.values())
        net_st = safe_stats(self.net_samples_kbps)
        net_fault_st = safe_stats(self.net_samples_fault_kbps)

        tasks_out = []
        omitted_tasks = 0
        duplicate_tasks = 0
        goal_pos_errs = []
        goal_yaw_errs = []
        for tid in sorted(self.task_ledger):
            e = self.task_ledger[tid]
            if e.last_status in (MissionTask.PENDING, MissionTask.ACTIVE):
                omitted_tasks += 1
            if e.completion_count > 1:
                duplicate_tasks += 1
            if e.goal_pos_err_m is not None:
                goal_pos_errs.append(e.goal_pos_err_m)
            if e.goal_yaw_err_rad is not None:
                goal_yaw_errs.append(e.goal_yaw_err_rad)
            tasks_out.append(
                {
                    "task_id": e.task_id,
                    "preferred_robot": e.preferred_robot,
                    "initial_assigned_robot": e.initial_assigned_robot,
                    "final_assigned_robot": e.final_assigned_robot,
                    "failed_robots": e.failed_robots,
                    "final_status": e.last_status,
                    "assigned_t_sim": e.assigned_t,
                    "reassigned_t_sim": e.reassigned_t,
                    "completed_t_sim": e.completed_t,
                    "completion_count": e.completion_count,
                    "goal_pos_err_m": e.goal_pos_err_m,
                    "goal_yaw_err_rad": e.goal_yaw_err_rad,
                }
            )

        summary = {
            "meta": {
                "trial_id": self.args.trial_id or f"{self.args.scenario}_{self.args.run_id}",
                "scenario": self.args.scenario,
                "run_id": self.args.run_id,
                "robots": self.robots,
                "elapsed_sec": elapsed,
                "start_sim_sec": self.start_ros,
                "finish_reason": self.finish_reason,
                "scene_meta_path": str(self.scene_meta_path) if self.scene_meta_path else None,
                "scene_xml_path": str(self.scene_geometry.xml_path) if self.scene_geometry else None,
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
                "omitted_tasks": omitted_tasks,
                "duplicate_completed_tasks": duplicate_tasks,
                "completion_rate": completion_rate,
                "duration_sec": mission_duration,
                "takeover_latency_sec": takeover_latency_sec,
                "goal_pos_err_m": safe_stats(goal_pos_errs),
                "goal_yaw_err_rad": safe_stats(goal_yaw_errs),
                "tasks": tasks_out,
            },
            "safety": {
                "collision_source": collision_source,
                "collided": any_collision,
                "total_collision_events": total_collision_events,
                "peer_geo_overlap_events": self.peer_geo_overlap_events,
                "min_peer_distance_m": (
                    self.min_peer_distance_m if math.isfinite(self.min_peer_distance_m) else None
                ),
                "min_peer_contour_clearance_m": (
                    self.min_peer_contour_clearance_m
                    if math.isfinite(self.min_peer_contour_clearance_m)
                    else None
                ),
            },
            "comms": {
                "total_bytes": self.bw_total_bytes,
                "total_msgs": self.bw_total_msgs,
                "mean_bandwidth_kbps": mean_bw_kbps,
                "peak_1s_bandwidth_kbps": bw_st["max"],
                "p95_1s_bandwidth_kbps": bw_st["p95"],
                "by_topic": self.bw_by_topic,
                "fault_window": {
                    "duration_sec": self.any_fault_active_sec,
                    "total_bytes": self.bw_fault_bytes,
                    "total_msgs": self.bw_fault_msgs,
                    "mean_bandwidth_kbps": fault_bw_kbps,
                    "peak_1s_bandwidth_kbps": bw_fault_st["max"],
                    "by_topic": self.bw_fault_by_topic,
                },
                "os_network": {
                    "interfaces": list(self.net_overall.keys()),
                    "overall_total_bytes": net_total_bytes,
                    "overall_mean_kbps": (net_total_bytes / 1024.0 / elapsed) if elapsed > 1e-3 else 0.0,
                    "overall_peak_1s_kbps": net_st["max"],
                    "overall_by_iface": self.net_overall,
                    "fault_window_total_bytes": net_fault_bytes,
                    "fault_window_mean_kbps": (
                        (net_fault_bytes / 1024.0 / self.any_fault_active_sec)
                        if self.any_fault_active_sec > 1e-3
                        else None
                    ),
                    "fault_window_peak_1s_kbps": net_fault_st["max"],
                    "fault_window_by_iface": self.net_fault,
                },
            },
            "robots": robots_summary,
        }

        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Record cooperative navigation benchmark metrics.")
    p.add_argument("--trial-id", default="", help="Structured trial ID per protocol section 6")
    p.add_argument("--scenario", default="default", help="Scenario label recorded in summary.json")
    p.add_argument("--run-id", default="run_0", help="Run identifier recorded in summary.json")
    p.add_argument("--robots", default="diff_drive,ackermann", help="Comma-separated robot namespaces")
    p.add_argument("--output-dir", required=True, help="Output directory for summary.json, timeseries.csv, events.csv")
    p.add_argument("--duration", type=float, default=0.0, help="Max record duration in seconds (0 = until Ctrl+C / mission done)")
    p.add_argument("--stop-on-mission-done", action="store_true", help="Exit automatically when /coop/mission_state reaches COMPLETED/FAILED/CANCELED")
    p.add_argument("--gt-topic-template", default="/{robot}/ground_truth", help="Ground truth Odometry topic template (empty to disable)")
    p.add_argument("--collision-topic-template", default="/{robot}/sim/collision", help="MuJoCo Bool collision topic template (empty to disable)")
    p.add_argument("--collision-detail-topic-template", default="/{robot}/sim/collision_detail", help="MuJoCo JSON collision detail topic template")
    p.add_argument("--scene-meta", default="/home/nvidia/map/coop_eval_arena/scene_meta.json", help="Path to scene_meta.json for world->map transform & XML")
    p.add_argument("--scene-xml", default="", help="Optional override path to MuJoCo runtime XML for geometric raycast & clearance")
    p.add_argument("--net-ifaces", default="enP2p1s0,lo", help="Comma-separated OS network interfaces in /proc/net/dev to meter")
    p.add_argument("--sector-half-angle-deg", type=float, default=60.0, help="Forward safety sector half-angle in degrees")
    p.add_argument("--sector-min-range-m", type=float, default=0.5, help="Forward safety sector min range (m)")
    p.add_argument("--sector-max-range-m", type=float, default=6.5, help="Forward safety sector max range (m)")
    p.add_argument("--sector-bins", type=int, default=24, help="Angular bins for FOV coverage & raycasting")
    p.add_argument("--sector-rings", type=int, default=8, help="Radial rings for independent geometric raycast visibility")
    p.add_argument("--cloud-stale-sec", type=float, default=0.8, help="Max age for obstacle/ground cloud to count as live")
    p.add_argument("--ackermann-collision-radius-m", type=float, default=0.522)
    p.add_argument("--diff-drive-collision-radius-m", type=float, default=0.465)
    p.add_argument("--vel-ema-alpha", type=float, default=0.35, help="EMA smoothing factor on odom linear.x for acceleration/jerk")
    p.add_argument("--wall-timeout-sec", type=float, default=0.0, help="Hard wall-clock timeout in seconds (0 = auto when duration > 0)")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args, _ = parser.parse_known_args(argv)

    rclpy.init(args=argv)
    node = CoopEvalRecorder(args)

    def _handle_sig(_signum, _frame):
        node.finished = True
        node.finish_reason = "signal_stop"

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    wall_limit = float(args.wall_timeout_sec)
    if wall_limit <= 0.0 and float(args.duration) > 0.0:
        wall_limit = max(float(args.duration) * 3.0 + 30.0, 60.0)

    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
            if wall_limit > 0.0 and (time.monotonic() - node.start_wall) >= wall_limit:
                node.finished = True
                node.finish_reason = "wall_timeout"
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
        f"collided={s['collided']} ({s['collision_source']}, events={s['total_collision_events']}) | "
        f"bw_mean={c['mean_bandwidth_kbps']:.2f} KB/s net_mean={c['os_network']['overall_mean_kbps']:.2f} KB/s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
