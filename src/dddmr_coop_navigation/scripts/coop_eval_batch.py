#!/usr/bin/env python3
"""
Batch experiment runner and quantitative aggregator for cooperative navigation benchmarks (E00–E07, M01–M03).

Subcommands:
  run        Execute scenarios from a YAML suite against a running simulation/stack.
             Supports /sim/reset_world, pre-run topic checks, recorder-first start,
             optional rosbag2 capture, and Section-6 manifest.yaml + runs.csv archiving.
  aggregate  Aggregate all summary.json files under a directory into CSV & Markdown reports.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml


DEFAULT_REPOS = {
    "ddd_Navgation": Path("/home/nvidia/navigation_ws/src/ddd_Navgation"),
    "FASTLIO2_ROS2": Path("/home/nvidia/slam_ws/src/FASTLIO2_ROS2"),
    "web-control": Path("/home/nvidia/web_ws/src/web-control"),
}


def _fmt_mean_std(vals: List[Optional[float]], digits: int = 3, scale: float = 1.0) -> str:
    clean = [float(v) * scale for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return "-"
    arr = np.asarray(clean, dtype=np.float64)
    if arr.size == 1:
        return f"{arr[0]:.{digits}f}"
    return f"{np.mean(arr):.{digits}f} ± {np.std(arr):.{digits}f}"


def _mean_or_none(vals: List[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def _std_or_none(vals: List[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.std(clean)) if len(clean) >= 2 else (0.0 if len(clean) == 1 else None)


def _sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_git_versions() -> Dict[str, Dict[str, Any]]:
    versions: Dict[str, Dict[str, Any]] = {}
    for name, repo in DEFAULT_REPOS.items():
        if not repo.is_dir():
            versions[name] = {"exists": False}
            continue
        try:
            commit = subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            branch = subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            dirty_out = subprocess.check_output(
                ["git", "-C", str(repo), "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            versions[name] = {
                "commit": commit,
                "branch": branch,
                "dirty": bool(dirty_out),
            }
        except Exception as exc:
            versions[name] = {"error": str(exc)}
    return versions


def _collect_map_hashes(scene_meta_path: Optional[Path]) -> Dict[str, Optional[str]]:
    if not scene_meta_path or not scene_meta_path.is_file():
        return {}
    map_dir = scene_meta_path.parent
    out: Dict[str, Optional[str]] = {}
    for fname in ("scene_meta.json", "coop_eval_runtime.xml", "coop_eval_static.xml", "GridMap.bin", "GlobalMap.pcd"):
        p = map_dir / fname
        if p.is_file():
            out[fname] = _sha256_file(p)
    return out


def _flatten_summary(summary: Dict[str, Any], path: Path) -> Dict[str, Any]:
    meta = summary.get("meta", {})
    mission = summary.get("mission", {})
    safety = summary.get("safety", {})
    comms = summary.get("comms", {})
    os_net = comms.get("os_network", {})
    robots = summary.get("robots", {})

    ate_xys = []
    ate_yaws = []
    own_covs = []
    comb_covs = []
    fault_comb_covs = []
    geo_eff_owns = []
    geo_eff_combs = []
    fault_geo_combs = []
    mppi_p95s = []
    mppi_maxs = []
    peak_decels = []
    jerk_rmss = []
    jerk_maxs = []
    ext_max_pts = []
    path_lengths = []
    reverses = []
    waits = []
    geo_clearances = []

    for rdata in robots.values():
        ate = rdata.get("ate", {})
        if ate.get("xy_rmse_m") is not None:
            ate_xys.append(ate["xy_rmse_m"])
        if ate.get("yaw_rmse_rad") is not None:
            ate_yaws.append(ate["yaw_rmse_rad"])

        cov = rdata.get("fov_coverage", {})
        if cov.get("own_overall", {}).get("mean") is not None:
            own_covs.append(cov["own_overall"]["mean"])
        if cov.get("combined_overall", {}).get("mean") is not None:
            comb_covs.append(cov["combined_overall"]["mean"])
        if cov.get("combined_fault_window", {}).get("mean") is not None:
            fault_comb_covs.append(cov["combined_fault_window"]["mean"])

        geo = rdata.get("geo_raycast_visibility", {})
        if geo.get("own_effective_overall", {}).get("mean") is not None:
            geo_eff_owns.append(geo["own_effective_overall"]["mean"])
        if geo.get("combined_effective_overall", {}).get("mean") is not None:
            geo_eff_combs.append(geo["combined_effective_overall"]["mean"])
        if geo.get("combined_effective_fault_window", {}).get("mean") is not None:
            fault_geo_combs.append(geo["combined_effective_fault_window"]["mean"])

        col = rdata.get("collision", {})
        if col.get("min_geo_obstacle_clearance_m") is not None:
            geo_clearances.append(col["min_geo_obstacle_clearance_m"])

        nav = rdata.get("navigation", {})
        if nav.get("gt_path_length_m") is not None:
            path_lengths.append(nav["gt_path_length_m"])
        if nav.get("reverse_count") is not None:
            reverses.append(float(nav["reverse_count"]))
        if nav.get("waiting_time_sec") is not None:
            waits.append(float(nav["waiting_time_sec"]))

        mppi = rdata.get("mppi_timing_ms", {})
        if mppi.get("total_p95_mean") is not None:
            mppi_p95s.append(mppi["total_p95_mean"])
        if mppi.get("total_max") is not None:
            mppi_maxs.append(mppi["total_max"])

        kin = rdata.get("kinematics_smoothness", {})
        if kin.get("peak_decel_mps2") is not None:
            peak_decels.append(kin["peak_decel_mps2"])
        if kin.get("jerk_rms_mps3") is not None:
            jerk_rmss.append(kin["jerk_rms_mps3"])
        if kin.get("jerk_max_abs_mps3") is not None:
            jerk_maxs.append(kin["jerk_max_abs_mps3"])

        ext = rdata.get("external_obstacle_cloud", {})
        if ext.get("frames", 0) > 0:
            ext_max_pts.append(float(ext.get("max_points", 0)))

    return {
        "trial_id": meta.get("trial_id", path.parent.name),
        "scenario": meta.get("scenario", path.parent.parent.name),
        "run_id": meta.get("run_id", path.parent.name),
        "elapsed_sec": meta.get("elapsed_sec"),
        "finish_reason": meta.get("finish_reason", ""),
        "completion_rate": mission.get("completion_rate"),
        "completed_tasks": mission.get("completed_tasks"),
        "total_tasks": mission.get("total_tasks"),
        "omitted_tasks": mission.get("omitted_tasks"),
        "mission_duration_sec": mission.get("duration_sec"),
        "takeover_latency_sec": mission.get("takeover_latency_sec"),
        "collision_source": safety.get("collision_source", "unknown"),
        "collided": 1.0 if safety.get("collided") else 0.0,
        "collision_events": safety.get("total_collision_events", 0),
        "min_geo_obs_clearance_m": min(geo_clearances) if geo_clearances else None,
        "min_peer_dist_m": safety.get("min_peer_distance_m"),
        "min_peer_clearance_m": safety.get("min_peer_contour_clearance_m"),
        "ate_xy_rmse_m": _mean_or_none(ate_xys),
        "ate_yaw_rmse_rad": _mean_or_none(ate_yaws),
        "total_gt_path_m": sum(path_lengths) if path_lengths else None,
        "total_reverses": sum(reverses) if reverses else None,
        "total_waiting_sec": sum(waits) if waits else None,
        "bw_mean_kbps": comms.get("mean_bandwidth_kbps"),
        "bw_peak_1s_kbps": comms.get("peak_1s_bandwidth_kbps"),
        "net_mean_kbps": os_net.get("overall_mean_kbps"),
        "ext_cloud_max_pts": max(ext_max_pts) if ext_max_pts else None,
        "own_fov_cov_mean": _mean_or_none(own_covs),
        "comb_fov_cov_mean": _mean_or_none(comb_covs),
        "fault_comb_fov_cov_mean": _mean_or_none(fault_comb_covs),
        "geo_eff_own_mean": _mean_or_none(geo_eff_owns),
        "geo_eff_comb_mean": _mean_or_none(geo_eff_combs),
        "fault_geo_eff_comb_mean": _mean_or_none(fault_geo_combs),
        "mppi_p95_ms": max(mppi_p95s) if mppi_p95s else None,
        "mppi_max_ms": max(mppi_maxs) if mppi_maxs else None,
        "peak_decel_mps2": min(peak_decels) if peak_decels else None,
        "jerk_rms_mps3": _mean_or_none(jerk_rmss),
        "jerk_max_abs_mps3": max(jerk_maxs) if jerk_maxs else None,
        "summary_path": str(path),
    }


def aggregate_results(results_dir: Path) -> Tuple[Path, Path, Path]:
    summary_files = sorted(results_dir.rglob("summary.json"))
    if not summary_files:
        raise FileNotFoundError(f"No summary.json files found under {results_dir}")

    rows: List[Dict[str, Any]] = []
    for p in summary_files:
        data = json.loads(p.read_text(encoding="utf-8"))
        rows.append(_flatten_summary(data, p))

    runs_csv = results_dir / "batch_runs.csv"
    fieldnames = list(rows[0].keys())
    with runs_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["scenario"])].append(row)

    metric_cols = [
        "ate_xy_rmse_m",
        "completion_rate",
        "collided",
        "min_geo_obs_clearance_m",
        "min_peer_clearance_m",
        "total_gt_path_m",
        "bw_mean_kbps",
        "net_mean_kbps",
        "geo_eff_comb_mean",
        "fault_geo_eff_comb_mean",
        "comb_fov_cov_mean",
        "mppi_p95_ms",
        "peak_decel_mps2",
        "jerk_rms_mps3",
        "mission_duration_sec",
        "takeover_latency_sec",
    ]

    summary_rows: List[Dict[str, Any]] = []
    md_lines = [
        "# Multi-Scenario Cooperative Navigation Evaluation Report",
        "",
        f"- Source directory: `{results_dir}`",
        f"- Total runs aggregated: **{len(rows)}** across **{len(grouped)}** scenarios",
        "",
        "| Scenario | N | ATE XY (m) | Comp (%) | Coll (%) | Min Geo Clr (m) | Path (m) | Coop BW (KB/s) | OS Net (KB/s) | Geo Vis (%) | MPPI P95 (ms) | Takeover (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for scenario, srows in grouped.items():
        sdict: Dict[str, Any] = {"scenario": scenario, "runs": len(srows)}
        for col in metric_cols:
            vals = [r[col] for r in srows]
            sdict[f"{col}_mean"] = _mean_or_none(vals)
            sdict[f"{col}_std"] = _std_or_none(vals)
        summary_rows.append(sdict)

        md_lines.append(
            "| {sc} | {n} | {ate} | {comp} | {col} | {clr} | {path_m} | {bw} | {net} | {gvis} | {mppi} | {tk} |".format(
                sc=scenario,
                n=len(srows),
                ate=_fmt_mean_std([r["ate_xy_rmse_m"] for r in srows], 3),
                comp=_fmt_mean_std([r["completion_rate"] for r in srows], 1, 100.0),
                col=_fmt_mean_std([r["collided"] for r in srows], 1, 100.0),
                clr=_fmt_mean_std([r["min_geo_obs_clearance_m"] for r in srows], 2),
                path_m=_fmt_mean_std([r["total_gt_path_m"] for r in srows], 1),
                bw=_fmt_mean_std([r["bw_mean_kbps"] for r in srows], 2),
                net=_fmt_mean_std([r["net_mean_kbps"] for r in srows], 1),
                gvis=_fmt_mean_std([r["geo_eff_comb_mean"] for r in srows], 1, 100.0),
                mppi=_fmt_mean_std([r["mppi_p95_ms"] for r in srows], 2),
                tk=_fmt_mean_std([r["takeover_latency_sec"] for r in srows], 2),
            )
        )

    summary_csv = results_dir / "batch_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    report_md = results_dir / "batch_report.md"
    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return runs_csv, summary_csv, report_md


class _RosHelper:
    """Persistent lightweight ROS 2 client helper for batch orchestration."""

    def __init__(self) -> None:
        import rclpy
        self._rclpy = rclpy
        self._own_init = not rclpy.ok()
        if self._own_init:
            rclpy.init()
        self.node = rclpy.create_node("coop_eval_batch_helper")

    def close(self) -> None:
        self.node.destroy_node()
        if self._own_init and self._rclpy.ok():
            self._rclpy.shutdown()

    def call_trigger(self, srv_name: str, timeout_sec: float = 5.0) -> Tuple[bool, str]:
        from std_srvs.srv import Trigger

        client = self.node.create_client(Trigger, srv_name)
        try:
            if not client.wait_for_service(timeout_sec=timeout_sec):
                return False, f"service {srv_name} unavailable"
            fut = client.call_async(Trigger.Request())
            self._rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout_sec)
            res = fut.result()
            if res is None:
                return False, f"service {srv_name} timed out"
            return bool(res.success), str(res.message)
        finally:
            self.node.destroy_client(client)

    def call_mission_control(self, command: int, target_robot: str = "", timeout_sec: float = 3.0) -> Tuple[bool, str]:
        from dddmr_coop_msgs.srv import MissionControl

        srv = "/coop/mission/control"
        client = self.node.create_client(MissionControl, srv)
        try:
            if not client.wait_for_service(timeout_sec=timeout_sec):
                return False, f"service {srv} unavailable"
            req = MissionControl.Request()
            req.command = int(command)
            req.target_robot = str(target_robot)
            fut = client.call_async(req)
            self._rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout_sec)
            res = fut.result()
            if res is None:
                return False, f"service {srv} timed out"
            return bool(res.ok), str(res.message)
        finally:
            self.node.destroy_client(client)

    def cancel_and_clear_mission(self, timeout_sec: float = 12.0) -> Tuple[bool, str]:
        """Cancel any active mission/goals first, wait until flights stop, then CLEAR."""
        # Fast path: if nothing is running, CLEAR succeeds immediately.
        ok, msg = self.call_mission_control(4, timeout_sec=3.0)  # CLEAR=4
        if ok:
            return True, msg

        # Otherwise CANCEL active goals first, then poll CLEAR until flights_ drains.
        self.call_mission_control(3, timeout_sec=3.0)  # CANCEL=3
        deadline = time.monotonic() + timeout_sec
        last_msg = msg
        while time.monotonic() < deadline:
            time.sleep(0.4)
            ok, last_msg = self.call_mission_control(4, timeout_sec=3.0)
            if ok:
                return True, f"canceled_then_cleared: {last_msg}"
        return False, f"clear_timeout_after_cancel: {last_msg}"

    def set_fault_params(self, robot: str, params: Dict[str, Any]) -> None:
        if not params:
            return
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters

        node_srv = f"/{robot}/fault_injector/set_parameters"
        client = self.node.create_client(SetParameters, node_srv)
        try:
            if not client.wait_for_service(timeout_sec=3.0):
                print(f"[warn] service {node_srv} not ready, skipping param update", file=sys.stderr)
                return
            req = SetParameters.Request()
            for k, v in params.items():
                pv = ParameterValue()
                if isinstance(v, bool):
                    pv.type = ParameterType.PARAMETER_BOOL
                    pv.bool_value = v
                elif isinstance(v, int):
                    pv.type = ParameterType.PARAMETER_INTEGER
                    pv.integer_value = v
                elif isinstance(v, float):
                    pv.type = ParameterType.PARAMETER_DOUBLE
                    pv.double_value = v
                else:
                    pv.type = ParameterType.PARAMETER_STRING
                    pv.string_value = str(v)
                req.parameters.append(Parameter(name=str(k), value=pv))
            fut = client.call_async(req)
            self._rclpy.spin_until_future_complete(self.node, fut, timeout_sec=5.0)
            res = fut.result()
            if res is None:
                print(f"[warn] {node_srv} timed out", file=sys.stderr)
            else:
                for p, r in zip(req.parameters, res.results):
                    if not r.successful:
                        print(f"[warn] param {p.name} rejected: {r.reason}", file=sys.stderr)
        finally:
            self.node.destroy_client(client)

    def dispatch_mission(self, tasks_cfg: List[Dict[str, Any]], auto_start: bool = True) -> None:
        from dddmr_coop_msgs.msg import MissionTask
        from dddmr_coop_msgs.srv import SetMission
        from geometry_msgs.msg import PoseStamped

        srv = "/coop/mission/set_tasks"
        client = self.node.create_client(SetMission, srv)
        try:
            if not client.wait_for_service(timeout_sec=5.0):
                raise RuntimeError(f"{srv} service not available")
            req = SetMission.Request()
            req.auto_start = auto_start
            for idx, t in enumerate(tasks_cfg, start=1):
                mt = MissionTask()
                mt.task_id = int(t.get("task_id", idx))
                mt.preferred_robot = str(t.get("preferred_robot", ""))
                mt.note = str(t.get("note", ""))
                ps = PoseStamped()
                ps.header.frame_id = str(t.get("frame_id", "map"))
                ps.pose.position.x = float(t["x"])
                ps.pose.position.y = float(t["y"])
                ps.pose.position.z = float(t.get("z", 0.0))
                yaw = float(t.get("yaw", 0.0))
                ps.pose.orientation.z = math.sin(0.5 * yaw)
                ps.pose.orientation.w = math.cos(0.5 * yaw)
                mt.target_pose = ps
                req.tasks.append(mt)

            fut = client.call_async(req)
            self._rclpy.spin_until_future_complete(self.node, fut, timeout_sec=5.0)
            res = fut.result()
            if res is None or not res.ok:
                raise RuntimeError(f"SetMission failed: {res.message if res else 'timeout'}")
        finally:
            self.node.destroy_client(client)

    def precheck_topics(self, required_topics: List[str]) -> Dict[str, bool]:
        # Allow DDS graph discovery briefly
        for _ in range(5):
            self._rclpy.spin_once(self.node, timeout_sec=0.1)
        present = {name for name, _ in self.node.get_topic_names_and_types()}
        return {t: (t in present) for t in required_topics}

    def relocalize_from_ground_truth(
        self,
        robots: List[str],
        gt_tpl: str,
        scene_meta_path: Optional[Path],
        timeout_sec: float = 15.0,
        pos_tol_m: float = 0.65,
        yaw_tol_rad: float = 0.30,
        republish_interval_sec: float = 3.5,
        min_fresh_odom_samples: int = 2,
    ) -> Dict[str, Any]:
        """Publish /{robot}/initialpose from post-reset ground truth and wait for localization convergence."""
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from nav_msgs.msg import Odometry
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

        def _rpy_to_R(roll: float, pitch: float, yaw: float) -> np.ndarray:
            cr, sr = math.cos(roll), math.sin(roll)
            cp, sp = math.cos(pitch), math.sin(pitch)
            cy, sy = math.cos(yaw), math.sin(yaw)
            return np.array(
                [
                    [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                    [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                    [-sp, cp * sr, cp * cr],
                ],
                dtype=np.float64,
            )

        def _quat_to_R(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
            n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            if n < 1e-12:
                return np.eye(3, dtype=np.float64)
            qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
            return np.array(
                [
                    [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
                    [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
                    [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
                ],
                dtype=np.float64,
            )

        def _wrap_angle(a: float) -> float:
            return math.atan2(math.sin(a), math.cos(a))

        scene_R: Optional[np.ndarray] = None
        scene_t: Optional[np.ndarray] = None
        if scene_meta_path and scene_meta_path.is_file():
            meta = json.loads(scene_meta_path.read_text(encoding="utf-8"))
            tf_cfg = meta.get("transform")
            if isinstance(tf_cfg, dict):
                scene_t = np.array(
                    [float(tf_cfg.get("x", 0.0)), float(tf_cfg.get("y", 0.0)), float(tf_cfg.get("z", 0.0))],
                    dtype=np.float64,
                )
                scene_R = _rpy_to_R(
                    float(tf_cfg.get("roll", 0.0)),
                    float(tf_cfg.get("pitch", 0.0)),
                    float(tf_cfg.get("yaw", 0.0)),
                )

        def _gt_msg_to_map(msg: Odometry) -> Tuple[float, float, float, float]:
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            fid = str(msg.header.frame_id or "").strip().lstrip("/")
            if scene_R is not None and scene_t is not None and fid != "map":
                pm = scene_R @ np.array([float(p.x), float(p.y), float(p.z)], dtype=np.float64) + scene_t
                Rm = scene_R @ _quat_to_R(float(q.x), float(q.y), float(q.z), float(q.w))
                yaw = math.atan2(float(Rm[1, 0]), float(Rm[0, 0]))
                return float(pm[0]), float(pm[1]), float(pm[2]), yaw
            Rm = _quat_to_R(float(q.x), float(q.y), float(q.z), float(q.w))
            yaw = math.atan2(float(Rm[1, 0]), float(Rm[0, 0]))
            return float(p.x), float(p.y), float(p.z), yaw

        sub_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        pub_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        gt_map: Dict[str, Optional[Tuple[float, float, float, float]]] = {r: None for r in robots}
        est_map: Dict[str, Optional[Tuple[float, float, float, float]]] = {r: None for r in robots}
        est_after_pub: Dict[str, int] = {r: 0 for r in robots}
        last_pub_wall: Dict[str, float] = {r: 0.0 for r in robots}
        pub_count: Dict[str, int] = {r: 0 for r in robots}
        converged: Dict[str, bool] = {r: False for r in robots}
        last_err: Dict[str, Tuple[Optional[float], Optional[float]]] = {r: (None, None) for r in robots}

        subs: List[Any] = []
        pubs: Dict[str, Any] = {}

        def _make_gt_cb(name: str):
            def _cb(msg: Odometry) -> None:
                gt_map[name] = _gt_msg_to_map(msg)
            return _cb

        def _make_est_cb(name: str):
            def _cb(msg: Odometry) -> None:
                p = msg.pose.pose.position
                q = msg.pose.pose.orientation
                Rm = _quat_to_R(float(q.x), float(q.y), float(q.z), float(q.w))
                yaw = math.atan2(float(Rm[1, 0]), float(Rm[0, 0]))
                est_map[name] = (float(p.x), float(p.y), float(p.z), yaw)
                if pub_count[name] > 0:
                    est_after_pub[name] += 1
            return _cb

        def _publish_initialpose(name: str, pose_xyzyaw: Tuple[float, float, float, float]) -> None:
            mx, my, mz, myaw = pose_xyzyaw
            msg = PoseWithCovarianceStamped()
            msg.header.frame_id = "map"
            msg.header.stamp = self.node.get_clock().now().to_msg()
            msg.pose.pose.position.x = mx
            msg.pose.pose.position.y = my
            msg.pose.pose.position.z = mz
            msg.pose.pose.orientation.z = math.sin(0.5 * myaw)
            msg.pose.pose.orientation.w = math.cos(0.5 * myaw)
            msg.pose.covariance[0] = 0.25
            msg.pose.covariance[7] = 0.25
            msg.pose.covariance[35] = 0.0685
            pubs[name].publish(msg)
            last_pub_wall[name] = time.monotonic()
            pub_count[name] += 1
            est_after_pub[name] = 0

        t0 = time.monotonic()
        try:
            for r in robots:
                if gt_tpl:
                    subs.append(self.node.create_subscription(Odometry, gt_tpl.format(robot=r), _make_gt_cb(r), sub_qos))
                subs.append(self.node.create_subscription(Odometry, f"/{r}/localization/odometry", _make_est_cb(r), sub_qos))
                pubs[r] = self.node.create_publisher(PoseWithCovarianceStamped, f"/{r}/initialpose", pub_qos)

            # Wait briefly for DDS discovery of initialpose subscribers & fresh GT samples
            disc_deadline = t0 + min(2.5, timeout_sec * 0.3)
            while time.monotonic() < disc_deadline:
                self._rclpy.spin_once(self.node, timeout_sec=0.05)
                all_gt = all(gt_map[r] is not None for r in robots)
                all_matched = all(pubs[r].get_subscription_count() > 0 for r in robots)
                if all_gt and all_matched:
                    break

            deadline = t0 + timeout_sec
            while time.monotonic() < deadline:
                self._rclpy.spin_once(self.node, timeout_sec=0.05)
                now_w = time.monotonic()
                for r in robots:
                    if converged[r]:
                        continue
                    gtp = gt_map[r]
                    if gtp is None:
                        continue
                    if pub_count[r] == 0 or (now_w - last_pub_wall[r]) >= republish_interval_sec:
                        _publish_initialpose(r, gtp)
                    estp = est_map[r]
                    if estp is not None and est_after_pub[r] >= min_fresh_odom_samples:
                        pos_err = math.hypot(estp[0] - gtp[0], estp[1] - gtp[1])
                        yaw_err = abs(_wrap_angle(estp[3] - gtp[3]))
                        last_err[r] = (round(pos_err, 4), round(yaw_err, 4))
                        if pos_err <= pos_tol_m and yaw_err <= yaw_tol_rad:
                            converged[r] = True
                if all(converged.values()):
                    break

            # Allow coordinator & planner to ingest fresh localization odometry
            if all(converged.values()):
                settle_end = time.monotonic() + 0.5
                while time.monotonic() < settle_end:
                    self._rclpy.spin_once(self.node, timeout_sec=0.05)
        finally:
            for s in subs:
                self.node.destroy_subscription(s)
            for p in pubs.values():
                self.node.destroy_publisher(p)

        elapsed = round(time.monotonic() - t0, 3)
        per_robot = {}
        for r in robots:
            per_robot[r] = {
                "converged": converged[r],
                "gt_seen": gt_map[r] is not None,
                "initialpose_pubs": pub_count[r],
                "fresh_odom_samples": est_after_pub[r],
                "pos_err_m": last_err[r][0],
                "yaw_err_rad": last_err[r][1],
            }
        return {
            "ok": all(converged.values()),
            "elapsed_sec": elapsed,
            "robots": per_robot,
        }


def _classify_result(summary: Dict[str, Any], expect_mission: bool) -> Tuple[str, str]:
    """Classify trial outcome per Section 6: pass / algo_fail / safety_stop / capture_error."""
    meta = summary.get("meta", {})
    mission = summary.get("mission", {})
    safety = summary.get("safety", {})
    robots = summary.get("robots", {})

    # Capture error checks: no GT samples when GT expected
    any_gt = any(r.get("ate", {}).get("gt_samples", 0) > 0 for r in robots.values())
    if not any_gt:
        return "capture_error", "no_ground_truth_samples"

    if safety.get("collided"):
        return "algo_fail", f"collision({safety.get('total_collision_events', 0)})"

    if expect_mission:
        if not mission.get("seen"):
            return "capture_error", "mission_state_not_seen"
        comp = mission.get("completion_rate")
        if comp is not None and comp >= 1.0:
            return "pass", "mission_completed"
        any_locked = any(r.get("fault_injector", {}).get("active_duration_sec", 0.0) > 0.0 for r in robots.values())
        if any_locked and mission.get("reassigned_tasks", 0) > 0 and (comp is not None and comp > 0.0):
            return "safety_stop", f"partial_or_takeover({mission.get('completed_tasks')}/{mission.get('total_tasks')})"
        return "algo_fail", f"incomplete({mission.get('completed_tasks')}/{mission.get('total_tasks')},{meta.get('finish_reason')})"

    return "pass", str(meta.get("finish_reason", "done"))


def _build_bag_topics(robots: List[str], gt_tpl: str, col_tpl: str, col_det_tpl: str) -> List[str]:
    topics = ["/clock", "/tf", "/tf_static", "/coop/mission_state"]
    for r in robots:
        topics.extend(
            [
                gt_tpl.format(robot=r),
                col_tpl.format(robot=r),
                col_det_tpl.format(robot=r),
                f"/{r}/localization/odometry",
                f"/{r}/odom",
                f"/{r}/cmd_vel",
                f"/{r}/coop/assist_command",
                f"/{r}/coop/health_status",
                f"/{r}/coop/motion_state",
                f"/{r}/coop/mppi_safety_scale",
                f"/{r}/coop/fault_injector/status",
                f"/{r}/coop/external_obstacles",
            ]
        )
    return [t for t in topics if t]


def run_suite(args: argparse.Namespace) -> int:
    suite_path = Path(args.config)
    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    defaults = suite.get("defaults", {})
    scenarios = suite.get("scenarios", [])
    if args.only:
        allowed = {s.strip() for s in args.only.split(",") if s.strip()}
        scenarios = [s for s in scenarios if s.get("name") in allowed]
    if not scenarios:
        print("No matching scenarios found.", file=sys.stderr)
        return 1

    out_root = Path(args.output_dir)
    runs_root = out_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    recorder_script = Path(__file__).resolve().parent / "coop_eval_recorder.py"

    default_robots = str(defaults.get("robots", "diff_drive,ackermann"))
    gt_tpl = str(defaults.get("gt_topic_template", "/{robot}/ground_truth"))
    col_tpl = str(defaults.get("collision_topic_template", "/{robot}/sim/collision"))
    col_det_tpl = str(defaults.get("collision_detail_topic_template", "/{robot}/sim/collision_detail"))
    scene_meta = str(defaults.get("scene_meta", "/home/nvidia/map/coop_eval_arena/scene_meta.json"))
    net_ifaces = str(defaults.get("net_ifaces", "enP2p1s0,lo"))
    use_sim_time = bool(defaults.get("use_sim_time", True))
    reset_sim = bool(defaults.get("reset_sim", True)) and (not args.no_reset_sim)
    reset_srv = str(defaults.get("reset_service", "/sim/reset_world"))
    post_reset_settle = float(defaults.get("post_reset_settle_sec", 2.5))
    record_bag = bool(args.record_bag or defaults.get("record_bag", False))
    base_seed = int(defaults.get("base_seed", 42))

    git_versions = _collect_git_versions()
    map_hashes = _collect_map_hashes(Path(scene_meta) if scene_meta else None)

    ros_helper: Optional[_RosHelper] = None
    if not args.dry_run:
        ros_helper = _RosHelper()

    runs_index_rows: List[Dict[str, Any]] = []

    try:
        for sc in scenarios:
            sc_name = str(sc["name"])
            robots_str = str(sc.get("robots", default_robots))
            robot_list = [x.strip() for x in robots_str.split(",") if x.strip()]
            repeats = int(args.repeats if args.repeats > 0 else sc.get("repeats", defaults.get("repeats", 1)))
            duration = float(sc.get("duration_sec", defaults.get("duration_sec", 120.0)))
            stop_on_done = bool(sc.get("stop_on_mission_done", defaults.get("stop_on_mission_done", True)))
            faults_by_robot: Dict[str, Dict[str, Any]] = sc.get("fault_injectors", {})
            tasks_cfg = sc.get("tasks", defaults.get("tasks", []))

            # Section-6 structured metadata
            exp_id = str(sc.get("experiment_id", "E00"))
            mode = str(sc.get("mode", defaults.get("mode", "reload")))
            group = str(sc.get("group", "B0"))
            zone = str(sc.get("zone", "mix"))
            role_tag = str(sc.get("role_tag", "pair" if len(robot_list) > 1 else robot_list[0]))
            mapping_group = str(sc.get("mapping_group", defaults.get("mapping_group", "none")))
            helper_robot = str(sc.get("helper", ""))
            assisted_robot = str(sc.get("assisted", ""))
            map_id = str(sc.get("map_id", defaults.get("map_id", "coop_eval_arena_prior")))
            source_mapping_trial = str(sc.get("source_mapping_trial", defaults.get("source_mapping_trial", "")))

            for rep in range(repeats):
                seed = base_seed + rep
                run_id = f"r{rep + 1:02d}"
                trial_id = f"{exp_id}-{mode}-{group}-{zone}-{role_tag}-s{seed:03d}-{run_id}"
                # Ensure uniqueness if multiple scenarios share metadata
                if (runs_root / trial_id).exists():
                    trial_id = f"{trial_id}-{sc_name}"
                run_dir = runs_root / trial_id
                run_dir.mkdir(parents=True, exist_ok=True)
                print(f"\n=== [{trial_id}] scenario={sc_name} ({rep + 1}/{repeats}) ===")

                precheck_info: Dict[str, Any] = {"reset_sim": reset_sim}

                if not args.dry_run and ros_helper is not None:
                    # 1) Cancel any lingering goals, clear previous mission & faults
                    ok_clr, msg_clr = ros_helper.cancel_and_clear_mission(timeout_sec=12.0)
                    precheck_info["mission_clear"] = {"ok": ok_clr, "msg": msg_clr}
                    if not ok_clr:
                        print(f"[warn] mission cancel/clear incomplete: {msg_clr}", file=sys.stderr)
                    for r in robot_list:
                        ros_helper.call_trigger(f"/{r}/coop/fault_injector/reset", timeout_sec=2.0)
                        ros_helper.set_fault_params(
                            r,
                            {
                                "active": False,
                                "fault_mode": "none",
                                "comms_degrade_enabled": False,
                                "trigger_after_sec": -1.0,
                                "duration_sec": -1.0,
                            },
                        )

                    # 2) Reset simulation world (monotonic /clock preserved)
                    if reset_sim:
                        ok_rst, msg_rst = ros_helper.call_trigger(reset_srv, timeout_sec=8.0)
                        precheck_info["sim_reset"] = {"ok": ok_rst, "msg": msg_rst}
                        if not ok_rst:
                            print(f"[warn] sim reset failed: {msg_rst}", file=sys.stderr)
                        time.sleep(post_reset_settle)

                        # Re-seed localizers from post-reset ground truth so teleported robots relocalize cleanly
                        reloc_info = ros_helper.relocalize_from_ground_truth(
                            robots=robot_list,
                            gt_tpl=gt_tpl,
                            scene_meta_path=Path(scene_meta) if scene_meta else None,
                            timeout_sec=float(defaults.get("relocalize_timeout_sec", 15.0)),
                        )
                        precheck_info["relocalize"] = reloc_info
                        if reloc_info["ok"]:
                            print(
                                f"[batch] post-reset relocalization converged in {reloc_info['elapsed_sec']:.2f}s: "
                                + ", ".join(
                                    f"{r}(err={d['pos_err_m']}m)" for r, d in reloc_info["robots"].items()
                                )
                            )
                        else:
                            print(
                                f"[warn] post-reset relocalization incomplete: {reloc_info['robots']}",
                                file=sys.stderr,
                            )

                    # Recover any locked vehicle in coordinator after reset & relocalization
                    for r in robot_list:
                        ros_helper.call_mission_control(6, target_robot=r, timeout_sec=2.0)  # RECOVER_ROBOT=6

                    # 3) Topic pre-check
                    req_topics = ["/clock"]
                    for r in robot_list:
                        if gt_tpl:
                            req_topics.append(gt_tpl.format(robot=r))
                        if col_tpl:
                            req_topics.append(col_tpl.format(robot=r))
                    precheck_info["topics"] = ros_helper.precheck_topics(req_topics)

                cmd = [
                    sys.executable,
                    str(recorder_script),
                    "--trial-id", trial_id,
                    "--scenario", sc_name,
                    "--run-id", run_id,
                    "--robots", robots_str,
                    "--output-dir", str(run_dir),
                    "--duration", str(duration),
                    "--gt-topic-template", gt_tpl,
                    "--collision-topic-template", col_tpl,
                    "--collision-detail-topic-template", col_det_tpl,
                    "--scene-meta", scene_meta,
                    "--net-ifaces", net_ifaces,
                ]
                if stop_on_done:
                    cmd.append("--stop-on-mission-done")
                if use_sim_time:
                    cmd.extend(["--ros-args", "-p", "use_sim_time:=true"])

                bag_proc: Optional[subprocess.Popen] = None
                bag_dir = run_dir / "rosbag2"
                result_block: Dict[str, Any] = {"status": "dry_run", "reason": "dry_run"}

                if args.dry_run:
                    print("[dry-run]", " ".join(cmd))
                else:
                    # 4) Start rosbag2 (optional) + recorder FIRST (per Section 6 Rule 2)
                    if record_bag:
                        bag_topics = _build_bag_topics(robot_list, gt_tpl, col_tpl, col_det_tpl)
                        bag_cmd = ["ros2", "bag", "record", "-o", str(bag_dir), *bag_topics]
                        bag_proc = subprocess.Popen(
                            bag_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                        )

                    rec_proc = subprocess.Popen(cmd)
                    time.sleep(1.0)

                    # 5) Apply scenario fault injector params & dispatch mission AFTER recorder is live
                    assert ros_helper is not None
                    for r in robot_list:
                        r_params = dict(faults_by_robot.get(r, {}))
                        if r_params:
                            r_params.setdefault("seed", seed)
                            ros_helper.set_fault_params(r, r_params)

                    dispatched = False
                    if tasks_cfg and not args.no_dispatch_mission:
                        try:
                            ros_helper.dispatch_mission(tasks_cfg, auto_start=True)
                            dispatched = True
                        except Exception as exc:
                            print(f"[error] dispatch_mission failed: {exc}", file=sys.stderr)
                            precheck_info["dispatch_error"] = str(exc)

                    # Wait for recorder completion
                    rec_rc = rec_proc.wait()

                    # Stop bag cleanly
                    if bag_proc is not None:
                        bag_proc.send_signal(signal.SIGINT)
                        try:
                            bag_proc.wait(timeout=10.0)
                        except subprocess.TimeoutExpired:
                            bag_proc.kill()

                    # Clear faults & cancel/clear mission after run
                    for r in robot_list:
                        ros_helper.set_fault_params(
                            r,
                            {
                                "active": False,
                                "fault_mode": "none",
                                "comms_degrade_enabled": False,
                                "trigger_after_sec": -1.0,
                                "duration_sec": -1.0,
                            },
                        )
                    ros_helper.cancel_and_clear_mission(timeout_sec=12.0)

                    summary_path = run_dir / "summary.json"
                    if summary_path.is_file():
                        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
                        st, reason = _classify_result(summary_data, expect_mission=dispatched)
                        result_block = {
                            "status": st,
                            "reason": reason,
                            "recorder_returncode": rec_rc,
                            "finish_reason": summary_data.get("meta", {}).get("finish_reason"),
                            "collided": summary_data.get("safety", {}).get("collided"),
                            "collision_source": summary_data.get("safety", {}).get("collision_source"),
                            "completion_rate": summary_data.get("mission", {}).get("completion_rate"),
                        }
                    else:
                        result_block = {
                            "status": "capture_error",
                            "reason": f"missing_summary_json(rc={rec_rc})",
                        }
                    time.sleep(float(defaults.get("cooldown_sec", 2.0)))

                # 6) Write Section-6 manifest.yaml
                manifest = {
                    "trial_id": trial_id,
                    "experiment_id": exp_id,
                    "scenario": sc_name,
                    "description": str(sc.get("description", "")),
                    "group": group,
                    "zone": zone,
                    "helper": helper_robot,
                    "assisted": assisted_robot,
                    "seed": seed,
                    "mode": mode,
                    "mapping_group": mapping_group,
                    "initial_transform": sc.get("initial_transform", None),
                    "map_id": map_id,
                    "map_hashes": map_hashes,
                    "source_mapping_trial": source_mapping_trial,
                    "versions": {
                        "ros_distro": os.environ.get("ROS_DISTRO", "unknown"),
                        "repos": git_versions,
                    },
                    "parameters": {
                        "robots": robot_list,
                        "duration_sec": duration,
                        "stop_on_mission_done": stop_on_done,
                        "fault_injectors": faults_by_robot,
                        "tasks": tasks_cfg,
                        "reset_sim": reset_sim,
                        "record_bag": record_bag,
                        "net_ifaces": net_ifaces,
                    },
                    "clock_and_frames": {
                        "use_sim_time": use_sim_time,
                        "clock_mode": "monotonic_on_reset",
                        "gt_topic_template": gt_tpl,
                        "collision_topic_template": col_tpl,
                        "collision_detail_topic_template": col_det_tpl,
                        "scene_meta": scene_meta,
                    },
                    "precheck": precheck_info,
                    "command": " ".join(cmd),
                    "artifacts": {
                        "summary_json": "summary.json",
                        "timeseries_csv": "timeseries.csv",
                        "events_csv": "events.csv",
                        "ground_truth_dir": "ground_truth/",
                        "rosbag2_dir": "rosbag2/" if record_bag else None,
                    },
                    "result": result_block,
                    "notes": str(sc.get("notes", "")),
                }
                (run_dir / "manifest.yaml").write_text(
                    yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
                runs_index_rows.append(
                    {
                        "trial_id": trial_id,
                        "experiment_id": exp_id,
                        "scenario": sc_name,
                        "mode": mode,
                        "group": group,
                        "zone": zone,
                        "seed": seed,
                        "status": result_block["status"],
                        "reason": result_block["reason"],
                        "run_dir": str(run_dir.relative_to(out_root)),
                    }
                )
    finally:
        if ros_helper is not None:
            ros_helper.close()

    # Write top-level runs.csv
    if runs_index_rows:
        idx_path = out_root / "runs.csv"
        with idx_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(runs_index_rows[0].keys()))
            w.writeheader()
            w.writerows(runs_index_rows)

    if not args.dry_run:
        runs_csv, summary_csv, report_md = aggregate_results(out_root)
        print(f"\n[coop_eval_batch] aggregated:\n  - {runs_csv}\n  - {summary_csv}\n  - {report_md}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Batch cooperative navigation benchmark runner & aggregator.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run scenarios defined in a YAML file")
    p_run.add_argument("--config", required=True, help="Path to eval_scenarios.yaml")
    p_run.add_argument("--output-dir", required=True, help="Directory to store per-run outputs and reports")
    p_run.add_argument("--only", default="", help="Comma-separated subset of scenario names to run")
    p_run.add_argument("--repeats", type=int, default=0, help="Override repeat count per scenario (0 = use YAML)")
    p_run.add_argument("--no-dispatch-mission", action="store_true", help="Do not call /coop/mission/set_tasks automatically")
    p_run.add_argument("--no-reset-sim", action="store_true", help="Skip calling /sim/reset_world between runs")
    p_run.add_argument("--record-bag", action="store_true", help="Record curated ROS 2 topics to rosbag2/ in each trial")
    p_run.add_argument("--dry-run", action="store_true", help="Print commands & generate manifests without invoking ROS 2 nodes")

    p_agg = sub.add_parser("aggregate", help="Aggregate existing summary.json files into CSV & Markdown")
    p_agg.add_argument("--results-dir", required=True, help="Root directory containing summary.json files")

    args = parser.parse_args(argv)
    if args.cmd == "run":
        return run_suite(args)
    if args.cmd == "aggregate":
        runs_csv, summary_csv, report_md = aggregate_results(Path(args.results_dir))
        print(f"Generated:\n  - {runs_csv}\n  - {summary_csv}\n  - {report_md}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
