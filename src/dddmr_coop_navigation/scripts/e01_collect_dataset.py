#!/usr/bin/env python3
"""
E01 Dataset Collector: Synchronized dual-robot LiDAR + Ground Truth + Odometry capture
across Zone A (open + clutter) and Zone B (high-wall blind corners & occlusion).

Saves compressed .npz frames and metadata under --output-dir for offline E01
mutual-observation & ROI gating-bias calibration.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Reuse proven reset/relocalization helper and scene transform/geometry from coop_eval scripts
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from coop_eval_batch import _RosHelper
from coop_eval_recorder import SceneGeometry, SceneTransform


def pc2_to_xyzi(msg: Any, max_range: float = 22.0) -> np.ndarray:
    """Fast extraction of finite (x, y, z, intensity) float32 points within max_range."""
    n_pts = int(msg.width) * int(msg.height)
    if n_pts == 0 or not msg.data:
        return np.empty((0, 4), dtype=np.float32)
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(n_pts, int(msg.point_step))
    xyz = np.frombuffer(np.ascontiguousarray(raw[:, :12]).tobytes(), dtype=np.float32).reshape(n_pts, 3)
    if int(msg.point_step) >= 16:
        inten = np.frombuffer(np.ascontiguousarray(raw[:, 12:16]).tobytes(), dtype=np.float32).reshape(n_pts, 1)
    else:
        inten = np.zeros((n_pts, 1), dtype=np.float32)
    mask = np.all(np.isfinite(xyz), axis=1)
    r2 = xyz[:, 0] * xyz[:, 0] + xyz[:, 1] * xyz[:, 1]
    mask &= (r2 > 0.16) & (r2 <= max_range * max_range) & (xyz[:, 2] >= -0.8) & (xyz[:, 2] <= 2.2)
    return np.hstack([xyz[mask], inten[mask]]).astype(np.float32)


def odom_to_pose7(msg: Any) -> np.ndarray:
    p = msg.pose.pose.position
    q = msg.pose.pose.orientation
    return np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=np.float64)


def stamp_sec(msg: Any) -> float:
    return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9


def build_sweeps_world() -> List[Dict[str, Any]]:
    """Two complementary dual-robot sweeps in MuJoCo world coordinates (verified clear of walls/obstacles)."""
    return [
        {
            "name": "sweep1_zone_a_range_heading",
            "duration_sec": 95.0,
            "tasks_world": [
                # Phase 1: diff_drive loops around ackermann in Zone A (ranges 2-14m, all angles)
                {"task_id": 1, "robot": "diff_drive", "wx": 11.5, "wy": 2.5, "wyaw": 3.14, "note": "A_mid_north"},
                {"task_id": 2, "robot": "diff_drive", "wx": 10.5, "wy": -3.0, "wyaw": -1.57, "note": "A_mid_south"},
                {"task_id": 3, "robot": "ackermann",  "wx": 13.5, "wy": -3.5, "wyaw": 3.14, "note": "A_ack_south"},
                {"task_id": 4, "robot": "diff_drive", "wx": 3.5,  "wy": 2.5,  "wyaw": 3.14, "note": "A_west_far"},
                {"task_id": 5, "robot": "ackermann",  "wx": 11.0, "wy": 3.2,  "wyaw": 1.57, "note": "A_ack_center"},
                {"task_id": 6, "robot": "diff_drive", "wx": 12.0, "wy": 8.8,  "wyaw": 0.0,  "note": "A_north_clutter"},
                {"task_id": 7, "robot": "ackermann",  "wx": 3.0,  "wy": 2.8,  "wyaw": 3.14, "note": "A_ack_west_far"},
                {"task_id": 8, "robot": "diff_drive", "wx": 17.5, "wy": 1.0,  "wyaw": -1.57,"note": "A_east_return"},
            ],
        },
        {
            "name": "sweep2_zone_ab_clutter_occlusion",
            "duration_sec": 95.0,
            "tasks_world": [
                # Zone A -> Zone B blind corners: generates near-wall clutter, partial & full wall occlusion
                {"task_id": 1, "robot": "diff_drive", "wx": 2.0,  "wy": 3.0,  "wyaw": 3.14, "note": "B_entry_diff"},
                {"task_id": 2, "robot": "ackermann",  "wx": 8.0,  "wy": 0.5,  "wyaw": 3.14, "note": "A_clutter_ack"},
                {"task_id": 3, "robot": "diff_drive", "wx": -6.0, "wy": -0.5, "wyaw": -1.57,"note": "B_south_bay_diff"},
                {"task_id": 4, "robot": "ackermann",  "wx": 1.5,  "wy": 3.2,  "wyaw": 3.14, "note": "B_entry_ack"},
                {"task_id": 5, "robot": "diff_drive", "wx": -12.0,"wy": 3.2,  "wyaw": 3.14, "note": "B_west_occluded_diff"},
                {"task_id": 6, "robot": "ackermann",  "wx": -5.5, "wy": 3.6,  "wyaw": 3.14, "note": "B_north_corner_ack"},
                {"task_id": 7, "robot": "diff_drive", "wx": -6.0, "wy": -5.2, "wyaw": 0.0,  "note": "B_south_exit_diff"},
                {"task_id": 8, "robot": "ackermann",  "wx": -12.0,"wy": 3.0,  "wyaw": -1.57,"note": "B_west_bay_ack"},
            ],
        },
    ]


def collect_sweep(
    ros_helper: _RosHelper,
    sweep: Dict[str, Any],
    scene_tf: SceneTransform,
    scene_geom: Optional[SceneGeometry],
    out_dir: Path,
    sample_hz: float = 4.0,
) -> Dict[str, Any]:
    from dddmr_coop_msgs.msg import MissionState
    from nav_msgs.msg import Odometry
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2

    robots = ["diff_drive", "ackermann"]
    sweep_name = sweep["name"]
    sweep_dir = out_dir / sweep_name
    sweep_dir.mkdir(parents=True, exist_ok=True)

    # Convert world waypoints -> map frame and verify clearance
    tasks_map = []
    for t in sweep["tasks_world"]:
        wx, wy, wyaw = float(t["wx"]), float(t["wy"]), float(t["wyaw"])
        if scene_geom is not None:
            clr, obs_name = scene_geom.min_surface_distance_xy(wx, wy)
            if clr < 0.85:
                print(f"[warn] {sweep_name} T{t['task_id']} ({wx},{wy}) clearance={clr:.2f}m to {obs_name}", file=sys.stderr)
        mx, my, mz, myaw = scene_tf.world_to_map(
            wx, wy, 0.0, 0.0, 0.0, math.sin(0.5 * wyaw), math.cos(0.5 * wyaw)
        )
        tasks_map.append(
            {
                "task_id": int(t["task_id"]),
                "x": round(mx, 3),
                "y": round(my, 3),
                "z": round(mz, 3),
                "yaw": round(myaw, 3),
                "preferred_robot": str(t["robot"]),
                "note": str(t["note"]),
            }
        )

    # Reset world + relocalize cleanly
    print(f"\n=== [E01 Collect] {sweep_name} ===")
    ros_helper.cancel_and_clear_mission(timeout_sec=12.0)
    for r in robots:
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
    ok_rst, msg_rst = ros_helper.call_trigger("/sim/reset_world", timeout_sec=8.0)
    if not ok_rst:
        raise RuntimeError(f"/sim/reset_world failed: {msg_rst}")
    time.sleep(2.5)
    reloc = ros_helper.relocalize_from_ground_truth(
        robots=robots,
        gt_tpl="/{robot}/ground_truth",
        scene_meta_path=Path("/home/nvidia/map/coop_eval_arena/scene_meta.json"),
        timeout_sec=15.0,
    )
    print(f"[collect] relocalize ok={reloc['ok']} ({reloc['elapsed_sec']}s): {reloc['robots']}")
    for r in robots:
        ros_helper.call_mission_control(6, target_robot=r, timeout_sec=2.0)

    # Subscribe to lidar, ground_truth, localization/odometry, mission_state
    sub_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
    latest_pc: Dict[str, Optional[Any]] = {r: None for r in robots}
    latest_gt: Dict[str, Optional[Any]] = {r: None for r in robots}
    latest_odom: Dict[str, Optional[Any]] = {r: None for r in robots}
    mission_terminal = {"done": False, "status": 0, "completed": 0, "total": len(tasks_map)}

    subs = []
    for r in robots:
        subs.append(ros_helper.node.create_subscription(PointCloud2, f"/{r}/lidar/points", lambda m, k=r: latest_pc.__setitem__(k, m), sub_qos))
        subs.append(ros_helper.node.create_subscription(Odometry, f"/{r}/ground_truth", lambda m, k=r: latest_gt.__setitem__(k, m), sub_qos))
        subs.append(ros_helper.node.create_subscription(Odometry, f"/{r}/localization/odometry", lambda m, k=r: latest_odom.__setitem__(k, m), sub_qos))

    def _on_mission(msg: MissionState) -> None:
        mission_terminal["status"] = int(msg.mission_status)
        tasks = list(getattr(msg, "tasks", []))
        mission_terminal["completed"] = sum(1 for t in tasks if int(t.status) == 2)
        if int(msg.mission_status) in (3, 4, 5) and len(tasks) > 0:
            mission_terminal["done"] = True

    subs.append(ros_helper.node.create_subscription(MissionState, "/coop/mission_state", _on_mission, 10))

    # Wait briefly for initial messages before dispatching mission
    t_wait = time.monotonic() + 2.5
    while time.monotonic() < t_wait:
        ros_helper._rclpy.spin_once(ros_helper.node, timeout_sec=0.05)
        if all(latest_pc[r] is not None and latest_gt[r] is not None for r in robots):
            break

    ros_helper.dispatch_mission(tasks_map, auto_start=True)

    period = 1.0 / sample_hz
    t_start = time.monotonic()
    duration = float(sweep["duration_sec"])
    next_save = t_start
    frame_idx = 0
    saved_meta: List[Dict[str, Any]] = []

    try:
        while (time.monotonic() - t_start) < duration:
            ros_helper._rclpy.spin_once(ros_helper.node, timeout_sec=0.03)
            now_w = time.monotonic()
            if now_w >= next_save:
                next_save = now_w + period
                if all(latest_pc[r] is not None and latest_gt[r] is not None for r in robots):
                    diff_pc = latest_pc["diff_drive"]
                    ack_pc = latest_pc["ackermann"]
                    diff_gt = latest_gt["diff_drive"]
                    ack_gt = latest_gt["ackermann"]
                    diff_odom = latest_odom["diff_drive"]
                    ack_odom = latest_odom["ackermann"]

                    t_diff_pc = stamp_sec(diff_pc)
                    t_ack_pc = stamp_sec(ack_pc)
                    t_diff_gt = stamp_sec(diff_gt)
                    t_ack_gt = stamp_sec(ack_gt)

                    # Skip if lidar & gt are badly desynchronized (> 0.25s)
                    if abs(t_diff_pc - t_diff_gt) > 0.25 or abs(t_ack_pc - t_ack_gt) > 0.25:
                        continue

                    d_pts = pc2_to_xyzi(diff_pc)
                    a_pts = pc2_to_xyzi(ack_pc)
                    d_gt7 = odom_to_pose7(diff_gt)
                    a_gt7 = odom_to_pose7(ack_gt)
                    d_od7 = odom_to_pose7(diff_odom) if diff_odom is not None else np.full(7, np.nan)
                    a_od7 = odom_to_pose7(ack_odom) if ack_odom is not None else np.full(7, np.nan)

                    dist_xy = float(math.hypot(d_gt7[0] - a_gt7[0], d_gt7[1] - a_gt7[1]))
                    fname = f"frame_{frame_idx:04d}.npz"
                    np.savez_compressed(
                        sweep_dir / fname,
                        t_diff_pc=np.float64(t_diff_pc),
                        t_ack_pc=np.float64(t_ack_pc),
                        t_diff_gt=np.float64(t_diff_gt),
                        t_ack_gt=np.float64(t_ack_gt),
                        diff_pts=d_pts,
                        ack_pts=a_pts,
                        diff_gt_world=d_gt7,
                        ack_gt_world=a_gt7,
                        diff_odom_map=d_od7,
                        ack_odom_map=a_od7,
                    )
                    saved_meta.append(
                        {
                            "frame": fname,
                            "t_sim": round(0.5 * (t_diff_pc + t_ack_pc), 3),
                            "dist_xy_m": round(dist_xy, 3),
                            "diff_pts": int(len(d_pts)),
                            "ack_pts": int(len(a_pts)),
                        }
                    )
                    frame_idx += 1
            if mission_terminal["done"] and (now_w - t_start) > 5.0:
                print(f"[collect] {sweep_name} mission completed ({mission_terminal['completed']}/{mission_terminal['total']}), captured {frame_idx} frames")
                break
    finally:
        for s in subs:
            ros_helper.node.destroy_subscription(s)
        ros_helper.cancel_and_clear_mission(timeout_sec=10.0)

    dists = [m["dist_xy_m"] for m in saved_meta]
    summary = {
        "name": sweep_name,
        "frames": frame_idx,
        "mission_completed": mission_terminal["completed"],
        "mission_total": mission_terminal["total"],
        "dist_min_m": round(min(dists), 3) if dists else None,
        "dist_max_m": round(max(dists), 3) if dists else None,
        "relocalize": reloc,
    }
    (sweep_dir / "index.json").write_text(json.dumps({"summary": summary, "frames": saved_meta}, indent=2), encoding="utf-8")
    print(f"[collect] {sweep_name} done: frames={frame_idx}, dist=[{summary['dist_min_m']}, {summary['dist_max_m']}]m")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect synchronized E01 dual-robot point-cloud dataset")
    ap.add_argument("--output-dir", default=str(Path.home() / "eval_results/e01_probe/dataset"))
    ap.add_argument("--scene-meta", default="/home/nvidia/map/coop_eval_arena/scene_meta.json")
    ap.add_argument("--sample-hz", type=float, default=4.0)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = Path(args.scene_meta)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    scene_tf = SceneTransform(meta["transform"])
    xml_path = meta_path.parent / str(meta["xml"])
    scene_geom = SceneGeometry(xml_path) if xml_path.is_file() else None

    ros_helper = _RosHelper()
    try:
        sweep_summaries = []
        for sweep in build_sweeps_world():
            sweep_summaries.append(collect_sweep(ros_helper, sweep, scene_tf, scene_geom, out_dir, sample_hz=args.sample_hz))
    finally:
        ros_helper.close()

    dataset_meta = {
        "scene_meta": str(meta_path),
        "scene_xml": str(xml_path),
        "lidar_extrinsics_base_to_lidar": {
            "diff_drive": [0.0, 0.0, 0.307],
            "ackermann": [0.0, 0.0, 0.384],
        },
        "vehicle_dimensions_m": {
            "diff_drive": {"length": 0.73, "width": 0.46, "height": 0.31},
            "ackermann": {"length": 0.82, "width": 0.63, "height": 0.41},
        },
        "sweeps": sweep_summaries,
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(dataset_meta, indent=2), encoding="utf-8")
    print(f"\n[E01 Collect] Saved dataset metadata to {out_dir / 'dataset_meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
