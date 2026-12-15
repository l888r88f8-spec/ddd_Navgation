#!/usr/bin/env python3
"""
Batch experiment runner and quantitative aggregator for cooperative navigation benchmarks.

Subcommands:
  run        Execute scenarios from a YAML suite against a running simulation/stack.
  aggregate  Aggregate all summary.json files under a directory into CSV & Markdown reports.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml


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


def _flatten_summary(summary: Dict[str, Any], path: Path) -> Dict[str, Any]:
    meta = summary.get("meta", {})
    mission = summary.get("mission", {})
    safety = summary.get("safety", {})
    comms = summary.get("comms", {})
    robots = summary.get("robots", {})

    # Aggregate across robots (or pick target robot if specified)
    ate_xys = []
    ate_yaws = []
    own_covs = []
    comb_covs = []
    fault_comb_covs = []
    mppi_p95s = []
    mppi_maxs = []
    peak_decels = []
    jerk_rmss = []
    jerk_maxs = []
    ext_max_pts = []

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
        "scenario": meta.get("scenario", path.parent.parent.name),
        "run_id": meta.get("run_id", path.parent.name),
        "elapsed_sec": meta.get("elapsed_sec"),
        "finish_reason": meta.get("finish_reason", ""),
        "completion_rate": mission.get("completion_rate"),
        "completed_tasks": mission.get("completed_tasks"),
        "total_tasks": mission.get("total_tasks"),
        "mission_duration_sec": mission.get("duration_sec"),
        "takeover_latency_sec": mission.get("takeover_latency_sec"),
        "collided": 1.0 if safety.get("collided") else 0.0,
        "collision_events": safety.get("total_collision_events", 0),
        "min_peer_dist_m": safety.get("min_peer_distance_m"),
        "ate_xy_rmse_m": _mean_or_none(ate_xys),
        "ate_yaw_rmse_rad": _mean_or_none(ate_yaws),
        "bw_mean_kbps": comms.get("mean_bandwidth_kbps"),
        "bw_peak_1s_kbps": comms.get("peak_1s_bandwidth_kbps"),
        "ext_cloud_max_pts": max(ext_max_pts) if ext_max_pts else None,
        "own_fov_cov_mean": _mean_or_none(own_covs),
        "comb_fov_cov_mean": _mean_or_none(comb_covs),
        "fault_comb_fov_cov_mean": _mean_or_none(fault_comb_covs),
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
        "bw_mean_kbps",
        "bw_peak_1s_kbps",
        "comb_fov_cov_mean",
        "fault_comb_fov_cov_mean",
        "mppi_p95_ms",
        "peak_decel_mps2",
        "jerk_rms_mps3",
        "jerk_max_abs_mps3",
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
        "| Scenario | N | ATE XY RMSE (m) | Completion (%) | Collision (%) | BW Mean (KB/s) | FOV Cov (%) | Fault FOV (%) | MPPI P95 (ms) | Peak Decel (m/s²) | Jerk RMS (m/s³) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for scenario, srows in grouped.items():
        sdict: Dict[str, Any] = {"scenario": scenario, "runs": len(srows)}
        for col in metric_cols:
            vals = [r[col] for r in srows]
            sdict[f"{col}_mean"] = _mean_or_none(vals)
            sdict[f"{col}_std"] = _std_or_none(vals)
        summary_rows.append(sdict)

        md_lines.append(
            "| {sc} | {n} | {ate} | {comp} | {col} | {bw} | {fov} | {ffov} | {mppi} | {decel} | {jerk} |".format(
                sc=scenario,
                n=len(srows),
                ate=_fmt_mean_std([r["ate_xy_rmse_m"] for r in srows], 3),
                comp=_fmt_mean_std([r["completion_rate"] for r in srows], 1, 100.0),
                col=_fmt_mean_std([r["collided"] for r in srows], 1, 100.0),
                bw=_fmt_mean_std([r["bw_mean_kbps"] for r in srows], 2),
                fov=_fmt_mean_std([r["comb_fov_cov_mean"] for r in srows], 1, 100.0),
                ffov=_fmt_mean_std([r["fault_comb_fov_cov_mean"] for r in srows], 1, 100.0),
                mppi=_fmt_mean_std([r["mppi_p95_ms"] for r in srows], 2),
                decel=_fmt_mean_std([r["peak_decel_mps2"] for r in srows], 2),
                jerk=_fmt_mean_std([r["jerk_rms_mps3"] for r in srows], 2),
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


def _run_cmd(cmd: List[str], check: bool = False, timeout: Optional[float] = None) -> int:
    proc = subprocess.run(cmd, check=check, timeout=timeout)
    return proc.returncode


def _set_fault_params(robot: str, params: Dict[str, Any]) -> None:
    if not params:
        return
    import rclpy
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
    from rcl_interfaces.srv import SetParameters

    node_srv = f"/{robot}/fault_injector/set_parameters"
    need_init = not rclpy.ok()
    if need_init:
        rclpy.init()
    node = rclpy.create_node("coop_eval_param_setter")
    try:
        client = node.create_client(SetParameters, node_srv)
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
        rclpy.spin_until_future_complete(node, fut, timeout_sec=5.0)
        res = fut.result()
        if res is None:
            print(f"[warn] {node_srv} timed out", file=sys.stderr)
        else:
            for p, r in zip(req.parameters, res.results):
                if not r.successful:
                    print(f"[warn] param {p.name} rejected: {r.reason}", file=sys.stderr)
    finally:
        node.destroy_node()
        if need_init and rclpy.ok():
            rclpy.shutdown()


def _reset_fault_injector(robot: str) -> None:
    import rclpy
    from std_srvs.srv import Trigger

    srv = f"/{robot}/coop/fault_injector/reset"
    need_init = not rclpy.ok()
    if need_init:
        rclpy.init()
    node = rclpy.create_node("coop_eval_reset_client")
    try:
        client = node.create_client(Trigger, srv)
        if not client.wait_for_service(timeout_sec=2.0):
            return
        fut = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, fut, timeout_sec=3.0)
    finally:
        node.destroy_node()
        if need_init and rclpy.ok():
            rclpy.shutdown()


def _dispatch_mission(tasks_cfg: List[Dict[str, Any]], auto_start: bool = True) -> None:
    import rclpy
    from dddmr_coop_msgs.msg import MissionTask
    from dddmr_coop_msgs.srv import SetMission
    from geometry_msgs.msg import PoseStamped

    rclpy.init()
    node = rclpy.create_node("coop_eval_mission_dispatcher")
    try:
        client = node.create_client(SetMission, "/coop/mission/set_tasks")
        if not client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("/coop/mission/set_tasks service not available")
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
        rclpy.spin_until_future_complete(node, fut, timeout_sec=5.0)
        res = fut.result()
        if res is None or not res.ok:
            raise RuntimeError(f"SetMission failed: {res.message if res else 'timeout'}")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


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
    out_root.mkdir(parents=True, exist_ok=True)
    recorder_script = Path(__file__).resolve().parent / "coop_eval_recorder.py"

    robots = str(defaults.get("robots", "diff_drive,ackermann"))
    gt_tpl = str(defaults.get("gt_topic_template", "/{robot}/ground_truth/odom"))
    use_sim_time = bool(defaults.get("use_sim_time", True))

    for sc in scenarios:
        sc_name = str(sc["name"])
        repeats = int(args.repeats if args.repeats > 0 else sc.get("repeats", defaults.get("repeats", 1)))
        duration = float(sc.get("duration_sec", defaults.get("duration_sec", 90.0)))
        stop_on_done = bool(sc.get("stop_on_mission_done", defaults.get("stop_on_mission_done", True)))
        faults_by_robot: Dict[str, Dict[str, Any]] = sc.get("fault_injectors", {})
        tasks_cfg = sc.get("tasks", defaults.get("tasks", []))

        for rep in range(repeats):
            run_id = f"run_{rep:02d}"
            run_dir = out_root / sc_name / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n=== Scenario [{sc_name}] {run_id} ({rep + 1}/{repeats}) ===")

            # Configure fault injectors
            for r in [x.strip() for x in robots.split(",") if x.strip()]:
                r_params = dict(faults_by_robot.get(r, {}))
                if not r_params:
                    r_params = {"active": False, "fault_mode": "none", "comms_degrade_enabled": False}
                else:
                    r_params.setdefault("seed", int(defaults.get("base_seed", 42)) + rep)
                if not args.dry_run:
                    _reset_fault_injector(r)
                    _set_fault_params(r, r_params)

            if tasks_cfg and not args.dry_run and not args.no_dispatch_mission:
                _dispatch_mission(tasks_cfg, auto_start=True)

            cmd = [
                sys.executable,
                str(recorder_script),
                "--scenario", sc_name,
                "--run-id", run_id,
                "--robots", robots,
                "--output-dir", str(run_dir),
                "--duration", str(duration),
                "--gt-topic-template", gt_tpl,
            ]
            if stop_on_done:
                cmd.append("--stop-on-mission-done")
            if use_sim_time:
                cmd.extend(["--ros-args", "-p", "use_sim_time:=true"])

            if args.dry_run:
                print("[dry-run]", " ".join(cmd))
            else:
                _run_cmd(cmd, check=False)
                # Clear faults after run
                for r in [x.strip() for x in robots.split(",") if x.strip()]:
                    _set_fault_params(
                        r, {"active": False, "fault_mode": "none", "comms_degrade_enabled": False}
                    )
                time.sleep(float(defaults.get("cooldown_sec", 2.0)))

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
    p_run.add_argument("--dry-run", action="store_true", help="Print commands without invoking ROS 2 nodes")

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
