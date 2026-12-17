#!/usr/bin/env python3
"""
E01 Offline Mutual-Observation & ROI Gating-Bias Calibration Probe.

Evaluates pure 3D LiDAR cross-vehicle pose extraction (ackermann <-> diff_drive) on
datasets captured by e01_collect_dataset.py:
  1) Range & relative-aspect accuracy/recall (Raw Centroid vs L-Shape Box Fitting)
  2) Occlusion & clutter false-association rate (negative control)
  3) Mahalanobis ROI gating truncation & selection bias sweep as prior error approaches gate boundary
  4) Usable regime recommendation: full (x, y, yaw) vs position-only (x, y) & reflective pillar Go/No-Go
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from coop_eval_recorder import SceneGeometry, quat_xyzw_to_matrix, wrap_angle


def pose7_to_Rt(p7: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    t = p7[:3].astype(np.float64)
    R = quat_xyzw_to_matrix(float(p7[3]), float(p7[4]), float(p7[5]), float(p7[6]))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return R, t, yaw


def wrap_pi_over_2(a: float) -> float:
    """Wrap angle to [-pi/2, pi/2] (axial / mod-180 deg error)."""
    a = wrap_angle(a)
    if a > 0.5 * math.pi:
        a -= math.pi
    elif a < -0.5 * math.pi:
        a += math.pi
    return a


def connected_components_2d(pts_xy: np.ndarray, cell_size: float = 0.16) -> List[np.ndarray]:
    """Fast 8-neighbor grid connected-component clustering in 2D."""
    if len(pts_xy) == 0:
        return []
    ix = np.floor(pts_xy[:, 0] / cell_size).astype(np.int64)
    iy = np.floor(pts_xy[:, 1] / cell_size).astype(np.int64)
    cell_to_idx: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for k in range(len(pts_xy)):
        cell_to_idx[(int(ix[k]), int(iy[k]))].append(k)

    visited = set()
    clusters: List[np.ndarray] = []
    for cell in cell_to_idx:
        if cell in visited:
            continue
        stack = [cell]
        visited.add(cell)
        idxs: List[int] = []
        while stack:
            cx, cy = stack.pop()
            idxs.extend(cell_to_idx[(cx, cy)])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (cx + dx, cy + dy)
                    if nb in cell_to_idx and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        clusters.append(np.asarray(idxs, dtype=np.int64))
    return clusters


def fit_lshape_box(
    pts_xy: np.ndarray,
    obs_xy: np.ndarray,
    length_m: float,
    width_m: float,
    prior_yaw: Optional[float] = None,
) -> Tuple[float, float, float, float, float]:
    """
    Fit an oriented (length_m x width_m) rectangle to partial (one-sided L-shape) LiDAR returns.

    Aligns the visible near-side edges (facing obs_xy) to the rectangle boundary to eliminate
    the systematic centroid pull toward the observer.

    Returns: (cx, cy, yaw_resolved, fit_rmse_m, lshape_confidence)
    """
    centroid = pts_xy.mean(axis=0)
    rel = pts_xy - centroid
    obs_rel = obs_xy - centroid

    # Coarse search over [0, pi) at 2 deg steps, then fine 0.5 deg refinement
    def _eval_angle(theta: float) -> Tuple[float, np.ndarray, float, float, float]:
        c, s = math.cos(theta), math.sin(theta)
        # Rotate points into box frame: u along length, v along width
        u = c * rel[:, 0] + s * rel[:, 1]
        v = -s * rel[:, 0] + c * rel[:, 1]
        obs_u = c * obs_rel[0] + s * obs_rel[1]
        obs_v = -s * obs_rel[0] + c * obs_rel[1]

        # Near-side face along u is max(u) if observer is at +u, else min(u)
        # Anchor center using 92nd/8th percentile to stay robust to 1-2 outlier points
        if obs_u >= 0.0:
            u_near = float(np.percentile(u, 94))
            cu = u_near - 0.5 * length_m
        else:
            u_near = float(np.percentile(u, 6))
            cu = u_near + 0.5 * length_m

        if obs_v >= 0.0:
            v_near = float(np.percentile(v, 94))
            cv = v_near - 0.5 * width_m
        else:
            v_near = float(np.percentile(v, 6))
            cv = v_near + 0.5 * width_m

        # Signed coords relative to anchored box center
        du = u - cu
        dv = v - cv
        # Distance to the two visible near faces (L-shape) + penalty for points sticking outside box
        u_face = 0.5 * length_m if obs_u >= 0.0 else -0.5 * length_m
        v_face = 0.5 * width_m if obs_v >= 0.0 else -0.5 * width_m
        dist_u = np.abs(du - u_face)
        dist_v = np.abs(dv - v_face)
        d_edge = np.minimum(dist_u, dist_v)

        out_u = np.maximum(0.0, np.abs(du) - 0.5 * length_m)
        out_v = np.maximum(0.0, np.abs(dv) - 0.5 * width_m)
        out_pen = np.hypot(out_u, out_v)

        # Span match penalty: observed span should not exceed box size
        span_u = float(np.percentile(u, 96) - np.percentile(u, 4))
        span_v = float(np.percentile(v, 96) - np.percentile(v, 4))
        overflow = max(0.0, span_u - length_m - 0.05) + max(0.0, span_v - width_m - 0.05)

        cost = float(np.mean(d_edge * d_edge) + 2.5 * np.mean(out_pen * out_pen) + 0.5 * overflow * overflow)

        # Back to world frame
        center_w = centroid + np.array([c * cu - s * cv, s * cu + c * cv], dtype=np.float64)
        rmse = float(math.sqrt(max(0.0, float(np.mean(d_edge * d_edge)))))
        # Two-edge support: fraction of points closer to u-face vs v-face (both > 0.15 => strong L-shape)
        f_u = float(np.mean(dist_u < dist_v))
        f_v = 1.0 - f_u
        two_edge = min(f_u, f_v) * 2.0  # in [0, 1], 1 = balanced L-shape
        return cost, center_w, rmse, two_edge, max(span_u / length_m, span_v / width_m)

    best_cost = 1e18
    best_theta = 0.0
    for deg in range(0, 180, 3):
        th = math.radians(deg)
        cost, _, _, _, _ = _eval_angle(th)
        if cost < best_cost:
            best_cost = cost
            best_theta = th

    # Fine refinement around best_theta (+/- 4 deg in 0.5 deg steps)
    best_res = _eval_angle(best_theta)
    for k in range(-8, 9):
        th = best_theta + math.radians(0.5 * k)
        res = _eval_angle(th)
        if res[0] < best_res[0]:
            best_res = res
            best_theta = th

    _, center_w, rmse, two_edge, span_cov = best_res

    # Resolve 180-deg heading ambiguity using prior_yaw if provided
    yaw_ax = wrap_angle(best_theta)
    if prior_yaw is not None:
        cand1 = yaw_ax
        cand2 = wrap_angle(yaw_ax + math.pi)
        yaw_resolved = cand1 if abs(wrap_angle(cand1 - prior_yaw)) <= abs(wrap_angle(cand2 - prior_yaw)) else cand2
    else:
        yaw_resolved = yaw_ax

    # Heading confidence combines fit quality, 2-edge L-shape visibility, and span coverage
    conf = float(
        np.clip(
            math.exp(-rmse / 0.08) * (0.4 + 0.6 * two_edge) * min(1.0, span_cov / 0.65),
            0.0,
            1.0,
        )
    )
    return float(center_w[0]), float(center_w[1]), float(yaw_resolved), rmse, conf


@dataclass
class ExtractResult:
    detected: bool
    n_pts: int = 0
    centroid_xy: Optional[Tuple[float, float]] = None
    box_xy: Optional[Tuple[float, float]] = None
    box_yaw: Optional[float] = None
    fit_rmse_m: float = math.nan
    yaw_conf: float = 0.0
    maha_dist: float = math.nan
    n_clusters_valid: int = 0


def extract_peer_in_roi(
    pts_lidar: np.ndarray,
    obs_R: np.ndarray,
    obs_t: np.ndarray,
    lidar_z_offset: float,
    prior_xy: Tuple[float, float],
    prior_yaw: Optional[float],
    gate_radius_m: float,
    tgt_length: float,
    tgt_width: float,
    tgt_height: float,
    min_pts: int = 6,
) -> ExtractResult:
    """
    Prior-gated ROI extraction in observer world-aligned horizontal frame:
      1) Transform raw LiDAR points to world frame using observer pose + lidar_z_offset
      2) Spatial pre-filter around prior_xy within (gate_radius_m + 0.6m)
      3) Tall-structure (wall/pillar) column rejection: reject 0.25m XY cells that have returns > tgt_height + 0.35m
      4) Ground removal (z < 0.07m) & height band (z <= tgt_height + 0.20m)
      5) 2D connected-component clustering + geometric footprint filter
      6) Select candidate closest to prior within gate_radius_m & run L-shape box fitting
    """
    if len(pts_lidar) == 0:
        return ExtractResult(detected=False)

    # Transform to world frame
    pts_base = pts_lidar[:, :3].astype(np.float64)
    pts_base[:, 2] += lidar_z_offset
    pts_w = (obs_R @ pts_base.T).T + obs_t

    px, py = float(prior_xy[0]), float(prior_xy[1])
    pad_r = gate_radius_m + 0.65
    dx = pts_w[:, 0] - px
    dy = pts_w[:, 1] - py
    in_pad = (dx * dx + dy * dy) <= (pad_r * pad_r)
    pts_roi = pts_w[in_pad]
    if len(pts_roi) < min_pts:
        return ExtractResult(detected=False)

    # Tall-structure rejection (walls & pillars exceed vehicle height + 0.32m)
    tall_thresh = tgt_height + 0.32
    tall_mask = pts_roi[:, 2] > tall_thresh
    cell_tall = 0.25
    tall_cells = set()
    if np.any(tall_mask):
        t_ix = np.floor(pts_roi[tall_mask, 0] / cell_tall).astype(np.int64)
        t_iy = np.floor(pts_roi[tall_mask, 1] / cell_tall).astype(np.int64)
        for cx, cy in zip(t_ix, t_iy):
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    tall_cells.add((int(cx + ox), int(cy + oy)))

    # Ground removal + target height band + circular ROI gate
    z_ok = (pts_roi[:, 2] >= 0.07) & (pts_roi[:, 2] <= tgt_height + 0.22)
    r_ok = ((pts_roi[:, 0] - px) ** 2 + (pts_roi[:, 1] - py) ** 2) <= (gate_radius_m * gate_radius_m)
    cand_pts = pts_roi[z_ok & r_ok]
    if len(cand_pts) < min_pts:
        return ExtractResult(detected=False)

    if tall_cells:
        c_ix = np.floor(cand_pts[:, 0] / cell_tall).astype(np.int64)
        c_iy = np.floor(cand_pts[:, 1] / cell_tall).astype(np.int64)
        keep = np.array([(int(x), int(y)) not in tall_cells for x, y in zip(c_ix, c_iy)], dtype=bool)
        cand_pts = cand_pts[keep]
    if len(cand_pts) < min_pts:
        return ExtractResult(detected=False)

    # Cluster remaining non-ground, non-tall points in ROI
    clusters = connected_components_2d(cand_pts[:, :2], cell_size=0.18)
    max_diag = math.hypot(tgt_length, tgt_width) * 1.45
    valid_cands = []
    for idxs in clusters:
        if len(idxs) < min_pts:
            continue
        cpts = cand_pts[idxs]
        span_x = float(cpts[:, 0].max() - cpts[:, 0].min())
        span_y = float(cpts[:, 1].max() - cpts[:, 1].min())
        diag = math.hypot(span_x, span_y)
        z_max = float(cpts[:, 2].max())
        # Reject huge clusters (merged crates/walls) or tiny noise specks
        if diag > max_diag or diag < 0.14:
            continue
        if z_max > tgt_height + 0.20:
            continue
        mean_xy = cpts[:, :2].mean(axis=0)
        d_prior = float(math.hypot(mean_xy[0] - px, mean_xy[1] - py))
        if d_prior > gate_radius_m:
            continue
        valid_cands.append((d_prior, -len(idxs), cpts))

    if not valid_cands:
        return ExtractResult(detected=False)

    # Select cluster closest to prior (ties broken by point count)
    valid_cands.sort(key=lambda item: (item[0], item[1]))
    d_prior, _, best_pts = valid_cands[0]
    cent = best_pts[:, :2].mean(axis=0)
    bx, by, byaw, rmse, conf = fit_lshape_box(
        best_pts[:, :2],
        obs_t[:2],
        length_m=tgt_length,
        width_m=tgt_width,
        prior_yaw=prior_yaw,
    )
    return ExtractResult(
        detected=True,
        n_pts=int(len(best_pts)),
        centroid_xy=(float(cent[0]), float(cent[1])),
        box_xy=(bx, by),
        box_yaw=byaw,
        fit_rmse_m=rmse,
        yaw_conf=conf,
        maha_dist=d_prior,
        n_clusters_valid=len(valid_cands),
    )


def summarize_errors(vals: List[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"n": 0, "rmse": None, "mean": None, "med": None, "p95": None, "max": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "rmse": round(float(np.sqrt(np.mean(a * a))), 4),
        "mean": round(float(np.mean(a)), 4),
        "med": round(float(np.median(a)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "max": round(float(np.max(a)), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="E01 mutual-observation & ROI gating-bias calibration probe")
    ap.add_argument("--dataset-dir", default=str(Path.home() / "eval_results/e01_probe/dataset"))
    ap.add_argument("--output-dir", default=str(Path.home() / "eval_results/e01_probe/report"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds_dir = Path(args.dataset_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((ds_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    xml_path = Path(meta["scene_xml"])
    scene_geom = SceneGeometry(xml_path)
    lidar_z = {k: float(v[2]) for k, v in meta["lidar_extrinsics_base_to_lidar"].items()}
    veh_dim = meta["vehicle_dimensions_m"]

    # Load all frames across sweeps
    frame_files: List[Tuple[str, Path]] = []
    for sw in meta["sweeps"]:
        sw_dir = ds_dir / sw["name"]
        for fp in sorted(sw_dir.glob("frame_*.npz")):
            frame_files.append((sw["name"], fp))

    print(f"[E01 Probe] Loaded {len(frame_files)} synchronized frames from {ds_dir}")

    rng = np.random.default_rng(args.seed)

    # =========================================================================
    # Experiment E01-1 & E01-2: Nominal Prior (sigma_xy=0.35m, sigma_yaw=15deg, gate=1.35m)
    #   Stratified by direction, LOS clear vs occluded, range bins, aspect bins
    # =========================================================================
    sigma_xy_nom = 0.35
    sigma_yaw_nom = math.radians(15.0)
    gate_nom = 1.35  # ~3*sigma_xy + small margin

    range_bins = [(0.0, 3.0, "1.5-3m"), (3.0, 6.0, "3-6m"), (6.0, 10.0, "6-10m"), (10.0, 15.0, "10-15m"), (15.0, 30.0, ">15m")]

    records: List[Dict[str, Any]] = []
    loaded_pairs: List[Dict[str, Any]] = []  # Cache clear frames for Experiment E01-3 bias sweep

    for sw_name, fp in frame_files:
        z = np.load(fp)
        poses = {
            "diff_drive": pose7_to_Rt(z["diff_gt_world"]),
            "ackermann": pose7_to_Rt(z["ack_gt_world"]),
        }
        clouds = {
            "diff_drive": z["diff_pts"],
            "ackermann": z["ack_pts"],
        }

        for obs, tgt in [("ackermann", "diff_drive"), ("diff_drive", "ackermann")]:
            obs_R, obs_t, obs_yaw = poses[obs]
            tgt_R, tgt_t, tgt_yaw = poses[tgt]
            dist_xy = float(math.hypot(tgt_t[0] - obs_t[0], tgt_t[1] - obs_t[1]))
            if dist_xy < 0.8 or dist_xy > 20.5:
                continue

            # Independent geometric LOS check using MuJoCo XML
            ray_dir = np.array([[(tgt_t[0] - obs_t[0]) / dist_xy, (tgt_t[1] - obs_t[1]) / dist_xy]], dtype=np.float64)
            hit_dist = float(scene_geom.raycast_2d(float(obs_t[0]), float(obs_t[1]), ray_dir, max_range=dist_xy + 1.0)[0])
            los_clear = hit_dist >= (dist_xy - 0.35)
            clutter_dist, clutter_name = scene_geom.min_surface_distance_xy(float(tgt_t[0]), float(tgt_t[1]))

            # Relative aspect angle: 0 deg = front/rear axial, 90 deg = broadside
            ray_angle = math.atan2(tgt_t[1] - obs_t[1], tgt_t[0] - obs_t[0])
            aspect_deg = abs(math.degrees(wrap_pi_over_2(tgt_yaw - ray_angle)))  # in [0, 90]
            if aspect_deg < 25.0:
                aspect_bin = "axial(0-25d)"
            elif aspect_deg > 65.0:
                aspect_bin = "broadside(65-90d)"
            else:
                aspect_bin = "oblique(25-65d)"

            # Perturbed prior (simulating degraded peer broadcast)
            px = float(tgt_t[0] + rng.normal(0.0, sigma_xy_nom))
            py = float(tgt_t[1] + rng.normal(0.0, sigma_xy_nom))
            pyaw = wrap_angle(tgt_yaw + float(rng.normal(0.0, sigma_yaw_nom)))

            dim = veh_dim[tgt]
            res = extract_peer_in_roi(
                pts_lidar=clouds[obs],
                obs_R=obs_R,
                obs_t=obs_t,
                lidar_z_offset=lidar_z[obs],
                prior_xy=(px, py),
                prior_yaw=pyaw,
                gate_radius_m=gate_nom,
                tgt_length=float(dim["length"]),
                tgt_width=float(dim["width"]),
                tgt_height=float(dim["height"]),
            )

            cent_err = math.hypot(res.centroid_xy[0] - tgt_t[0], res.centroid_xy[1] - tgt_t[1]) if res.detected else math.nan
            box_err = math.hypot(res.box_xy[0] - tgt_t[0], res.box_xy[1] - tgt_t[1]) if res.detected else math.nan
            yaw_ax_err = abs(math.degrees(wrap_pi_over_2(res.box_yaw - tgt_yaw))) if res.detected else math.nan
            yaw_full_err = abs(math.degrees(wrap_angle(res.box_yaw - tgt_yaw))) if res.detected else math.nan
            # False association: detected when LOS is occluded, OR detected > 0.75m away from true target (locked onto crate/wall)
            false_assoc = bool(res.detected and ((not los_clear) or (box_err > 0.75)))
            true_pos = bool(res.detected and los_clear and (box_err <= 0.75))

            rbin = ">15m"
            for lo, hi, lbl in range_bins:
                if lo <= dist_xy < hi:
                    rbin = lbl
                    break

            records.append(
                {
                    "sweep": sw_name,
                    "frame": fp.name,
                    "pair": f"{obs}->{tgt}",
                    "obs": obs,
                    "tgt": tgt,
                    "dist_m": round(dist_xy, 3),
                    "range_bin": rbin,
                    "aspect_deg": round(aspect_deg, 1),
                    "aspect_bin": aspect_bin,
                    "los_clear": los_clear,
                    "clutter_dist_m": round(clutter_dist, 3),
                    "clutter_name": clutter_name,
                    "detected": res.detected,
                    "true_pos": true_pos,
                    "false_assoc": false_assoc,
                    "n_pts": res.n_pts,
                    "cent_err_m": round(cent_err, 4) if math.isfinite(cent_err) else None,
                    "box_err_m": round(box_err, 4) if math.isfinite(box_err) else None,
                    "yaw_ax_err_deg": round(yaw_ax_err, 2) if math.isfinite(yaw_ax_err) else None,
                    "yaw_full_err_deg": round(yaw_full_err, 2) if math.isfinite(yaw_full_err) else None,
                    "fit_rmse_m": round(res.fit_rmse_m, 4) if math.isfinite(res.fit_rmse_m) else None,
                    "yaw_conf": round(res.yaw_conf, 3),
                }
            )

            # Subsample clear mid-range frames (3-10m) for E01-3 gating truncation-bias sweep
            if los_clear and 2.5 <= dist_xy <= 10.5 and len(loaded_pairs) < 160:
                loaded_pairs.append(
                    {
                        "pair": f"{obs}->{tgt}",
                        "obs": obs,
                        "tgt": tgt,
                        "obs_R": obs_R,
                        "obs_t": obs_t,
                        "tgt_t": tgt_t,
                        "tgt_yaw": tgt_yaw,
                        "pts": clouds[obs],
                        "dist_m": dist_xy,
                    }
                )

    # Save per-frame CSV
    csv_path = out_dir / "e01_frame_records.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    # =========================================================================
    # Experiment E01-3: ROI Gating Truncation & Selection Bias Sweep
    #   Fix gate_radius_m = 1.0m, sweep systematic prior bias b_prior along +radial (away from obs)
    #   and +lateral from 0.0m to 1.5m (0.0 to 1.5 * r_gate)
    # =========================================================================
    gate_bias_r = 1.0
    bias_levels = [0.0, 0.25, 0.50, 0.70, 0.85, 1.00, 1.15, 1.30]
    bias_sweep_rows = []
    for b in bias_levels:
        radial_errs = []
        lateral_errs = []
        xy_errs = []
        yaw_errs = []
        n_total = 0
        n_det = 0
        n_false = 0
        for item in loaded_pairs:
            n_total += 1
            obs_t = item["obs_t"]
            tgt_t = item["tgt_t"]
            tgt_yaw = item["tgt_yaw"]
            dim = veh_dim[item["tgt"]]
            # Unit radial vector (obs -> tgt) & lateral vector
            u_rad = (tgt_t[:2] - obs_t[:2]) / item["dist_m"]
            u_lat = np.array([-u_rad[1], u_rad[0]], dtype=np.float64)
            # Apply systematic prior bias along +u_rad (plus small 0.15m zero-mean jitter)
            jitter = rng.normal(0.0, 0.15, size=2)
            prior_xy = tgt_t[:2] + b * u_rad + jitter
            res = extract_peer_in_roi(
                pts_lidar=item["pts"],
                obs_R=item["obs_R"],
                obs_t=obs_t,
                lidar_z_offset=lidar_z[item["obs"]],
                prior_xy=(float(prior_xy[0]), float(prior_xy[1])),
                prior_yaw=tgt_yaw,
                gate_radius_m=gate_bias_r,
                tgt_length=float(dim["length"]),
                tgt_width=float(dim["width"]),
                tgt_height=float(dim["height"]),
            )
            if res.detected:
                n_det += 1
                err_vec = np.array([res.box_xy[0] - tgt_t[0], res.box_xy[1] - tgt_t[1]], dtype=np.float64)
                e_xy = float(np.linalg.norm(err_vec))
                if e_xy > 0.75:
                    n_false += 1
                else:
                    radial_errs.append(float(np.dot(err_vec, u_rad)))
                    lateral_errs.append(float(np.dot(err_vec, u_lat)))
                    xy_errs.append(e_xy)
                    yaw_errs.append(abs(math.degrees(wrap_pi_over_2(res.box_yaw - tgt_yaw))))

        bias_sweep_rows.append(
            {
                "prior_bias_m": b,
                "bias_over_gate": round(b / gate_bias_r, 2),
                "n_total": n_total,
                "accept_rate_pct": round(100.0 * n_det / max(1, n_total), 1),
                "false_assoc_pct": round(100.0 * n_false / max(1, n_total), 2),
                "radial_bias_mean_m": round(float(np.mean(radial_errs)), 4) if radial_errs else None,
                "radial_err_std_m": round(float(np.std(radial_errs)), 4) if radial_errs else None,
                "lateral_bias_mean_m": round(float(np.mean(lateral_errs)), 4) if lateral_errs else None,
                "xy_rmse_m": round(float(np.sqrt(np.mean(np.square(xy_errs)))), 4) if xy_errs else None,
                "yaw_ax_p95_deg": round(float(np.percentile(yaw_errs, 95)), 2) if yaw_errs else None,
            }
        )

    # =========================================================================
    # Aggregate Tables & Markdown Report
    # =========================================================================
    md = [
        "# E01 Pure-LiDAR Cross-Vehicle Mutual Observation & ROI Gating-Bias Calibration Report",
        "",
        f"- Dataset: `{ds_dir}` ({len(frame_files)} synchronized frames, {len(records)} directed observation samples)",
        f"- Nominal prior perturbation: `sigma_xy = {sigma_xy_nom:.2f} m`, `sigma_yaw = {math.degrees(sigma_yaw_nom):.0f} deg`, Mahalanobis ROI gate radius = `{gate_nom:.2f} m`",
        "",
        "## 1. Range-Stratified Performance (LOS Clear Frames)",
        "",
        "| Direction | Range Bin | N (LOS) | Recall (%) | False Assoc (%) | Med Pts | Centroid XY RMSE (m) | L-Shape Box XY RMSE (m) | Box XY P95 (m) | Axial Yaw RMSE (deg) | Axial Yaw P95 (deg) | High-Conf Yaw P95 (deg) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    summary_json: Dict[str, Any] = {
        "n_frames": len(frame_files),
        "n_samples": len(records),
        "range_table": [],
        "aspect_table": [],
        "occlusion_negative_control": {},
        "clutter_sensitivity": [],
        "gating_bias_sweep": bias_sweep_rows,
    }

    for pair in ["ackermann->diff_drive", "diff_drive->ackermann"]:
        for _, _, rbin in range_bins:
            sub = [r for r in records if r["pair"] == pair and r["range_bin"] == rbin and r["los_clear"]]
            if not sub:
                continue
            tp = [r for r in sub if r["true_pos"]]
            fa = [r for r in sub if r["false_assoc"]]
            recall = 100.0 * len(tp) / len(sub)
            fa_rate = 100.0 * len(fa) / len(sub)
            med_pts = int(np.median([r["n_pts"] for r in tp])) if tp else 0
            c_stat = summarize_errors([r["cent_err_m"] for r in tp if r["cent_err_m"] is not None])
            b_stat = summarize_errors([r["box_err_m"] for r in tp if r["box_err_m"] is not None])
            y_stat = summarize_errors([r["yaw_ax_err_deg"] for r in tp if r["yaw_ax_err_deg"] is not None])
            y_hc = summarize_errors([r["yaw_ax_err_deg"] for r in tp if r["yaw_ax_err_deg"] is not None and r["yaw_conf"] >= 0.45])

            row_obj = {
                "pair": pair,
                "range_bin": rbin,
                "n_los": len(sub),
                "recall_pct": round(recall, 1),
                "false_assoc_pct": round(fa_rate, 2),
                "med_pts": med_pts,
                "centroid_xy_rmse_m": c_stat["rmse"],
                "box_xy_rmse_m": b_stat["rmse"],
                "box_xy_p95_m": b_stat["p95"],
                "yaw_ax_rmse_deg": y_stat["rmse"],
                "yaw_ax_p95_deg": y_stat["p95"],
                "yaw_hc_p95_deg": y_hc["p95"],
                "yaw_hc_frac_pct": round(100.0 * (y_hc["n"] or 0) / max(1, len(tp)), 1),
            }
            summary_json["range_table"].append(row_obj)
            md.append(
                f"| `{pair}` | {rbin} | {len(sub)} | {recall:.1f} | {fa_rate:.2f} | {med_pts} | "
                f"{c_stat['rmse'] if c_stat['rmse'] is not None else '-'} | "
                f"{b_stat['rmse'] if b_stat['rmse'] is not None else '-'} | "
                f"{b_stat['p95'] if b_stat['p95'] is not None else '-'} | "
                f"{y_stat['rmse'] if y_stat['rmse'] is not None else '-'} | "
                f"{y_stat['p95'] if y_stat['p95'] is not None else '-'} | "
                f"{y_hc['p95'] if y_hc['p95'] is not None else '-'} ({row_obj['yaw_hc_frac_pct']}%) |"
            )

    md.extend(
        [
            "",
            "## 2. Relative Aspect-Angle Breakdown (LOS Clear, Range 1.5–10 m)",
            "",
            "| Direction | Aspect Bin | N (LOS) | Recall (%) | Centroid XY RMSE (m) | Box XY RMSE (m) | Axial Yaw RMSE (deg) | Axial Yaw P95 (deg) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for pair in ["ackermann->diff_drive", "diff_drive->ackermann"]:
        for abin in ["axial(0-25d)", "oblique(25-65d)", "broadside(65-90d)"]:
            sub = [r for r in records if r["pair"] == pair and r["aspect_bin"] == abin and r["los_clear"] and r["dist_m"] <= 10.0]
            if not sub:
                continue
            tp = [r for r in sub if r["true_pos"]]
            recall = 100.0 * len(tp) / len(sub)
            c_stat = summarize_errors([r["cent_err_m"] for r in tp])
            b_stat = summarize_errors([r["box_err_m"] for r in tp])
            y_stat = summarize_errors([r["yaw_ax_err_deg"] for r in tp])
            summary_json["aspect_table"].append(
                {
                    "pair": pair,
                    "aspect_bin": abin,
                    "n_los": len(sub),
                    "recall_pct": round(recall, 1),
                    "centroid_xy_rmse_m": c_stat["rmse"],
                    "box_xy_rmse_m": b_stat["rmse"],
                    "yaw_ax_rmse_deg": y_stat["rmse"],
                    "yaw_ax_p95_deg": y_stat["p95"],
                }
            )
            md.append(
                f"| `{pair}` | {abin} | {len(sub)} | {recall:.1f} | "
                f"{c_stat['rmse'] if c_stat['rmse'] is not None else '-'} | "
                f"{b_stat['rmse'] if b_stat['rmse'] is not None else '-'} | "
                f"{y_stat['rmse'] if y_stat['rmse'] is not None else '-'} | "
                f"{y_stat['p95'] if y_stat['p95'] is not None else '-'} |"
            )

    # Negative Control: LOS Occluded & Near-Clutter
    occ = [r for r in records if not r["los_clear"]]
    occ_fa = [r for r in occ if r["detected"]]
    near_clut = [r for r in records if r["los_clear"] and r["clutter_dist_m"] < 1.8]
    near_clut_tp = [r for r in near_clut if r["true_pos"]]
    near_clut_fa = [r for r in near_clut if r["false_assoc"]]
    summary_json["occlusion_negative_control"] = {
        "n_occluded": len(occ),
        "n_false_detections": len(occ_fa),
        "false_positive_rate_pct": round(100.0 * len(occ_fa) / max(1, len(occ)), 2),
        "n_near_clutter_los": len(near_clut),
        "near_clutter_recall_pct": round(100.0 * len(near_clut_tp) / max(1, len(near_clut)), 1),
        "near_clutter_false_assoc_pct": round(100.0 * len(near_clut_fa) / max(1, len(near_clut)), 2),
    }

    md.extend(
        [
            "",
            "## 3. Occlusion Negative Control & Near-Clutter False Association",
            "",
            f"- **Occluded frames (LOS blocked by walls/obstacles)**: `N = {len(occ)}`, false detections = `{len(occ_fa)}` (**FP rate = {summary_json['occlusion_negative_control']['false_positive_rate_pct']:.2f}%**)",
            f"- **Near-clutter clear frames (`clutter_dist < 1.8 m`)**: `N = {len(near_clut)}`, recall = **{summary_json['occlusion_negative_control']['near_clutter_recall_pct']:.1f}%**, false association = **{summary_json['occlusion_negative_control']['near_clutter_false_assoc_pct']:.2f}%**",
            "",
            f"## 4. ROI Gating Truncation & Selection Bias Sweep (Fixed Gate `r_gate = {gate_bias_r:.1f} m`, `N = {len(loaded_pairs)}` Clear Frames)",
            "",
            "| Prior Radial Bias `b` (m) | `b / r_gate` | Accept Rate (%) | False Assoc (%) | Radial Mean Bias (m) | Radial Err Std (m) | Lateral Mean Bias (m) | XY RMSE (m) | Axial Yaw P95 (deg) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in bias_sweep_rows:
        md.append(
            f"| {row['prior_bias_m']:.2f} | {row['bias_over_gate']:.2f} | {row['accept_rate_pct']:.1f} | "
            f"{row['false_assoc_pct']:.2f} | "
            f"{row['radial_bias_mean_m'] if row['radial_bias_mean_m'] is not None else '-'} | "
            f"{row['radial_err_std_m'] if row['radial_err_std_m'] is not None else '-'} | "
            f"{row['lateral_bias_mean_m'] if row['lateral_bias_mean_m'] is not None else '-'} | "
            f"{row['xy_rmse_m'] if row['xy_rmse_m'] is not None else '-'} | "
            f"{row['yaw_ax_p95_deg'] if row['yaw_ax_p95_deg'] is not None else '-'} |"
        )

    (out_dir / "e01_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    report_path = out_dir / "e01_report.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[E01 Probe] Report written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
