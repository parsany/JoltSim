#!/usr/bin/env python3
"""Experiment 5: LiDAR / raycast accuracy vs. analytical & MuJoCo mj_multiRay, plus 1..64 env scaling."""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import time
from pathlib import Path
from typing import Dict, List

import mujoco
import numpy as np

import joltsim
from validation_common import RESULTS_DIR, env_metadata, max_abs, rmse, write_csv, write_pareto_svg

CALIBRATED_SCENE_MJCF = """
<mujoco model="lidar_calib">
  <worldbody>
    <geom name="ground" type="plane" size="10 10 0.1"/>
    <body name="sph1" pos="0.0 0.0 0.5">
      <geom type="sphere" size="0.35"/>
    </body>
    <body name="sph2" pos="1.0 -0.5 0.8">
      <geom type="sphere" size="0.40"/>
    </body>
  </worldbody>
</mujoco>
"""


def _analytic_ray_dist_normal(orig: np.ndarray, d: np.ndarray, max_dist: float, spheres: list[tuple[np.ndarray, float]]):
    """Exact ray intersection against z=0 plane and static spheres."""
    best_t = max_dist
    best_n = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    hit = False

    # Plane z = 0 (n = +Z)
    if d[2] < -1e-8 and orig[2] > 0.0:
        t = -orig[2] / d[2]
        if 0.0 < t < best_t:
            best_t = t
            best_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            hit = True

    for c, r in spheres:
        oc = orig - c
        b = float(np.dot(oc, d))
        c_val = float(np.dot(oc, oc) - r * r)
        disc = b * b - c_val
        if disc >= 0.0:
            t = -b - math.sqrt(disc)
            if 0.0 < t < best_t:
                best_t = t
                p = orig + t * d
                best_n = (p - c) / r
                hit = True
    return hit, best_t, best_n


def check_ray_accuracy(num_rays: int = 512, max_dist: float = 10.0) -> Dict[str, float]:
    """Compare JoltSim raycast_batch and MuJoCo mj_multiRay against exact analytical intersections."""
    spheres = [
        (np.array([0.0, 0.0, 0.5], dtype=np.float64), 0.35),
        (np.array([1.0, -0.5, 0.8], dtype=np.float64), 0.40),
    ]

    w = joltsim.World()
    w.add_ground_plane(z=0.0)
    for idx, (c, r) in enumerate(spheres):
        s = joltsim.ShapeDesc()
        s.type = joltsim.ShapeType.Sphere
        s.radius = float(r)
        b = joltsim.BodyDesc()
        b.name = f"sph{idx+1}"
        b.is_static = True
        b.pos = c.tolist()
        b.collision_shapes = [s]
        w.add_body(b)
    w.optimize_broadphase()

    rng = np.random.default_rng(7)
    origin = np.array([0.3, -0.2, 3.0], dtype=np.float64)
    dirs = rng.normal(size=(num_rays, 3))
    dirs[:, 2] = -np.abs(dirs[:, 2]) - 0.35
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

    starts_f32 = np.broadcast_to(origin.astype(np.float32), (num_rays, 3)).copy()
    dirs_f32 = dirs.astype(np.float32)
    hits_js = w.raycast_batch(starts_f32, dirs_f32, max_dist=max_dist)
    dists_js = hits_js["fraction"].astype(np.float64) * max_dist
    normals_js = np.stack([hits_js["nx"], hits_js["ny"], hits_js["nz"]], axis=-1).astype(np.float64)

    # Analytical ground truth
    dists_gt = np.empty(num_rays, dtype=np.float64)
    normals_gt = np.empty((num_rays, 3), dtype=np.float64)
    for i in range(num_rays):
        _, dists_gt[i], normals_gt[i] = _analytic_ray_dist_normal(origin, dirs[i], max_dist, spheres)

    # MuJoCo mj_multiRay
    m_mj = mujoco.MjModel.from_xml_string(CALIBRATED_SCENE_MJCF)
    d_mj = mujoco.MjData(m_mj)
    mujoco.mj_forward(m_mj, d_mj)
    geomid_mj = np.empty(num_rays, dtype=np.int32)
    dist_mj = np.empty(num_rays, dtype=np.float64)
    normal_mj_flat = np.empty(3 * num_rays, dtype=np.float64)
    mujoco.mj_multiRay(
        m_mj,
        d_mj,
        origin,
        np.ascontiguousarray(dirs.reshape(-1), dtype=np.float64),
        None,
        True,
        -1,
        geomid_mj,
        dist_mj,
        normal_mj_flat,
        num_rays,
        max_dist,
    )
    normal_mj = normal_mj_flat.reshape(-1, 3)
    del normal_mj

    valid = dists_gt < max_dist - 1e-3
    return {
        "hit_dist_rmse_vs_analytic_m": rmse(dists_js[valid], dists_gt[valid]),
        "hit_dist_max_vs_analytic_m": max_abs(dists_js[valid], dists_gt[valid]),
        "normal_rmse_vs_analytic": rmse(normals_js[valid], normals_gt[valid]),
        "hit_dist_rmse_vs_mujoco_m": rmse(dists_js[valid], dist_mj[valid]),
        "mj_dist_rmse_vs_analytic_m": rmse(dist_mj[valid], dists_gt[valid]),
    }


def bench_scaling(num_envs: int, num_rays: int = 4096, num_iters: int = 30) -> tuple[float, float]:
    vw = joltsim.VecWorld(num_envs=num_envs, num_threads=0)
    vw.add_ground_plane(z=0.0)
    for gx, gy, gz, r in ((0.0, 0.0, 0.5, 0.35), (1.0, -0.5, 0.8, 0.40)):
        s = joltsim.ShapeDesc()
        s.type = joltsim.ShapeType.Sphere
        s.radius = r
        b = joltsim.BodyDesc()
        b.is_static = True
        b.pos = [gx, gy, gz]
        b.collision_shapes = [s]
        vw.add_body(b)
    vw.optimize_broadphase()

    rng = np.random.default_rng(42)
    dirs = rng.normal(size=(num_rays, 3)).astype(np.float32)
    dirs[:, 2] = -np.abs(dirs[:, 2]) - 0.3
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    starts = np.broadcast_to(np.array([[0.3, -0.2, 3.0]], dtype=np.float32), (num_rays, 3)).copy()

    for _ in range(3):
        vw.raycast_batch(starts, dirs, 10.0)
    t0 = time.perf_counter()
    for _ in range(num_iters):
        vw.raycast_batch(starts, dirs, 10.0)
    js_mrays = (num_envs * num_rays * num_iters) / max(time.perf_counter() - t0, 1e-9) / 1e6

    m_mj = mujoco.MjModel.from_xml_string(CALIBRATED_SCENE_MJCF)
    datas = [mujoco.MjData(m_mj) for _ in range(num_envs)]
    for d in datas:
        mujoco.mj_forward(m_mj, d)
    pnt = np.array([0.3, -0.2, 3.0], dtype=np.float64)
    vec = np.ascontiguousarray(dirs.reshape(-1), dtype=np.float64)

    def _mj_cast(d):
        gid = np.empty(num_rays, dtype=np.int32)
        dst = np.empty(num_rays, dtype=np.float64)
        mujoco.mj_multiRay(m_mj, d, pnt, vec, None, True, -1, gid, dst, None, num_rays, 10.0)

    _mj_cast(datas[0])
    t0 = time.perf_counter()
    if num_envs == 1:
        for _ in range(num_iters):
            _mj_cast(datas[0])
    else:
        workers = min(os.cpu_count() or 8, num_envs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for _ in range(num_iters):
                list(ex.map(_mj_cast, datas))
    mj_mrays = (num_envs * num_rays * num_iters) / max(time.perf_counter() - t0, 1e-9) / 1e6
    return js_mrays, mj_mrays


def run_experiment(quick: bool = False, out_dir: Path = RESULTS_DIR) -> Dict[str, object]:
    meta = env_metadata()
    print(f"[05_lidar] JoltSim {meta['joltsim_version']} vs MuJoCo {meta['mujoco_version']} & Analytical")
    acc = check_ray_accuracy()
    print(
        f"  Hit accuracy vs Analytic: dist_rmse={acc['hit_dist_rmse_vs_analytic_m']:.3e} m, "
        f"normal_rmse={acc['normal_rmse_vs_analytic']:.3e}, vs MJ dist_rmse={acc['hit_dist_rmse_vs_mujoco_m']:.3e} m"
    )

    env_counts = [1, 16] if quick else [1, 4, 16, 64]
    iters = 15 if quick else 40
    rows: List[Dict[str, object]] = []
    js_pts, mj_pts = [], []
    for n in env_counts:
        js_mr, mj_mr = bench_scaling(n, num_rays=4096, num_iters=iters)
        speedup = js_mr / max(mj_mr, 1e-9)
        rows.append(
            {
                "num_envs": n,
                "rays_per_env": 4096,
                "joltsim_mrays_s": round(js_mr, 3),
                "mujoco_mrays_s": round(mj_mr, 3),
                "speedup": round(speedup, 2),
                "dist_rmse_analytic_m": f"{acc['hit_dist_rmse_vs_analytic_m']:.3e}",
                "normal_rmse_analytic": f"{acc['normal_rmse_vs_analytic']:.3e}",
            }
        )
        js_pts.append((n, js_mr, f"{js_mr:.1f}M"))
        mj_pts.append((n, mj_mr, f"{mj_mr:.1f}M"))
        print(f"  envs={n:2d}: JoltSim={js_mr:6.2f} Mrays/s | MuJoCo={mj_mr:5.2f} Mrays/s | Speedup={speedup:.2f}x")

    csv_path = write_csv(
        out_dir / "05_lidar_validation.csv",
        ["num_envs", "rays_per_env", "joltsim_mrays_s", "mujoco_mrays_s", "speedup", "dist_rmse_analytic_m", "normal_rmse_analytic"],
        rows,
    )
    svg_path = write_pareto_svg(
        out_dir / "05_lidar_scaling.svg",
        "Batched LiDAR (4,096 rays/env): Parallel Scaling vs. MuJoCo mj_multiRay",
        "Parallel Environments",
        "Throughput (Mrays/s)",
        [
            {"name": "JoltSim", "color": "#38BDF8", "points": js_pts},
            {"name": "MuJoCo 4.0.1", "color": "#F59E0B", "points": mj_pts},
        ],
    )
    return {"accuracy": acc, "rows": rows, "csv": str(csv_path), "svg": str(svg_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="LiDAR raycast accuracy & parallel scaling benchmark")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    run_experiment(quick=args.quick, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
