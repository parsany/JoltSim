#!/usr/bin/env python3
"""Head-to-head CPU benchmark: JoltSim vs MuJoCo 4.0.1 on 100-object clutter & batched raycasting."""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.metadata
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import mujoco
import numpy as np

import joltsim


def build_clutter_mjcf(num_objects: int = 100) -> str:
    lines = [
        '<mujoco model="clutter_100">',
        '  <option timestep="0.00416667" gravity="0 0 -9.81"/>',
        '  <worldbody>',
        '    <geom name="ground" type="plane" size="5 5 0.1" friction="0.8 0.005 0.0001"/>',
    ]
    for i in range(num_objects):
        gx = (i % 10 - 4.5) * 0.09
        gy = ((i // 10) % 10 - 4.5) * 0.09
        gz = 0.08 + (i // 50) * 0.09
        lines.append(f'    <body name="obj_{i}" pos="{gx:.4f} {gy:.4f} {gz:.4f}">')
        lines.append('      <freejoint/>')
        if i % 2 == 0:
            lines.append('      <geom type="box" size="0.03 0.03 0.03" mass="0.25"/>')
        else:
            lines.append('      <geom type="sphere" size="0.03" mass="0.25"/>')
        lines.append('    </body>')
    lines.append('  </worldbody>')
    lines.append('</mujoco>')
    return "\n".join(lines)


def _setup_joltsim_clutter(num_envs: int, num_objects: int, num_threads: int) -> joltsim.VecWorld:
    cfg = joltsim.SolverConfig()
    cfg.num_velocity_steps = 16
    cfg.num_position_steps = 4
    cfg.max_bodies = 512
    cfg.max_body_pairs = 8192
    cfg.max_contact_constraints = 4096

    vw = joltsim.VecWorld(num_envs=num_envs, num_threads=num_threads, config=cfg)
    vw.add_ground_plane(z=0.0, friction=0.8)
    for i in range(num_objects):
        bd = joltsim.BodyDesc()
        bd.name = f"obj_{i}"
        gx = (i % 10 - 4.5) * 0.09
        gy = ((i // 10) % 10 - 4.5) * 0.09
        gz = 0.08 + (i // 50) * 0.09
        bd.pos = [float(gx), float(gy), float(gz)]
        bd.mass = 0.25
        s = joltsim.ShapeDesc()
        if i % 2 == 0:
            s.type = joltsim.ShapeType.Box
            s.half_extents = [0.03, 0.03, 0.03]
        else:
            s.type = joltsim.ShapeType.Sphere
            s.radius = 0.03
        bd.collision_shapes = [s]
        vw.add_body(bd)
    vw.optimize_broadphase()
    return vw


def bench_clutter_step(num_envs: int, num_steps: int, substeps: int, dt: float, num_objects: int = 100):
    # JoltSim
    vw = _setup_joltsim_clutter(num_envs, num_objects, num_threads=0)
    for _ in range(10):
        vw.step(dt, substeps=substeps)
    t0 = time.perf_counter()
    for _ in range(num_steps):
        vw.step(dt, substeps=substeps)
    js_elapsed = time.perf_counter() - t0
    js_sps = (num_envs * num_steps) / js_elapsed

    # MuJoCo 4.0.1 CPU (mj_step release GIL -> ThreadPoolExecutor for multi-env)
    xml = build_clutter_mjcf(num_objects)
    m = mujoco.MjModel.from_xml_string(xml)
    m.opt.timestep = dt / substeps
    datas = [mujoco.MjData(m) for _ in range(num_envs)]

    def step_env(d):
        for _ in range(substeps):
            mujoco.mj_step(m, d)

    # Warmup
    for _ in range(10):
        for d in datas:
            step_env(d)

    t0 = time.perf_counter()
    if num_envs == 1:
        d = datas[0]
        for _ in range(num_steps):
            for _ in range(substeps):
                mujoco.mj_step(m, d)
    else:
        workers = min(os.cpu_count() or 8, num_envs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for _ in range(num_steps):
                list(ex.map(step_env, datas))
    mj_elapsed = time.perf_counter() - t0
    mj_sps = (num_envs * num_steps) / mj_elapsed
    return js_sps, mj_sps


def bench_raycast_lidar(num_envs: int, num_rays: int = 4096, num_iters: int = 50, num_objects: int = 100):
    # Settle clutter briefly
    vw = _setup_joltsim_clutter(num_envs, num_objects, num_threads=0)
    for _ in range(30):
        vw.step(1.0 / 60.0, substeps=4)

    rng = np.random.default_rng(42)
    dirs = rng.normal(size=(num_rays, 3)).astype(np.float32)
    dirs[:, 2] = -np.abs(dirs[:, 2]) - 0.2
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    starts = np.broadcast_to(np.array([[0.0, 0.0, 2.0]], dtype=np.float32), (num_rays, 3)).copy()

    # Warmup JoltSim
    for _ in range(5):
        vw.raycast_batch(starts, dirs, 10.0)
    t0 = time.perf_counter()
    for _ in range(num_iters):
        vw.raycast_batch(starts, dirs, 10.0)
    js_elapsed = time.perf_counter() - t0
    js_mrays = (num_envs * num_rays * num_iters) / js_elapsed / 1e6

    # MuJoCo mj_multiRay
    xml = build_clutter_mjcf(num_objects)
    m = mujoco.MjModel.from_xml_string(xml)
    datas = [mujoco.MjData(m) for _ in range(num_envs)]
    for d in datas:
        for _ in range(120):
            mujoco.mj_step(m, d)

    pnt = np.array([0.0, 0.0, 2.0], dtype=np.float64)
    vec = np.ascontiguousarray(dirs.reshape(-1), dtype=np.float64)
    geomid = np.empty(num_rays, dtype=np.int32)
    dist = np.empty(num_rays, dtype=np.float64)

    def ray_env(d):
        gid = np.empty(num_rays, dtype=np.int32)
        dst = np.empty(num_rays, dtype=np.float64)
        mujoco.mj_multiRay(m, d, pnt, vec, None, True, -1, gid, dst, None, num_rays, 10.0)

    for d in datas:
        mujoco.mj_multiRay(m, d, pnt, vec, None, True, -1, geomid, dist, None, num_rays, 10.0)

    t0 = time.perf_counter()
    if num_envs == 1:
        d = datas[0]
        for _ in range(num_iters):
            mujoco.mj_multiRay(m, d, pnt, vec, None, True, -1, geomid, dist, None, num_rays, 10.0)
    else:
        workers = min(os.cpu_count() or 8, num_envs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for _ in range(num_iters):
                list(ex.map(ray_env, datas))
    mj_elapsed = time.perf_counter() - t0
    mj_mrays = (num_envs * num_rays * num_iters) / mj_elapsed / 1e6
    return js_mrays, mj_mrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--out", type=str, default=str(Path(__file__).with_name("mujoco_results.json")))
    args = parser.parse_args()

    results = {
        "cpu": platform.processor() or platform.machine(),
        "cores": os.cpu_count(),
        "mujoco_version": mujoco.__version__,
        "joltsim_version": importlib.metadata.version("joltsim"),
        "clutter_100": [],
        "raycast_4096": [],
    }

    print(f"CPU: {results['cpu']} ({results['cores']} threads) | MuJoCo {mujoco.__version__} vs JoltSim {results['joltsim_version']}")
    print("\n--- 100-Object Clutter (dt=1/60s, substeps=4) ---")
    for n in [1, 16, 64]:
        js_sps, mj_sps = bench_clutter_step(n, args.steps, args.substeps, args.dt)
        speedup = js_sps / mj_sps
        results["clutter_100"].append({"envs": n, "joltsim_sps": js_sps, "mujoco_sps": mj_sps, "speedup": speedup})
        print(f"envs={n:3d} | JoltSim: {js_sps:10.1f} step/s | MuJoCo: {mj_sps:10.1f} step/s | Speedup: {speedup:.2f}x")

    print("\n--- Batched Raycast / LiDAR (4096 rays/env on 100-Object Clutter) ---")
    for n in [1, 16, 64]:
        js_mr, mj_mr = bench_raycast_lidar(n, num_rays=4096, num_iters=40)
        speedup = js_mr / mj_mr
        results["raycast_4096"].append({"envs": n, "joltsim_mrays_s": js_mr, "mujoco_mrays_s": mj_mr, "speedup": speedup})
        print(f"envs={n:3d} | JoltSim: {js_mr:8.2f} Mrays/s | MuJoCo: {mj_mr:8.2f} Mrays/s | Speedup: {speedup:.2f}x")

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
