#!/usr/bin/env python3
"""Head-to-head CPU throughput benchmark: JoltSim vs PyBullet (single & multi-process)."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pybullet as p

import joltsim

ROOT = Path(__file__).resolve().parents[2]
PANDA_URDF = ROOT / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
A1_URDF = ROOT / "bullet3/examples/pybullet/gym/pybullet_data/a1/a1.urdf"
PYBULLET_DATA = ROOT / "bullet3/examples/pybullet/gym/pybullet_data"


def bench_joltsim(scene: str, num_envs: int, num_steps: int, substeps: int, dt: float) -> float:
    cfg = joltsim.SolverConfig()
    cfg.num_velocity_steps = 16
    cfg.num_position_steps = 4
    cfg.max_bodies = 2048 if scene == "clutter" else 512
    cfg.max_body_pairs = 16384 if scene == "clutter" else 4096
    cfg.max_contact_constraints = 8192 if scene == "clutter" else 2048

    vw = joltsim.VecWorld(num_envs=num_envs, num_threads=0, config=cfg)
    vw.add_ground_plane(z=0.0, friction=0.8)

    if scene == "panda":
        model = joltsim.load_urdf(PANDA_URDF, fixed_base=True, default_kp=300.0, default_kd=30.0)
        vw.add_articulation(model.desc)
        target = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)
    elif scene == "a1":
        model = joltsim.load_urdf(A1_URDF, base_pos=(0.0, 0.0, 0.35), fixed_base=False, default_kp=80.0, default_kd=3.0)
        vw.add_articulation(model.desc)
        target = np.tile(np.array([0.0, 0.9, -1.8], dtype=np.float32), 4)
    elif scene == "clutter":
        model = joltsim.load_urdf(PANDA_URDF, fixed_base=True, default_kp=300.0, default_kd=30.0)
        vw.add_articulation(model.desc)
        rng = np.random.default_rng(0)
        for i in range(100):
            bd = joltsim.BodyDesc()
            bd.name = f"obj_{i}"
            gx = (i % 10 - 4.5) * 0.12 + 0.55
            gy = ((i // 10) % 10 - 4.5) * 0.12
            gz = 0.15 + (i // 50) * 0.12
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
        target = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)
    else:
        raise ValueError(scene)

    vw.optimize_broadphase()
    vw.ctrl[:] = target

    # Warmup
    for _ in range(10):
        vw.step(dt, substeps=substeps)

    t0 = time.perf_counter()
    for _ in range(num_steps):
        vw.step(dt, substeps=substeps)
    elapsed = time.perf_counter() - t0
    return (num_envs * num_steps) / elapsed


def _pb_setup_client(scene: str, substeps: int, dt: float) -> tuple:
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(str(PYBULLET_DATA), physicsClientId=cid)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(dt / substeps, physicsClientId=cid)
    p.loadURDF("plane.urdf", physicsClientId=cid)

    if scene in ("panda", "clutter"):
        robot = p.loadURDF(str(PANDA_URDF), [0, 0, 0], useFixedBase=True, physicsClientId=cid)
        joints = [j for j in range(p.getNumJoints(robot, physicsClientId=cid))
                  if p.getJointInfo(robot, j, physicsClientId=cid)[2] != p.JOINT_FIXED]
        targets = [0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03]
        if scene == "clutter":
            col_box = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.03, 0.03, 0.03], physicsClientId=cid)
            col_sph = p.createCollisionShape(p.GEOM_SPHERE, radius=0.03, physicsClientId=cid)
            for i in range(100):
                gx = (i % 10 - 4.5) * 0.12 + 0.55
                gy = ((i // 10) % 10 - 4.5) * 0.12
                gz = 0.15 + (i // 50) * 0.12
                p.createMultiBody(0.25, col_box if i % 2 == 0 else col_sph, -1, [gx, gy, gz], physicsClientId=cid)
    elif scene == "a1":
        robot = p.loadURDF(str(A1_URDF), [0, 0, 0.35], useFixedBase=False, physicsClientId=cid)
        joints = [j for j in range(p.getNumJoints(robot, physicsClientId=cid))
                  if p.getJointInfo(robot, j, physicsClientId=cid)[2] != p.JOINT_FIXED]
        targets = [0.0, 0.9, -1.8] * 4
    else:
        raise ValueError(scene)
    return cid, robot, joints, targets


def bench_pybullet_single(scene: str, num_envs: int, num_steps: int, substeps: int, dt: float) -> float:
    clients = [_pb_setup_client(scene, substeps, dt) for _ in range(num_envs)]
    for cid, robot, joints, targets in clients:
        for _ in range(10):
            p.setJointMotorControlArray(robot, joints, p.POSITION_CONTROL, targetPositions=targets, physicsClientId=cid)
            for _ in range(substeps):
                p.stepSimulation(physicsClientId=cid)

    t0 = time.perf_counter()
    for _ in range(num_steps):
        for cid, robot, joints, targets in clients:
            p.setJointMotorControlArray(robot, joints, p.POSITION_CONTROL, targetPositions=targets, physicsClientId=cid)
            for _ in range(substeps):
                p.stepSimulation(physicsClientId=cid)
    elapsed = time.perf_counter() - t0

    for cid, _, _, _ in clients:
        p.disconnect(physicsClientId=cid)
    return (num_envs * num_steps) / elapsed


def _pb_worker(conn, scene: str, envs_per_worker: int, num_steps: int, substeps: int, dt: float):
    clients = [_pb_setup_client(scene, substeps, dt) for _ in range(envs_per_worker)]
    for cid, robot, joints, targets in clients:
        for _ in range(10):
            p.setJointMotorControlArray(robot, joints, p.POSITION_CONTROL, targetPositions=targets, physicsClientId=cid)
            for _ in range(substeps):
                p.stepSimulation(physicsClientId=cid)
    conn.send("ready")
    conn.recv()  # start signal
    for _ in range(num_steps):
        for cid, robot, joints, targets in clients:
            p.setJointMotorControlArray(robot, joints, p.POSITION_CONTROL, targetPositions=targets, physicsClientId=cid)
            for _ in range(substeps):
                p.stepSimulation(physicsClientId=cid)
    for cid, _, _, _ in clients:
        p.disconnect(physicsClientId=cid)
    conn.send("done")


def bench_pybullet_mp(scene: str, num_envs: int, num_steps: int, substeps: int, dt: float) -> float:
    n_workers = min(num_envs, os.cpu_count() or 4)
    if n_workers <= 1:
        return bench_pybullet_single(scene, num_envs, num_steps, substeps, dt)

    base = num_envs // n_workers
    rem = num_envs % n_workers
    procs = []
    conns = []
    for w in range(n_workers):
        cnt = base + (1 if w < rem else 0)
        parent_c, child_c = mp.Pipe()
        proc = mp.Process(target=_pb_worker, args=(child_c, scene, cnt, num_steps, substeps, dt))
        proc.start()
        procs.append(proc)
        conns.append(parent_c)

    for c in conns:
        assert c.recv() == "ready"
    t0 = time.perf_counter()
    for c in conns:
        c.send("go")
    for c in conns:
        assert c.recv() == "done"
    elapsed = time.perf_counter() - t0
    for proc in procs:
        proc.join()
    return (num_envs * num_steps) / elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", nargs="+", type=int, default=[1, 8, 32, 64])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    print(f"CPU: {platform.processor() or platform.machine()} | Cores: {os.cpu_count()}")
    print(f"Control dt={args.dt:.5f}s, substeps={args.substeps} ({args.substeps/args.dt:.0f} Hz physics), steps={args.steps}")
    print("-" * 86)
    print(f"{'Scene':<10} {'Envs':>5} {'JoltSim (steps/s)':>18} {'PB-1Proc':>14} {'PB-MultiProc':>14} {'Speedup vs MP':>15}")
    print("-" * 86)

    results: List[Dict] = []
    for scene in ["panda", "a1", "clutter"]:
        for n in args.envs:
            steps = args.steps if scene != "clutter" or n <= 32 else 100
            j_sps = bench_joltsim(scene, n, steps, args.substeps, args.dt)
            pb1_sps = bench_pybullet_single(scene, n, steps, args.substeps, args.dt) if n <= 16 else float("nan")
            pbmp_sps = bench_pybullet_mp(scene, n, steps, args.substeps, args.dt)
            speedup = j_sps / pbmp_sps
            pb1_str = f"{pb1_sps:14.1f}" if not np.isnan(pb1_sps) else f"{'N/A':>14}"
            print(f"{scene:<10} {n:>5} {j_sps:18.1f} {pb1_str} {pbmp_sps:14.1f} {speedup:14.2f}x")
            results.append({
                "scene": scene, "envs": n, "joltsim_sps": j_sps,
                "pybullet_single_sps": None if np.isnan(pb1_sps) else pb1_sps,
                "pybullet_mp_sps": pbmp_sps, "speedup_vs_mp": speedup,
            })

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
