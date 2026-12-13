#!/usr/bin/env python3
"""Experiment 4: 666-object clutter stress test & speed-vs-accuracy Pareto sweep (JoltSim vs MuJoCo vs PyBullet)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import mujoco
import numpy as np
import pybullet as pb
import pybullet_data

import joltsim
from validation_common import RESULTS_DIR, env_metadata, write_csv, write_pareto_svg

NUM_OBJECTS = 666
HALF_EXTENT = 0.035


def _object_grid(n: int = NUM_OBJECTS) -> List[tuple[float, float, float, bool]]:
    """Deterministic 3D grid of 666 boxes/spheres packed above z=0."""
    cols = 10
    rows = 10
    out = []
    for i in range(n):
        ix = i % cols
        iy = (i // cols) % rows
        iz = i // (cols * rows)
        gx = (ix - (cols - 1) / 2.0) * 0.11
        gy = (iy - (rows - 1) / 2.0) * 0.11
        gz = 0.12 + iz * 0.11
        out.append((float(gx), float(gy), float(gz), (i % 2 == 0)))
    return out


def _build_clutter_mjcf(objs: List[tuple[float, float, float, bool]], dt_sub: float) -> str:
    lines = [
        '<mujoco model="clutter_666">',
        f'  <option timestep="{dt_sub:.8f}" gravity="0 0 -9.81"/>',
        '  <worldbody>',
        '    <geom name="ground" type="plane" size="8 8 0.1" friction="0.7 0.005 0.0001"/>',
    ]
    for i, (gx, gy, gz, is_box) in enumerate(objs):
        lines.append(f'    <body name="o{i}" pos="{gx:.4f} {gy:.4f} {gz:.4f}">')
        lines.append('      <freejoint/>')
        if is_box:
            lines.append(f'      <geom type="box" size="{HALF_EXTENT} {HALF_EXTENT} {HALF_EXTENT}" mass="0.25"/>')
        else:
            lines.append(f'      <geom type="sphere" size="{HALF_EXTENT}" mass="0.25"/>')
        lines.append('    </body>')
    lines.append('  </worldbody>')
    lines.append('</mujoco>')
    return "\n".join(lines)


def run_joltsim_666(objs, steps: int, dt: float, substeps: int, vel_steps: int, pos_steps: int) -> Dict[str, float]:
    cfg = joltsim.SolverConfig()
    cfg.num_velocity_steps = vel_steps
    cfg.num_position_steps = pos_steps
    cfg.max_bodies = 1024
    cfg.max_body_pairs = 16384
    cfg.max_contact_constraints = 8192

    w = joltsim.World(cfg)
    w.add_ground_plane(z=0.0, friction=0.7)
    box_s = joltsim.ShapeDesc()
    box_s.type = joltsim.ShapeType.Box
    box_s.half_extents = [HALF_EXTENT, HALF_EXTENT, HALF_EXTENT]
    sph_s = joltsim.ShapeDesc()
    sph_s.type = joltsim.ShapeType.Sphere
    sph_s.radius = HALF_EXTENT

    for i, (gx, gy, gz, is_box) in enumerate(objs):
        bd = joltsim.BodyDesc()
        bd.name = f"o{i}"
        bd.pos = [gx, gy, gz]
        bd.mass = 0.25
        bd.friction = 0.7
        bd.collision_shapes = [box_s if is_box else sph_s]
        w.add_body(bd)
    w.optimize_broadphase()

    for _ in range(10):
        w.step(dt, substeps=substeps)

    t0 = time.perf_counter()
    for _ in range(steps):
        w.step(dt, substeps=substeps)
    elapsed = time.perf_counter() - t0

    zs = w.body_pos[1:, 2]  # exclude ground plane at index 0
    max_pen_mm = max(0.0, (HALF_EXTENT - float(np.min(zs))) * 1000.0)
    lin_ke = 0.5 * 0.25 * float(np.sum(w.body_linvel[1:] ** 2))
    return {"sps": steps / max(elapsed, 1e-9), "max_ground_pen_mm": max_pen_mm, "residual_lin_ke_J": lin_ke}


def run_mujoco_666(objs, steps: int, dt: float, substeps: int, iters: int) -> Dict[str, float]:
    xml = _build_clutter_mjcf(objs, dt / substeps)
    m = mujoco.MjModel.from_xml_string(xml)
    m.opt.iterations = iters
    d = mujoco.MjData(m)
    for _ in range(10):
        for _ in range(substeps):
            mujoco.mj_step(m, d)
    t0 = time.perf_counter()
    for _ in range(steps):
        for _ in range(substeps):
            mujoco.mj_step(m, d)
    elapsed = time.perf_counter() - t0
    zs = d.xpos[1:, 2]
    max_pen_mm = max(0.0, (HALF_EXTENT - float(np.min(zs))) * 1000.0)
    lin_ke = 0.5 * 0.25 * float(np.sum(d.qvel.reshape(-1, 6)[:, :3] ** 2))
    return {"sps": steps / max(elapsed, 1e-9), "max_ground_pen_mm": max_pen_mm, "residual_lin_ke_J": lin_ke}


def run_pybullet_666(objs, steps: int, dt: float, substeps: int) -> Dict[str, float]:
    cid = pb.connect(pb.DIRECT)
    try:
        pb.setGravity(0, 0, -9.81, physicsClientId=cid)
        pb.setTimeStep(dt / substeps, physicsClientId=cid)
        pb.loadURDF(str(Path(pybullet_data.getDataPath()) / "plane.urdf"), physicsClientId=cid)
        col_box = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[HALF_EXTENT] * 3, physicsClientId=cid)
        col_sph = pb.createCollisionShape(pb.GEOM_SPHERE, radius=HALF_EXTENT, physicsClientId=cid)
        bids = []
        for gx, gy, gz, is_box in objs:
            bids.append(
                pb.createMultiBody(
                    baseMass=0.25,
                    baseCollisionShapeIndex=col_box if is_box else col_sph,
                    basePosition=[gx, gy, gz],
                    physicsClientId=cid,
                )
            )
        for _ in range(10):
            for _ in range(substeps):
                pb.stepSimulation(physicsClientId=cid)
        t0 = time.perf_counter()
        for _ in range(steps):
            for _ in range(substeps):
                pb.stepSimulation(physicsClientId=cid)
        elapsed = time.perf_counter() - t0
        min_z = min(pb.getBasePositionAndOrientation(b, physicsClientId=cid)[0][2] for b in bids)
        ke = sum(0.5 * 0.25 * sum(v * v for v in pb.getBaseVelocity(b, physicsClientId=cid)[0]) for b in bids)
        max_pen_mm = max(0.0, (HALF_EXTENT - float(min_z)) * 1000.0)
        return {"sps": steps / max(elapsed, 1e-9), "max_ground_pen_mm": max_pen_mm, "residual_lin_ke_J": float(ke)}
    finally:
        pb.disconnect(cid)


def run_experiment(quick: bool = False, out_dir: Path = RESULTS_DIR) -> Dict[str, object]:
    meta = env_metadata()
    print(f"[04_clutter_666] {NUM_OBJECTS} falling objects | JoltSim {meta['joltsim_version']} vs MuJoCo {meta['mujoco_version']} vs PyBullet")
    objs = _object_grid(NUM_OBJECTS)
    steps = 40 if quick else 120
    sweeps = [(1.0 / 60.0, 2, 8, 2), (1.0 / 60.0, 4, 16, 4)] if quick else [
        (1.0 / 60.0, 1, 8, 2),
        (1.0 / 60.0, 2, 8, 2),
        (1.0 / 60.0, 4, 16, 4),
        (1.0 / 120.0, 2, 16, 4),
        (1.0 / 240.0, 1, 32, 8),
    ]

    rows: List[Dict[str, object]] = []
    js_pts, mj_pts, pb_pts = [], [], []
    for dt, sub, vs, ps in sweeps:
        r_js = run_joltsim_666(objs, steps, dt, sub, vs, ps)
        r_mj = run_mujoco_666(objs, steps, dt, sub, iters=max(4, vs * 2))
        r_pb = run_pybullet_666(objs, steps, dt, sub)
        label = f"{int(round(1/dt))}Hz/s{sub}/v{vs}"
        for eng, res in (("JoltSim", r_js), ("MuJoCo", r_mj), ("PyBullet", r_pb)):
            rows.append(
                {
                    "engine": eng,
                    "dt": round(dt, 5),
                    "substeps": sub,
                    "vel_steps": vs,
                    "pos_steps": ps,
                    "sps": round(res["sps"], 1),
                    "max_ground_pen_mm": round(res["max_ground_pen_mm"], 3),
                    "residual_lin_ke_J": round(res["residual_lin_ke_J"], 3),
                }
            )
        js_pts.append((r_js["sps"], r_js["max_ground_pen_mm"], label))
        mj_pts.append((r_mj["sps"], r_mj["max_ground_pen_mm"], label))
        pb_pts.append((r_pb["sps"], r_pb["max_ground_pen_mm"], label))
        print(
            f"  {label:12s} | JS={r_js['sps']:6.1f} sps (pen={r_js['max_ground_pen_mm']:5.2f}mm) | "
            f"MJ={r_mj['sps']:6.1f} (pen={r_mj['max_ground_pen_mm']:5.2f}mm) | "
            f"PB={r_pb['sps']:6.1f} (pen={r_pb['max_ground_pen_mm']:5.2f}mm)"
        )

    csv_path = write_csv(
        out_dir / "04_clutter_666_pareto.csv",
        ["engine", "dt", "substeps", "vel_steps", "pos_steps", "sps", "max_ground_pen_mm", "residual_lin_ke_J"],
        rows,
    )
    svg_path = write_pareto_svg(
        out_dir / "04_clutter_666_pareto.svg",
        "666-Object Clutter: Speed vs. Ground Penetration Error",
        "Throughput (steps/s)",
        "Max Ground Penetration (mm)",
        [
            {"name": "JoltSim", "color": "#38BDF8", "points": js_pts},
            {"name": "MuJoCo 4.0.1", "color": "#F59E0B", "points": mj_pts},
            {"name": "PyBullet", "color": "#F472B6", "points": pb_pts},
        ],
    )
    return {"rows": rows, "csv": str(csv_path), "svg": str(svg_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="666-object clutter Pareto benchmark (JoltSim vs MuJoCo vs PyBullet)")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    run_experiment(quick=args.quick, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
