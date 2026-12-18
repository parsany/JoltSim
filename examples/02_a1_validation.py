#!/usr/bin/env python3
"""Experiment 2: Unitree A1 standing stability, open-loop trot contact stability, & momentum vs. MuJoCo/PyBullet."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List

import mujoco
import numpy as np
import pybullet as pb
import pybullet_data

import joltsim
from validation_common import RESULTS_DIR, env_metadata, load_urdf_in_mujoco, rmse, write_csv, write_pareto_svg

STAND_ANGLES = np.tile(np.array([0.0, 0.9, -1.8], dtype=np.float32), 4)


def _a1_trot_targets(step: int, stand_steps: int, dt: float) -> np.ndarray:
    tgt = STAND_ANGLES.copy()
    if step >= stand_steps:
        t = (step - stand_steps) * dt
        pa = 0.25 * math.sin(2.0 * math.pi * 2.0 * t)
        pb_val = -pa
        tgt[1] += pa; tgt[2] -= 1.5 * pa
        tgt[10] += pa; tgt[11] -= 1.5 * pa
        tgt[4] += pb_val; tgt[5] -= 1.5 * pb_val
        tgt[7] += pb_val; tgt[8] -= 1.5 * pb_val
    return tgt


def run_joltsim_a1(total_steps: int, stand_steps: int, dt: float, substeps: int) -> Dict[str, object]:
    a1 = joltsim.load_urdf(joltsim.get_asset_path("a1/a1.urdf"), base_pos=(0.0, 0.0, 0.35), fixed_base=False, default_kp=80.0, default_kd=3.0)
    cfg = joltsim.SolverConfig()
    cfg.num_velocity_steps = 16
    cfg.num_position_steps = 4
    w = joltsim.World(cfg)
    w.add_ground_plane(z=0.0, friction=1.0)
    w.add_articulation(a1.desc)
    w.optimize_broadphase()
    w.ctrl[:] = STAND_ANGLES

    zs, roll_pitch, seps, linmom_norms = [], [], [], []
    base_mass = float(a1.desc.links[0].mass)
    t0 = time.perf_counter()
    for step in range(total_steps):
        w.ctrl[:] = _a1_trot_targets(step, stand_steps, dt)
        w.step(dt, substeps=substeps)
        zs.append(float(w.qpos[2]))
        qx, qy, qz, qw = [float(x) for x in w.qpos[3:7]]
        roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
        roll_pitch.append(math.hypot(roll, pitch))
        seps.append(float(np.max(w.joint_error)) * 1000.0)
        linmom_norms.append(float(base_mass * np.linalg.norm(w.qvel[:3])))
    elapsed = time.perf_counter() - t0
    return {
        "sps": total_steps / max(elapsed, 1e-9),
        "z_hist": np.asarray(zs, dtype=np.float64),
        "trunk_z_mean": float(np.mean(zs)),
        "trunk_z_min": float(np.min(zs)),
        "tilt_rmse_rad": float(np.sqrt(np.mean(np.square(roll_pitch)))),
        "steady_sep_mm": float(np.mean(seps[-min(60, len(seps)):])),
        "max_sep_mm": float(np.max(seps)),
        "mean_linmom": float(np.mean(linmom_norms)),
    }


def run_pybullet_a1(total_steps: int, stand_steps: int, dt: float, substeps: int) -> Dict[str, object]:
    pb_a1 = str(Path(pybullet_data.getDataPath()) / "a1/a1.urdf")
    if not Path(pb_a1).exists():
        pb_a1 = str(joltsim.get_asset_path("a1/a1.urdf"))
    cid = pb.connect(pb.DIRECT)
    try:
        pb.setGravity(0, 0, -9.81, physicsClientId=cid)
        pb.setTimeStep(dt / substeps, physicsClientId=cid)
        pb.loadURDF(str(Path(pybullet_data.getDataPath()) / "plane.urdf"), physicsClientId=cid)
        robot = pb.loadURDF(pb_a1, [0, 0, 0.35], useFixedBase=False, physicsClientId=cid)
        joints = [
            j
            for j in range(pb.getNumJoints(robot, physicsClientId=cid))
            if pb.getJointInfo(robot, j, physicsClientId=cid)[2] != pb.JOINT_FIXED
        ]
        zs = []
        t0 = time.perf_counter()
        for step in range(total_steps):
            tgt = _a1_trot_targets(step, stand_steps, dt).tolist()
            pb.setJointMotorControlArray(robot, joints, pb.POSITION_CONTROL, targetPositions=tgt, physicsClientId=cid)
            for _ in range(substeps):
                pb.stepSimulation(physicsClientId=cid)
            pos, _ = pb.getBasePositionAndOrientation(robot, physicsClientId=cid)
            zs.append(pos[2])
        elapsed = time.perf_counter() - t0
        return {"sps": total_steps / max(elapsed, 1e-9), "z_hist": np.asarray(zs, dtype=np.float64)}
    finally:
        pb.disconnect(cid)


def run_mujoco_a1(total_steps: int, stand_steps: int, dt: float, substeps: int) -> Dict[str, object]:
    a1_path = joltsim.get_asset_path("a1/a1.urdf")
    m, d = load_urdf_in_mujoco(
        a1_path,
        add_ground=True,
        floating_base=True,
        base_pos=(0.0, 0.0, 0.35),
        actuated_kp=80.0,
        actuated_kv=3.0,
    )
    m.opt.timestep = dt / substeps
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    zs = []
    t0 = time.perf_counter()
    for step in range(total_steps):
        d.ctrl[:] = _a1_trot_targets(step, stand_steps, dt)
        for _ in range(substeps):
            mujoco.mj_step(m, d)
        zs.append(float(d.qpos[2]))
    elapsed = time.perf_counter() - t0
    return {"sps": total_steps / max(elapsed, 1e-9), "z_hist": np.asarray(zs, dtype=np.float64)}


def run_experiment(quick: bool = False, out_dir: Path = RESULTS_DIR) -> Dict[str, object]:
    meta = env_metadata()
    print(f"[02_a1] JoltSim {meta['joltsim_version']} vs MuJoCo {meta['mujoco_version']} vs PyBullet {meta['pybullet_version']}")

    sweeps = [(1.0 / 60.0, 2), (1.0 / 60.0, 4)] if quick else [(1.0 / 60.0, 2), (1.0 / 60.0, 4), (1.0 / 120.0, 2), (1.0 / 240.0, 1)]
    stand_sec = 1.5 if quick else 5.0
    trot_sec = 1.5 if quick else 5.0

    rows: List[Dict[str, object]] = []
    pareto_pts = []
    for dt, substeps in sweeps:
        stand_steps = int(round(stand_sec / dt))
        total_steps = int(round((stand_sec + trot_sec) / dt))
        js_res = run_joltsim_a1(total_steps, stand_steps, dt, substeps)
        pb_res = run_pybullet_a1(total_steps, stand_steps, dt, substeps)
        mj_res = run_mujoco_a1(total_steps, stand_steps, dt, substeps)

        z_rmse_mj = rmse(js_res["z_hist"], mj_res["z_hist"])
        z_rmse_pb = rmse(js_res["z_hist"], pb_res["z_hist"])
        rows.append(
            {
                "dt": round(dt, 5),
                "substeps": substeps,
                "joltsim_sps": round(float(js_res["sps"]), 1),
                "mujoco_sps": round(float(mj_res["sps"]), 1),
                "pybullet_sps": round(float(pb_res["sps"]), 1),
                "trunk_z_mean_m": round(float(js_res["trunk_z_mean"]), 4),
                "trunk_z_rmse_vs_mj_m": round(z_rmse_mj, 4),
                "trunk_z_rmse_vs_pb_m": round(z_rmse_pb, 4),
                "tilt_rmse_rad": round(float(js_res["tilt_rmse_rad"]), 4),
                "steady_sep_mm": round(float(js_res["steady_sep_mm"]), 4),
                "mean_linmom": round(float(js_res["mean_linmom"]), 4),
            }
        )
        pareto_pts.append((float(js_res["sps"]), z_rmse_mj, f"dt={1/dt:.0f}Hz/s{substeps}"))
        print(
            f"  dt={dt*1000:5.2f}ms sub={substeps}: JS={js_res['sps']:6.1f} | MJ={mj_res['sps']:6.1f} | "
            f"z_rmse(MJ)={z_rmse_mj:.4f}m | sep={js_res['steady_sep_mm']:.3f}mm"
        )

    csv_path = write_csv(
        out_dir / "02_a1_validation.csv",
        [
            "dt",
            "substeps",
            "joltsim_sps",
            "mujoco_sps",
            "pybullet_sps",
            "trunk_z_mean_m",
            "trunk_z_rmse_vs_mj_m",
            "trunk_z_rmse_vs_pb_m",
            "tilt_rmse_rad",
            "steady_sep_mm",
            "mean_linmom",
        ],
        rows,
    )
    svg_path = write_pareto_svg(
        out_dir / "02_a1_pareto.svg",
        "Unitree A1 Stand+Trot: Throughput vs. Trunk Height Error (vs. MuJoCo)",
        "JoltSim Throughput (steps/s)",
        "Trunk Z RMSE vs. MuJoCo (m)",
        [{"name": "JoltSim A1 sweep", "color": "#4ADE80", "points": pareto_pts}],
    )
    return {"rows": rows, "csv": str(csv_path), "svg": str(svg_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Unitree A1 standing + trot cross-engine validation")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    run_experiment(quick=args.quick, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
