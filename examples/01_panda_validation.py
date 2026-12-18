#!/usr/bin/env python3
"""Experiment 1: Franka Panda dynamics, mass matrix, inverse dynamics, 10s hold, & solver Pareto."""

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
from validation_common import RESULTS_DIR, env_metadata, load_urdf_in_mujoco, max_abs, rmse, write_csv, write_pareto_svg


def check_dynamics_accuracy() -> Dict[str, float]:
    """Compare mass matrix M(q) and RNEA inverse dynamics against MuJoCo on identical URDF."""
    urdf_path = joltsim.get_asset_path("franka_panda/panda.urdf")
    panda = joltsim.load_urdf(urdf_path, fixed_base=True, merge_fixed_links=True, min_inertia_diag=0.0)
    w = joltsim.World()
    w.set_gravity(0.0, 0.0, -9.81)
    art_idx = w.add_articulation(panda.desc)

    m_mj, d_mj = load_urdf_in_mujoco(urdf_path, add_ground=False, floating_base=False)
    q = np.array([0.2, -0.5, 0.3, -1.8, 0.4, 1.4, 0.6, 0.02, 0.02], dtype=np.float32)
    qd = np.array([0.4, -0.3, 0.2, 0.5, -0.4, 0.3, -0.2, 0.0, 0.0], dtype=np.float32)
    qdd = np.array([0.5, 0.2, -0.3, 0.4, -0.2, 0.1, 0.3, 0.0, 0.0], dtype=np.float32)

    # Set MuJoCo state & compute full M and RNEA (set qacc after mj_forward so it isn't overwritten)
    d_mj.qpos[:] = q
    d_mj.qvel[:] = qd
    mujoco.mj_forward(m_mj, d_mj)
    M_mj = np.zeros((m_mj.nv, m_mj.nv), dtype=np.float64)
    mujoco.mj_fullM(m_mj, d_mj, M_mj)
    d_mj.qacc[:] = qdd
    mujoco.mj_inverse(m_mj, d_mj)
    tau_mj = np.asarray(d_mj.qfrc_inverse, dtype=np.float64)

    # Set JoltSim articulation pose via IK/step? Update qpos directly before RNEA (RNEA takes explicit q,qd,qdd)
    M_js = np.asarray(w.calculate_mass_matrix(art_idx), dtype=np.float64)
    # Zero velocity/qpos M(q=0) parity first:
    d_mj0 = mujoco.MjData(m_mj)
    mujoco.mj_forward(m_mj, d_mj0)
    M_mj0 = np.zeros((m_mj.nv, m_mj.nv), dtype=np.float64)
    mujoco.mj_fullM(m_mj, d_mj0, M_mj0)

    tau_js = np.asarray(w.calculate_inverse_dynamics(art_idx, q, qd, qdd), dtype=np.float64)

    # Also compare Jacobian at q=0 vs MuJoCo panda_link7
    ee_link = panda.link_names.index("panda_link7")
    J_js = np.asarray(w.calculate_jacobian(art_idx, ee_link), dtype=np.float64)
    body_id_mj = mujoco.mj_name2id(m_mj, mujoco.mjtObj.mjOBJ_BODY, "panda_link7")
    jacp = np.zeros((3, m_mj.nv), dtype=np.float64)
    jacr = np.zeros((3, m_mj.nv), dtype=np.float64)
    mujoco.mj_jacBody(m_mj, d_mj0, jacp, jacr, body_id_mj)
    J_mj = np.vstack([jacp, jacr])

    return {
        "M0_rmse_vs_mj": rmse(M_js, M_mj0),
        "J0_rmse_vs_mj": rmse(J_js, J_mj),
        "rnea_rmse_vs_mj": rmse(tau_js, tau_mj),
        "rnea_max_vs_mj": max_abs(tau_js, tau_mj),
    }


def run_mujoco_traj(steps: int, dt: float, substeps: int) -> np.ndarray:
    urdf_path = joltsim.get_asset_path("franka_panda/panda.urdf")
    m, d = load_urdf_in_mujoco(
        urdf_path,
        add_ground=True,
        floating_base=False,
        actuated_kp=300.0,
        actuated_kv=30.0,
    )
    m.opt.timestep = dt / substeps
    nominal = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float64)
    d.qpos[:] = nominal
    mujoco.mj_forward(m, d)
    q_hist = []
    for step in range(steps):
        t = step * dt
        tgt = nominal.copy()
        tgt[0] += 0.5 * math.sin(2.0 * math.pi * 0.5 * t)
        tgt[1] += 0.3 * math.sin(2.0 * math.pi * 0.5 * t)
        tgt[3] += 0.3 * math.cos(2.0 * math.pi * 0.5 * t)
        d.ctrl[:] = tgt
        for _ in range(substeps):
            mujoco.mj_step(m, d)
        q_hist.append(d.qpos[:7].copy())
    return np.asarray(q_hist, dtype=np.float64)


def run_pybullet_traj(steps: int, dt: float, substeps: int) -> np.ndarray:
    pb_urdf = str(Path(pybullet_data.getDataPath()) / "franka_panda/panda.urdf")
    cid = pb.connect(pb.DIRECT)
    try:
        pb.setGravity(0, 0, -9.81, physicsClientId=cid)
        pb.setTimeStep(dt / substeps, physicsClientId=cid)
        robot = pb.loadURDF(pb_urdf, [0, 0, 0], useFixedBase=True, physicsClientId=cid)
        joints = [
            j
            for j in range(pb.getNumJoints(robot, physicsClientId=cid))
            if pb.getJointInfo(robot, j, physicsClientId=cid)[2] != pb.JOINT_FIXED
        ]
        nominal = [0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03]
        for j, q0 in zip(joints, nominal):
            pb.resetJointState(robot, j, q0, 0.0, physicsClientId=cid)
        q_hist = []
        for step in range(steps):
            t = step * dt
            tgt = list(nominal)
            tgt[0] += 0.5 * math.sin(2.0 * math.pi * 0.5 * t)
            tgt[1] += 0.3 * math.sin(2.0 * math.pi * 0.5 * t)
            tgt[3] += 0.3 * math.cos(2.0 * math.pi * 0.5 * t)
            pb.setJointMotorControlArray(robot, joints, pb.POSITION_CONTROL, targetPositions=tgt, physicsClientId=cid)
            for _ in range(substeps):
                pb.stepSimulation(physicsClientId=cid)
            states = pb.getJointStates(robot, joints[:7], physicsClientId=cid)
            q_hist.append([s[0] for s in states])
        return np.asarray(q_hist, dtype=np.float64)
    finally:
        pb.disconnect(cid)


def run_joltsim_traj(steps: int, dt: float, substeps: int, vel_steps: int, pos_steps: int):
    urdf_path = joltsim.get_asset_path("franka_panda/panda.urdf")
    panda = joltsim.load_urdf(urdf_path, fixed_base=True, default_kp=300.0, default_kd=30.0)
    cfg = joltsim.SolverConfig()
    cfg.num_velocity_steps = vel_steps
    cfg.num_position_steps = pos_steps
    w = joltsim.World(cfg)
    w.add_ground_plane(z=-0.01)
    w.add_articulation(panda.desc)
    w.optimize_broadphase()

    nominal = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)
    w.ctrl[:] = nominal
    for _ in range(30):
        w.step(dt, substeps=substeps)

    q_hist = []
    sep_hist = []
    t0 = time.perf_counter()
    for step in range(steps):
        t = step * dt
        tgt = nominal.copy()
        tgt[0] += 0.5 * math.sin(2.0 * math.pi * 0.5 * t)
        tgt[1] += 0.3 * math.sin(2.0 * math.pi * 0.5 * t)
        tgt[3] += 0.3 * math.cos(2.0 * math.pi * 0.5 * t)
        w.ctrl[:] = tgt
        w.step(dt, substeps=substeps)
        q_hist.append(w.qpos[:7].copy())
        sep_hist.append(float(np.max(w.joint_error)) * 1000.0)
    elapsed = time.perf_counter() - t0
    sps = steps / max(elapsed, 1e-9)
    return np.asarray(q_hist, dtype=np.float64), float(np.mean(sep_hist[-30:])), float(np.max(sep_hist)), sps


def run_hold_drift(seconds: float = 10.0, dt: float = 1.0 / 60.0) -> Dict[str, float]:
    panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
    w = joltsim.World()
    w.add_ground_plane(z=-0.01)
    w.add_articulation(panda.desc)
    w.optimize_broadphase()
    nominal = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)
    w.ctrl[:] = nominal
    steps = int(round(seconds / dt))
    for _ in range(60):
        w.step(dt, substeps=4)
    q_ref = w.qpos[:7].copy()
    seps = []
    for _ in range(steps):
        w.step(dt, substeps=4)
        seps.append(float(np.max(w.joint_error)) * 1000.0)
    return {
        "hold_seconds": seconds,
        "hold_qpos_drift_rad": max_abs(w.qpos[:7], q_ref),
        "hold_steady_sep_mm": float(np.mean(seps[-60:])),
        "hold_max_sep_mm": float(np.max(seps)),
    }


def run_experiment(quick: bool = False, out_dir: Path = RESULTS_DIR) -> Dict[str, object]:
    meta = env_metadata()
    print(f"[01_panda] JoltSim {meta['joltsim_version']} vs MuJoCo {meta['mujoco_version']} vs PyBullet {meta['pybullet_version']}")

    dyn = check_dynamics_accuracy()
    print(
        f"  Dynamics parity vs MuJoCo: M0_rmse={dyn['M0_rmse_vs_mj']:.4e}, "
        f"J0_rmse={dyn['J0_rmse_vs_mj']:.4e}, RNEA_rmse={dyn['rnea_rmse_vs_mj']:.4e} Nm"
    )

    dt = 1.0 / 60.0
    steps = 90 if quick else 180
    q_mj = run_mujoco_traj(steps, dt, substeps=4)
    q_pb = run_pybullet_traj(steps, dt, substeps=4)
    sweeps = [(8, 2, 2), (16, 4, 4)] if quick else [(8, 2, 1), (8, 2, 2), (16, 4, 2), (16, 4, 4), (32, 8, 4), (32, 8, 8)]

    rows: List[Dict[str, object]] = []
    pareto_pts = []
    for vs, ps, sub in sweeps:
        q_js, steady_sep, max_sep, sps = run_joltsim_traj(steps, dt, sub, vs, ps)
        err_mj = rmse(q_js, q_mj)
        err_pb = rmse(q_js, q_pb)
        rows.append(
            {
                "vel_steps": vs,
                "pos_steps": ps,
                "substeps": sub,
                "sps": round(sps, 1),
                "qpos_rmse_vs_mujoco_rad": round(err_mj, 5),
                "qpos_rmse_vs_pybullet_rad": round(err_pb, 5),
                "steady_sep_mm": round(steady_sep, 4),
                "max_sep_mm": round(max_sep, 4),
            }
        )
        pareto_pts.append((sps, err_mj, f"v{vs}/s{sub}"))
        print(
            f"  vel={vs:2d} pos={ps} sub={sub}: {sps:7.1f} step/s | "
            f"RMSE(MJ)={err_mj:.4f} rad | RMSE(PB)={err_pb:.4f} rad | sep={steady_sep:.3f} mm"
        )

    hold = run_hold_drift(seconds=2.0 if quick else 10.0, dt=dt)
    print(
        f"  Hold ({hold['hold_seconds']:.0f}s): qpos_drift={hold['hold_qpos_drift_rad']:.5f} rad, "
        f"steady_sep={hold['hold_steady_sep_mm']:.3f} mm"
    )

    csv_path = write_csv(
        out_dir / "01_panda_validation.csv",
        ["vel_steps", "pos_steps", "substeps", "sps", "qpos_rmse_vs_mujoco_rad", "qpos_rmse_vs_pybullet_rad", "steady_sep_mm", "max_sep_mm"],
        rows,
    )
    svg_path = write_pareto_svg(
        out_dir / "01_panda_pareto.svg",
        "Franka Panda: Throughput vs. Trajectory Error (vs. MuJoCo 4.0.1)",
        "JoltSim Throughput (steps/s)",
        "Joint Position RMSE vs. MuJoCo (rad)",
        [{"name": "JoltSim sweep", "color": "#38BDF8", "points": pareto_pts}],
    )
    return {"dynamics": dyn, "hold": hold, "rows": rows, "csv": str(csv_path), "svg": str(svg_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Franka Panda cross-engine validation & Pareto sweep")
    parser.add_argument("--quick", action="store_true", help="Run shorter CI-friendly sweep")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    run_experiment(quick=args.quick, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
