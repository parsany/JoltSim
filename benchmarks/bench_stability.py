#!/usr/bin/env python3
"""Phase 1 stability & fidelity kill-test: Franka Panda payload sweep & Unitree A1 hold/trot."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pybullet as p

import joltsim

ROOT = Path(__file__).resolve().parents[2]
PANDA_URDF = ROOT / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
A1_URDF = ROOT / "bullet3/examples/pybullet/gym/pybullet_data/a1/a1.urdf"
PYBULLET_DATA = ROOT / "bullet3/examples/pybullet/gym/pybullet_data"


def run_panda_case(payload_ratio: float, vel_steps: int, pos_steps: int, substeps: int, min_inertia: float):
    # panda_link7 mass is 0.2 kg -> ratio 1:1 = 0.2 kg, 5:1 = 1.0 kg, 20:1 = 4.0 kg
    model = joltsim.load_urdf(
        PANDA_URDF,
        fixed_base=True,
        default_kp=300.0,
        default_kd=30.0,
        min_inertia_diag=min_inertia,
    )
    if payload_ratio > 0.0:
        # Add payload mass onto the last link (panda_hand)
        hand_link = model.desc.links[-3]  # panda_hand (before left/right fingers)
        hand_link.mass += 0.2 * payload_ratio

    cfg = joltsim.SolverConfig()
    cfg.num_velocity_steps = vel_steps
    cfg.num_position_steps = pos_steps
    w = joltsim.World(cfg)
    w.add_ground_plane(z=-0.01)
    w.add_articulation(model.desc)
    w.optimize_broadphase()

    dt = 1.0 / 60.0
    nominal = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)

    q_hist = []
    sep_hist = []
    for step in range(180):  # 3 seconds
        t = step * dt
        tgt = nominal.copy()
        tgt[0] += 0.5 * math.sin(2.0 * math.pi * 0.5 * t)
        tgt[1] += 0.3 * math.sin(2.0 * math.pi * 0.5 * t)
        tgt[3] += 0.3 * math.cos(2.0 * math.pi * 0.5 * t)
        w.ctrl[:] = tgt
        w.step(dt, substeps=substeps)
        q_hist.append(w.qpos[:7].copy())
        sep_hist.append(float(np.max(w.joint_error)) * 1000.0)

    q_hist = np.asarray(q_hist)
    steady_sep = float(np.mean(sep_hist[-60:]))
    max_sep = float(np.max(sep_hist))
    return steady_sep, max_sep, q_hist


def run_panda_pybullet_ref(payload_ratio: float):
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(str(PYBULLET_DATA), physicsClientId=cid)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(1.0 / 240.0, physicsClientId=cid)
    robot = p.loadURDF(str(PANDA_URDF), [0, 0, 0], useFixedBase=True, physicsClientId=cid)
    joints = [j for j in range(p.getNumJoints(robot, physicsClientId=cid))
              if p.getJointInfo(robot, j, physicsClientId=cid)[2] != p.JOINT_FIXED]
    if payload_ratio > 0.0:
        # link 8 is panda_hand in raw URDF
        dyn = p.getDynamicsInfo(robot, 8, physicsClientId=cid)
        p.changeDynamics(robot, 8, mass=dyn[0] + 0.2 * payload_ratio, physicsClientId=cid)

    dt = 1.0 / 60.0
    nominal = [0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03]
    q_hist = []
    for step in range(180):
        t = step * dt
        tgt = list(nominal)
        tgt[0] += 0.5 * math.sin(2.0 * math.pi * 0.5 * t)
        tgt[1] += 0.3 * math.sin(2.0 * math.pi * 0.5 * t)
        tgt[3] += 0.3 * math.cos(2.0 * math.pi * 0.5 * t)
        p.setJointMotorControlArray(robot, joints, p.POSITION_CONTROL, targetPositions=tgt, physicsClientId=cid)
        for _ in range(4):
            p.stepSimulation(physicsClientId=cid)
        states = p.getJointStates(robot, joints[:7], physicsClientId=cid)
        q_hist.append([s[0] for s in states])
    p.disconnect(physicsClientId=cid)
    return np.asarray(q_hist, dtype=np.float32)


def run_a1_trot():
    model = joltsim.load_urdf(A1_URDF, base_pos=(0.0, 0.0, 0.35), fixed_base=False, default_kp=80.0, default_kd=3.0)
    cfg = joltsim.SolverConfig()
    cfg.num_velocity_steps = 16
    cfg.num_position_steps = 4
    w = joltsim.World(cfg)
    w.add_ground_plane(z=0.0, friction=1.0)
    w.add_articulation(model.desc)
    w.optimize_broadphase()

    dt = 1.0 / 60.0
    stand = np.tile(np.array([0.0, 0.9, -1.8], dtype=np.float32), 4)
    seps = []
    zs = []
    for step in range(600):  # 5s stand + 5s trot
        tgt = stand.copy()
        if step >= 300:
            t = (step - 300) * dt
            phase_a = 0.25 * math.sin(2.0 * math.pi * 2.0 * t)
            phase_b = -phase_a
            # Diagonal pairs: (FR, RL) vs (FL, RR)
            tgt[1] += phase_a; tgt[2] -= 1.5 * phase_a
            tgt[10] += phase_a; tgt[11] -= 1.5 * phase_a
            tgt[4] += phase_b; tgt[5] -= 1.5 * phase_b
            tgt[7] += phase_b; tgt[8] -= 1.5 * phase_b
        w.ctrl[:] = tgt
        w.step(dt, substeps=4)
        seps.append(float(np.max(w.joint_error)) * 1000.0)
        zs.append(float(w.qpos[2]))

    print(f"A1 10s Stand+Trot: trunk_z min={min(zs):.3f}m max={max(zs):.3f}m | "
          f"steady_sep={np.mean(seps[-60:]):.3f}mm max_sep={max(seps):.3f}mm")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()

    print("=== Franka Panda Payload & Solver Sweep ===")
    print(f"{'Ratio':>6} {'VelSteps':>8} {'PosSteps':>8} {'Substeps':>8} {'MinInert':>9} {'SteadySep(mm)':>14} {'MaxSep(mm)':>11} {'RMSE vs PB':>11}")
    print("-" * 82)

    if args.sweep:
        configs = [
            (0.0, 10, 2, 2, 0.0),
            (0.0, 16, 4, 4, 0.0),
            (1.0, 16, 4, 4, 0.0),
            (5.0, 16, 4, 4, 0.0),
            (5.0, 20, 6, 4, 1e-3),
            (20.0, 16, 4, 4, 0.0),
            (20.0, 24, 8, 4, 1e-2),
        ]
    else:
        configs = [
            (0.0, 16, 4, 4, 0.0),
            (1.0, 16, 4, 4, 0.0),
            (5.0, 16, 4, 4, 1e-3),
            (20.0, 16, 4, 4, 1e-3),
        ]

    ref_cache = {}
    for ratio, vs, ps, sub, mi in configs:
        if ratio not in ref_cache:
            ref_cache[ratio] = run_panda_pybullet_ref(ratio)
        s_sep, m_sep, q_j = run_panda_case(ratio, vs, ps, sub, mi)
        rmse = float(np.sqrt(np.mean((q_j - ref_cache[ratio]) ** 2)))
        print(f"{ratio:5.1f}x {vs:8d} {ps:8d} {sub:8d} {mi:9.0e} {s_sep:14.3f} {m_sep:11.3f} {rmse:11.4f}")

    print("\n=== Unitree A1 Stand & Trot ===")
    run_a1_trot()


if __name__ == "__main__":
    main()
