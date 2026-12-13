#!/usr/bin/env python3
"""Experiment 3: SimBenchmark-style contact physics, restitution, friction, & double-pendulum energy drift."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List

import mujoco
import numpy as np

import joltsim
from validation_common import RESULTS_DIR, env_metadata, rmse, write_csv, write_pareto_svg

DOUBLE_PENDULUM_MJCF = """
<mujoco model="double_pendulum_energy">
  <option gravity="0 0 -9.81" timestep="0.0020833333">
    <flag energy="enable"/>
  </option>
  <worldbody>
    <body name="link1" pos="0 0 3">
      <joint name="j1" type="hinge" axis="0 1 0" pos="0 0 0" damping="0"/>
      <inertial pos="0.5 0 0" mass="2.0" diaginertia="0.01 0.01 0.01"/>
      <geom type="capsule" fromto="0 0 0 1.0 0 0" size="0.04" contype="0" conaffinity="0"/>
      <body name="link2" pos="1.0 0 0">
        <joint name="j2" type="hinge" axis="0 1 0" pos="0 0 0" damping="0"/>
        <inertial pos="0.4 0 0" mass="1.5" diaginertia="0.01 0.01 0.01"/>
        <geom type="capsule" fromto="0 0 0 0.8 0 0" size="0.035" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def bench_double_pendulum_energy(duration_s: float, substeps_list: List[int]) -> List[Dict[str, object]]:
    """Measure mechanical energy drift |E(T) - E(0)| / |K_max| and qpos RMSE vs. MuJoCo."""
    dt = 1.0 / 60.0
    steps = int(round(duration_s / dt))

    # MuJoCo reference at dt / 8 (480 Hz)
    m_mj = mujoco.MjModel.from_xml_string(DOUBLE_PENDULUM_MJCF)
    m_mj.opt.timestep = dt / 8.0
    d_mj = mujoco.MjData(m_mj)
    mujoco.mj_forward(m_mj, d_mj)
    e0_mj = float(d_mj.energy[0] + d_mj.energy[1])
    q_mj_hist = []
    e_mj_hist = []
    for _ in range(steps):
        for _ in range(8):
            mujoco.mj_step(m_mj, d_mj)
        q_mj_hist.append(d_mj.qpos.copy())
        e_mj_hist.append(float(d_mj.energy[0] + d_mj.energy[1]))
    q_mj_arr = np.asarray(q_mj_hist, dtype=np.float64)
    mj_drift_j = float(np.max(np.abs(np.asarray(e_mj_hist) - e0_mj)))

    # Build equivalent JoltSim double pendulum from same XML
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".xml", mode="w", encoding="utf-8") as tmp:
        tmp.write(DOUBLE_PENDULUM_MJCF)
        tmp.flush()
        model = joltsim.load_mjcf(tmp.name, fixed_base=True, default_kp=0.0, default_kd=0.0, min_inertia_diag=0.0)

    # Zero out motors and air damping so pendulum swings conservatively
    for j in model.desc.joints:
        j.motor.mode = joltsim.MotorMode.Off
    for lk in model.desc.links:
        lk.linear_damping = 0.0
        lk.angular_damping = 0.0

    m1, m2 = 2.0, 1.5
    g = 9.81
    rows: List[Dict[str, object]] = []
    for sub in substeps_list:
        w = joltsim.World()
        w.set_gravity(0.0, 0.0, -g)
        art_idx = w.add_articulation(model.desc)
        w.optimize_broadphase()

        def _energy() -> float:
            M = np.asarray(w.calculate_mass_matrix(art_idx), dtype=np.float64)
            qd = np.asarray(w.qvel, dtype=np.float64)
            K = 0.5 * float(qd @ (M @ qd))
            # Index 0 is world_base; link1=1, link2=2
            U = 0.0
            for li, mass, com_x in ((1, m1, 0.5), (2, m2, 0.4)):
                p = w.body_pos[li]
                q = w.body_quat[li]  # x, y, z, w
                qx, qy, qz, qw = [float(v) for v in q]
                z_com = float(p[2]) + 2.0 * (qx * qz - qw * qy) * com_x
                U += mass * g * z_com
            return K + U

        e0 = _energy()
        es = [e0]
        qs = []
        for _ in range(steps):
            w.step(dt, substeps=sub)
            qs.append(w.qpos.copy())
            es.append(_energy())
        q_js_arr = np.asarray(qs, dtype=np.float64)
        e_arr = np.asarray(es, dtype=np.float64)
        drift_j = float(np.max(np.abs(e_arr - e0)))
        rel_drift_pct = 100.0 * drift_j / max(abs(e0), 1e-6)
        n_cmp = min(60, len(q_js_arr))
        q_err_1s = rmse(q_js_arr[:n_cmp], q_mj_arr[:n_cmp])
        rows.append(
            {
                "test": "double_pendulum",
                "param": f"substeps={sub}",
                "metric_1_name": "max_energy_drift_J",
                "metric_1_val": round(drift_j, 4),
                "metric_2_name": "qpos_1s_rmse_vs_mujoco_rad",
                "metric_2_val": round(q_err_1s, 4),
                "reference": f"MJ_drift={mj_drift_j:.4f}J, rel={rel_drift_pct:.2f}%",
            }
        )
        print(f"  Double pendulum (substeps={sub}): E_drift={drift_j:.4f} J ({rel_drift_pct:.2f}%), 1s_qRMSE(MJ)={q_err_1s:.4f} rad")
    return rows


def bench_restitution() -> List[Dict[str, object]]:
    """Verify sphere bounce apex ratio h1/h0 matches analytical e^2."""
    rows: List[Dict[str, object]] = []
    radius = 0.1
    h0 = 2.0
    for e_rest in (0.0, 0.5, 0.85):
        w = joltsim.World()
        w.set_gravity(0.0, 0.0, -9.81)
        w.add_ground_plane(z=0.0, friction=0.2, restitution=e_rest)
        s = joltsim.ShapeDesc()
        s.type = joltsim.ShapeType.Sphere
        s.radius = radius
        b = joltsim.BodyDesc()
        b.name = "ball"
        b.mass = 1.0
        b.pos = [0.0, 0.0, h0 + radius]
        b.restitution = e_rest
        b.linear_damping = 0.0
        b.collision_shapes = [s]
        b_idx = w.add_body(b)
        w.optimize_broadphase()

        # Simulate ~1.4s at 240 Hz; track height after first contact (~0.64s)
        dt = 1.0 / 240.0
        zs = []
        vzs = []
        for _ in range(340):
            w.step(dt, substeps=2)
            zs.append(float(w.body_pos[b_idx, 2]) - radius)
            vzs.append(float(w.body_linvel[b_idx, 2]))
        # Find upward bounce peak after vz became negative then positive
        touched = False
        h1 = 0.0
        for z, vz in zip(zs, vzs):
            if z < 0.02:
                touched = True
            elif touched and z > h1:
                h1 = z
        exp_ratio = e_rest ** 2
        meas_ratio = h1 / h0
        err = abs(meas_ratio - exp_ratio)
        rows.append(
            {
                "test": "restitution_bounce",
                "param": f"e={e_rest:.2f}",
                "metric_1_name": "measured_h1_over_h0",
                "metric_1_val": round(meas_ratio, 4),
                "metric_2_name": "abs_err_vs_e2",
                "metric_2_val": round(err, 4),
                "reference": f"analytical_e2={exp_ratio:.4f}",
            }
        )
        print(f"  Restitution (e={e_rest:.2f}): h1/h0={meas_ratio:.4f} vs analytical e^2={exp_ratio:.4f} (err={err:.4f})")
    return rows


def bench_ramp_friction_and_rolling() -> List[Dict[str, object]]:
    """Compare box sliding (Coulomb) and solid sphere rolling vs. analytical acceleration."""
    rows: List[Dict[str, object]] = []
    theta = math.radians(25.0)
    g = 9.81
    w = joltsim.World()
    w.set_gravity(0.0, 0.0, -g)

    ramp_shape = joltsim.ShapeDesc()
    ramp_shape.type = joltsim.ShapeType.Box
    ramp_shape.half_extents = [6.0, 3.0, 0.1]
    ramp = joltsim.BodyDesc()
    ramp.is_static = True
    ramp.pos = [0.0, 0.0, 0.0]
    ramp.quat = [0.0, math.sin(theta / 2.0), 0.0, math.cos(theta / 2.0)]
    ramp.friction = 0.6
    ramp.collision_shapes = [ramp_shape]
    ramp_idx = w.add_body(ramp)

    # Box 1 (mu=0.10 sliding), Box 2 (mu=0.35 sliding), Sphere 3 (mu=0.6 rolling without slip)
    n_vec = np.array([math.sin(theta), 0.0, math.cos(theta)])
    box_s = joltsim.ShapeDesc()
    box_s.type = joltsim.ShapeType.Box
    box_s.half_extents = [0.1, 0.1, 0.1]

    sph_s = joltsim.ShapeDesc()
    sph_s.type = joltsim.ShapeType.Sphere
    sph_s.radius = 0.1

    def add_slider(y: float, shape, mu: float) -> int:
        bd = joltsim.BodyDesc()
        bd.mass = 1.0
        bd.pos = (np.array([-2.0 * math.cos(theta), y, 2.0 * math.sin(theta)]) + 0.102 * n_vec).tolist()
        bd.quat = ramp.quat
        bd.friction = mu
        bd.linear_damping = 0.0
        bd.angular_damping = 0.0
        bd.collision_shapes = [shape]
        idx = w.add_body(bd)
        w.set_contact_pair_properties(ramp_idx, idx, friction=mu, restitution=0.0)
        return idx

    b_low = add_slider(-1.0, box_s, 0.10)
    b_mid = add_slider(0.0, box_s, 0.35)
    sph_roll = add_slider(1.0, sph_s, 0.60)
    w.optimize_broadphase()

    p0_low = w.body_pos[b_low].copy()
    p0_mid = w.body_pos[b_mid].copy()
    p0_sph = w.body_pos[sph_roll].copy()
    dt = 1.0 / 240.0
    t_sim = 0.8
    steps = int(round(t_sim / dt))
    for _ in range(steps):
        w.step(dt, substeps=2)

    slope_dir = np.array([math.cos(theta), 0.0, -math.sin(theta)])
    for name, idx, p0, a_exp in (
        ("slide_mu_0.10", b_low, p0_low, g * (math.sin(theta) - 0.10 * math.cos(theta))),
        ("slide_mu_0.35", b_mid, p0_mid, g * (math.sin(theta) - 0.35 * math.cos(theta))),
        ("roll_sphere", sph_roll, p0_sph, (5.0 / 7.0) * g * math.sin(theta)),
    ):
        s_meas = float(np.dot(w.body_pos[idx] - p0, slope_dir))
        s_exp = 0.5 * a_exp * (t_sim ** 2)
        rel_err = abs(s_meas - s_exp) / max(s_exp, 1e-6)
        rows.append(
            {
                "test": "ramp_friction",
                "param": name,
                "metric_1_name": "distance_m",
                "metric_1_val": round(s_meas, 4),
                "metric_2_name": "rel_err_vs_analytical",
                "metric_2_val": round(rel_err, 4),
                "reference": f"analytical={s_exp:.4f}m",
            }
        )
        print(f"  Ramp ({name}): dist={s_meas:.4f} m vs analytical={s_exp:.4f} m (rel_err={rel_err*100:.2f}%)")
    return rows


def bench_box_stack_penetration() -> List[Dict[str, object]]:
    """5-box vertical stack settling penetration across solver iterations."""
    rows: List[Dict[str, object]] = []
    for vel_steps, pos_steps in ((4, 1), (8, 2), (16, 4), (32, 8)):
        cfg = joltsim.SolverConfig()
        cfg.num_velocity_steps = vel_steps
        cfg.num_position_steps = pos_steps
        w = joltsim.World(cfg)
        w.add_ground_plane(z=0.0, friction=0.8)
        s = joltsim.ShapeDesc()
        s.type = joltsim.ShapeType.Box
        s.half_extents = [0.15, 0.15, 0.1]
        box_ids = []
        for i in range(5):
            bd = joltsim.BodyDesc()
            bd.mass = 1.0
            bd.pos = [0.0, 0.0, 0.1 + i * 0.205]
            bd.collision_shapes = [s]
            box_ids.append(w.add_body(bd))
        w.optimize_broadphase()

        for _ in range(180):
            w.step(1.0 / 60.0, substeps=4)
        # Ground box min Z vs expected 0.1
        pen_mm = max(0.0, (0.1 - float(w.body_pos[box_ids[0], 2])) * 1000.0)
        lat_drift_mm = float(np.max(np.linalg.norm(w.body_pos[box_ids, :2], axis=1))) * 1000.0
        rows.append(
            {
                "test": "stack_5boxes",
                "param": f"v{vel_steps}_p{pos_steps}",
                "metric_1_name": "ground_penetration_mm",
                "metric_1_val": round(pen_mm, 4),
                "metric_2_name": "max_lateral_drift_mm",
                "metric_2_val": round(lat_drift_mm, 4),
                "reference": "ideal_pen=0mm",
            }
        )
        print(f"  Stack (v={vel_steps}, p={pos_steps}): pen={pen_mm:.3f} mm, lateral_drift={lat_drift_mm:.3f} mm")
    return rows


def run_experiment(quick: bool = False, out_dir: Path = RESULTS_DIR) -> Dict[str, object]:
    meta = env_metadata()
    print(f"[03_contacts_and_energy] JoltSim {meta['joltsim_version']} vs MuJoCo {meta['mujoco_version']} & Analytical")
    dp_rows = bench_double_pendulum_energy(duration_s=3.0 if quick else 10.0, substeps_list=[1, 2, 4, 8])
    rest_rows = bench_restitution()
    ramp_rows = bench_ramp_friction_and_rolling()
    stack_rows = bench_box_stack_penetration()
    all_rows = dp_rows + rest_rows + ramp_rows + stack_rows

    csv_path = write_csv(
        out_dir / "03_contacts_and_energy.csv",
        ["test", "param", "metric_1_name", "metric_1_val", "metric_2_name", "metric_2_val", "reference"],
        all_rows,
    )
    pts = [(int(r["param"].split("=")[1]), float(r["metric_1_val"]), r["param"]) for r in dp_rows]
    svg_path = write_pareto_svg(
        out_dir / "03_double_pendulum_energy.svg",
        "Double Pendulum: Substeps vs. Max Mechanical Energy Drift",
        "Substeps per 60 Hz step",
        "Max Energy Drift |E(t) - E(0)| (J)",
        [{"name": "JoltSim", "color": "#FBBF24", "points": pts}],
    )
    return {"rows": all_rows, "csv": str(csv_path), "svg": str(svg_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Contact physics & analytical energy conservation suite")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    run_experiment(quick=args.quick, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
