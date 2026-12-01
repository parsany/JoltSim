from pathlib import Path
import numpy as np
import joltsim

A1_URDF = (
    Path(__file__).resolve().parents[2]
    / "bullet3/examples/pybullet/gym/pybullet_data/a1/a1.urdf"
)


def test_load_and_stand_a1():
    model = joltsim.load_urdf(
        A1_URDF,
        base_pos=(0.0, 0.0, 0.35),
        fixed_base=False,
        default_kp=80.0,
        default_kd=3.0,
    )
    assert len(model.actuated_joint_names) == 12  # 4 legs * (hip, thigh, calf)

    w = joltsim.World()
    w.add_ground_plane(z=0.0, friction=1.0)
    w.add_articulation(model.desc)
    w.optimize_broadphase()

    assert w.nq == 7 + 12
    assert w.nv == 6 + 12
    assert w.nu == 12

    # Nominal standing pose: [hip, upper, lower] * 4
    stand = np.tile(np.array([0.0, 0.9, -1.8], dtype=np.float32), 4)
    w.ctrl[:] = stand

    for _ in range(300):  # 5 seconds at 60Hz (240Hz physics)
        w.step(1.0 / 60.0, substeps=4)

    trunk_z = float(w.qpos[2])
    steady_sep_mm = float(np.max(w.joint_error)) * 1000.0

    assert 0.18 < trunk_z < 0.45, f"A1 collapsed or launched: trunk_z={trunk_z:.3f}"
    assert steady_sep_mm < 2.0, f"A1 joint separation too high: {steady_sep_mm:.3f} mm"
