from pathlib import Path
import numpy as np
import joltsim

PANDA_URDF = (
    Path(__file__).resolve().parents[2]
    / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
)


def test_load_and_control_panda():
    model = joltsim.load_urdf(
        PANDA_URDF,
        base_pos=(0.0, 0.0, 0.0),
        fixed_base=True,
        default_kp=300.0,
        default_kd=30.0,
    )
    assert len(model.actuated_joint_names) == 9  # 7 arm + 2 fingers

    w = joltsim.World()
    w.add_ground_plane(z=-0.01)
    w.add_articulation(model.desc)
    w.optimize_broadphase()

    assert w.nq == 9
    assert w.nv == 9
    assert w.nu == 9

    target = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)
    w.ctrl[:] = target

    max_sep_mm = 0.0
    for _ in range(240):
        w.step(1.0 / 60.0, substeps=4)
        max_sep_mm = max(max_sep_mm, float(np.max(w.joint_error)) * 1000.0)

    steady_sep_mm = float(np.max(w.joint_error)) * 1000.0
    rmse = float(np.sqrt(np.mean((w.qpos[:7] - target[:7]) ** 2)))

    assert steady_sep_mm < 2.0, f"Steady joint separation too high: {steady_sep_mm:.3f} mm"
    assert rmse < 0.15, f"Tracking RMSE too high: {rmse:.3f} rad"
