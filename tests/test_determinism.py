from pathlib import Path
import numpy as np
import joltsim

PANDA_URDF = (
    Path(__file__).resolve().parents[2]
    / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
)


def test_vecworld_determinism_and_reset():
    model = joltsim.load_urdf(PANDA_URDF, fixed_base=True, default_kp=250.0, default_kd=25.0)

    def run_rollout():
        vw = joltsim.VecWorld(num_envs=16, num_threads=4)
        vw.add_ground_plane(z=-0.01)
        vw.add_articulation(model.desc)
        vw.optimize_broadphase()

        rng = np.random.default_rng(42)
        actions = rng.uniform(-0.8, 0.8, size=(100, 16, vw.nu)).astype(np.float32)
        for t in range(100):
            vw.ctrl[:] = actions[t]
            vw.step(1.0 / 60.0, substeps=2)

        qpos_final = vw.qpos.copy()
        qvel_final = vw.qvel.copy()
        bpos_final = vw.body_pos.copy()

        vw.reset_all()
        for t in range(100):
            vw.ctrl[:] = actions[t]
            vw.step(1.0 / 60.0, substeps=2)

        assert np.array_equal(vw.qpos, qpos_final)
        assert np.array_equal(vw.qvel, qvel_final)
        assert np.array_equal(vw.body_pos, bpos_final)
        return qpos_final, qvel_final

    q1, v1 = run_rollout()
    q2, v2 = run_rollout()
    assert np.array_equal(q1, q2)
    assert np.array_equal(v1, v2)
