from pathlib import Path
import numpy as np
import joltsim

PANDA_URDF = (
    Path(__file__).resolve().parents[2]
    / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
)


def test_world_and_vec_contacts():
    w = joltsim.World()
    w.add_ground_plane(z=0.0, friction=0.8)
    box = joltsim.BodyDesc()
    box.name = "crate"
    box.pos = [0.0, 0.0, 0.35]
    box.mass = 2.0
    s = joltsim.ShapeDesc()
    s.type = joltsim.ShapeType.Box
    s.half_extents = [0.1, 0.1, 0.1]
    box.collision_shapes = [s]
    w.add_body(box)

    for _ in range(60):
        w.step(1.0 / 60.0, 2)

    contacts = w.contacts
    assert len(contacts) >= 1
    assert contacts.dtype == joltsim.CONTACT_DTYPE
    assert np.any((contacts["body1"] == 0) & (contacts["body2"] == 1))
    assert np.any(contacts["nz"] > 0.9)

    w.reset()
    assert w.contact_count == 0
    assert len(w.contacts) == 0

    vw = joltsim.VecWorld(num_envs=4, num_threads=2)
    vw.add_ground_plane(z=0.0)
    vw.add_body(box)
    for _ in range(60):
        vw.step(1.0 / 60.0, 2)
    assert vw.total_contact_count >= 4
    assert np.all(vw.contact_counts >= 1)
    assert len(vw.contacts) == vw.total_contact_count


def test_raycast_batch_world_and_vec():
    w = joltsim.World()
    w.add_ground_plane(z=0.0)
    box = joltsim.BodyDesc()
    box.name = "target"
    box.is_static = True
    box.pos = [1.0, 0.0, 0.5]
    s = joltsim.ShapeDesc()
    s.type = joltsim.ShapeType.Box
    s.half_extents = [0.25, 0.25, 0.25]
    box.collision_shapes = [s]
    w.add_body(box)
    w.optimize_broadphase()

    starts = np.array([
        [0.0, 0.0, 2.0],
        [1.0, 0.0, 2.0],
        [5.0, 5.0, 2.0],
    ], dtype=np.float32)
    dirs = np.array([
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0],  # upward miss
    ], dtype=np.float32)

    hits = w.raycast_batch(starts, dirs, max_dist=5.0)
    assert hits.dtype == joltsim.RAY_HIT_DTYPE
    assert hits.shape == (3,)
    assert hits["body_idx"][0] == 0 and abs(hits["pz"][0] - 0.0) < 1e-3
    assert hits["body_idx"][1] == 1 and abs(hits["pz"][1] - 0.75) < 1e-3
    assert hits["nz"][1] > 0.99
    assert hits["body_idx"][2] == -1

    vw = joltsim.VecWorld(num_envs=4, num_threads=2)
    vw.add_ground_plane(z=0.0)
    vw.add_body(box)
    vw.optimize_broadphase()

    vhits = vw.raycast_batch(starts, dirs, max_dist=5.0)
    assert vhits.shape == (4, 3)
    assert np.all(vhits["body_idx"][:, 0] == 0)
    assert np.all(vhits["body_idx"][:, 1] == 1)
    assert np.all(vhits["body_idx"][:, 2] == -1)


def test_save_and_load_state():
    model = joltsim.load_urdf(PANDA_URDF, fixed_base=True, default_kp=250.0, default_kd=25.0)
    w = joltsim.World()
    w.add_ground_plane(z=-0.01)
    w.add_articulation(model.desc)
    w.optimize_broadphase()

    w.ctrl[:] = np.array([0.3, -0.5, 0.2, -1.5, 0.1, 1.2, 0.5, 0.02, 0.02], dtype=np.float32)
    for _ in range(30):
        w.step(1.0 / 60.0, 2)

    snap = w.save_state()

    w.ctrl[:] = np.array([-0.4, -0.2, 0.5, -1.0, -0.3, 1.8, -0.2, 0.01, 0.01], dtype=np.float32)
    for _ in range(40):
        w.step(1.0 / 60.0, 2)
    q_after = w.qpos.copy()
    v_after = w.qvel.copy()

    w.load_state(snap)
    w.ctrl[:] = np.array([-0.4, -0.2, 0.5, -1.0, -0.3, 1.8, -0.2, 0.01, 0.01], dtype=np.float32)
    for _ in range(40):
        w.step(1.0 / 60.0, 2)

    assert np.array_equal(w.qpos, q_after)
    assert np.array_equal(w.qvel, v_after)


def test_dls_ik_panda():
    model = joltsim.load_urdf(PANDA_URDF, fixed_base=True, default_kp=300.0, default_kd=30.0)
    w = joltsim.World()
    w.set_gravity(0.0, 0.0, 0.0)
    w.add_ground_plane(z=-0.01)
    w.add_articulation(model.desc)
    w.optimize_broadphase()

    ee_link_idx = len(model.link_names) - 3  # panda_hand
    ee_body_idx = 1 + ee_link_idx
    goal = [0.45, 0.20, 0.45]

    q_init = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)
    q_sol = np.array(
        w.calculate_ik(0, ee_link_idx, goal, q_init=q_init, max_iters=100, tol=1e-4, damping=0.05),
        dtype=np.float32,
    )
    w.ctrl[:] = q_sol
    for _ in range(180):
        w.step(1.0 / 60.0, 4)

    ee_actual = w.body_pos[ee_body_idx]
    err_mm = float(np.linalg.norm(ee_actual - np.array(goal, dtype=np.float32))) * 1000.0
    assert err_mm < 1.0, f"IK reach error too high: {err_mm:.2f} mm"
