import math
import numpy as np
import pytest

import joltsim


def test_2link_pendulum_analytical_dynamics():
    """Verify Jacobian, Mass Matrix, and Gravity Compensation on a planar 2-link pendulum."""
    w = joltsim.World()
    w.set_gravity(0.0, 0.0, -9.81)

    l1_len = 1.0
    m1 = 2.0
    m2 = 1.5

    art = joltsim.ArticulationDesc()
    art.fixed_base = True
    art.disable_adjacent_collisions = True

    base = joltsim.BodyDesc()
    base.name = "base"
    base.is_static = True
    base.pos = [0.0, 0.0, 3.0]

    # Link 1: point mass at end of link 1 (x = l1_len)
    link1 = joltsim.BodyDesc()
    link1.name = "link1"
    link1.pos = [l1_len, 0.0, 3.0]
    link1.mass = m1
    link1.has_explicit_inertia = True
    link1.com_offset = [0.0, 0.0, 0.0]
    link1.inertia_3x3 = [1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4]

    # Link 2: point mass at end of link 2 (x = l1_len + l2_len)
    l2_len = 0.8
    link2 = joltsim.BodyDesc()
    link2.name = "link2"
    link2.pos = [l1_len + l2_len, 0.0, 3.0]
    link2.mass = m2
    link2.has_explicit_inertia = True
    link2.com_offset = [0.0, 0.0, 0.0]
    link2.inertia_3x3 = [1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4]

    art.links = [base, link1, link2]

    j1 = joltsim.JointDesc()
    j1.name = "j1"
    j1.type = joltsim.JointType.Revolute
    j1.parent_link_idx = 0
    j1.child_link_idx = 1
    j1.anchor_world = [0.0, 0.0, 3.0]
    j1.axis_world = [0.0, 1.0, 0.0]

    j2 = joltsim.JointDesc()
    j2.name = "j2"
    j2.type = joltsim.JointType.Revolute
    j2.parent_link_idx = 1
    j2.child_link_idx = 2
    j2.anchor_world = [l1_len, 0.0, 3.0]
    j2.axis_world = [0.0, 1.0, 0.0]

    art.joints = [j1, j2]
    w.add_articulation(art)

    # At horizontal q = [0, 0]:
    # J_lin for link 2 along [0,0] = [[0, 0], [0, 0], [-(l1+l2), -l2]] (axis +Y => d(x,z)/dtheta = (z, -x))
    J = w.calculate_jacobian(0, 2)
    assert J.shape == (6, 2)
    assert np.allclose(J[2], [-(l1_len + l2_len), -l2_len], atol=1e-3)
    assert np.allclose(J[4], [1.0, 1.0], atol=1e-4)

    # Analytical mass matrix at q = [0, 0]:
    # M11 = m1*l1^2 + m2*(l1+l2)^2, M12 = M21 = m2*l2*(l1+l2), M22 = m2*l2^2
    M = w.calculate_mass_matrix(0)
    M11_exp = m1 * l1_len**2 + m2 * (l1_len + l2_len) ** 2
    M12_exp = m2 * l2_len * (l1_len + l2_len)
    M22_exp = m2 * l2_len**2
    M_exp = np.array([[M11_exp, M12_exp], [M12_exp, M22_exp]], dtype=np.float32)
    assert np.allclose(M, M_exp, atol=2e-2)

    # Analytical gravity torque at q = [0, 0]: tau = -[m1*g*l1 + m2*g*(l1+l2), m2*g*l2]
    tau = np.array(w.calculate_inverse_dynamics(0, w.qpos, w.qvel, np.zeros(2, dtype=np.float32)))
    g = 9.81
    tau_exp = np.array([-(m1 * g * l1_len + m2 * g * (l1_len + l2_len)), -(m2 * g * l2_len)])
    assert np.allclose(tau, tau_exp, atol=5e-2)


def test_franka_panda_dynamics_vs_pybullet():
    """Cross-check JoltSim Jacobian and Mass Matrix on Franka Panda against PyBullet."""
    pb = pytest.importorskip("pybullet")
    pb_data = pytest.importorskip("pybullet_data")

    urdf_path = joltsim.get_asset_path("franka_panda/panda.urdf")
    pb_urdf_path = f"{pb_data.getDataPath()}/franka_panda/panda.urdf"
    w = joltsim.World()
    panda = joltsim.load_urdf(urdf_path, fixed_base=True, merge_fixed_links=False)
    w.add_articulation(panda.desc)

    cid = pb.connect(pb.DIRECT)
    try:
        pb.setGravity(0, 0, -9.81, physicsClientId=cid)
        robot_id = pb.loadURDF(pb_urdf_path, useFixedBase=True, physicsClientId=cid)

        num_joints = pb.getNumJoints(robot_id, physicsClientId=cid)
        pb_dof_indices = []
        for ji in range(num_joints):
            jinfo = pb.getJointInfo(robot_id, ji, physicsClientId=cid)
            if jinfo[2] != pb.JOINT_FIXED:
                pb_dof_indices.append(ji)
        assert len(pb_dof_indices) == w.nv

        q_test = [0.0] * w.nv
        zeros = [0.0] * w.nv
        for i, ji in enumerate(pb_dof_indices):
            pb.resetJointState(robot_id, ji, q_test[i], 0.0, physicsClientId=cid)

        # Compare Mass Matrix shape & prismatic finger inertia against PyBullet
        # (revolute links in panda.urdf use URDF default inertia=0.1 vs PyBullet's shape-estimated inertia)
        M_pb = np.array(pb.calculateMassMatrix(robot_id, q_test, physicsClientId=cid), dtype=np.float32)
        M_js = w.calculate_mass_matrix(0)
        assert M_js.shape == M_pb.shape
        assert np.allclose(M_js[7:, 7:], M_pb[7:, 7:], atol=1e-4)

        # Compare End-Effector Jacobian elementwise against PyBullet at panda_link7 COM
        ee_link_pb = pb_dof_indices[-3]  # panda_link7
        j_t, j_r = pb.calculateJacobian(
            robot_id,
            ee_link_pb,
            [0.0, 0.0, 0.0],
            q_test,
            zeros,
            zeros,
            physicsClientId=cid,
        )
        J_pb = np.vstack([np.array(j_t), np.array(j_r)])
        js_link7_idx = panda.link_names.index("panda_link7")
        J_js = w.calculate_jacobian(0, js_link7_idx)
        assert J_js.shape == J_pb.shape
        assert np.allclose(J_js, J_pb, atol=1e-3)
    finally:
        pb.disconnect(cid)


def test_collision_filtering_pair_and_group_mask():
    w = joltsim.World()
    w.add_ground_plane()

    def _sphere(name, z):
        b = joltsim.BodyDesc()
        b.name = name
        b.pos = [0.0, 0.0, z]
        s = joltsim.ShapeDesc()
        s.type = joltsim.ShapeType.Sphere
        s.radius = 0.2
        b.collision_shapes = [s]
        return w.add_body(b)

    s1 = _sphere("s1", 0.25)
    s2 = _sphere("s2", 0.70)
    # Disable collision between s1 and ground (body 0) -> s1 falls right through z=0
    w.set_collision_filter_pair(0, s1, False)
    # Disable collision between s2 and s1 via group/mask (s2 only collides with group 2, ground is 0xFFFFFFFF)
    w.set_collision_filter_group_mask(s2, group=2, mask=1)
    w.set_collision_filter_group_mask(s1, group=4, mask=4)
    w.optimize_broadphase()

    for _ in range(60):
        w.step(1.0 / 60.0, substeps=2)

    # s1 ignored ground -> fell below z=0; s2 collided with ground -> rests near z=0.2
    assert w.body_pos[s1, 2] < -0.5
    assert abs(float(w.body_pos[s2, 2]) - 0.2) < 0.05


def test_collision_filtering_ground_vs_articulation_link():
    """Verify set_collision_filter_pair works between standalone ground (group 0) and articulation links."""
    w = joltsim.World()
    ground_idx = w.add_ground_plane(z=0.0)

    art = joltsim.ArticulationDesc()
    art.fixed_base = False
    base = joltsim.BodyDesc()
    base.name = "floating_box"
    base.pos = [0.0, 0.0, 0.3]
    base.mass = 1.0
    s = joltsim.ShapeDesc()
    s.type = joltsim.ShapeType.Box
    s.half_extents = [0.1, 0.1, 0.1]
    base.collision_shapes = [s]
    art.links = [base]
    w.add_articulation(art)

    link_body_idx = 1
    w.set_collision_filter_pair(ground_idx, link_body_idx, False)
    w.optimize_broadphase()

    for _ in range(60):
        w.step(1.0 / 60.0, substeps=2)

    assert w.body_pos[link_body_idx, 2] < -0.5
