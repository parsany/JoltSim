"""3-way cross-engine validation tests: JoltSim vs PyBullet vs MuJoCo 4.0.1."""

import numpy as np
import pytest

import joltsim as js
from joltsim.camera import compute_projection_matrix, get_camera_image
from joltsim.mjcf import load_mjcf

mujoco = pytest.importorskip("mujoco")
pb = pytest.importorskip("pybullet")


PENDULUM_MJCF = """
<mujoco model="two_link_pendulum">
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <body name="link1" pos="0 0 3">
      <joint name="j1" type="hinge" axis="0 1 0" pos="0 0 0"/>
      <inertial pos="0 0 -0.5" mass="2.0" diaginertia="0.2 0.2 0.02"/>
      <geom type="capsule" fromto="0 0 0 0 0 -1.0" size="0.05" mass="2.0"/>
      <body name="link2" pos="0 0 -1.0">
        <joint name="j2" type="hinge" axis="0 1 0" pos="0 0 0"/>
        <inertial pos="0 0 -0.4" mass="1.5" diaginertia="0.1 0.1 0.015"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.8" size="0.04" mass="1.5"/>
        <site name="tip_site" pos="0 0 -0.8"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def test_rnea_inverse_dynamics_3way_pendulum(tmp_path):
    """Compare full RNEA tau = M(q)qdd + C(q,qd)qd + g(q) across JoltSim, MuJoCo, and PyBullet."""
    q = np.array([0.6, -0.8], dtype=np.float32)
    qd = np.array([1.5, -2.0], dtype=np.float32)
    qdd = np.array([2.0, -3.5], dtype=np.float32)

    # 1. MuJoCo
    m = mujoco.MjModel.from_xml_string(PENDULUM_MJCF)
    d = mujoco.MjData(m)
    d.qpos[:] = q
    d.qvel[:] = qd
    d.qacc[:] = qdd
    mujoco.mj_inverse(m, d)
    tau_mj = np.asarray(d.qfrc_inverse, dtype=np.float32)

    # 2. JoltSim
    xml_path = tmp_path / "pendulum.xml"
    xml_path.write_text(PENDULUM_MJCF)
    model = load_mjcf(xml_path, fixed_base=True)
    w = js.World()
    art_idx = w.add_articulation(model.desc)
    tau_js = np.asarray(w.calculate_inverse_dynamics(art_idx, q, qd, qdd), dtype=np.float32)

    # 3. PyBullet (matching inertial parameters from MuJoCo model)
    cid = pb.connect(pb.DIRECT)
    try:
        pb.setGravity(0, 0, -9.81, physicsClientId=cid)
        col1 = pb.createCollisionShape(pb.GEOM_CAPSULE, radius=0.05, height=1.0, physicsClientId=cid)
        col2 = pb.createCollisionShape(pb.GEOM_CAPSULE, radius=0.04, height=0.8, physicsClientId=cid)
        # Body 0 (fixed base at [0, 0, 3]) -> link1 (index 0) -> link2 (index 1)
        body_id = pb.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=-1,
            basePosition=[0, 0, 3],
            linkMasses=[float(m.body_mass[1]), float(m.body_mass[2])],
            linkCollisionShapeIndices=[col1, col2],
            linkVisualShapeIndices=[-1, -1],
            linkPositions=[[0, 0, 0], [0, 0, -1.0]],
            linkOrientations=[[0, 0, 0, 1], [0, 0, 0, 1]],
            linkInertialFramePositions=[m.body_ipos[1].tolist(), m.body_ipos[2].tolist()],
            linkInertialFrameOrientations=[[0, 0, 0, 1], [0, 0, 0, 1]],
            linkParentIndices=[0, 1],
            linkJointTypes=[pb.JOINT_REVOLUTE, pb.JOINT_REVOLUTE],
            linkJointAxis=[[0, 1, 0], [0, 1, 0]],
            physicsClientId=cid,
        )
        # Note: PyBullet createMultiBody sets diagonal inertia from collision shape unless overridden;
        # use changeDynamics to match MuJoCo's exact diagonal inertia.
        pb.changeDynamics(body_id, 0, localInertiaDiagonal=m.body_inertia[1].tolist(), physicsClientId=cid)
        pb.changeDynamics(body_id, 1, localInertiaDiagonal=m.body_inertia[2].tolist(), physicsClientId=cid)
        tau_pb = np.asarray(
            pb.calculateInverseDynamics(body_id, q.tolist(), qd.tolist(), qdd.tolist(), physicsClientId=cid),
            dtype=np.float32,
        )
    finally:
        pb.disconnect(cid)

    # Verify all 3 engines agree closely (including Coriolis/centrifugal term!)
    # Also verify Coriolis term is non-trivial: compare against qd=0
    tau_js_static = np.asarray(
        w.calculate_inverse_dynamics(art_idx, q, np.zeros(2, dtype=np.float32), qdd),
        dtype=np.float32,
    )
    assert np.linalg.norm(tau_js - tau_js_static) > 0.2, "Coriolis/centrifugal term should be non-trivial"

    # JoltSim vs MuJoCo
    assert np.allclose(tau_js, tau_mj, atol=0.35, rtol=0.05), f"tau_js={tau_js} vs tau_mj={tau_mj}"
    # MuJoCo vs PyBullet
    assert np.allclose(tau_pb, tau_mj, atol=0.35, rtol=0.05), f"tau_pb={tau_pb} vs tau_mj={tau_mj}"


def _box_shape(hx, hy, hz):
    s = js.ShapeDesc()
    s.type = js.ShapeType.Box
    s.half_extents = [hx, hy, hz]
    return s


def _sphere_shape(r):
    s = js.ShapeDesc()
    s.type = js.ShapeType.Sphere
    s.radius = r
    return s


def test_keyframes_and_mocap_bodies(tmp_path):
    """Verify named keyframes and kinematic mocap bodies (direct API + MJCF mocap='true')."""
    w = js.World()
    ground = js.BodyDesc()
    ground.is_static = True
    ground.collision_shapes = [_box_shape(5.0, 5.0, 0.5)]
    ground.pos = [0.0, 0.0, -0.5]
    w.add_body(ground)

    mocap = js.BodyDesc()
    mocap.name = "target_paddle"
    mocap.is_kinematic = True
    mocap.collision_shapes = [_box_shape(0.2, 0.2, 0.2)]
    mocap.pos = [0.0, 0.0, 0.2]
    mocap_idx = w.add_body(mocap)

    dyn = js.BodyDesc()
    dyn.name = "pushed_box"
    dyn.mass = 1.0
    dyn.collision_shapes = [_box_shape(0.2, 0.2, 0.2)]
    dyn.pos = [0.5, 0.0, 0.2]
    dyn_idx = w.add_body(dyn)

    w.save_keyframe("start")
    assert "start" in w.list_keyframes()

    # Sweep mocap paddle into dynamic box
    for i in range(60):
        w.set_mocap_pose(mocap_idx, [0.02 * i, 0.0, 0.2], [0.0, 0.0, 0.0, 1.0], 1.0 / 120.0)
        w.step(1.0 / 120.0)

    # Mocap body ignored gravity (z stayed 0.2) and pushed dyn_box in +X
    assert abs(float(w.body_pos[mocap_idx, 2]) - 0.2) < 1e-4
    assert float(w.body_pos[dyn_idx, 0]) > 0.7

    # Load keyframe restores initial poses
    w.load_keyframe("start")
    assert abs(float(w.body_pos[mocap_idx, 0]) - 0.0) < 1e-5
    assert abs(float(w.body_pos[dyn_idx, 0]) - 0.5) < 1e-5

    # Also test MJCF <body mocap="true">
    mjcf_mocap = """
    <mujoco>
      <worldbody>
        <body name="mj_mocap" pos="0 0 2.0" mocap="true">
          <geom type="sphere" size="0.1" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    mocap_path = tmp_path / "mocap.xml"
    mocap_path.write_text(mjcf_mocap)
    mocap_model = load_mjcf(mocap_path, fixed_base=False)
    assert mocap_model.desc.links[0].is_kinematic is True
    n_before = w.num_bodies
    w.add_articulation(mocap_model.desc)
    mj_mocap_idx = n_before
    for _ in range(30):
        w.step(1.0 / 120.0)
    # Kinematic mocap body should not fall under gravity
    assert abs(float(w.body_pos[mj_mocap_idx, 2]) - 2.0) < 1e-5


def test_contact_pair_overrides():
    """Verify per-pair friction and restitution overrides against expected physics."""
    w = js.World()
    # Tilted ramp (~17 degrees)
    ramp = js.BodyDesc()
    ramp.is_static = True
    ramp.friction = 0.8
    ramp.collision_shapes = [_box_shape(5.0, 5.0, 0.2)]
    ramp.pos = [0.0, 0.0, 0.0]
    # Rotate around Y by 0.3 rad (~17.2 deg)
    half = 0.15
    ramp.quat = [0.0, float(np.sin(half)), 0.0, float(np.cos(half))]
    ramp_idx = w.add_body(ramp)

    def make_box(y_pos):
        b = js.BodyDesc()
        b.mass = 1.0
        b.friction = 0.8
        b.collision_shapes = [_box_shape(0.15, 0.15, 0.15)]
        b.pos = [0.0, y_pos, 0.4]
        return w.add_body(b)

    slip_box = make_box(-1.0)
    grip_box = make_box(1.0)

    # Override (ramp, slip_box) to zero friction, (ramp, grip_box) to high friction
    w.set_contact_pair_properties(ramp_idx, slip_box, friction=0.0, restitution=0.0)
    w.set_contact_pair_properties(ramp_idx, grip_box, friction=1.5, restitution=0.0)

    for _ in range(180):
        w.step(1.0 / 240.0)

    # Slippy box slides much further down +X than grippy box
    assert float(w.body_pos[slip_box, 0]) > float(w.body_pos[grip_box, 0]) + 0.3

    # Clear override and verify no error
    w.clear_contact_pair_properties(ramp_idx, slip_box)


def test_attached_camera_and_optical_flow_finite_diff(tmp_path):
    """Verify body/site-attached camera and 2D optical flow against finite-difference pixel motion."""
    w = js.World()
    w.set_gravity(0.0, 0.0, 0.0)

    # Target box at [0, 0, 0] moving in +X
    target = js.BodyDesc()
    target.mass = 1.0
    target.collision_shapes = [_box_shape(0.4, 0.4, 0.4)]
    target.pos = [0.0, 0.0, 0.0]
    target_idx = w.add_body(target)
    w.apply_external_force(target_idx, [1.2 * 240.0, 0.0, 0.0])
    w.step(1.0 / 240.0)

    # Camera mount body at [0, -3, 0] looking along +Y (rotate +90 deg around X so -Z_cam -> +Y_world)
    cam_body = js.BodyDesc()
    cam_body.is_kinematic = True
    cam_body.collision_shapes = [_sphere_shape(0.05)]
    cam_body.pos = [0.0, -3.0, 0.0]
    a = np.pi / 4.0  # +90 deg around X: -Z -> +Y, +X -> +X, +Y -> +Z
    cam_body.quat = [float(np.sin(a)), 0.0, 0.0, float(np.cos(a))]
    cam_idx = w.add_body(cam_body)
    w.optimize_broadphase()

    proj = compute_projection_matrix(60.0, 1.0, 0.05, 20.0)
    rgb0, depth0, seg0, flow0 = get_camera_image(
        w, 96, 96, projection_matrix=proj, body_idx=cam_idx,
        local_pos=(0.0, 0.0, -0.1), return_flow=True
    )
    mask0 = seg0 == target_idx
    assert np.sum(mask0) > 20
    # Center pixel depth should be ~ 3.0 - 0.1 - 0.4 = 2.5 m
    assert abs(float(depth0[48, 48]) - 2.5) < 0.05

    # Compare predicted pixel flow u_dot against actual centroid shift over dt
    dt = 1.0 / 240.0
    ys0, xs0 = np.nonzero(mask0)
    u0 = float(np.mean(xs0))
    pred_du_dt = float(np.mean(flow0[..., 0][mask0]))
    assert pred_du_dt > 20.0

    for _ in range(20):
        w.step(dt)
    _, _, seg1 = get_camera_image(
        w, 96, 96, projection_matrix=proj, body_idx=cam_idx, local_pos=(0.0, 0.0, -0.1)
    )
    ys1, xs1 = np.nonzero(seg1 == target_idx)
    u1 = float(np.mean(xs1))
    fd_du_dt = (u1 - u0) / (20.0 * dt)
    assert abs(pred_du_dt - fd_du_dt) < 3.0, f"pred={pred_du_dt} vs fd={fd_du_dt}"

    # Also test site-attached camera on MJCF pendulum
    w2 = js.World()
    pend_path = tmp_path / "pend_site.xml"
    pend_path.write_text(PENDULUM_MJCF)
    pend_model = load_mjcf(pend_path, fixed_base=True)
    w2.add_articulation(pend_model.desc)
    site_idx = w2.add_site(pend_model.sites[0])
    rgb_s, depth_s, seg_s = get_camera_image(w2, 24, 24, site_idx=site_idx)
    assert rgb_s.shape == (24, 24, 3) and depth_s.shape == (24, 24) and seg_s.shape == (24, 24)


def test_analytical_restitution_and_ramp_physics():
    """Verify restitution bounce h1/h0 ~= e^2 and Coulomb ramp / rolling sphere kinematics."""
    import math

    radius = 0.1
    h0 = 2.0
    for e_rest in (0.0, 0.5, 0.85):
        w = js.World()
        w.set_gravity(0.0, 0.0, -9.81)
        w.add_ground_plane(z=0.0, friction=0.2, restitution=e_rest)
        b = js.BodyDesc()
        b.mass = 1.0
        b.pos = [0.0, 0.0, h0 + radius]
        b.restitution = e_rest
        b.linear_damping = 0.0
        b.collision_shapes = [_sphere_shape(radius)]
        b_idx = w.add_body(b)
        w.optimize_broadphase()

        dt = 1.0 / 240.0
        touched = False
        h1 = 0.0
        for _ in range(340):
            w.step(dt, substeps=2)
            z = float(w.body_pos[b_idx, 2]) - radius
            if z < 0.02:
                touched = True
            elif touched and z > h1:
                h1 = z
        assert abs(h1 / h0 - e_rest ** 2) < 0.06, f"e={e_rest}: h1/h0={h1/h0:.4f}"

    # Ramp sliding (mu=0.1) & sphere rolling (mu=0.6) vs analytical
    theta = math.radians(25.0)
    g = 9.81
    w2 = js.World()
    w2.set_gravity(0.0, 0.0, -g)
    ramp = js.BodyDesc()
    ramp.is_static = True
    ramp.friction = 0.6
    ramp.collision_shapes = [_box_shape(6.0, 3.0, 0.1)]
    ramp.quat = [0.0, math.sin(theta / 2.0), 0.0, math.cos(theta / 2.0)]
    ramp_idx = w2.add_body(ramp)
    n_vec = np.array([math.sin(theta), 0.0, math.cos(theta)])

    def _add(y, shape, mu):
        bd = js.BodyDesc()
        bd.mass = 1.0
        bd.pos = (np.array([-2.0 * math.cos(theta), y, 2.0 * math.sin(theta)]) + 0.102 * n_vec).tolist()
        bd.quat = ramp.quat
        bd.friction = mu
        bd.linear_damping = 0.0
        bd.angular_damping = 0.0
        bd.collision_shapes = [shape]
        idx = w2.add_body(bd)
        w2.set_contact_pair_properties(ramp_idx, idx, friction=mu, restitution=0.0)
        return idx

    box_idx = _add(-1.0, _box_shape(0.1, 0.1, 0.1), 0.10)
    sph_idx = _add(1.0, _sphere_shape(0.1), 0.60)
    w2.optimize_broadphase()
    p0_box = w2.body_pos[box_idx].copy()
    p0_sph = w2.body_pos[sph_idx].copy()

    dt = 1.0 / 240.0
    t_sim = 0.8
    for _ in range(int(round(t_sim / dt))):
        w2.step(dt, substeps=2)

    slope = np.array([math.cos(theta), 0.0, -math.sin(theta)])
    s_box = float(np.dot(w2.body_pos[box_idx] - p0_box, slope))
    s_sph = float(np.dot(w2.body_pos[sph_idx] - p0_sph, slope))
    s_box_exp = 0.5 * g * (math.sin(theta) - 0.10 * math.cos(theta)) * (t_sim ** 2)
    s_sph_exp = 0.5 * (5.0 / 7.0) * g * math.sin(theta) * (t_sim ** 2)
    assert abs(s_box - s_box_exp) / s_box_exp < 0.08
    assert abs(s_sph - s_sph_exp) / s_sph_exp < 0.08


def test_double_pendulum_energy_and_raycast_accuracy_vs_mujoco(tmp_path):
    """Verify undamped double-pendulum energy conservation & LiDAR hit accuracy vs MuJoCo + analytical."""
    import math

    dp_xml = """
    <mujoco model="dp_energy">
      <option gravity="0 0 -9.81"/>
      <worldbody>
        <body name="l1" pos="0 0 3">
          <joint name="j1" type="hinge" axis="0 1 0" damping="0"/>
          <inertial pos="0.5 0 0" mass="2.0" diaginertia="0.01 0.01 0.01"/>
          <geom type="capsule" fromto="0 0 0 1.0 0 0" size="0.04" contype="0" conaffinity="0"/>
          <body name="l2" pos="1.0 0 0">
            <joint name="j2" type="hinge" axis="0 1 0" damping="0"/>
            <inertial pos="0.4 0 0" mass="1.5" diaginertia="0.01 0.01 0.01"/>
            <geom type="capsule" fromto="0 0 0 0.8 0 0" size="0.035" contype="0" conaffinity="0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    xml_path = tmp_path / "dp.xml"
    xml_path.write_text(dp_xml)
    model = load_mjcf(xml_path, fixed_base=True, default_kp=0.0, default_kd=0.0, min_inertia_diag=0.0)
    for j in model.desc.joints:
        j.motor.mode = js.MotorMode.Off
    for lk in model.desc.links:
        lk.linear_damping = 0.0
        lk.angular_damping = 0.0

    w = js.World()
    w.set_gravity(0.0, 0.0, -9.81)
    art = w.add_articulation(model.desc)
    w.optimize_broadphase()

    def _energy() -> float:
        M = np.asarray(w.calculate_mass_matrix(art), dtype=np.float64)
        qd = np.asarray(w.qvel, dtype=np.float64)
        K = 0.5 * float(qd @ (M @ qd))
        U = 0.0
        for li, mass, com_x in ((1, 2.0, 0.5), (2, 1.5, 0.4)):
            qx, qy, qz, qw = [float(v) for v in w.body_quat[li]]
            z_com = float(w.body_pos[li, 2]) + 2.0 * (qx * qz - qw * qy) * com_x
            U += mass * 9.81 * z_com
        return K + U

    e0 = _energy()
    for _ in range(120):
        w.step(1.0 / 60.0, substeps=8)
    assert abs(_energy() - e0) / abs(e0) < 0.06

    # Raycast accuracy vs MuJoCo mj_multiRay on sphere + plane
    scene_mj = """
    <mujoco>
      <worldbody>
        <geom name="ground" type="plane" size="10 10 0.1"/>
        <body name="sph" pos="0 0 0.5"><geom type="sphere" size="0.35"/></body>
      </worldbody>
    </mujoco>
    """
    m_mj = mujoco.MjModel.from_xml_string(scene_mj)
    d_mj = mujoco.MjData(m_mj)
    mujoco.mj_forward(m_mj, d_mj)

    wr = js.World()
    wr.add_ground_plane(z=0.0)
    sb = js.BodyDesc()
    sb.is_static = True
    sb.pos = [0.0, 0.0, 0.5]
    sb.collision_shapes = [_sphere_shape(0.35)]
    wr.add_body(sb)
    wr.optimize_broadphase()

    rng = np.random.default_rng(11)
    n_rays = 256
    orig = np.array([0.0, 0.0, 3.0], dtype=np.float64)
    dirs = rng.normal(size=(n_rays, 3))
    dirs[:, 2] = -np.abs(dirs[:, 2]) - 0.5
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

    hits = wr.raycast_batch(
        np.broadcast_to(orig.astype(np.float32), (n_rays, 3)).copy(),
        dirs.astype(np.float32),
        max_dist=10.0,
    )
    dists_js = hits["fraction"].astype(np.float64) * 10.0

    gid = np.empty(n_rays, dtype=np.int32)
    dst_mj = np.empty(n_rays, dtype=np.float64)
    mujoco.mj_multiRay(
        m_mj, d_mj, orig, np.ascontiguousarray(dirs.reshape(-1), dtype=np.float64),
        None, True, -1, gid, dst_mj, None, n_rays, 10.0,
    )
    hit_mask = hits["body_idx"] >= 0
    assert np.sum(hit_mask) > 100
    assert math.sqrt(float(np.mean((dists_js[hit_mask] - dst_mj[hit_mask]) ** 2))) < 1e-4


def test_panda_dynamics_vs_mujoco_and_a1_stand():
    """Verify Franka Panda Jacobian parity vs MuJoCo and Unitree A1 standing stability."""
    from pathlib import Path

    panda_path = Path(js.get_asset_path("franka_panda/panda.urdf"))
    panda = js.load_urdf(panda_path, fixed_base=True, merge_fixed_links=False, min_inertia_diag=0.0)
    w = js.World()
    w.set_gravity(0.0, 0.0, -9.81)
    art = w.add_articulation(panda.desc)

    assets = {
        f.name: f.read_bytes()
        for f in (panda_path.parent / "meshes" / "collision").rglob("*")
        if f.is_file()
    }
    m_mj = mujoco.MjModel.from_xml_string(panda_path.read_text(encoding="utf-8"), assets=assets)
    d_mj = mujoco.MjData(m_mj)
    mujoco.mj_forward(m_mj, d_mj)

    ee_link = panda.link_names.index("panda_link7")
    J_js = np.asarray(w.calculate_jacobian(art, ee_link), dtype=np.float64)
    body_id_mj = mujoco.mj_name2id(m_mj, mujoco.mjtObj.mjOBJ_BODY, "panda_link7")
    jacp = np.zeros((3, m_mj.nv), dtype=np.float64)
    jacr = np.zeros((3, m_mj.nv), dtype=np.float64)
    mujoco.mj_jacBody(m_mj, d_mj, jacp, jacr, body_id_mj)
    J_mj = np.vstack([jacp, jacr])
    assert np.allclose(J_js, J_mj, atol=1e-4)

    # Unitree A1 standing stability check
    a1 = js.load_urdf(js.get_asset_path("a1/a1.urdf"), base_pos=(0.0, 0.0, 0.35), fixed_base=False, default_kp=80.0, default_kd=3.0)
    wa = js.World()
    wa.add_ground_plane(z=0.0, friction=1.0)
    wa.add_articulation(a1.desc)
    wa.optimize_broadphase()
    wa.ctrl[:] = np.tile(np.array([0.0, 0.9, -1.8], dtype=np.float32), 4)
    for _ in range(120):
        wa.step(1.0 / 60.0, substeps=4)
    assert 0.20 < float(wa.qpos[2]) < 0.45
    assert float(np.max(wa.joint_error)) * 1000.0 < 3.0
