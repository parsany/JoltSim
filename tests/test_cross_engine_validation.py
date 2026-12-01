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
