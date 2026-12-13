"""Regression tests for Round 2 production-readiness audit fixes."""

from __future__ import annotations

import socket
from pathlib import Path

import numpy as np
import pytest

import joltsim


def _box_body(name: str, pos: list[float], half: list[float], mass: float = 1.0, *, is_static: bool = False):
    b = joltsim.BodyDesc()
    b.name = name
    b.pos = pos
    b.mass = mass
    b.is_static = is_static
    s = joltsim.ShapeDesc()
    s.type = joltsim.ShapeType.Box
    s.half_extents = half
    b.collision_shapes = [s]
    return b


def test_r2_p0_1_mesh_oob_and_nonstatic_rejected():
    w = joltsim.World()
    b = joltsim.BodyDesc()
    b.name = "bad_mesh"
    b.is_static = True
    s = joltsim.ShapeDesc()
    s.type = joltsim.ShapeType.Mesh
    s.vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    s.indices = [0, 1, 99]
    b.collision_shapes = [s]
    with pytest.raises((RuntimeError, ValueError)):
        w.add_body(b)

    b_dyn = joltsim.BodyDesc()
    b_dyn.name = "dyn_mesh"
    b_dyn.is_static = False
    b_dyn.is_kinematic = False
    b_dyn.mass = 1.0
    s_ok = joltsim.ShapeDesc()
    s_ok.type = joltsim.ShapeType.Mesh
    s_ok.vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    s_ok.indices = [0, 1, 2]
    b_dyn.collision_shapes = [s_ok]
    with pytest.raises((RuntimeError, ValueError)):
        w.add_body(b_dyn)

    b_dyn.is_static = True
    b_dyn.mass = 0.0
    assert w.add_body(b_dyn) >= 0


def test_r2_p0_2_self_link_and_cycle_articulation_rejected():
    w = joltsim.World()
    art = joltsim.ArticulationDesc()
    art.fixed_base = True
    art.links = [_box_body("l0", [0.0, 0.0, 1.0], [0.1, 0.1, 0.1])]
    j = joltsim.JointDesc()
    j.name = "j_self"
    j.type = joltsim.JointType.Revolute
    j.parent_link_idx = 0
    j.child_link_idx = 0
    j.anchor_world = [0.0, 0.0, 1.0]
    j.axis_world = [0.0, 1.0, 0.0]
    art.joints = [j]
    with pytest.raises((RuntimeError, ValueError)):
        w.add_articulation(art)

    # Directed cycle across 2 links: 0 -> 1 -> 0
    art2 = joltsim.ArticulationDesc()
    art2.fixed_base = True
    art2.links = [
        _box_body("l0", [0.0, 0.0, 1.0], [0.1, 0.1, 0.1]),
        _box_body("l1", [0.0, 0.0, 1.3], [0.1, 0.1, 0.1]),
    ]
    j01 = joltsim.JointDesc()
    j01.name = "j01"
    j01.type = joltsim.JointType.Revolute
    j01.parent_link_idx = 0
    j01.child_link_idx = 1
    j01.anchor_world = [0.0, 0.0, 1.15]
    j01.axis_world = [0.0, 1.0, 0.0]
    j10 = joltsim.JointDesc()
    j10.name = "j10"
    j10.type = joltsim.JointType.Revolute
    j10.parent_link_idx = 1
    j10.child_link_idx = 0
    j10.anchor_world = [0.0, 0.0, 1.15]
    j10.axis_world = [0.0, 1.0, 0.0]
    art2.joints = [j01, j10]
    a2 = w.add_articulation(art2)
    with pytest.raises((RuntimeError, ValueError)):
        w.calculate_ik(a2, 1, [0.1, 0.0, 1.3])
    with pytest.raises((RuntimeError, ValueError)):
        w.calculate_jacobian(a2, 1)
    with pytest.raises((RuntimeError, ValueError)):
        w.calculate_inverse_dynamics(
            a2,
            np.zeros(w.articulation_nq(a2), dtype=np.float32),
            np.zeros(w.articulation_nv(a2), dtype=np.float32),
            np.zeros(w.articulation_nv(a2), dtype=np.float32),
        )


def test_r2_p1_1_retained_views_survive_realloc():
    w = joltsim.World()
    w.add_ground_plane()
    w.add_body(_box_body("b0", [0.0, 0.0, 0.5], [0.1, 0.1, 0.1]))
    pos_view = w.body_pos.copy()
    held_pos = w.body_pos
    held_contacts = w.contacts

    # Trigger vector/buffer growth via multiple bodies + steps
    for i in range(1, 10):
        w.add_body(_box_body(f"b{i}", [float(i), 0.0, 0.2], [0.1, 0.1, 0.1]))
    w.step(1.0 / 60.0, substeps=2)
    assert np.isfinite(held_pos).all()
    assert held_pos.shape == pos_view.shape
    _ = len(held_contacts)

    vw = joltsim.VecWorld(num_envs=2, num_threads=2)
    vw.add_ground_plane()
    vw.add_body(_box_body("vb0", [0.0, 0.0, 0.5], [0.1, 0.1, 0.1]))
    v_held_pos = vw.body_pos
    v_held_contacts = vw.contacts
    for i in range(1, 6):
        vw.add_body(_box_body(f"vb{i}", [float(i), 0.0, 0.2], [0.1, 0.1, 0.1]))
    vw.step(1.0 / 60.0, substeps=2)
    assert np.isfinite(v_held_pos).all()
    _ = len(v_held_contacts)


def test_r2_p1_2_breakable_constraint_reset_restores_cleanly():
    w = joltsim.World()
    w.add_ground_plane()
    b1 = w.add_body(_box_body("anchor", [0.0, 0.0, 1.0], [0.1, 0.1, 0.1], is_static=True))
    b2 = w.add_body(_box_body("hanging", [0.0, 0.0, 0.7], [0.1, 0.1, 0.1], mass=1.0))

    c = joltsim.RuntimeConstraintDesc()
    c.type = joltsim.RuntimeConstraintType.Fixed
    c.body1 = b1
    c.body2 = b2
    c.pivot1 = [0.0, 0.0, -0.15]
    c.pivot2 = [0.0, 0.0, 0.15]
    c.max_force = 1.0
    w.add_constraint(c)

    # Pull hard enough to break the constraint
    for _ in range(10):
        w.apply_external_force(b2, [500.0, 0.0, 0.0])
        w.step(1.0 / 60.0, substeps=2)

    w.reset()
    pos_after_reset = np.array(w.body_pos[b2], copy=True)
    assert np.allclose(pos_after_reset, [0.0, 0.0, 0.7], atol=1e-4)
    w.step(1.0 / 60.0, substeps=2)
    assert np.isfinite(w.body_pos).all()


def test_r2_p1_3_viewer_server_bind_error_and_ik_floating_base():
    pytest.importorskip("websockets")
    from joltsim.viewer.server import ViewerServer

    # Occupy an ephemeral port to verify immediate bind error propagation
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    used_port = sock.getsockname()[1]
    try:
        w = joltsim.World()
        w.add_ground_plane()
        srv = ViewerServer(w, host="127.0.0.1", port=used_port)
        with pytest.raises(OSError):
            srv.start(block=False)
    finally:
        sock.close()

    # Origin port check when active port > 0
    w2 = joltsim.World()
    w2.add_ground_plane()
    art = joltsim.ArticulationDesc()
    art.fixed_base = False
    art.links = [
        _box_body("base", [0.0, 0.0, 0.5], [0.1, 0.1, 0.1]),
        _box_body("arm", [0.0, 0.0, 0.8], [0.05, 0.05, 0.15]),
    ]
    j = joltsim.JointDesc()
    j.name = "arm_j"
    j.type = joltsim.JointType.Revolute
    j.parent_link_idx = 0
    j.child_link_idx = 1
    j.anchor_world = [0.0, 0.0, 0.65]
    j.axis_world = [0.0, 1.0, 0.0]
    j.motor.mode = joltsim.MotorMode.Position
    j.motor.kp = 100.0
    j.motor.kd = 10.0
    j.motor.max_effort = 100.0
    art.joints = [j]
    w2.add_articulation(art)

    srv2 = ViewerServer(w2, host="127.0.0.1", port=8765)
    assert srv2._is_allowed_origin("http://127.0.0.1:8765")
    assert not srv2._is_allowed_origin("http://127.0.0.1:9999")

    # solve_ik on floating base must write q_sol[7] into ctrl[0], NOT q_sol[0]
    srv2._handle_command('{"cmd": "solve_ik", "art_idx": 0, "link_idx": 1, "pos": [0.2, 0.0, 0.8]}')
    q_expected = np.asarray(w2.calculate_ik(0, 1, [0.2, 0.0, 0.8], None), dtype=np.float32)
    assert len(q_expected) == 8
    assert float(w2.ctrl[0]) == pytest.approx(float(q_expected[7]), abs=1e-5)

    # set_view_mode clamps out-of-range env_idx
    srv2._handle_command('{"cmd": "set_view_mode", "mode": "grid", "env_idx": 99}')
    assert srv2.selected_env == 0


def test_r2_p1_4_site_body_idx_and_optical_flow():
    from joltsim import camera

    w = joltsim.World()
    w.add_ground_plane()
    b_idx = w.add_body(_box_body("mover", [0.0, 0.0, 0.5], [0.1, 0.1, 0.1]))
    s = joltsim.SiteDesc()
    s.name = "cam_site"
    s.body_idx = b_idx
    s.local_pos = [0.0, 0.0, 0.1]
    s_idx = w.add_site(s)
    assert w.site_body_idx(s_idx) == b_idx
    with pytest.raises((IndexError, RuntimeError, ValueError)):
        w.site_body_idx(999)

    w.step(1.0 / 60.0)
    proj = camera.compute_projection_matrix(60.0, 1.0, 0.05, 20.0)
    rgb, depth, seg, flow = camera.get_camera_image(
        w, width=16, height=16, site_idx=s_idx, projection_matrix=proj, return_flow=True
    )
    assert rgb.shape == (16, 16, 3)
    assert flow.shape == (16, 16, 2)
    assert np.isfinite(depth).all()
    assert seg.shape == (16, 16)


def test_r2_p1_5_nan_inf_and_inverted_limits_guards():
    w = joltsim.World()
    b_stat = w.add_body(_box_body("stat", [0.0, 0.0, 0.5], [0.1, 0.1, 0.1], is_static=True))
    b_dyn = w.add_body(_box_body("dyn", [1.0, 0.0, 0.5], [0.1, 0.1, 0.1], mass=1.0))

    with pytest.raises((ValueError, RuntimeError)):
        w.apply_external_force(b_dyn, [float("nan"), 0.0, 0.0])
    with pytest.raises((ValueError, RuntimeError)):
        w.apply_external_torque(b_dyn, [0.0, float("inf"), 0.0])
    with pytest.raises((ValueError, RuntimeError)):
        w.set_body_pose(b_dyn, [float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    with pytest.raises((ValueError, RuntimeError)):
        w.set_mocap_pose(b_stat, [0.0, 0.0, 0.5], [0.0, 0.0, 0.0, 1.0], dt=0.0)

    art = joltsim.ArticulationDesc()
    art.fixed_base = True
    art.links = [
        _box_body("l0", [0.0, 0.0, 1.0], [0.1, 0.1, 0.1]),
        _box_body("l1", [0.0, 0.0, 1.3], [0.1, 0.1, 0.1]),
    ]
    j = joltsim.JointDesc()
    j.name = "j_bad"
    j.type = joltsim.JointType.Revolute
    j.parent_link_idx = 0
    j.child_link_idx = 1
    j.anchor_world = [0.0, 0.0, 1.15]
    j.axis_world = [0.0, 1.0, 0.0]
    j.lower_limit = 1.0
    j.upper_limit = -1.0
    art.joints = [j]
    with pytest.raises((ValueError, RuntimeError)):
        w.add_articulation(art)


def test_r2_p1_6_soft_body_tag_vs_ground_zero():
    w = joltsim.World()
    w.add_ground_plane(z=0.0)
    sb = joltsim.SoftBodyDesc()
    sb.name = "patch"
    sb.pos = [0.0, 0.0, 1.0]
    sb.vertices = [
        -1.0, -1.0, 0.0,
        1.0, -1.0, 0.0,
        1.0, 1.0, 0.0,
        -1.0, 1.0, 0.0,
    ]
    sb.faces = [0, 1, 2, 0, 2, 3]
    sb.inv_masses = [0.0, 0.0, 0.0, 0.0]
    sb_idx = w.add_soft_body(sb)
    w.optimize_broadphase()

    starts = np.array([[0.0, 0.0, 2.0], [5.0, 5.0, 2.0]], dtype=np.float32)
    dirs = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=np.float32)
    hits = w.raycast_batch(starts, dirs, max_dist=5.0)
    assert int(hits["body_idx"][0]) == -2 - sb_idx
    assert int(hits["body_idx"][1]) == 0


def test_r2_p2_2_spherical_rnea_and_floating_base_jacobian_mass():
    w = joltsim.World()
    art = joltsim.ArticulationDesc()
    art.fixed_base = False
    art.links = [
        _box_body("base", [0.0, 0.0, 1.0], [0.1, 0.1, 0.1], mass=2.0),
        _box_body("ball_child", [0.2, 0.0, 1.0], [0.08, 0.08, 0.08], mass=1.0),
    ]
    j = joltsim.JointDesc()
    j.name = "sph"
    j.type = joltsim.JointType.Spherical
    j.parent_link_idx = 0
    j.child_link_idx = 1
    j.anchor_world = [0.1, 0.0, 1.0]
    j.axis_world = [0.0, 1.0, 0.0]
    art.joints = [j]
    a_idx = w.add_articulation(art)

    J = np.asarray(w.calculate_jacobian(a_idx, 1), dtype=np.float64)
    M = np.asarray(w.calculate_mass_matrix(a_idx), dtype=np.float64)
    assert J.shape == (6, w.nv)
    assert M.shape == (w.nv, w.nv)
    assert np.linalg.norm(J[:, :6]) > 1.0
    assert np.allclose(M, M.T, atol=1e-4)
    assert np.min(np.linalg.eigvalsh(M)) > 0.0

    tau = np.asarray(
        w.calculate_inverse_dynamics(
            a_idx,
            np.array(w.qpos, dtype=np.float32),
            np.zeros(w.nv, dtype=np.float32),
            np.zeros(w.nv, dtype=np.float32),
        ),
        dtype=np.float64,
    )
    assert np.isfinite(tau).all()


def test_r2_p2_4_urdf_ros_meshes_and_sdf_world_joint(tmp_path: Path):
    pkg = tmp_path / "pkg"
    urdf_dir = pkg / "urdf"
    mesh_dir = pkg / "meshes"
    urdf_dir.mkdir(parents=True)
    mesh_dir.mkdir(parents=True)

    (mesh_dir / "part.stl").write_text(
        "solid tri\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 0.1 0 0\nvertex 0 0.1 0\nendloop\nendfacet\nendsolid tri\n"
    )

    urdf_ok = urdf_dir / "robot.urdf"
    urdf_ok.write_text(
        """<robot name="ros_pkg">
  <link name="base">
    <inertial><mass value="1.0"/><inertia ixx="0" iyy="0" izz="0"/></inertial>
    <collision><geometry><mesh filename="../meshes/part.stl"/></geometry></collision>
  </link>
</robot>"""
    )
    m = joltsim.load_urdf(urdf_ok, fixed_base=True)
    assert len(m.desc.links) == 1
    assert len(m.desc.links[0].collision_shapes) >= 1

    urdf_escape = urdf_dir / "escape.urdf"
    urdf_escape.write_text(
        """<robot name="bad">
  <link name="base">
    <collision><geometry><mesh filename="../../../../etc/passwd"/></geometry></collision>
  </link>
</robot>"""
    )
    with pytest.raises((ValueError, FileNotFoundError)):
        joltsim.load_urdf(urdf_escape, fixed_base=True)

    sdf_file = tmp_path / "scene.sdf"
    sdf_file.write_text(
        """<sdf version="1.7">
  <model name="mounted">
    <link name="base"><inertial><mass>1.0</mass></inertial>
      <collision name="c"><geometry><box><size>0.2 0.2 0.2</size></box></geometry></collision>
    </link>
    <link name="arm"><inertial><mass>0.5</mass></inertial>
      <collision name="c2"><geometry><box><size>0.1 0.1 0.3</size></box></geometry></collision>
    </link>
    <joint name="w_fix" type="fixed"><parent>world</parent><child>base</child></joint>
    <joint name="j1" type="revolute"><parent>base</parent><child>arm</child></joint>
  </model>
</sdf>"""
    )
    sm = joltsim.load_sdf(sdf_file)
    assert len(sm.articulations) == 1
    assert sm.articulations[0].fixed_base is True


def test_r2_p2_5_to_torch_device_variants():
    torch = pytest.importorskip("torch")
    from joltsim import to_torch

    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    t1 = to_torch(arr, device=torch.device("cpu"))
    t2 = to_torch(arr, device="cpu:0")
    arr[0] = 99.0
    assert float(t1[0]) == pytest.approx(1.0)
    assert float(t2[0]) == pytest.approx(1.0)


def test_r2_p2_7_vecworld_oob_and_atomic_load_state():
    vw = joltsim.VecWorld(num_envs=2, num_threads=2)
    vw.add_ground_plane()
    b0 = vw.add_body(_box_body("b0", [0.0, 0.0, 0.5], [0.1, 0.1, 0.1]))
    bad_ids = np.array([5], dtype=np.uint32)
    pos_one = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    quat_one = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    with pytest.raises((IndexError, ValueError, RuntimeError)):
        vw.reset_envs(bad_ids)
    with pytest.raises((IndexError, ValueError, RuntimeError)):
        vw.set_body_poses(bad_ids, b0, pos_one, quat_one)

    snaps = vw.save_state()
    vw.set_body_poses(
        np.array([0], dtype=np.uint32),
        b0,
        np.array([[0.0, 0.0, 2.5]], dtype=np.float32),
        quat_one,
    )
    # Atomic failure: valid env 0 + corrupt snapshot for env 1 -> env 0 must NOT mutate
    with pytest.raises((ValueError, RuntimeError)):
        vw.load_state([snaps[0], b"bad_snapshot"])
    assert float(vw.body_pos[0, b0, 2]) == pytest.approx(2.5, abs=1e-4)

    # Atomic failure: valid env 0 + invalid env 99 in set_body_poses -> env 0 must NOT mutate
    with pytest.raises((IndexError, ValueError, RuntimeError)):
        vw.set_body_poses(
            np.array([0, 99], dtype=np.uint32),
            b0,
            np.array([[0.0, 0.0, 4.0], [0.0, 0.0, 4.0]], dtype=np.float32),
            np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        )
    assert float(vw.body_pos[0, b0, 2]) == pytest.approx(2.5, abs=1e-4)


def test_r2_residual_mjcf_jointless_fixed_base_and_malformed_origin(tmp_path: Path):
    pytest.importorskip("websockets")
    from joltsim.viewer.server import ViewerServer

    xml_fixed = tmp_path / "arm_welded.xml"
    xml_fixed.write_text(
        """<mujoco>
  <worldbody>
    <body name="base" pos="0 0 1">
      <geom type="box" size="0.1 0.1 0.1"/>
      <body name="arm" pos="0 0 0.3">
        <joint name="j0" type="hinge" axis="0 1 0"/>
        <geom type="box" size="0.05 0.05 0.15"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
    )
    m = joltsim.load_mjcf(xml_fixed)
    assert m.desc.fixed_base is True

    w = joltsim.World()
    w.add_articulation(m.desc)
    srv = ViewerServer(w, host="127.0.0.1", port=8765)
    assert not srv._is_allowed_origin("http://127.0.0.1:99999")
    assert not srv._is_allowed_origin("http://[::1")
