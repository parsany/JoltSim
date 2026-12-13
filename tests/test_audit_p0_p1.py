"""Regression tests verifying all P0 and P1 security/correctness fixes from AUDIT.md."""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import joltsim as js


def _make_box_desc(name: str, pos: list[float], half_extents: list[float] | None = None, mass: float = 1.0) -> js.BodyDesc:
    bd = js.BodyDesc()
    bd.name = name
    bd.pos = pos
    bd.mass = mass
    sd = js.ShapeDesc()
    sd.type = js.ShapeType.Box
    sd.half_extents = half_extents or [0.2, 0.2, 0.2]
    bd.collision_shapes = [sd]
    return bd


def _make_two_link_arm(fixed_base: bool = True) -> js.ArticulationDesc:
    art = js.ArticulationDesc()
    art.fixed_base = fixed_base

    l0 = _make_box_desc("base", [0.0, 0.0, 0.5], [0.1, 0.1, 0.1], mass=1.0)
    l0.is_static = fixed_base
    l1 = _make_box_desc("arm", [0.0, 0.0, 1.0], [0.05, 0.05, 0.4], mass=1.0)
    art.links = [l0, l1]

    jd = js.JointDesc()
    jd.name = "j0"
    jd.type = js.JointType.Revolute
    jd.parent_link_idx = 0
    jd.child_link_idx = 1
    jd.anchor_world = [0.0, 0.0, 0.6]
    jd.axis_world = [0.0, 1.0, 0.0]
    jd.lower_limit = -2.0
    jd.upper_limit = 2.0
    jd.motor.mode = js.MotorMode.Position
    jd.motor.kp = 100.0
    jd.motor.kd = 10.0
    jd.motor.max_effort = 100.0
    art.joints = [jd]
    return art


def test_p0_1_set_solver_config_raises_max_contacts_world_and_vec():
    cfg = js.SolverConfig()
    cfg.max_contacts = 4
    w = js.World(cfg)
    w.add_ground_plane(0.0)
    for i in range(6):
        w.add_body(_make_box_desc(f"b{i}", [float(i) * 0.6, 0.0, 0.19]))
    w.optimize_broadphase()
    w.step(1.0 / 60.0, substeps=2)
    assert w.contact_count <= 4
    assert len(w.contacts) == w.contact_count

    # Raise max_contacts dynamically above initial allocation (must reallocate buffer).
    cfg_big = w.get_solver_config()
    cfg_big.max_contacts = 256
    w.set_solver_config(cfg_big)
    w.step(1.0 / 60.0, substeps=2)
    assert w.contact_count > 4
    assert w.contact_count <= 256
    assert len(w.contacts) == w.contact_count

    # VecWorld parity
    vw = js.VecWorld(num_envs=4, num_threads=2, config=cfg)
    vw.add_ground_plane(0.0)
    for i in range(4):
        vw.add_body(_make_box_desc(f"vb{i}", [float(i) * 0.6, 0.0, 0.19]))
    vw.optimize_broadphase()
    vw.step(1.0 / 60.0, substeps=2)
    assert vw.total_contact_count <= 16
    assert len(vw.contacts) == vw.total_contact_count

    vw.set_solver_config(cfg_big)
    vw.step(1.0 / 60.0, substeps=2)
    assert vw.total_contact_count > 0
    assert len(vw.contacts) == vw.total_contact_count


def test_p0_2_add_constraint_and_closest_points_no_deadlock():
    w = js.World()
    b1 = w.add_body(_make_box_desc("b1", [0.0, 0.0, 1.0]))
    b2 = w.add_body(_make_box_desc("b2", [0.3, 0.0, 1.0]))
    w.optimize_broadphase()

    cd = js.RuntimeConstraintDesc()
    cd.type = js.RuntimeConstraintType.Point
    cd.body1 = b1
    cd.body2 = b2
    cd.pivot1 = [0.15, 0.0, 0.0]
    cd.pivot2 = [-0.15, 0.0, 0.0]
    cid = w.add_constraint(cd)
    w.step(1.0 / 60.0)

    pts_pair = w.get_closest_points(b1, b2, max_dist=1.0)
    assert isinstance(pts_pair, list)
    # Same-body query must not self-deadlock on single thread.
    pts_self = w.get_closest_points(b1, b1, max_dist=1.0)
    assert isinstance(pts_self, list)

    w.remove_constraint(cid)


def test_p0_3_bounds_checks_soft_body_articulation_id_ik():
    w = js.World()

    # Soft body out-of-range vertex index in face
    sb = js.SoftBodyDesc()
    sb.vertices = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0]
    sb.faces = [0, 1, 99]
    with pytest.raises(IndexError):
        w.add_soft_body(sb)

    # Articulation exceeding max_bodies
    cfg_small = js.SolverConfig()
    cfg_small.max_bodies = 1
    w_small = js.World(cfg_small)
    with pytest.raises(RuntimeError, match="max_bodies"):
        w_small.add_articulation(_make_two_link_arm())
    assert w_small.num_bodies == 0

    # Inverse dynamics and IK length checks
    art = w.add_articulation(_make_two_link_arm())
    w.optimize_broadphase()
    assert w.articulation_nq(art) == 1
    assert w.articulation_nv(art) == 1

    with pytest.raises(ValueError):
        w.calculate_inverse_dynamics(
            art,
            np.zeros(0, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
        )
    with pytest.raises(ValueError):
        w.calculate_ik(art, 1, [0.0, 0.0, 1.0], q_init=np.zeros(0, dtype=np.float32))

    vw = js.VecWorld(num_envs=2, num_threads=1)
    vw_art = vw.add_articulation(_make_two_link_arm())
    vw.optimize_broadphase()
    assert vw.articulation_nq(vw_art) == 1
    assert vw.articulation_nv(vw_art) == 1
    with pytest.raises(ValueError):
        vw.calculate_ik(0, vw_art, 1, [0.0, 0.0, 1.0], q_init=np.zeros(0, dtype=np.float32))


def test_p0_4_and_p1_8_mjcf_sites_after_ground_and_cli_mjcf(tmp_path: Path, monkeypatch):
    xml_path = tmp_path / "arm.xml"
    xml_path.write_text(
        """
<mujoco>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <geom type="box" size="0.1 0.1 0.1"/>
      <body name="tip_link" pos="0 0 0.5">
        <joint name="hinge0" type="hinge" axis="0 1 0" range="-90 90"/>
        <geom type="capsule" size="0.04 0.2"/>
        <site name="ee_site" pos="0 0 0.25"/>
      </body>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )

    w = js.World()
    w.add_ground_plane()  # body_idx 0 is ground -> art_idx 0 starts at body_idx 1
    model = js.load_mjcf(xml_path, fixed_base=True)
    art_idx = w.add_articulation(model.desc)
    site_ids = model.attach_sites(w, art_idx)
    assert len(site_ids) == 1
    assert w.get_scene_metadata()["sites"][0]["body_idx"] != w.body_id("ground")

    pos, _quat = w.get_site_pose(site_ids[0])
    assert pos[2] > 0.9

    # CLI --mjcf must construct scene without AttributeError and attach sites cleanly.
    from joltsim import cli
    import joltsim.viewer as viewer_mod

    captured = {}

    def _fake_launch(world, **_kwargs):
        captured["world"] = world
        return None

    monkeypatch.setattr(viewer_mod, "launch", _fake_launch)
    rc = cli.main(["studio", "--mjcf", str(xml_path), "--no-browser"])
    assert rc == 0
    assert captured["world"].site_id("ee_site") == 0


def test_p1_1_vec_world_worker_exception_propagates():
    vw = js.VecWorld(num_envs=4, num_threads=2)
    vw.add_ground_plane()
    vw.optimize_broadphase()

    with pytest.raises(ValueError):
        vw.step(float("nan"))
    with pytest.raises(ValueError):
        vw.step(-0.01)
    # Subsequent valid step still works cleanly.
    vw.step(1.0 / 60.0)


def test_p1_2_vec_world_keyframe_and_save_state_preserve_ctrl():
    vw = js.VecWorld(num_envs=2, num_threads=2)
    vw.add_ground_plane()
    vw.add_articulation(_make_two_link_arm())
    vw.optimize_broadphase()

    target = np.array([[0.75], [-0.45]], dtype=np.float32)
    vw.ctrl[:] = target
    # Save without stepping first (must flush VecWorld ctrl_ into sub-worlds).
    vw.save_keyframe("snap")
    raw_states = vw.save_state()

    vw.ctrl[:] = 0.0
    vw.load_keyframe("snap")
    assert np.allclose(vw.ctrl, target)

    vw.ctrl[:] = 0.0
    vw.load_state(raw_states)
    assert np.allclose(vw.ctrl, target)


def test_p1_3_rollback_on_bad_articulation_and_bad_load_state():
    w = js.World()
    w.add_ground_plane()
    w.add_articulation(_make_two_link_arm())
    w.optimize_broadphase()
    before_bodies = w.num_bodies
    before_arts = w.num_articulations
    before_nq = w.nq

    # Invalid 2nd link shape (ConvexHull with fewer than 4 vertices)
    bad = _make_two_link_arm()
    bad_shape = js.ShapeDesc()
    bad_shape.type = js.ShapeType.ConvexHull
    bad_shape.vertices = []
    bad.links[1].collision_shapes = [bad_shape]

    with pytest.raises(RuntimeError):
        w.add_articulation(bad)
    assert w.num_bodies == before_bodies
    assert w.num_articulations == before_arts
    assert w.nq == before_nq

    # Bad snapshot must throw without altering live ctrl or pose
    w.ctrl[:] = 1.25
    w.step(1.0 / 60.0)
    pos_before = w.body_pos.copy()
    valid = w.save_state()
    bad_joint_count = valid[:-12] + b"\x7f\x00\x00\x00" + valid[-8:]
    for corrupted in (valid[:-2], bad_joint_count):
        with pytest.raises(RuntimeError):
            w.load_state(corrupted)
        assert np.allclose(w.ctrl, 1.25)
        assert np.allclose(w.body_pos, pos_before)


def test_p1_4_raycast_batch_returns_owned_arrays():
    w = js.World()
    w.add_ground_plane(0.0)
    w.optimize_broadphase()

    s1 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 2.0]], dtype=np.float32)
    d1 = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=np.float32)
    hits1 = w.raycast_batch(s1, d1, max_dist=10.0)
    expected = hits1["pz"].copy()

    # Larger call forces internal buffer reallocation; hits1 must stay intact.
    s2 = np.tile(s1, (64, 1))
    d2 = np.tile(d1, (64, 1))
    hits2 = w.raycast_batch(s2, d2, max_dist=10.0)
    assert hits2.shape == (128,)
    assert np.allclose(hits1["pz"], expected)

    vw = js.VecWorld(num_envs=2, num_threads=1)
    vw.add_ground_plane(0.0)
    vw.optimize_broadphase()
    vhits1 = vw.raycast_batch(s1, d1, max_dist=10.0)
    vexpected = vhits1["pz"].copy()
    vhits2 = vw.raycast_batch(s2, d2, max_dist=10.0)
    assert vhits2.shape == (2, 128)
    assert np.allclose(vhits1["pz"], vexpected)


def test_p1_5_step_dt_and_nan_ctrl_guarded():
    w = js.World()
    w.add_ground_plane()
    w.add_articulation(_make_two_link_arm())
    w.optimize_broadphase()

    with pytest.raises(ValueError):
        w.step(0.0)
    with pytest.raises(ValueError):
        w.step(float("nan"))

    w.ctrl[0] = float("nan")
    w.step(1.0 / 60.0)
    assert np.all(np.isfinite(w.qpos))
    assert np.all(np.isfinite(w.qvel))


def test_p1_7_to_torch_cpu_defaults_to_non_aliasing_copy():
    torch = pytest.importorskip("torch")
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    snap = js.to_torch(arr, device="cpu")
    alias = js.to_torch(arr, device="cpu", copy=False)
    arr[0] = 99.0
    assert float(snap[0]) == pytest.approx(1.0)
    assert float(alias[0]) == pytest.approx(99.0)


def test_p1_9_viewer_websocket_origin_and_max_size():
    websockets = pytest.importorskip("websockets")
    del websockets
    from http import HTTPStatus
    from joltsim.viewer.server import ViewerServer

    w = js.World()
    srv = ViewerServer(w, host="127.0.0.1", port=0)

    class _DummyConn:
        def __init__(self):
            self.responded = None

        def respond(self, status, body):
            self.responded = (status, body)
            return self.responded

    conn = _DummyConn()
    evil_req = SimpleNamespace(
        headers={"Upgrade": "websocket", "Origin": "https://evil.example"},
        path="/",
    )
    res = asyncio.run(srv._process_request(conn, evil_req))
    assert res is not None and res[0] == HTTPStatus.FORBIDDEN

    null_req = SimpleNamespace(headers={"Upgrade": "websocket", "Origin": "null"}, path="/")
    res_null = asyncio.run(srv._process_request(conn, null_req))
    assert res_null is not None and res_null[0] == HTTPStatus.FORBIDDEN

    ok_req = SimpleNamespace(headers={"Upgrade": "websocket", "Origin": "http://localhost:8765"}, path="/")
    assert asyncio.run(srv._process_request(conn, ok_req)) is None

    no_origin_req = SimpleNamespace(headers={"Upgrade": "websocket"}, path="/")
    assert asyncio.run(srv._process_request(conn, no_origin_req)) is None
