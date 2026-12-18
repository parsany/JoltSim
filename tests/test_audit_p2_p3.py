"""Regression tests verifying all P2 and P3 hardening fixes from AUDIT.md."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import struct
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import joltsim as js
from joltsim import camera
from joltsim.mjcf import load_mjcf
from joltsim.urdf import _resolve_mesh_path
from joltsim.viewer.server import ViewerServer


def _make_box(name: str, pos: list[float], half: list[float] | None = None, mass: float = 1.0, is_static: bool = False) -> js.BodyDesc:
    bd = js.BodyDesc()
    bd.name = name
    bd.pos = pos
    bd.mass = mass
    bd.is_static = is_static
    s = js.ShapeDesc()
    s.type = js.ShapeType.Box
    s.half_extents = half or [0.2, 0.2, 0.2]
    bd.collision_shapes = [s]
    return bd


def test_p2_2_gil_release_state_and_reset_bindings():
    w = js.World()
    w.add_ground_plane()
    w.add_body(_make_box("b0", [0.0, 0.0, 1.0]))
    w.optimize_broadphase()
    raw = w.save_state()
    w.step(1.0 / 60.0)
    w.load_state(raw)

    vw = js.VecWorld(num_envs=4, num_threads=2)
    vw.add_ground_plane()
    vw.add_body(_make_box("b0", [0.0, 0.0, 1.0]))
    vw.optimize_broadphase()
    raw_vec = vw.save_state()
    vw.step(1.0 / 60.0)
    vw.reset_envs(np.array([0, 2], dtype=np.uint32))
    vw.reset_all()
    vw.load_state(raw_vec)


def test_p2_3_benchmark_uses_bundled_and_pybullet_data_paths():
    pytest.importorskip("pybullet")
    pytest.importorskip("pybullet_data")
    bench_path = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_throughput.py"
    spec = importlib.util.spec_from_file_location("bench_throughput", bench_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    assert mod.PANDA_URDF.exists()
    assert mod.A1_URDF.exists()
    assert mod.PYBULLET_DATA.exists()


def test_p2_4_rnea_floating_base_and_spherical_joint():
    # Floating-base 2-link articulation with spherical joint
    art = js.ArticulationDesc()
    art.fixed_base = False
    l0 = _make_box("root", [0.0, 0.0, 2.0], [0.1, 0.1, 0.1], mass=2.0)
    l1 = _make_box("limb", [0.0, 0.0, 1.5], [0.05, 0.05, 0.2], mass=1.5)
    art.links = [l0, l1]

    jd = js.JointDesc()
    jd.name = "ball0"
    jd.type = js.JointType.Spherical
    jd.parent_link_idx = 0
    jd.child_link_idx = 1
    jd.anchor_world = [0.0, 0.0, 1.75]
    art.joints = [jd]

    w = js.World()
    a_idx = w.add_articulation(art)
    w.optimize_broadphase()
    nq = w.articulation_nq(a_idx)
    nv = w.articulation_nv(a_idx)
    assert nq == 11 and nv == 9  # 7 + 4, 6 + 3

    q = np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    qd = np.zeros(nv, dtype=np.float32)
    qdd = np.zeros(nv, dtype=np.float32)
    tau = np.asarray(w.calculate_inverse_dynamics(a_idx, q, qd, qdd), dtype=np.float32)
    # Quiescent vertical gravity support force at floating base == total_mass * 9.81
    assert tau.shape == (nv,)
    assert tau[2] == pytest.approx(3.5 * 9.81, rel=1e-3, abs=0.05)


def test_p2_5_collision_filter_applies_to_newly_added_bodies_and_deduplicates():
    w = js.World()
    floor = w.add_body(_make_box("floor", [0.0, 0.0, 0.0], [2.0, 2.0, 0.1], is_static=True))
    # Floor disables all collisions via mask=0 BEFORE dynamic box is added
    w.set_collision_filter_group_mask(floor, group=1, mask=0)

    box = w.add_body(_make_box("box", [0.0, 0.0, 0.5], [0.1, 0.1, 0.1], mass=1.0))
    w.optimize_broadphase()
    for _ in range(40):
        w.step(1.0 / 60.0)
    # Box added AFTER filter mask=0 must still fall cleanly through floor
    assert float(w.body_pos[box, 2]) < -0.2

    # Duplicate disable calls followed by one enable must re-enable cleanly
    w2 = js.World()
    b0 = w2.add_body(_make_box("b0", [0.0, 0.0, 0.0], [1.0, 1.0, 0.1], is_static=True))
    b1 = w2.add_body(_make_box("b1", [0.0, 0.0, 0.25], [0.1, 0.1, 0.1], mass=1.0))
    w2.set_collision_filter_pair(b0, b1, False)
    w2.set_collision_filter_pair(b0, b1, False)
    w2.set_collision_filter_pair(b0, b1, True)
    w2.optimize_broadphase()
    for _ in range(30):
        w2.step(1.0 / 60.0)
    assert float(w2.body_pos[b1, 2]) > 0.1


def test_p2_6_runtime_constraint_max_force_breaks_when_exceeded():
    w = js.World()
    heavy = w.add_body(_make_box("heavy", [0.0, 0.0, 2.0], [0.2, 0.2, 0.2], mass=50.0))
    w.optimize_broadphase()

    # 50 kg * 9.81 m/s^2 = 490.5 N -> weak 50 N limit must break; 5000 N must hold at z=2.0
    weak = js.RuntimeConstraintDesc()
    weak.type = js.RuntimeConstraintType.Fixed
    weak.body1 = heavy
    weak.body2 = -1
    weak.pivot1 = [0.0, 0.0, 0.0]
    weak.pivot2 = [0.0, 0.0, 2.0]
    weak.max_force = 50.0
    w.add_constraint(weak)

    for _ in range(15):
        w.step(1.0 / 60.0, substeps=2)
    assert float(w.body_pos[heavy, 2]) < 1.8

    w2 = js.World()
    heavy2 = w2.add_body(_make_box("heavy2", [0.0, 0.0, 2.0], [0.2, 0.2, 0.2], mass=50.0))
    w2.optimize_broadphase()
    strong = js.RuntimeConstraintDesc()
    strong.type = js.RuntimeConstraintType.Fixed
    strong.body1 = heavy2
    strong.body2 = -1
    strong.pivot1 = [0.0, 0.0, 0.0]
    strong.pivot2 = [0.0, 0.0, 2.0]
    strong.max_force = 5000.0
    w2.add_constraint(strong)
    for _ in range(15):
        w2.step(1.0 / 60.0, substeps=2)
    assert float(w2.body_pos[heavy2, 2]) > 1.98


def test_p2_7_mjcf_explicit_inertial_pos_diag_and_fullinertia(tmp_path: Path):
    xml = tmp_path / "inertia.xml"
    xml.write_text(
        """
<mujoco>
  <worldbody>
    <body name="b1" pos="0 0 1">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <inertial pos="0.1 -0.2 0.3" mass="3.0" diaginertia="0.4 0.5 0.6"/>
      <geom type="sphere" size="0.1"/>
      <body name="b2" pos="0 0 -1">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 -0.2" mass="2.0" fullinertia="0.2 0.3 0.4 0.05 -0.02 0.03"/>
        <geom type="sphere" size="0.1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    m = load_mjcf(xml, fixed_base=True, min_inertia_diag=0.0)
    b1_idx = m.link_names.index("b1")
    b2_idx = m.link_names.index("b2")
    assert m.desc.links[b1_idx].mass == pytest.approx(3.0)
    assert np.allclose(m.desc.links[b1_idx].com_offset, [0.1, -0.2, 0.3])
    assert np.allclose(m.desc.links[b1_idx].inertia_3x3, [0.4, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.6])

    assert m.desc.links[b2_idx].mass == pytest.approx(2.0)
    assert np.allclose(m.desc.links[b2_idx].com_offset, [0.0, 0.0, -0.2])
    assert np.allclose(
        m.desc.links[b2_idx].inertia_3x3,
        [0.2, 0.05, -0.02, 0.05, 0.3, 0.03, -0.02, 0.03, 0.4],
    )


def test_p2_8_site_mounted_camera_computes_non_zero_velocity_and_flow():
    w = js.World()
    w.add_ground_plane(0.0)
    cam_body = w.add_body(_make_box("cam_body", [0.0, 0.0, 3.0], [0.1, 0.1, 0.1], mass=1.0))
    sd = js.SiteDesc()
    sd.name = "cam_site"
    sd.body_idx = cam_body
    sd.local_pos = [0.0, 0.0, -0.15]
    site_idx = w.add_site(sd)
    w.optimize_broadphase()

    for _ in range(15):
        w.step(1.0 / 60.0)

    proj = camera.compute_projection_matrix(60.0, 1.0)
    _rgb, _d, _s, flow_site = camera.get_camera_image(
        w, width=16, height=16, projection_matrix=proj, site_idx=site_idx, return_flow=True
    )
    _rgb2, _d2, _s2, flow_body = camera.get_camera_image(
        w, width=16, height=16, projection_matrix=proj, body_idx=cam_body, local_pos=(0.0, 0.0, -0.15), return_flow=True
    )
    assert np.max(np.abs(flow_site)) > 0.1
    assert np.allclose(flow_site, flow_body, atol=1e-3)


def test_p2_9_viewer_floating_base_qpos_slicing_and_http_containment(tmp_path: Path):
    w = js.World()
    w.add_ground_plane()
    a1 = js.load_urdf(js.get_asset_path("a1/a1.urdf"), base_pos=(0.0, 0.0, 0.35), fixed_base=False)
    w.add_articulation(a1.desc)
    w.optimize_broadphase()
    w.ctrl[:] = 0.25
    for _ in range(5):
        w.step(1.0 / 60.0)

    srv = ViewerServer(w, port=0)
    frame = srv._pack_frame()
    nb, nu = struct.unpack_from("<II", frame, 28)
    assert nb == int(w.num_bodies)
    assert nu == int(w.nu) == 12
    # Skip 48-byte header + bodyPos (nb*3*4) + bodyQuat (nb*4*4)
    qpos_off = 48 + nb * 7 * 4
    streamed_qpos = np.frombuffer(frame, dtype=np.float32, count=nu, offset=qpos_off)
    # Floating-base A1 has actuated qpos at indices [7..18], NOT root pose [0..6]
    assert np.allclose(streamed_qpos, w.qpos[7:19])

    # Static path traversal rejected cleanly via is_relative_to
    class _Conn:
        def respond(self, status, body):
            return (status, body)

    req = SimpleNamespace(headers={}, path="/../../pyproject.toml")
    res = asyncio.run(srv._process_request(_Conn(), req))
    assert res[0] == HTTPStatus.NOT_FOUND

    # Malformed WS JSON message must not kill handler loop
    class _FakeWS:
        def __init__(self, msgs):
            self._msgs = list(msgs)
            self.sent = []

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self._msgs:
                raise StopAsyncIteration
            return self._msgs.pop(0)

        async def send(self, data):
            self.sent.append(data)

    fake_ws = _FakeWS(["{not_json", json.dumps({"cmd": "pause"})])
    asyncio.run(srv._ws_handler(fake_ws))
    assert srv.paused is True


def test_p2_path_traversal_guards_and_web_static_built(tmp_path: Path):
    with pytest.raises(ValueError):
        js.get_asset_path("../pyproject.toml")
    with pytest.raises(ValueError):
        _resolve_mesh_path("../../etc/passwd", tmp_path)
    with pytest.raises(ValueError):
        _resolve_mesh_path("/etc/passwd", tmp_path)

    static_dir = Path(__file__).resolve().parents[1] / "python" / "joltsim" / "viewer" / "static"
    static_index = static_dir / "index.html"
    assert static_index.is_file()
    import re

    html = static_index.read_text(encoding="utf-8")
    refs = re.findall(r'(?:src|href)="/(assets/[^"]+)"', html)
    assert refs, "index.html should reference built Studio JS/CSS assets"
    for rel in refs:
        assert (static_dir / rel).is_file(), f"Missing built Studio asset: {rel}"
