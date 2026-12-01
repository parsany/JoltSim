"""Dedicated CUDA tensor bridge verification tests (skipped if CUDA unavailable)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")

import joltsim as js
from joltsim.camera import compute_projection_matrix, compute_view_matrix, get_camera_image
from joltsim.torch_bridge import to_torch


def _box_shape(hx, hy, hz):
    s = js.ShapeDesc()
    s.type = js.ShapeType.Box
    s.half_extents = [hx, hy, hz]
    return s


def _make_falling_box_world():
    w = js.World()
    ground = js.BodyDesc()
    ground.is_static = True
    ground.collision_shapes = [_box_shape(5.0, 5.0, 0.5)]
    ground.pos = [0.0, 0.0, -0.5]
    w.add_body(ground)

    box = js.BodyDesc()
    box.mass = 1.0
    box.collision_shapes = [_box_shape(0.25, 0.25, 0.25)]
    box.pos = [0.0, 0.0, 1.0]
    box_idx = w.add_body(box)
    return w, box_idx


def test_cuda_world_tensors_and_contacts():
    w, box_idx = _make_falling_box_world()
    w.apply_external_force(box_idx, [1.5 * 240.0, -0.5 * 240.0, 0.0])
    for _ in range(120):
        w.step(1.0 / 240.0)

    pos_cu = to_torch(w.body_pos, device="cuda")
    vel_cu = to_torch(w.body_linvel, device="cuda")
    assert pos_cu.is_cuda
    assert vel_cu.is_cuda
    assert np.allclose(pos_cu.cpu().numpy(), w.body_pos, atol=1e-6)
    assert np.allclose(vel_cu.cpu().numpy(), w.body_linvel, atol=1e-6)

    # Contacts structured array -> CUDA tensor via explicit copy of fields
    contacts = w.contacts
    assert len(contacts) > 0
    forces_cu = to_torch(np.asarray(contacts["impulse"], dtype=np.float32), device="cuda")
    assert forces_cu.is_cuda
    assert float(forces_cu.sum().item()) > 0.0


def test_cuda_vecworld_qpos_qvel_qfrc_and_raycast(tmp_path):
    vw = js.VecWorld(num_envs=4, num_threads=2)
    xml = """
    <mujoco>
      <worldbody>
        <body name="link1" pos="0 0 1">
          <joint name="j1" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    from joltsim.mjcf import load_mjcf

    xml_path = tmp_path / "pend.xml"
    xml_path.write_text(xml)
    model = load_mjcf(xml_path, fixed_base=True)

    vw.add_articulation(model.desc)
    for e in range(4):
        vw.qpos[e, 0] = 0.1 * (e + 1)
        vw.qfrc_motor[e, 0] = 0.5

    vw.step(1.0 / 240.0)

    qpos_cu = to_torch(vw.qpos, device="cuda")
    qvel_cu = to_torch(vw.qvel, device="cuda")
    qfrc_cu = to_torch(vw.qfrc_motor, device="cuda")
    assert qpos_cu.is_cuda and qpos_cu.shape == (4, 1)
    assert qvel_cu.is_cuda and qvel_cu.shape == (4, 1)
    assert qfrc_cu.is_cuda and qfrc_cu.shape == (4, 1)
    assert np.allclose(qpos_cu.cpu().numpy(), vw.qpos, atol=1e-6)
    assert np.allclose(qvel_cu.cpu().numpy(), vw.qvel, atol=1e-6)

    starts = np.array([[0.0, 1.0, 0.75]], dtype=np.float32)
    dirs = np.array([[0.0, -1.0, 0.0]], dtype=np.float32)
    hits = vw.raycast_batch(starts, dirs, 5.0)
    frac_cu = to_torch(np.asarray(hits["fraction"], dtype=np.float32), device="cuda")
    assert frac_cu.is_cuda and frac_cu.shape == (4, 1)


def test_cuda_camera_with_optical_flow():
    w, box_idx = _make_falling_box_world()
    w.apply_external_force(box_idx, [2.0 * 240.0, 0.0, 0.0])
    w.step(1.0 / 240.0)
    view = compute_view_matrix((0.0, -3.0, 1.0), (0.0, 0.0, 1.0))
    proj = compute_projection_matrix(60.0, 1.0, 0.05, 20.0)

    rgb, depth, seg, flow = get_camera_image(
        w, 32, 32, view_matrix=view, projection_matrix=proj,
        as_torch=True, device="cuda", return_flow=True,
    )
    assert rgb.is_cuda and rgb.shape == (32, 32, 3) and rgb.dtype == torch.uint8
    assert depth.is_cuda and depth.shape == (32, 32) and depth.dtype == torch.float32
    assert seg.is_cuda and seg.shape == (32, 32) and seg.dtype == torch.int32
    assert flow.is_cuda and flow.shape == (32, 32, 2) and flow.dtype == torch.float32

    box_pixels = seg == box_idx
    assert int(box_pixels.sum().item()) > 0
    # Box moves +X (right in this camera view), so du/dt > 0
    mean_du = float(flow[..., 0][box_pixels].mean().item())
    assert mean_du > 5.0


def test_cuda_ring_buffer_non_blocking_safety():
    """Verify >64 back-to-back async H2D transfers do not overwrite in-flight pinned slots."""
    transfers = []
    expected = []
    for i in range(96):
        arr = np.full((64, 64), float(i + 1), dtype=np.float32)
        expected.append(arr)
        transfers.append(to_torch(arr, device="cuda", non_blocking=True))
    torch.cuda.synchronize()
    for i, t in enumerate(transfers):
        assert np.allclose(t.cpu().numpy(), expected[i], atol=1e-6), f"Mismatch at ring slot {i}"
