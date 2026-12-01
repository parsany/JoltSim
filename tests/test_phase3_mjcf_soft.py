import math
import numpy as np
import pytest

import joltsim
import joltsim.envs as jenvs


@pytest.mark.parametrize(
    "xml_name,expected_motors",
    [
        ("ant.xml", 8),
        ("half_cheetah.xml", 6),
        ("hopper.xml", 3),
        ("walker2d.xml", 6),
        ("humanoid.xml", 21),
    ],
)
def test_load_and_step_mjcf(xml_name, expected_motors):
    path = joltsim.get_asset_path(f"mjcf/{xml_name}")
    model = joltsim.load_mjcf(path, default_kp=120.0, default_kd=12.0)
    assert len(model.motor_joint_names) == expected_motors

    vw = joltsim.VecWorld(num_envs=4, num_threads=2)
    vw.add_ground_plane(z=model.ground_z if model.has_ground_plane else 0.0)
    vw.add_articulation(model.desc)
    vw.optimize_broadphase()

    dt = 1.0 / 60.0
    for step in range(120):
        t = step * dt
        vw.ctrl[:] = 0.25 * math.sin(2.0 * math.pi * 1.0 * t)
        vw.step(dt, substeps=4)

    assert np.all(np.isfinite(vw.qpos))
    assert np.all(np.isfinite(vw.qvel))
    steady_sep_mm = float(np.max(vw.joint_error)) * 1000.0
    assert steady_sep_mm < 5.0, f"{xml_name} joint separation too high: {steady_sep_mm:.3f} mm"


def test_soft_body_cloth_and_rigid_interaction():
    w = joltsim.World()
    w.add_ground_plane(z=0.0)

    # Create an 8x8 horizontal cloth mesh at z=1.0 with 4 corners pinned
    nx, ny = 8, 8
    spacing = 0.15
    verts = []
    inv_masses = []
    for iy in range(ny):
        for ix in range(nx):
            x = (ix - 0.5 * (nx - 1)) * spacing
            y = (iy - 0.5 * (ny - 1)) * spacing
            verts.extend([x, y, 0.0])
            is_corner = (ix in (0, nx - 1)) and (iy in (0, ny - 1))
            inv_masses.append(0.0 if is_corner else 1.0)

    faces = []
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            v0 = iy * nx + ix
            v1 = v0 + 1
            v2 = v0 + nx
            v3 = v2 + 1
            faces.extend([v0, v2, v1, v1, v2, v3])

    sb = joltsim.SoftBodyDesc()
    sb.name = "cloth"
    sb.pos = [0.0, 0.0, 1.0]
    sb.vertices = verts
    sb.inv_masses = inv_masses
    sb.faces = faces
    sb.compliance = 1e-4
    sb.bend_compliance = 1e-3
    sb.bend_type = joltsim.SoftBendType.Distance
    sb_idx = w.add_soft_body(sb)
    assert sb_idx == 0
    assert w.num_soft_bodies == 1

    # Drop a rigid sphere onto the center of the cloth
    ball = joltsim.BodyDesc()
    ball.name = "ball"
    ball.pos = [0.0, 0.0, 1.5]
    ball.mass = 1.0
    s = joltsim.ShapeDesc()
    s.type = joltsim.ShapeType.Sphere
    s.radius = 0.15
    ball.collision_shapes = [s]
    w.add_body(ball)
    w.optimize_broadphase()

    v_view = w.soft_body_vertices(0)
    f_view = w.soft_body_faces(0)
    assert v_view.shape == (nx * ny, 3)
    assert f_view.shape == (len(faces) // 3, 3)

    for _ in range(90):
        w.step(1.0 / 60.0, substeps=2)

    # Corners remain pinned near z=1.0 while center sags below 1.0 under gravity + ball weight
    center_idx = (ny // 2) * nx + (nx // 2)
    assert abs(float(v_view[0, 2]) - 1.0) < 1e-3
    assert float(v_view[center_idx, 2]) < 0.95
    # Ball is supported by the cloth above ground
    assert float(w.body_pos[1, 2]) > 0.2


def test_bundled_assets_standalone():
    for env_id in ("PandaReach-v0", "A1Walk-v0", "ClutteredGrasp-v0"):
        env = jenvs.make(env_id, num_envs=2, num_threads=1)
        obs, _ = env.reset(seed=0)
        assert obs.shape[0] == 2
