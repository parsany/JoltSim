import numpy as np
import joltsim


def test_free_fall_analytical():
    w = joltsim.World()
    w.set_gravity(0.0, 0.0, -9.81)
    body = joltsim.BodyDesc()
    body.name = "sphere"
    body.pos = [0.0, 0.0, 10.0]
    body.mass = 2.0
    body.linear_damping = 0.0
    body.angular_damping = 0.0

    s = joltsim.ShapeDesc()
    s.type = joltsim.ShapeType.Sphere
    s.radius = 0.2
    body.collision_shapes = [s]
    idx = w.add_body(body)
    assert idx == 0

    dt = 1.0 / 240.0
    steps = 120  # 0.5 s
    for _ in range(steps):
        err = w.step(dt, 1)
        assert err == 0

    t = steps * dt
    expected_z = 10.0 - 0.5 * 9.81 * (t ** 2)
    actual_z = float(w.body_pos[0, 2])
    assert abs(actual_z - expected_z) < 0.02


def test_box_resting_on_ground():
    w = joltsim.World()
    w.add_ground_plane(z=0.0, friction=0.8)

    box = joltsim.BodyDesc()
    box.name = "crate"
    box.pos = [0.0, 0.0, 0.5]
    box.mass = 5.0
    s = joltsim.ShapeDesc()
    s.type = joltsim.ShapeType.Box
    s.half_extents = [0.25, 0.25, 0.25]
    box.collision_shapes = [s]
    idx = w.add_body(box)

    for _ in range(120):
        w.step(1.0 / 120.0, 2)

    z = float(w.body_pos[idx, 2])
    assert abs(z - 0.25) < 0.01


def test_custom_inertia_and_zero_copy_views():
    w = joltsim.World()
    b = joltsim.BodyDesc()
    b.name = "custom"
    b.pos = [0.0, 0.0, 2.0]
    b.mass = 3.0
    b.has_explicit_inertia = True
    b.com_offset = [0.1, 0.0, 0.0]
    b.inertia_3x3 = [0.2, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.4]
    s = joltsim.ShapeDesc()
    s.type = joltsim.ShapeType.Box
    s.half_extents = [0.2, 0.2, 0.2]
    b.collision_shapes = [s]
    w.add_body(b)

    pos_view = w.body_pos
    z0 = float(pos_view[0, 2])
    w.step(1.0 / 60.0, 2)
    # Zero-copy view updates in-place
    assert float(pos_view[0, 2]) < z0
