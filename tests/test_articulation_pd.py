import math
import numpy as np
import joltsim


def _make_pendulum(joint_type=joltsim.JointType.Revolute, kp=150.0, kd=15.0, max_effort=50.0):
    art = joltsim.ArticulationDesc()
    art.fixed_base = True

    base = joltsim.BodyDesc()
    base.name = "base"
    base.pos = [0.0, 0.0, 2.0]
    s0 = joltsim.ShapeDesc()
    s0.type = joltsim.ShapeType.Box
    s0.half_extents = [0.1, 0.1, 0.1]
    base.collision_shapes = [s0]

    arm = joltsim.BodyDesc()
    arm.name = "arm"
    arm.pos = [0.5, 0.0, 2.0]
    arm.mass = 1.0
    arm.has_explicit_inertia = True
    arm.inertia_3x3 = [0.01, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1]
    s1 = joltsim.ShapeDesc()
    s1.type = joltsim.ShapeType.Box
    s1.half_extents = [0.4, 0.05, 0.05]
    arm.collision_shapes = [s1]

    art.links = [base, arm]

    j = joltsim.JointDesc()
    j.name = "hinge"
    j.type = joint_type
    j.parent_link_idx = 0
    j.child_link_idx = 1
    j.anchor_world = [0.1, 0.0, 2.0]
    j.axis_world = [0.0, 1.0, 0.0]
    j.lower_limit = -2.5
    j.upper_limit = 2.5
    j.motor.mode = joltsim.MotorMode.Position
    j.motor.kp = kp
    j.motor.kd = kd
    j.motor.max_effort = max_effort
    art.joints = [j]
    return art


def test_revolute_pd_tracking():
    w = joltsim.World()
    w.set_gravity(0.0, 0.0, -9.81)
    w.add_articulation(_make_pendulum())
    w.optimize_broadphase()

    target = 0.75
    w.ctrl[0] = target
    for _ in range(180):
        w.step(1.0 / 120.0, 2)

    q = float(w.qpos[0])
    err_mm = float(w.joint_error[0]) * 1000.0
    assert abs(q - target) < 0.08
    assert err_mm < 1.0


def test_prismatic_pd_tracking():
    art = joltsim.ArticulationDesc()
    art.fixed_base = True

    base = joltsim.BodyDesc()
    base.name = "rail"
    base.pos = [0.0, 0.0, 1.0]
    s0 = joltsim.ShapeDesc()
    s0.type = joltsim.ShapeType.Box
    s0.half_extents = [0.1, 0.1, 0.1]
    base.collision_shapes = [s0]

    slider = joltsim.BodyDesc()
    slider.name = "slider"
    slider.pos = [0.0, 0.0, 1.0]
    slider.mass = 1.0
    s1 = joltsim.ShapeDesc()
    s1.type = joltsim.ShapeType.Box
    s1.half_extents = [0.05, 0.05, 0.05]
    slider.collision_shapes = [s1]

    art.links = [base, slider]
    j = joltsim.JointDesc()
    j.name = "slide"
    j.type = joltsim.JointType.Prismatic
    j.parent_link_idx = 0
    j.child_link_idx = 1
    j.anchor_world = [0.0, 0.0, 1.0]
    j.axis_world = [1.0, 0.0, 0.0]
    j.lower_limit = -0.5
    j.upper_limit = 0.5
    j.motor.mode = joltsim.MotorMode.Position
    j.motor.kp = 400.0
    j.motor.kd = 40.0
    j.motor.max_effort = 100.0
    art.joints = [j]

    w = joltsim.World()
    w.set_gravity(0.0, 0.0, 0.0)
    w.add_articulation(art)

    w.ctrl[0] = 0.25
    for _ in range(120):
        w.step(1.0 / 120.0, 2)

    assert abs(float(w.qpos[0]) - 0.25) < 0.01
    assert float(w.joint_error[0]) * 1000.0 < 0.5
