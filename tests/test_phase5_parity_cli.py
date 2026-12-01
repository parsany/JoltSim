import numpy as np
import joltsim
from joltsim import camera, cli


def test_external_force_torque_and_change_dynamics():
    w = joltsim.World()
    w.set_gravity(0.0, 0.0, 0.0)
    b = joltsim.BodyDesc()
    b.name = "box"
    b.mass = 2.0
    b.pos = [0.0, 0.0, 1.0]
    s = joltsim.ShapeDesc()
    s.type = joltsim.ShapeType.Box
    s.half_extents = [0.1, 0.1, 0.1]
    b.collision_shapes = [s]
    idx = w.add_body(b)

    w.change_dynamics(idx, mass=4.0, friction=0.9, restitution=0.5, linear_damping=0.0, angular_damping=0.0)
    w.apply_external_force(idx, [4.0, 0.0, 0.0])
    w.apply_external_torque(idx, [0.0, 0.0, 1.0])
    w.step(1.0 / 60.0, substeps=1)

    assert w.body_linvel[idx, 0] > 0.0
    assert w.body_angvel[idx, 2] > 0.0


def test_torque_motor_and_dynamics_matrices():
    w = joltsim.World()
    w.add_ground_plane()
    panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
    for jd in panda.desc.joints:
        if jd.type != joltsim.JointType.Fixed:
            jd.motor.mode = joltsim.MotorMode.Torque
            jd.motor.max_effort = 50.0
    w.add_articulation(panda.desc)
    w.optimize_broadphase()

    J = w.calculate_jacobian(0, len(panda.link_names) - 3)
    assert J.shape == (6, w.nv)
    assert np.linalg.norm(J) > 0.0

    M = w.calculate_mass_matrix(0)
    assert M.shape == (w.nv, w.nv)
    assert np.allclose(M, M.T, atol=1e-4)
    assert np.all(np.linalg.eigvalsh(M) > 0.0)

    tau = w.calculate_inverse_dynamics(0, w.qpos, w.qvel, np.zeros(w.nv, dtype=np.float32))
    assert len(tau) == w.nv

    w.ctrl[0] = 5.0
    for _ in range(10):
        w.step(1.0 / 60.0, substeps=4)
    assert abs(float(w.qvel[0])) > 1e-4


def test_runtime_constraints_heightfield_and_proximity():
    w = joltsim.World()

    # HeightField terrain (8x8)
    hf = joltsim.BodyDesc()
    hf.name = "terrain"
    hf.is_static = True
    hfs = joltsim.ShapeDesc()
    hfs.type = joltsim.ShapeType.HeightField
    hfs.heightfield_size = 8
    hfs.heightfield_scale = [0.5, 0.5, 1.0]
    hfs.vertices = [0.0] * 64
    hf.collision_shapes = [hfs]
    w.add_body(hf)

    # Two dynamic spheres
    sp = joltsim.BodyDesc()
    sp.name = "s1"
    sp.pos = [0.0, 0.0, 0.5]
    sps = joltsim.ShapeDesc()
    sps.type = joltsim.ShapeType.Sphere
    sps.radius = 0.2
    sp.collision_shapes = [sps]
    s1 = w.add_body(sp)

    sp.name = "s2"
    sp.pos = [0.5, 0.0, 0.5]
    s2 = w.add_body(sp)
    w.optimize_broadphase()

    pts = w.get_closest_points(s1, s2, max_dist=0.5)
    assert len(pts) >= 1
    assert abs(pts[0].distance - 0.1) < 0.02

    ov = w.get_overlapping_objects([-0.3, -0.3, 0.2], [0.8, 0.3, 0.8])
    assert s1 in ov and s2 in ov

    c = joltsim.RuntimeConstraintDesc()
    c.type = joltsim.RuntimeConstraintType.Fixed
    c.body1 = s1
    c.body2 = s2
    cid = w.add_constraint(c)
    w.step(1.0 / 60.0, substeps=2)
    w.remove_constraint(cid)


def test_sdf_camera_and_cli(tmp_path):
    sdf_path = tmp_path / "box_bot.sdf"
    sdf_path.write_text(
        """<?xml version="1.0"?>
<sdf version="1.6">
  <model name="box_bot">
    <link name="base">
      <pose>0 0 0.5 0 0 0</pose>
      <inertial><mass>1.0</mass></inertial>
      <collision name="c">
        <geometry><box><size>0.4 0.4 0.4</size></box></geometry>
      </collision>
    </link>
  </model>
</sdf>"""
    )
    sdf = joltsim.load_sdf(sdf_path)
    assert len(sdf.bodies) == 1

    w = joltsim.World()
    w.add_ground_plane()
    b_idx = w.add_body(sdf.bodies[0])
    w.optimize_broadphase()

    view = camera.compute_view_matrix((1.5, -1.5, 1.2), (0.0, 0.0, 0.4))
    proj = camera.compute_projection_matrix(60.0, 1.0)
    rgb, depth, seg = camera.get_camera_image(w, 32, 32, view, proj)
    assert rgb.shape == (32, 32, 3) and rgb.dtype == np.uint8
    assert depth.shape == (32, 32) and depth.dtype == np.float32
    assert seg.shape == (32, 32) and b_idx in seg

    assert cli.main(["info"]) == 0


def test_joint_ft_sensor_imu_and_batched_cuda_camera():
    import pytest
    torch = pytest.importorskip("torch")

    w = joltsim.World()
    w.add_ground_plane()
    panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
    w.add_articulation(panda.desc)
    w.optimize_broadphase()

    for _ in range(10):
        w.step(1.0 / 60.0, substeps=4)

    ft = w.get_joint_ft_sensor(0)
    assert ft.shape == (w.num_joints, 6)
    assert np.all(np.isfinite(ft))

    # Static base IMU with gravity compensation reads ~+9.81 m/s^2 on Z
    imu_base = w.get_imu(1, include_gravity=True)
    assert imu_base.shape == (6,)
    assert abs(float(imu_base[2]) - 9.81) < 0.2

    # Batched VecWorld camera + CUDA tensor bridge
    vw = joltsim.VecWorld(num_envs=4, num_threads=2)
    vw.add_ground_plane()
    vw.add_articulation(panda.desc)
    vw.optimize_broadphase()
    vw.step(1.0 / 60.0, substeps=2)

    view = camera.compute_view_matrix((1.5, -1.5, 1.2), (0.0, 0.0, 0.4))
    proj = camera.compute_projection_matrix(60.0, 1.0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rgb_t, depth_t, seg_t = camera.get_camera_image(vw, 16, 16, view, proj, as_torch=True, device=dev)
    assert tuple(rgb_t.shape) == (4, 16, 16, 3)
    assert tuple(depth_t.shape) == (4, 16, 16)
    assert tuple(seg_t.shape) == (4, 16, 16)


def test_rotated_sdf_and_planar_depth(tmp_path):
    # Rotated 90 deg around Z model with an arm link and joint along local X -> world Y
    sdf_path = tmp_path / "rot_arm.sdf"
    sdf_path.write_text(
        """<?xml version="1.0"?>
<sdf version="1.6">
  <model name="rot_arm">
    <pose>0 0 1 0 0 1.5707963</pose>
    <link name="base">
      <inertial><mass>1.0</mass></inertial>
      <collision name="c"><geometry><box><size>0.2 0.2 0.2</size></box></geometry></collision>
    </link>
    <link name="arm">
      <pose>0.5 0 0 0 0 0</pose>
      <inertial><mass>1.0</mass></inertial>
      <collision name="c"><geometry><box><size>0.2 0.2 0.2</size></box></geometry></collision>
    </link>
    <joint name="j1" type="revolute">
      <parent>base</parent>
      <child>arm</child>
      <axis><xyz>1 0 0</xyz></axis>
    </joint>
  </model>
</sdf>"""
    )
    sdf = joltsim.load_sdf(sdf_path)
    assert len(sdf.articulations) == 1
    art = sdf.articulations[0]
    # Arm quat should compose model yaw (+90 deg Z -> z~0.7071, w~0.7071)
    assert abs(art.links[1].quat[2] - 0.7071) < 1e-2
    assert abs(art.links[1].quat[3] - 0.7071) < 1e-2
    # Local X joint axis rotated by model yaw -> world +Y [0, 1, 0]
    assert np.allclose(art.joints[0].axis_world, [0.0, 1.0, 0.0], atol=1e-3)

    # Verify planar Z-depth on a flat ground plane at z=0 looking straight down from z=2.0
    w = joltsim.World()
    w.add_ground_plane(z=0.0)
    w.optimize_broadphase()
    view = camera.compute_view_matrix((0.0, 0.0, 2.0), (0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
    proj = camera.compute_projection_matrix(90.0, 1.0)
    _, depth, _ = camera.get_camera_image(w, 16, 16, view, proj, far=10.0)
    assert np.allclose(depth, 2.0, atol=1e-3)
