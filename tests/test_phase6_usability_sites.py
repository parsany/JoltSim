import numpy as np
import joltsim


def test_name_lookups_and_sites_world_and_vec():
    w = joltsim.World()
    w.add_ground_plane()
    panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
    w.add_articulation(panda.desc)

    assert w.body_id("ground") == 0
    link7_id = w.body_id("panda_link7")
    assert link7_id > 0
    assert w.body_id("nonexistent_body") == -1

    j1_id = w.joint_id("panda_joint1")
    assert j1_id >= 0
    assert w.joint_id("nonexistent_joint") == -1

    sd = joltsim.SiteDesc()
    sd.name = "ee_site"
    sd.body_idx = link7_id
    sd.local_pos = [0.0, 0.0, 0.1]
    s_idx = w.add_site(sd)
    assert w.site_id("ee_site") == s_idx
    assert w.site_id("missing_site") == -1

    pos, quat = w.get_site_pose(s_idx)
    assert pos.shape == (3,)
    assert quat.shape == (4,)
    assert abs(np.linalg.norm(quat) - 1.0) < 1e-4

    meta = w.get_scene_metadata()
    assert len(meta["sites"]) == 1
    assert meta["sites"][0]["name"] == "ee_site"

    vw = joltsim.VecWorld(num_envs=2, num_threads=2)
    vw.add_ground_plane()
    vw.add_articulation(panda.desc)
    assert vw.body_id("panda_link7") == link7_id
    vs_idx = vw.add_site(sd)
    vpos, vquat = vw.get_site_pose(1, vs_idx)
    assert np.allclose(vpos, pos, atol=1e-4)


def test_spherical_ball_joint_and_mjcf_sites(tmp_path):
    xml = tmp_path / "ball_pendulum.xml"
    xml.write_text(
        """<mujoco>
  <worldbody>
    <body name="pend" pos="0 0 2">
      <joint name="ball_j" type="ball"/>
      <geom type="sphere" size="0.1" pos="0.3 0 0"/>
      <site name="tip" pos="0.3 0 0"/>
    </body>
  </worldbody>
</mujoco>"""
    )
    m = joltsim.load_mjcf(xml)
    assert m.desc.joints[0].type == joltsim.JointType.Spherical
    assert len(m.sites) == 1
    assert m.sites[0].name == "tip"

    w = joltsim.World()
    w.add_articulation(m.desc)
    s_idx = w.add_site(m.sites[0])
    assert w.nq == 4 and w.nv == 3 and w.nu == 0

    for _ in range(30):
        w.step(1.0 / 60.0, substeps=2)

    q_ball = w.qpos[:4]
    assert abs(np.linalg.norm(q_ball) - 1.0) < 1e-4
    assert np.linalg.norm(w.qvel[:3]) > 1e-3
    tip_pos, _ = w.get_site_pose(s_idx)
    assert tip_pos[2] < 2.0


def test_urdf_mimic_joint_enforcement():
    w = joltsim.World()
    w.add_ground_plane()
    panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
    w.add_articulation(panda.desc)
    w.optimize_broadphase()

    # Command only panda_finger_joint1 (ctrl[7]); panda_finger_joint2 mimics it symmetrically
    w.ctrl[7] = 0.04
    w.ctrl[8] = 0.0  # should be overridden by mimic leader ctrl[7]
    for _ in range(60):
        w.step(1.0 / 60.0, substeps=4)

    assert abs(float(w.qpos[7]) - 0.04) < 0.005
    assert abs(float(w.qpos[8]) - 0.04) < 0.005
