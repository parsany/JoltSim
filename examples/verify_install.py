#!/usr/bin/env python3
"""Standalone smoke test to verify JoltSim installation and multiple simulations in any Python env."""

from __future__ import annotations

import numpy as np
import joltsim
from joltsim import camera


def sim_1_panda_world() -> None:
    print("\n[Sim 1] Single World: Franka Panda URDF + PD control + get_aabb")
    w = joltsim.World()
    w.add_ground_plane()

    panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
    w.add_articulation(panda.desc)
    w.optimize_broadphase()

    w.ctrl[:7] = [0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.8]
    for _ in range(120):
        w.step(1.0 / 60.0, substeps=4)

    ee_id = w.body_id("panda_link7")
    bmin, bmax = w.get_aabb(ee_id)
    print(f"  qpos[:4] = {np.round(w.qpos[:4], 3)}")
    print(f"  panda_link7 pos = {np.round(w.body_pos[ee_id], 3)}, aabb = ({np.round(bmin, 3)}, {np.round(bmax, 3)})")
    assert np.all(np.isfinite(w.qpos))


def sim_2_vecworld_clutter() -> None:
    print("\n[Sim 2] VecWorld: 8 parallel environments with 20 falling boxes each")
    vw = joltsim.VecWorld(num_envs=8, num_threads=0)
    vw.add_ground_plane(z=0.0, friction=0.8)

    box_shape = joltsim.ShapeDesc()
    box_shape.type = joltsim.ShapeType.Box
    box_shape.half_extents = [0.05, 0.05, 0.05]

    for i in range(20):
        bd = joltsim.BodyDesc()
        bd.mass = 0.5
        bd.pos = [float((i % 5 - 2) * 0.15), float((i // 5 - 1.5) * 0.15), 0.3 + 0.12 * i]
        bd.collision_shapes = [box_shape]
        vw.add_body(bd)

    vw.optimize_broadphase()
    for _ in range(60):
        vw.step(1.0 / 60.0, substeps=4)

    print(f"  body_pos shape = {vw.body_pos.shape}, total_contacts = {vw.total_contact_count}")
    assert vw.body_pos.shape == (8, 21, 3)


def sim_3_camera_and_flow() -> None:
    print("\n[Sim 3] Offscreen Camera + 2D Optical Flow")
    w = joltsim.World()
    w.set_gravity(0.0, 0.0, 0.0)

    s = joltsim.ShapeDesc()
    s.type = joltsim.ShapeType.Box
    s.half_extents = [0.3, 0.3, 0.3]
    bd = joltsim.BodyDesc()
    bd.mass = 1.0
    bd.pos = [0.0, 0.0, 0.0]
    bd.collision_shapes = [s]
    idx = w.add_body(bd)
    w.optimize_broadphase()
    w.apply_external_force(idx, [240.0, 0.0, 0.0])
    w.step(1.0 / 240.0)

    view = camera.compute_view_matrix((0.0, -2.5, 0.0), (0.0, 0.0, 0.0))
    proj = camera.compute_projection_matrix(60.0, 1.0)
    rgb, depth, seg, flow = camera.get_camera_image(w, 32, 32, view_matrix=view, projection_matrix=proj, return_flow=True)
    mask = seg == idx
    print(f"  rgb={rgb.shape}, depth={depth.shape}, hit_pixels={int(np.sum(mask))}, mean_du_dt={float(np.mean(flow[..., 0][mask])):.2f} px/s")
    assert np.sum(mask) > 0


def sim_4_gym_envs() -> None:
    print("\n[Sim 4] Optional Gymnasium VectorEnv (PandaReach-v0)")
    try:
        import joltsim.envs as jenvs
    except ImportError as exc:
        print(f"  Skipped (optional RL extras not installed: {exc})")
        return

    env = jenvs.make("PandaReach-v0", num_envs=4)
    obs, _ = env.reset(seed=0)
    obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
    env.close()
    print(f"  obs shape = {obs.shape}, reward mean = {float(np.mean(reward)):.4f}")


def main() -> None:
    print(f"JoltSim {joltsim.__version__} loaded from: {joltsim.__file__}")
    sim_1_panda_world()
    sim_2_vecworld_clutter()
    sim_3_camera_and_flow()
    sim_4_gym_envs()
    print("\nALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
