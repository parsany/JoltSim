"""Launch JoltSim Studio in the browser with a Franka Panda + dynamic box (or VecWorld grid)."""

import argparse
import numpy as np
import joltsim
from joltsim.viewer import launch


def build_single_world():
    w = joltsim.World()
    w.add_ground_plane()

    panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
    w.add_articulation(panda.desc)

    box = joltsim.BodyDesc()
    box.name = "target_cube"
    box.pos = [0.45, 0.0, 0.25]
    box.mass = 0.2
    box.friction = 1.2
    s = joltsim.ShapeDesc()
    s.type = joltsim.ShapeType.Box
    s.half_extents = [0.022, 0.022, 0.022]
    box.collision_shapes = [s]
    w.add_body(box)

    w.optimize_broadphase()
    # Gentle nominal pose
    nominal = np.array([0.0, -0.4, 0.0, -2.1, 0.0, 1.7, 0.78, 0.04, 0.04], dtype=np.float32)
    w.ctrl[: len(nominal)] = nominal[: w.nu]
    return w


def build_vec_world(num_envs: int = 16):
    vw = joltsim.VecWorld(num_envs=num_envs, num_threads=4)
    vw.add_ground_plane()
    panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
    vw.add_articulation(panda.desc)
    vw.optimize_broadphase()
    nominal = np.array([0.0, -0.4, 0.0, -2.1, 0.0, 1.7, 0.78, 0.04, 0.04], dtype=np.float32)
    vw.ctrl[:, : len(nominal)] = nominal[: vw.nu]
    return vw


def main():
    parser = argparse.ArgumentParser(description="JoltSim Studio Browser Demo")
    parser.add_argument("--vec", action="store_true", help="Launch 16-env VecWorld grid")
    parser.add_argument("--port", type=int, default=8765, help="HTTP/WebSocket port")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    world = build_vec_world(16) if args.vec else build_single_world()
    launch(world, port=args.port, open_browser=not args.no_browser, block=True)


if __name__ == "__main__":
    main()
