from __future__ import annotations

import argparse
import os
import sys
from importlib.metadata import PackageNotFoundError, version

import numpy as np

import joltsim


def _cmd_info() -> int:
    try:
        ver = version("joltsim")
    except PackageNotFoundError:
        ver = getattr(joltsim, "__version__", "unknown")

    extras = {}
    for name, mod in [("rl (gymnasium)", "gymnasium"), ("rl (torch)", "torch"), ("ui (websockets)", "websockets")]:
        try:
            __import__(mod)
            extras[name] = "installed"
        except ImportError:
            extras[name] = "not installed"

    print(f"joltsim {ver}")
    print(f"python  {sys.version.split()[0]}")
    print(f"cpus    {os.cpu_count() or 1}")
    print("camera  cpu raycast (built-in)")
    for k, v in extras.items():
        print(f"extra   {k}: {v}")
    return 0


def _cmd_studio(args: argparse.Namespace) -> int:
    from joltsim.viewer import launch

    if args.vec:
        world = joltsim.VecWorld(num_envs=args.num_envs, num_threads=min(4, os.cpu_count() or 1))
    else:
        world = joltsim.World()

    world.add_ground_plane()

    if args.urdf:
        model = joltsim.load_urdf(args.urdf, fixed_base=args.fixed_base)
        world.add_articulation(model.desc)
    elif args.mjcf:
        model = joltsim.load_mjcf(args.mjcf)
        for art in model.articulations:
            world.add_articulation(art)
        for body in model.bodies:
            world.add_body(body)
    elif args.sdf:
        model = joltsim.load_sdf(args.sdf)
        for art in model.articulations:
            world.add_articulation(art)
        for body in model.bodies:
            world.add_body(body)
    else:
        # Default demo: Franka Panda + dynamic cube
        model = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
        world.add_articulation(model.desc)
        if not args.vec:
            box = joltsim.BodyDesc()
            box.name = "target_cube"
            box.pos = [0.45, 0.0, 0.25]
            box.mass = 0.2
            box.friction = 1.2
            s = joltsim.ShapeDesc()
            s.type = joltsim.ShapeType.Box
            s.half_extents = [0.022, 0.022, 0.022]
            box.collision_shapes = [s]
            world.add_body(box)

    world.optimize_broadphase()

    if world.nu > 0 and not args.urdf and not args.mjcf and not args.sdf:
        nominal = np.array([0.0, -0.4, 0.0, -2.1, 0.0, 1.7, 0.78, 0.04, 0.04], dtype=np.float32)
        n = min(len(nominal), int(world.nu))
        if args.vec:
            world.ctrl[:, :n] = nominal[:n]
        else:
            world.ctrl[:n] = nominal[:n]

    launch(
        world,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        block=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="joltsim", description="JoltSim robotics simulator CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Show version, CPU count, and installed optional extras")

    st = sub.add_parser("studio", help="Launch JoltSim Studio in the browser")
    st.add_argument("--urdf", type=str, default=None, help="Path to URDF file")
    st.add_argument("--mjcf", type=str, default=None, help="Path to MJCF XML file")
    st.add_argument("--sdf", type=str, default=None, help="Path to SDF XML file")
    st.add_argument("--demo", action="store_true", help="Launch bundled Franka Panda demo (default)")
    st.add_argument("--fixed-base", action=argparse.BooleanOptionalAction, default=True, help="Fix base link when loading URDF")
    st.add_argument("--vec", action="store_true", help="Launch parallel VecWorld grid")
    st.add_argument("--num-envs", type=int, default=16, help="Number of envs for --vec")
    st.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    st.add_argument("--port", type=int, default=8765, help="HTTP/WebSocket port")
    st.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")

    args = parser.parse_args(argv)
    if args.command == "info":
        return _cmd_info()
    if args.command == "studio":
        return _cmd_studio(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
