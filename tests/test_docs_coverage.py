"""Enforce that every public symbol in JoltSim is documented in docs/."""

from pathlib import Path

import joltsim as js
from joltsim import camera, cli, envs, gym, viewer


def test_all_public_symbols_documented():
    docs_root = Path(__file__).resolve().parents[1] / "docs"
    doc_text = "\n".join(p.read_text(encoding="utf-8") for p in docs_root.rglob("*.md"))

    # Module-level exports (excluding typing/stdlib/internal helper imports)
    ignore_top = {"PackageNotFoundError", "torch_bridge", "assets", "mjcf", "sdf", "urdf"}
    top_symbols = [x for x in dir(js) if not x.startswith("_") and x not in ignore_top]
    world_symbols = [x for x in dir(js.World) if not x.startswith("_")]
    vec_symbols = [x for x in dir(js.VecWorld) if not x.startswith("_")]
    cam_symbols = [
        x for x in dir(camera)
        if not x.startswith("_") and x not in {"Any", "Optional", "Tuple", "annotations", "np"}
    ]
    viewer_symbols = [x for x in dir(viewer) if not x.startswith("_") and x != "server"]
    gym_symbols = ["JoltVectorEnv"]
    envs_symbols = ["PandaReachEnv", "A1WalkEnv", "ClutteredGraspEnv", "make"]
    cli_symbols = ["main"]

    groups = {
        "joltsim": top_symbols,
        "joltsim.World": world_symbols,
        "joltsim.VecWorld": vec_symbols,
        "joltsim.camera": cam_symbols,
        "joltsim.viewer": viewer_symbols,
        "joltsim.gym": gym_symbols,
        "joltsim.envs": envs_symbols,
        "joltsim.cli": cli_symbols,
    }

    missing_all = {}
    for group, names in groups.items():
        missing = [n for n in names if n not in doc_text]
        if missing:
            missing_all[group] = missing

    assert not missing_all, f"Undocumented public symbols: {missing_all}"
