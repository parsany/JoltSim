# JoltSim Documentation

**JoltSim** is a lightweight, `pip install`-able C++17 + Python (`nanobind`) robotics and reinforcement learning simulator powered by **Jolt Physics (v5.7.0)**.

It is designed for:
- **CPU-first vectorized RL rollouts** (`VecWorld` / `gymnasium.vector.VectorEnv`) with GIL-released C++ thread-pool stepping
- **Clutter-heavy multi-body manipulation** and **high-throughput batched raycasting / LiDAR**
- **Zero-copy NumPy views** and optional **async CUDA tensor transfers** via pinned host memory
- **Interactive browser-based 3D inspection** via **JoltSim Studio**

---

## Documentation Index

- **[Python & C++ Core API Reference](api.md)** — `World`, `VecWorld`, loaders (`load_urdf`, `load_mjcf`, `load_sdf`), dynamics/IK/RNEA, sensors, `get_aabb`, keyframes/mocap, `joltsim.camera`, and `to_torch`.
- **[Vectorized RL & Gymnasium Envs](rl_and_envs.md)** — `PandaReach-v0`, `A1Walk-v0`, `ClutteredGrasp-v0`, and CUDA PPO training.
- **[JoltSim Studio (3D Browser UI)](studio.md)** — `launch()`, `ViewerServer`, `add_debug_line()`, interactive picking, and SSH forwarding.
- **[Benchmarks & Validation](benchmarks.md)** — Head-to-head CPU benchmarks vs. PyBullet and MuJoCo 4.0.1, joint stability, and 3-engine RNEA validation.

---

## Installation

### From PyPI
```bash
pip install joltsim
# With Gymnasium VectorEnv & PyTorch CUDA RL extras:
pip install "joltsim[rl]"
# With JoltSim Studio browser 3D UI:
pip install "joltsim[ui]"
# All extras:
pip install "joltsim[rl,ui]"
```

### From Local Source
```bash
git clone https://github.com/parsany/JoltSim.git
cd JoltSim
python -m venv .venv
source .venv/bin/activate
pip install -e ".[rl,ui]"
```

### Verify Your Installation
Run the standalone multi-simulation smoke test from any directory:
```bash
python examples/verify_install.py
```

---

## Minimal Quickstart

```python
import numpy as np
import joltsim

w = joltsim.World()
w.add_ground_plane()

panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
w.add_articulation(panda.desc)
w.optimize_broadphase()

w.ctrl[:7] = [0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.8]
for _ in range(120):
    w.step(1.0 / 60.0, substeps=4)

print("Joint angles:", w.qpos)
print("EE pos:", w.body_pos[w.body_id("panda_link7")])
```
