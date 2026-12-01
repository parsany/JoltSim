# JoltSim

A lightweight, `pip install`-able C++17 + Python (`nanobind`) robotics and reinforcement learning simulator powered by **Jolt Physics (v5.7.0)**.

JoltSim targets CPU-first robotics prototyping, vectorized parallel RL rollouts (`VecWorld` / `gymnasium.vector.VectorEnv`), cluttered multi-body scenes, and optional async CUDA policy training via pinned host memory.

## Key Features
- **Multi-core vectorized stepping:** `VecWorld` steps $N$ isolated `PhysicsSystem` worlds in parallel across a persistent C++ thread pool with the Python GIL released.
- **Zero-copy NumPy & CUDA bridge:** 64-byte aligned contiguous `qpos`, `qvel`, `ctrl`, `qfrc_motor`, `joint_error`, `body_pos`, `body_quat`, `contacts` (`CONTACT_DTYPE`), and `raycast_batch` (`RAY_HIT_DTYPE`) views, plus `joltsim.to_torch(arr, device="cuda")` (with `torch` and `gymnasium` strictly optional).
- **Robotics-first joints & kinematics:** `SixDOFConstraint` implicit PD motors, explicit `MassProperties` & `OffsetCenterOfMassShape` link-frame alignment, URDF (`load_urdf`) + MJCF (`load_mjcf`) loaders, damped least-squares `calculate_ik()`, and `save_state()`/`load_state()`.
- **Rigid-soft hybrid physics:** Jolt `SoftBodySharedSettings` / `SoftBodyCreationSettings` with zero-copy `(V, 3)` vertex views.

## Installation

```bash
pip install -e .
# With Gymnasium VectorEnv & PyTorch CUDA RL extras:
pip install -e ".[rl]"
# With JoltSim Studio browser 3D UI (websockets):
pip install -e ".[ui]"
```

## Quickstart

### Load a URDF / MJCF & Step Parallel Environments
```python
import numpy as np
import joltsim

model = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
vw = joltsim.VecWorld(num_envs=32)
vw.add_ground_plane(z=-0.01)
vw.add_articulation(model.desc)
vw.optimize_broadphase()

vw.ctrl[:] = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)
for _ in range(120):
    vw.step(1.0 / 60.0, substeps=4)

print("qpos shape:", vw.qpos.shape, "max joint sep (mm):", np.max(vw.joint_error) * 1000.0)
```

### Gymnasium `VectorEnv` & Inverse Kinematics
```python
import joltsim
import joltsim.envs as jenvs

env = jenvs.make("PandaReach-v0", num_envs=32)
obs, _ = env.reset(seed=0)
obs, rewards, terminated, truncated, infos = env.step(env.action_space.sample())

# Damped Least-Squares IK on World
w = joltsim.World()
w.add_articulation(model.desc)
q_sol = w.calculate_ik(0, len(model.link_names) - 3, target_pos=[0.45, 0.20, 0.45])
```

### JoltSim Studio (Browser 3D UI)
Launch the interactive 3D inspector for any `World` or `VecWorld` (works locally or over SSH port-forwarding `ssh -L 8765:localhost:8765`):

```python
import joltsim
from joltsim.viewer import launch

w = joltsim.World()
w.add_ground_plane()
panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
w.add_articulation(panda.desc)
launch(w, port=8765)
```

Or run the bundled demo directly:
```bash
# Single Franka Panda + dynamic cube
python examples/viewer_demo.py

# 16-env VecWorld grid view
python examples/viewer_demo.py --vec

# Headless / SSH server (no auto-open browser)
python examples/viewer_demo.py --no-browser --port 8765
```

## Benchmarks vs. PyBullet (16-core `x86_64`, `dt=1/60s`, `substeps=4` / `240 Hz`)

| Scene | Envs | JoltSim (steps/s) | PyBullet-1Proc | PyBullet-MultiProc (16w) | Speedup vs MP |
| --- | ---: | ---: | ---: | ---: | ---: |
| `panda` (9 DoF) | 32 | 66,936 | — | 36,797 | 1.82x |
| `panda` (9 DoF) | 64 | 61,474 | — | 17,029 | 3.61x |
| `a1` (12 DoF) | 32 | 37,958 | — | 12,500 | 3.04x |
| `clutter` (Panda + 100 objs) | 64 | 10,869 | — | 1,676 | **6.48x** |

## Benchmarks vs. MuJoCo 4.0.1 CPU (16-core `x86_64`, `benchmarks/bench_mujoco.py`)

| Benchmark | Envs | JoltSim | MuJoCo 4.0.1 CPU | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 100-Object Clutter (`dt=1/60s`, 4 substeps) | 1 | 987.1 steps/s | 867.2 steps/s | 1.14x |
| 100-Object Clutter (`dt=1/60s`, 4 substeps) | 16 | 5,800.3 steps/s | 3,955.1 steps/s | 1.47x |
| 100-Object Clutter (`dt=1/60s`, 4 substeps) | 64 | 6,354.1 steps/s | 4,515.9 steps/s | 1.41x |
| Batched Raycast / LiDAR (4,096 rays/env) | 1 | 4.98 Mrays/s | 1.17 Mrays/s | **4.24x** |
| Batched Raycast / LiDAR (4,096 rays/env) | 16 | 32.75 Mrays/s | 7.13 Mrays/s | **4.59x** |
| Batched Raycast / LiDAR (4,096 rays/env) | 64 | 39.28 Mrays/s | 8.46 Mrays/s | **4.64x** |

- **Stability:** Franka Panda steady-state joint anchor separation is **0.037–0.046 mm** across 0x–20x payloads; Unitree A1 10s stand+trot steady separation is **0.390 mm**.
- **CUDA PPO (`PandaReach-v0`, 32 envs, RTX 3070 Ti):** **8,594 SPS** end-to-end (`examples/train_ppo.py`).

## Roadmap

See [ROADMAP.md](ROADMAP.md) for upcoming PyBullet-parity APIs, offscreen headless camera (`joltsim.camera`), ROS 2 bridge, and post-v1 Studio features.
