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
pip install joltsim
# With Gymnasium VectorEnv & PyTorch CUDA RL extras:
pip install "joltsim[rl]"
# With JoltSim Studio browser 3D UI (websockets):
pip install "joltsim[ui]"
```

From source:
```bash
git clone https://github.com/parsany/JoltSim.git && cd JoltSim
pip install -e ".[rl,ui]"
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
q_sol = w.calculate_ik(0, w.body_id("panda_link7"), target_pos=[0.45, 0.20, 0.45])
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

## Benchmarks & Validation (16-thread `x86_64` CPU, `dt=1/60s`, `substeps=4` / `240 Hz`)

### vs. MuJoCo 4.0.1 CPU ([`benchmarks/bench_mujoco.py`](benchmarks/bench_mujoco.py))

| Benchmark | Envs | JoltSim | MuJoCo 4.0.1 CPU | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Batched Raycast / LiDAR (4,096 rays/env) | 1 | 4.98 Mrays/s | 1.17 Mrays/s | **4.24x** |
| Batched Raycast / LiDAR (4,096 rays/env) | 16 | 32.75 Mrays/s | 7.13 Mrays/s | **4.59x** |
| Batched Raycast / LiDAR (4,096 rays/env) | 64 | 39.28 Mrays/s | 8.46 Mrays/s | **4.64x** |
| 100-Object Clutter (`dt=1/60s`, 4 substeps) | 1 | 987.1 steps/s | 867.2 steps/s | 1.14x |
| 100-Object Clutter (`dt=1/60s`, 4 substeps) | 16 | 5,800.3 steps/s | 3,955.1 steps/s | 1.47x |
| 100-Object Clutter (`dt=1/60s`, 4 substeps) | 64 | 6,354.1 steps/s | 4,515.9 steps/s | 1.41x |

### vs. PyBullet ([`benchmarks/bench_throughput.py`](benchmarks/bench_throughput.py), `num_velocity_steps=16`, `num_position_steps=4`)

| Scene | Envs | JoltSim (steps/s) | PyBullet-1Proc | PyBullet-MultiProc (16w) | Speedup vs MP |
| --- | ---: | ---: | ---: | ---: | ---: |
| `panda` (9 DoF) | 8 | 58,849 | 7,109 | 36,938 | 1.59x |
| `panda` (9 DoF) | 32 | 66,936 | — | 36,797 | 1.82x |
| `panda` (9 DoF) | 64 | 61,474 | — | 17,029 | 3.61x |
| `a1` (12 DoF) | 8 | 20,316 | 1,832 | 11,947 | 1.70x |
| `a1` (12 DoF) | 32 | 37,958 | — | 12,500 | 3.04x |
| `clutter` (Panda + 100 objs) | 8 | 8,265 | 535 | 2,729 | 3.03x |
| `clutter` (Panda + 100 objs) | 64 | 10,869 | — | 1,676 | **6.48x** |

- **3-Engine Dynamics Validation ([`tests/test_cross_engine_validation.py`](tests/test_cross_engine_validation.py), [`tests/test_dynamics_crosscheck.py`](tests/test_dynamics_crosscheck.py)):** Full RNEA inverse dynamics ($M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q)$), Jacobians, mass matrices, energy conservation, restitution, ramp friction, and raycast hit accuracy are cross-checked against **MuJoCo 4.0.1**, **PyBullet 3.2.7**, and analytical physics.
- **Validation & Speed-vs-Accuracy Suite ([`examples/README.md`](examples/README.md)):** Repeatable scripts (`examples/01_panda_validation.py` through `examples/05_lidar_validation.py`, run together via `examples/run_validation_suite.py`) exporting CSVs and Pareto SVG plots for Franka Panda, Unitree A1, contact/energy tests, 666-object clutter, and batched LiDAR.
- **Stability:** Franka Panda steady-state joint anchor separation is **0.037–0.046 mm** across 0x–20x payloads; Unitree A1 10s stand+trot steady separation is **0.390 mm** (`benchmarks/bench_stability.py`).
- **CUDA PPO (`PandaReach-v0`, 32 envs, RTX 3070 Ti):** **8,594 SPS** end-to-end (`examples/train_ppo.py`).

## Documentation

See the full documentation in [docs/index.md](docs/index.md):
- [API Reference](docs/api/python.md) (`World`, `VecWorld`, loaders, IK/RNEA, `get_aabb`, `joltsim.camera`, `to_torch`)
- [Vectorized RL & Gymnasium Envs](docs/guides/rl_and_torch.md)
- [JoltSim Studio (3D Browser UI)](docs/guides/studio.md)
- [Benchmarks & Validation](docs/benchmarks.md)

## Roadmap

See [ROADMAP.md](ROADMAP.md) for upcoming PyBullet-parity APIs, offscreen headless camera (`joltsim.camera`), ROS 2 bridge, and post-v1 Studio features.
