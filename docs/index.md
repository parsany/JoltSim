# JoltSim Documentation

**JoltSim** is a lightweight, `pip install`-able C++17 + Python (`nanobind`) robotics and reinforcement learning simulator powered by **Jolt Physics (v5.7.0)**.

It is built for:
- **CPU-first vectorized RL rollouts** (`VecWorld` / `gymnasium.vector.VectorEnv`) with GIL-released C++ thread-pool stepping
- **Clutter-heavy multi-body manipulation** and **batched raycasting / LiDAR**
- **64-byte aligned zero-copy NumPy buffers** and optional **PyTorch CUDA tensor transfers**
- **Interactive browser-based 3D inspection** via **JoltSim Studio**

```{toctree}
:maxdepth: 2
:caption: Getting Started

getting_started/installation
getting_started/quickstart
```

```{toctree}
:maxdepth: 2
:caption: User Guides

guides/worlds_and_physics
guides/articulations
guides/soft_bodies
guides/sensors_and_camera
guides/rl_and_torch
guides/studio
```

```{toctree}
:maxdepth: 2
:caption: Architecture & C++ Internals

architecture/memory_model
architecture/threading
architecture/cpp_api
```

```{toctree}
:maxdepth: 2
:caption: API Reference & Benchmarks

api/python
api/descriptors_enums
benchmarks
changelog
```
