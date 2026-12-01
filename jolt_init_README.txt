.
├── CMakeLists.txt
├── examples
│   └── hello_world.py
├── LICENSE
├── pyproject.toml
├── README.md
├── src
│   ├── bindings
│   │   ├── bindings.h
│   │   ├── math_bindings.cpp
│   │   ├── physics_bindings.cpp
│   │   └── shape_bindings.cpp
│   └── main.cpp
└── tree.txt

4 directories, 11 files


**Salvage the build config if it works, scrap the bindings.**

With only five C++ files in `src/`, there is almost no sunk cost here—and the file layout (`math_bindings.cpp`, `physics_bindings.cpp`, `shape_bindings.cpp`) is a strong signal that you were originally building a **1-to-1 class wrapper** around Jolt's C++ types. That's the exact architecture you want to avoid for a PyBullet successor.

Here is how to triage the old repo:

* **Scrap `math_bindings.cpp`:** In a robotics/RL simulator, **NumPy is your math library**. Exposing Jolt's `Vec3` or `Quat` classes to Python just creates chatty per-object boundary overhead and forces conversions back and forth with NumPy/PyTorch.
* **Scrap `physics_bindings.cpp` & `shape_bindings.cpp`:** Instead of wrapping Jolt's raw `PhysicsSystem` and `Shape` classes one by one, Phase 1 should expose a thin, robotics-first façade (`World`, `VecWorld`, `Articulation`) backed by flat contiguous NumPy buffers (`qpos`, `qvel`, `ctrl`, transforms).
* **Inspect and maybe keep `CMakeLists.txt` & `pyproject.toml`:** Getting Jolt's CMake flags (SIMD, determinism, `OBJECT_LAYER_BITS`, RTTI/exceptions) and Python wheel packaging working is annoying busywork. If that repo already compiles cleanly with `nanobind` and `scikit-build-core`, copy those build files over and just bump the versions—`scikit-build-core` hit 1.0 in July 2026 and Jolt is now on v5.7.0. If it used `pybind11` or `setuptools`, scrap those too and start clean.



If you want, paste `CMakeLists.txt` and `pyproject.toml` and I'll tell you in ten seconds whether the build setup is worth carrying over.
