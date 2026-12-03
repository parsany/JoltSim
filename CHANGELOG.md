# Changelog

All notable changes to **JoltSim** are documented here. Git tags (`v0.1.0`, `v0.2.0`) remain the canonical release records.

## [0.2.0] - 2026-12-01

### Added
- **Tier 2 Robotics & Physics Parity:**
  - Named keyframes (`save_keyframe`, `load_keyframe`, `list_keyframes`) on `World` and `VecWorld`.
  - Kinematic mocap bodies (`BodyDesc.is_kinematic`, `set_mocap_pose`, MJCF `<body mocap="true">`).
  - Per-pair contact material overrides (`set_contact_pair_properties`, `clear_contact_pair_properties`).
  - Full Recursive Newton-Euler Algorithm (RNEA) inverse dynamics (`calculate_inverse_dynamics`) with topological FK, velocity/acceleration propagation, and Coriolis/centrifugal terms $C(q,\dot{q})\dot{q}$.
  - World-space AABB query (`get_aabb`).
- **Camera & Optical Flow:**
  - Body- and site-attached camera mounting (`body_idx`, `site_idx`, `local_pos`, `local_quat`) and 2D optical flow (`return_flow=True`) in `joltsim.camera.get_camera_image`.
- **JoltSim Studio:**
  - Light/white-mode UI & 3D viewport theme.
  - Programmatic 3D debug lines (`ViewerServer.add_debug_line`, `remove_debug_line`, `clear_debug_lines`).
  - Closed-loop finger-midpoint IK servoing for the Franka Panda pick demo.
- **Packaging, Benchmarks & Validation:**
  - Exported `joltsim.__version__` and PEP 561 `py.typed` + `_core.pyi` stubs.
  - Cross-platform wheel + sdist + PyPI Trusted Publishing workflow (`.github/workflows/wheels.yml`).
  - 3-way RNEA validation (`tests/test_cross_engine_validation.py` vs. MuJoCo 4.0.1 and PyBullet 3.2.7) and CUDA bridge tests (`tests/test_cuda_bridge.py`).
  - Head-to-head MuJoCo 4.0.1 CPU benchmark (`benchmarks/bench_mujoco.py`).

## [0.1.0] - 2026-11-28

### Added
- Initial C++17 + `nanobind` core powered by Jolt Physics `v5.7.0`.
- `World` and multi-threaded `VecWorld` with 64-byte aligned zero-copy NumPy buffers (`qpos`, `qvel`, `ctrl`, `qfrc_motor`, `joint_error`, `body_pos`, `body_quat`, `body_linvel`, `body_angvel`, `contacts`, `raycast_batch`).
- `URDF`, `MJCF`, and `SDF` importers, damped least-squares `calculate_ik`, `calculate_jacobian`, `calculate_mass_matrix`, `get_joint_ft_sensor`, `get_imu`, `HeightField` terrain, and soft-body cloth simulation.
- Gymnasium `VectorEnv` (`PandaReach-v0`, `A1Walk-v0`, `ClutteredGrasp-v0`) and `joltsim.to_torch`.
- Browser-based **JoltSim Studio** 3D inspector (`joltsim studio` / `joltsim.viewer`).
