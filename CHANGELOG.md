# Changelog

All notable changes to **JoltSim** are documented here. Git tags (`v0.1.0`, `v0.2.0`, `v0.2.2`, `v0.2.3`) remain the canonical release records.

## [0.2.3] - 2026-12-19

### Fixed
- **Packaging & Repository Hygiene:**
  - Root-anchored `/joltsim/` in `.gitignore` so `python/joltsim/` and `include/joltsim/` are never ignored; tracked `python/joltsim/py.typed`, `python/joltsim/_core.pyi`, and built Studio static assets (`python/joltsim/viewer/static/assets/`).
  - Replaced hardcoded `"0.2.0"` fallback in `joltsim.__init__` with `pyproject.toml` lookup via `tomllib`, and synced `web/package.json` and `web/package-lock.json` versions.
  - Strengthened `test_p2_path_traversal_guards_and_web_static_built` to assert all JS/CSS bundle files referenced in `static/index.html` exist on disk.
- **Documentation & Validation Accuracy:**
  - Fixed broken relative links in `README.md` (`docs/api/python.md`, `docs/guides/rl_and_torch.md`, `docs/guides/studio.md`).
  - Switched `examples/01_panda_validation.py` to `merge_fixed_links=True` so massless virtual frames (`panda_link8`, `panda_grasptarget`) match MuJoCo 4.0.1 (`M0` RMSE `1.29e-07`, RNEA RMSE `1.65e-06 Nm`).
  - Enabled `mjINT_IMPLICITFAST` on the MuJoCo reference in `examples/02_a1_validation.py` to stabilize explicit PD tracking at 120 Hz.
  - Corrected `docs/benchmarks.md` 666-object clutter sweep metrics and added LiDAR scene-complexity context.
- **JoltSim Studio:**
  - Gated `PerturbController` velocity estimation and `apply_force` sends on new `SimFrame.frameId` updates to remove render-rate jitter during Shift+Drag.

## [0.2.2] - 2026-12-13

### Added
- **5-Part Cross-Engine Validation & Pareto Suite (`examples/`):**
  - `01_panda_validation.py`, `02_a1_validation.py`, `03_contacts_and_energy.py`, `04_clutter_666_pareto.py`, `05_lidar_validation.py`, `run_validation_suite.py`, `validation_common.py` (CSV + zero-dependency SVG charts), and `examples/README.md`.
  - Expanded `tests/test_cross_engine_validation.py` with restitution ($h_1/h_0 \approx e^2$), Coulomb ramp sliding/rolling, double-pendulum energy conservation, raycast hit accuracy vs. MuJoCo `mj_multiRay`, Panda Jacobian parity, and A1 standing stability (**83 tests total**).
- **JoltSim Studio:**
  - Added persistent Light/Dark theme toggle (`localStorage`) with matching horizon fog, removed the `Live` badge pill, and added critically damped `useFrame` Shift+Drag perturbation.

### Fixed
- **Round 1 & Round 2 Production-Readiness Audit Remediation:**
  - `ShapeType::Mesh` triangle index bounds checks and static/kinematic enforcement; articulation self-link and cycle guards in `world.cpp` and `ik.cpp`.
  - Converted retained NumPy buffer views on `World`, `VecWorld`, `SoftBodyRuntime`, and `WorldContactListener` to `SharedBuffer` (`std::shared_ptr`) with `nb::capsule` owners and `nb::rv_policy::automatic`.
  - Switched breakable `max_force` constraints to `SetEnabled(false)` so `World::reset()` restores state reliably.
  - Added `World.site_body_idx` / `VecWorld.site_body_idx` (removing per-frame `get_scene_metadata()` copies in `camera.get_camera_image`), `NaN`/`Inf` & inverted joint-limit guards, static-body guard in `set_mocap_pose`, and `kSoftBodyUserDataTag` (`-2 - sb_idx` ray hits).
  - Floating-base/spherical Jacobian and RNEA fixes, atomic `VecWorld::load_state` & `set_body_poses`, worker-spawn rollback, `max_effort` clamping, and `JOLTSIM_PORTABLE_SIMD` CI toggle.
  - URDF ROS `../meshes` resolution & zero-inertia fallback, MJCF jointless fixed-base inference, SDF `<parent>world</parent>` fixed joints, and `to_torch` `torch.device` normalization.
  - Concurrent `ViewerServer` WebSocket broadcast (`0.25s` timeout), immediate bind error propagation, malformed `Origin` port handling, actuated `solve_ik` offset mapping, grid-to-single mesh visibility fix, and `OrbitControls` lock during IK drag.
  - Fixed stale `bullet3` asset paths in `benchmarks/bench_stability.py` and read Sphinx fallback version from `pyproject.toml`.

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
