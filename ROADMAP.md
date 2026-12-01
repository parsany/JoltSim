# JoltSim Roadmap (Post-Studio v1)

This document tracks capabilities intentionally deferred from **JoltSim Studio (v1)** as well as upcoming **C++ Core (PyBullet Parity)** and **Ecosystem** milestones.

---

## 1. PyBullet Drop-In Parity (C++ Core)

- **Direct Force/Torque & Dynamics APIs:**
  - `MotorMode::Torque` for raw torque control (beyond `Off`, `Position`, and `Velocity`).
  - `apply_external_force` / `apply_external_torque` on rigid bodies and articulation links.
  - `calculate_jacobian` (expose internal `src/ik.cpp` Jacobian to Python).
  - `calculate_mass_matrix` and `calculate_inverse_dynamics` (RNEA / CRBA pass).
- **Domain Randomization & Runtime Scene Mutation:**
  - `change_dynamics` to randomize mass, friction, restitution, and damping per environment at reset time without rebuilding the world.
  - Runtime `add_constraint` / `remove_constraint` (suction grippers, magnetic welds, closed kinematic loops).
- **Terrain & Proximity Queries:**
  - `HeightFieldShape` wrapper (`GEOM_HEIGHTFIELD`) for rough-terrain quadruped locomotion.
  - `get_closest_points` / `get_overlapping_objects` (signed distance / proximity queries before contact).
- **Sensors & Importers:**
  - Full 6-axis joint force/torque sensors (beyond scalar `qfrc_motor`).
  - IMU helper (linear acceleration + angular velocity).
  - SDF (Simulation Description Format) importer.

---

## 2. Offscreen Headless Camera (`joltsim.camera`)

- `get_camera_image()` returning batched **RGB**, **depth**, and **per-body segmentation masks** via headless `wgpu` (Vulkan/Metal/DX12/software fallback) or `moderngl` (EGL).
- Optional zero-copy / pinned-memory PyTorch CUDA tensor output (`pip install joltsim[render]`) for vision-based RL.

---

## 3. ROS 2 Bridge (`joltsim.ros2`)

- Thin optional `rclpy` bridge publishing `/joint_states`, `/tf`, `/scan` (from `raycast_batch`), and `/camera/image_raw`, while subscribing to `/joint_commands`.

---

## 4. JoltSim Studio UI (Deferred from v1)

- **Built-in Code / Script Editor:** Webots-style in-browser IDE (deferred in favor of VS Code + Python `joltsim.viewer.launch(world)`).
- **Drag-and-Drop Scene / URDF Authoring:** Visual scene builder (deferred in favor of URDF/MJCF/Python API).
- **Photorealistic PBR / Raytracing Pipeline:** Heavy physically-based materials and path-traced rendering (v1 uses clean Three.js studio lighting + soft shadows).
