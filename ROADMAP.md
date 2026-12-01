# JoltSim Roadmap

This document tracks **Phase 5 (PyBullet Parity & Ecosystem)** progress and items intentionally deferred from **JoltSim Studio (v1)**.

---

## 1. PyBullet Drop-In Parity (C++ Core)

- **Direct Force/Torque & Dynamics APIs:**
  - [x] `MotorMode.Torque` for raw torque/force control (beyond `Off`, `Position`, and `Velocity`).
  - [x] `apply_external_force` / `apply_external_torque` on `World` and `VecWorld`.
  - [x] `calculate_jacobian` (`(6, nv)` spatial Jacobian `[J_lin; J_ang]`).
  - [x] `calculate_mass_matrix` (`(nv, nv)` CRBA-equivalent) and full RNEA `calculate_inverse_dynamics` (`M(q)qdd + C(q,qd)qd + g(q)`).
  - [x] Named keyframes (`save_keyframe`, `load_keyframe`, `list_keyframes`) & kinematic mocap bodies (`BodyDesc.is_kinematic`, `set_mocap_pose`, MJCF `<body mocap="true">`).
  - [x] Per-pair contact friction & restitution overrides (`set_contact_pair_properties`, `clear_contact_pair_properties`).
- **Domain Randomization & Runtime Scene Mutation:**
  - [x] `change_dynamics` to randomize mass, friction, restitution, and damping per environment at runtime without rebuilding the world.
  - [x] Runtime `add_constraint` / `remove_constraint` (`Fixed`, `Point`, `Hinge`, `Slider`).
- **Terrain & Proximity Queries:**
  - [x] `ShapeType.HeightField` wrapper (`JPH::HeightFieldShapeSettings`) for rough-terrain locomotion.
  - [x] `get_closest_points` / `get_overlapping_objects` (proximity / AABB overlap queries).
- **Sensors & Importers:**
  - [x] Full 6-axis joint force/torque sensors (`get_joint_ft_sensor(art_idx)` -> `(num_joints, 6)`).
  - [x] IMU helper (`get_imu(body_idx, include_gravity=True)` -> `(6,)` body-frame linear acceleration + angular velocity).
  - [x] SDF importer (`joltsim.load_sdf`).

---

## 2. Offscreen Headless Camera (`joltsim.camera`)

- [x] `get_camera_image()` returning **RGB**, **depth**, **per-body segmentation masks**, and optional **2D optical flow** (`return_flow=True`) for both `World` `(H, W, ...)` and batched `VecWorld` `(N, H, W, ...)`, with `body_idx`/`site_idx` mounting.
- [x] Optional zero-copy / pinned-memory PyTorch CUDA tensor output (`as_torch=True, device="cuda"`).

---

## 3. ROS 2 Bridge (`joltsim.ros2`)

- [ ] Thin optional `rclpy` bridge publishing `/joint_states`, `/tf`, `/scan` (from `raycast_batch`), and `/camera/image_raw`, while subscribing to `/joint_commands`.

---

## 4. JoltSim Studio UI (Deferred from v1)

- [ ] **Built-in Code / Script Editor:** Webots-style in-browser IDE (deferred in favor of VS Code + `joltsim studio`).
- [ ] **Drag-and-Drop Scene / URDF Authoring:** Visual scene builder (deferred in favor of URDF/MJCF/SDF/Python API).
- [ ] **Photorealistic PBR / Raytracing Pipeline:** Heavy physically-based materials and path-traced rendering (v1 uses clean Three.js studio lighting + soft shadows).
