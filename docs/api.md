# API Reference

## 1. Worlds (`World` and `VecWorld`)

### `joltsim.World(config=SolverConfig(), num_threads=1)`
Single physics world for prototyping, IK/RNEA, soft bodies, and interactive Studio sessions.

### `joltsim.VecWorld(num_envs, num_threads=0, config=SolverConfig())`
Vectorized container holding `num_envs` isolated `World` instances stepped in parallel across a persistent C++ thread pool (`num_threads=0` auto-detects hardware concurrency) with the Python GIL released.

#### Stepping & Broadphase
- `step(dt: float, substeps: int = 1)` — Step the simulation by `dt` seconds.
- `optimize_broadphase()` — Optimize Jolt's broadphase tree after adding bodies/articulations.
- `set_gravity(gx: float, gy: float, gz: float)` — Set world gravity vector.
- `reset()` (`World`) / `reset_all()` / `reset_envs(env_ids)` (`VecWorld`) — Reset state.

#### Zero-Copy NumPy Views
All state arrays are 64-byte aligned contiguous `float32` views:
- `qpos`, `qvel`, `ctrl`, `qfrc_motor`, `joint_error`: shape `(nq,)` / `(nv,)` / `(nu,)` on `World`, or `(N, ...)` on `VecWorld`.
- `body_pos` `(nb, 3)` / `(N, nb, 3)` — World positions.
- `body_quat` `(nb, 4)` / `(N, nb, 4)` — World quaternions in `xyzw` order.
- `body_linvel`, `body_angvel` `(nb, 3)` / `(N, nb, 3)` — World linear/angular velocities.
- `contacts` — Structured NumPy view with dtype `CONTACT_DTYPE` (`env_id`, `body1`, `body2`, `flags`, `px`, `py`, `pz`, `nx`, `ny`, `nz`, `impulse`, `penetration`).

#### Scene Construction & Lookup
- `add_ground_plane(z=0.0, friction=0.8, restitution=0.0)`
- `add_body(desc: BodyDesc) -> int`
- `add_articulation(desc: ArticulationDesc) -> int`
- `add_site(desc: SiteDesc) -> int`
- `body_id(name: str) -> int`, `joint_id(name: str) -> int`, `site_id(name: str) -> int`
- `get_site_pose(site_idx)` (`World`) / `get_site_pose(env_idx, site_idx)` (`VecWorld`) -> `(pos, quat)`
- `set_body_pose(body_idx, pos, quat)` (`World`) / `set_body_poses(env_ids, body_idx, pos, quat)` (`VecWorld`)

---

## 2. State, Keyframes & Mocap Bodies

- `save_state() -> bytes` / `load_state(data: bytes)` — Binary full-world snapshot.
- `save_keyframe(name: str)` / `load_keyframe(name: str)` / `list_keyframes() -> list[str]` — Named in-memory reset snapshots.
- **Kinematic Mocap Bodies:** Set `BodyDesc.is_kinematic = True` (or `<body mocap="true">` in MJCF) and drive target poses with:
  ```python
  w.set_mocap_pose(body_idx, pos, quat, dt=1.0/60.0)
  ```

---

## 3. Dynamics, Inverse Kinematics & RNEA

- `apply_external_force(body_idx, force)` / `apply_external_torque(body_idx, torque)` (also batched on `VecWorld`).
- `calculate_ik(art_idx, link_idx, target_pos, target_quat=None, max_iters=64, tol=1e-4, damping=0.05) -> np.ndarray` — Damped least-squares IK.
- `calculate_jacobian(art_idx, link_idx, local_point=None) -> np.ndarray` — `(6, nv)` spatial Jacobian `[J_lin; J_ang]`.
- `calculate_mass_matrix(art_idx) -> np.ndarray` — `(nv, nv)` joint-space inertia matrix $M(q)$.
- `calculate_inverse_dynamics(art_idx, qpos, qvel, qacc) -> np.ndarray` — Full Recursive Newton-Euler Algorithm (RNEA) computing $\tau = M(q)\ddot{q} + C(q, \dot{q})\dot{q} + g(q)$.

---

## 4. Runtime Mutation, Contacts & Proximity Queries

- `change_dynamics(body_idx, mass=-1.0, friction=-1.0, restitution=-1.0, linear_damping=-1.0, angular_damping=-1.0)` (also per-env on `VecWorld`).
- `set_contact_pair_properties(body1, body2, friction=-1.0, restitution=-1.0)` / `clear_contact_pair_properties(body1, body2)` — Per-pair contact material overrides.
- `set_collision_filter_pair(body1, body2, collide: bool)` / `set_collision_filter_group_mask(body_idx, group: int, mask: int)`
- `add_constraint(desc: RuntimeConstraintDesc) -> int` / `remove_constraint(constraint_id: int)` (`Fixed`, `Point`, `Hinge`, `Slider`).
- `raycast_batch(starts, directions, max_dist=10.0)` — Returns structured array with `RAY_HIT_DTYPE` (`body_idx`, `fraction`, `px`, `py`, `pz`, `nx`, `ny`, `nz`). Supports `(M, 3)` and `(N, M, 3)` on `VecWorld`.
- `get_aabb(body_idx)` (`World`) / `get_aabb(env_idx, body_idx)` (`VecWorld`) -> `(min_xyz, max_xyz)` world-space AABB.
- `get_closest_points(body1, body2, max_dist=0.5)` / `get_overlapping_objects(aabb_min, aabb_max)` (`World`).
- `get_joint_ft_sensor(art_idx)` -> `(num_joints, 6)` and `get_imu(body_idx, include_gravity=True)` -> `(6,)` (`World`).

---

## 5. Model Loaders & Bundled Assets

- `joltsim.load_urdf(path, base_pos=None, fixed_base=False, ...)` -> `UrdfModel`
- `joltsim.load_mjcf(path, base_pos=None, fixed_base=None, ...)` -> `MjcfModel` (including `<site>` and `<body mocap="true">`)
- `joltsim.load_sdf(path, ...)` -> `SdfModel`
- `joltsim.get_asset_path(rel_path)` — Access bundled assets (`franka_panda/panda.urdf`, `a1/a1.urdf`, `mujoco_menagerie/...`).

---

## 6. Offscreen Camera & 2D Optical Flow (`joltsim.camera`)

```python
from joltsim import camera

view = camera.compute_view_matrix(eye=(1.5, -1.5, 1.2), target=(0.0, 0.0, 0.4))
proj = camera.compute_projection_matrix(fov_deg=60.0, aspect=1.0, near=0.05, far=50.0)

# Static camera or mounted to a body_idx / site_idx:
rgb, depth, seg, flow = camera.get_camera_image(
    world_or_vec,
    width=64,
    height=64,
    view_matrix=view,     # or omit and pass body_idx=... / site_idx=...
    projection_matrix=proj,
    return_flow=True,     # (du/dt, dv/dt) in pixels/sec
    as_torch=True,
    device="cuda",
)
```

---

## 7. PyTorch CUDA Bridge (`joltsim.to_torch`)

```python
tensor = joltsim.to_torch(vw.qpos, device="cuda", non_blocking=True)
```
Uses a 64-slot pinned host ring buffer for safe asynchronous host-to-device DMA transfers without requiring `torch` at import time.
