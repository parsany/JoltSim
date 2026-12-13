# Python API Reference

## `joltsim.World`

### Construction & Stepping
- `World(config: SolverConfig = SolverConfig(), num_threads: int = 1)` — Create a single Jolt physics world.
- `step(dt: float, substeps: int = 1) -> int` — Advance simulation by `dt` seconds across `substeps` substeps (GIL released). Returns Jolt step error bitmask (`0` on success).
- `reset() -> None` — Restore initial snapshot/poses, zero velocities/controls, and reset contact count.
- `optimize_broadphase() -> None` — Rebuild Jolt broadphase tree after adding bodies.
- `set_gravity(x: float, y: float, z: float) -> None` — Set gravity vector ($\text{m/s}^2$).
- `set_solver_config(config: SolverConfig) -> None` / `get_solver_config() -> SolverConfig` — Update or inspect solver settings.

### Scene Building & Lookups
- `add_ground_plane(z: float = 0.0, friction: float = 0.8, restitution: float = 0.0) -> None`
- `add_body(desc: BodyDesc) -> int` — Add rigid/static/kinematic body; returns `body_idx`. Raises `RuntimeError` if shape construction fails.
- `add_articulation(desc: ArticulationDesc) -> int` — Add articulated multibody; returns `art_idx`.
- `add_soft_body(desc: SoftBodyDesc) -> int` — Add deformable soft body; returns `sb_idx`.
- `add_site(desc: SiteDesc) -> int` — Attach a named frame (`SiteDesc`) to a body; returns `site_idx`.
- `add_articulation_site(art_idx: int, desc: SiteDesc) -> int` — Attach a site whose `body_idx` is local (`link_idx`) to articulation `art_idx`; returns `site_idx`.
- `body_id(name: str) -> int` / `joint_id(name: str) -> int` / `site_id(name: str) -> int` — Look up index by name (returns `-1` if not found).
- `site_body_idx(site_idx: int) -> int` — Return the parent body index (`body_idx`) for `site_idx`. Raises `IndexError`/`out_of_range` if invalid.
- `get_site_pose(site_idx: int) -> tuple[np.ndarray, np.ndarray]` — Return `(pos, quat_xyzw)` in world frame. Raises `IndexError`/`out_of_range` if invalid.
- `get_scene_metadata() -> dict` — Return `{"bodies": [...], "joints": [...], "soft_bodies": [...], "sites": [...]}`.

### State, Keyframes & Mocap
- `save_state() -> bytes` / `load_state(data: bytes) -> None` — Binary snapshot serialization (GIL released).
- `save_keyframe(name: str) -> None` / `load_keyframe(name: str) -> None` / `list_keyframes() -> list[str]` — Named in-memory reset snapshots (`load_keyframe` raises `KeyError`/`out_of_range` if unknown).
- `set_body_pose(body_idx: int, pos: Sequence[float], quat: Sequence[float]) -> None` — Teleport a body to `(pos, quat_xyzw)`.
- `set_mocap_pose(body_idx: int, pos: Sequence[float], quat: Sequence[float], dt: float = 0.0) -> None` — Move a kinematic body (`BodyDesc.is_kinematic=True`) to target pose over `dt`.

### Properties & Zero-Copy Buffers
- `nq: int`, `nv: int`, `nu: int`, `num_joints: int`, `num_bodies: int`, `num_articulations: int`, `num_soft_bodies: int`, `contact_count: int`, `articulation_nq(art_idx: int) -> int`, `articulation_nv(art_idx: int) -> int`
- `qpos`, `qvel`, `ctrl`, `qfrc_motor`, `joint_error` (`float32` 1D views)
- `body_pos` `(nb, 3)`, `body_quat` `(nb, 4)`, `body_linvel` `(nb, 3)`, `body_angvel` `(nb, 3)` (`float32` 2D views)
- `contacts` (`CONTACT_DTYPE` structured view of active contacts)

### Control, Dynamics & Kinematics
- `set_articulation_motor_config(art_idx: int, joint_idx: int, motor: MotorConfig) -> None`
- `apply_external_force(body_idx: int, force: Sequence[float], pos: Sequence[float] | None = None) -> None`
- `apply_external_torque(body_idx: int, torque: Sequence[float]) -> None`
- `calculate_ik(art_idx: int, link_idx: int, target_pos: Sequence[float], target_quat: Sequence[float] | None = None, max_iters: int = 64, tol: float = 1e-4, damping: float = 0.05) -> np.ndarray`
- `calculate_jacobian(art_idx: int, link_idx: int, local_point: Sequence[float] | None = None) -> np.ndarray` (`(6, nv)`)
- `calculate_mass_matrix(art_idx: int) -> np.ndarray` (`(nv, nv)`)
- `calculate_inverse_dynamics(art_idx: int, qpos: np.ndarray, qvel: np.ndarray, qacc: np.ndarray) -> np.ndarray` (`(nv,)`, full RNEA)

### Soft Bodies, Materials, Constraints & Queries
- `soft_body_vertices(sb_idx: int) -> np.ndarray` (`(V, 3)` `float32`), `soft_body_faces(sb_idx: int) -> np.ndarray` (`(F, 3)` `uint32`)
- `set_soft_body_vertex_inv_mass(sb_idx: int, vert_idx: int, inv_mass: float) -> None`, `set_soft_body_pressure(sb_idx: int, pressure: float) -> None`
- `change_dynamics(body_idx: int, mass=-1.0, friction=-1.0, restitution=-1.0, linear_damping=-1.0, angular_damping=-1.0) -> None`
- `set_contact_pair_properties(body1: int, body2: int, friction=-1.0, restitution=-1.0) -> None`, `clear_contact_pair_properties(body1: int, body2: int) -> None`
- `set_collision_filter_pair(body1: int, body2: int, enable: bool) -> None`, `set_collision_filter_group_mask(body_idx: int, group: int, mask: int) -> None`
- `add_constraint(desc: RuntimeConstraintDesc) -> int`, `remove_constraint(constraint_id: int) -> None`
- `get_aabb(body_idx: int) -> tuple[np.ndarray, np.ndarray]`
- `get_closest_points(body1: int, body2: int, max_dist: float = 0.5) -> list[ClosestPointResult]`
- `get_overlapping_objects(aabb_min: Sequence[float], aabb_max: Sequence[float]) -> list[int]`
- `get_joint_ft_sensor(art_idx: int) -> np.ndarray` (`(num_joints, 6)`), `get_imu(body_idx: int, include_gravity: bool = True) -> np.ndarray` (`(6,)`)
- `raycast_batch(starts: np.ndarray, directions: np.ndarray, max_dist: float = 10.0) -> np.ndarray` (`RAY_HIT_DTYPE`, `(M,)`)

---

## `joltsim.VecWorld`

`VecWorld(num_envs: int, num_threads: int = 0, config: SolverConfig = SolverConfig())` mirrors `World` with batched `(N, ...)` arrays and `env_idx`-scoped methods:
- **Counters:** `num_envs`, `num_threads`, `nq`, `nv`, `nu`, `num_joints`, `num_bodies`, `articulation_nq`, `articulation_nv`, `total_contact_count`, `contact_counts` (`(N,)` `uint32`).
- **Stepping & Resets (GIL released):** `step(dt, substeps=1)`, `reset_all()`, `reset_envs(env_ids)`, `save_state(env_idx)`, `load_state(env_idx, data)`.
- **Keyframes, Mocap & Scene:** `save_keyframe(name)`, `load_keyframe(name)`, `list_keyframes()`, `set_mocap_pose(env_idx, body_idx, pos, quat, dt=0.0)`, `set_body_poses(env_ids, body_idx, pos, quat)`, `add_articulation_site(art_idx, desc)`, `site_body_idx(site_idx)`, `get_site_pose(env_idx, site_idx)`, `get_aabb(env_idx, body_idx)`, `get_scene_metadata()`.
- **Config, Materials & Filters:** `set_gravity`, `set_solver_config`, `optimize_broadphase`, `set_articulation_motor_config`, `change_dynamics(env_idx, body_idx, ...)`, `set_contact_pair_properties`, `clear_contact_pair_properties`, `set_collision_filter_pair`, `set_collision_filter_group_mask`, `apply_external_force(env_ids, body_idx, forces)`, `apply_external_torque(env_ids, body_idx, torques)`.
- **Queries:** `calculate_ik(env_idx, art_idx, link_idx, ...)`, `raycast_batch(starts, directions, max_dist=10.0)` (`(M, 3)` or `(N, M, 3)` -> `(N, M)`).

---

## Python Modules (`autodoc`)

```{eval-rst}
.. autofunction:: joltsim.load_urdf
.. autofunction:: joltsim.load_mjcf
.. autofunction:: joltsim.load_sdf
.. autofunction:: joltsim.get_asset_path
.. autofunction:: joltsim.to_torch

.. autoclass:: joltsim.UrdfModel
   :members:
.. autoclass:: joltsim.MjcfModel
   :members:
.. autoclass:: joltsim.SdfModel
   :members:

.. automodule:: joltsim.camera
   :members:
   :undoc-members:

.. automodule:: joltsim.viewer
   :members:
   :undoc-members:

.. automodule:: joltsim.gym
   :members:

.. automodule:: joltsim.envs
   :members:

.. automodule:: joltsim.cli
   :members:
```
