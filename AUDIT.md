# JoltSim Production Readiness Audit (Verified Against Source)

This audit verifies every claim from the external review directly against the `JoltSim` codebase (`include/joltsim/`, `src/`, `python/joltsim/`, `web/src/`, `.github/workflows/wheels.yml`) and tracks remediation status.

**Current Status:** All **P0 (4/4)**, **P1 (9/9)**, **P2 (11/11)**, and **P3 (4/4)** items are **FIXED** and verified by [tests/test_audit_p0_p1.py](tests/test_audit_p0_p1.py) and [tests/test_audit_p2_p3.py](tests/test_audit_p2_p3.py) (67/67 total tests passing).

---

## Meta-Review: What Was Accurate vs. Misleading in the Pasted Notes

- **The middle reply ("No P0 blockers in the code you shared") was misled by truncation:** Because `web/package-lock.json` truncated `src/world.cpp`, that pass missed real P0/P1 defects in `src/world.cpp`, `src/vec_world.cpp`, and `python/joltsim/cli.py`.
- **The full audit findings are accurate and verified in source:** Every P0 and P1 item below was confirmed directly in the repository files (and note P0.3/P1.8/P1.9 overlap across both C++ and Python bindings).

---

## 1. Confirmed Defects

### P0 — Launch Blockers (All Fixed)

#### P0.1 `[FIXED]` Heap Buffer Overflow After Increasing `SolverConfig.max_contacts`
- **Location:** `src/world.cpp` (`World::set_solver_config`), `include/joltsim/sensors.hpp` (`WorldContactListener::set_max_contacts`), `src/vec_world.cpp` (`VecWorld::set_solver_config`, `VecWorld::gather_contacts`)
- **Original Issue:** `World::set_solver_config` overwrote `config_ = cfg` without reallocating `contacts_` or updating `contact_listener_->max_contacts_`, while `World::contact_count()` clamped against `config_.max_contacts` and `VecWorld::gather_contacts()` copied without clamping.
- **Implemented Fix:**
  - `World::set_solver_config` reallocates `contacts_` atomically when `cfg.max_contacts` changes, resets `contact_count_`, updates `contact_listener_->set_max_contacts(cfg.max_contacts)`, and preserves init-time `PhysicsSystem` capacities (`max_bodies`, `max_body_pairs`, `max_contact_constraints`, `num_body_mutexes`, `temp_allocator_mb`).
  - `VecWorld::set_solver_config` reallocates `contacts_` to `num_envs * cfg.max_contacts` and updates `max_contacts_per_env_`; `VecWorld::gather_contacts` clamps per-env copies to remaining buffer capacity.
- **Verified By:** `tests/test_audit_p0_p1.py::test_p0_1_set_solver_config_raises_max_contacts_world_and_vec`.

#### P0.2 `[FIXED]` Deterministic Self-Deadlock & Unlocked Dereference in `World::add_constraint` / `World::get_closest_points`
- **Location:** `src/world.cpp` (`World::add_constraint`, `World::get_closest_points`)
- **Original Issue:** Sequential nested `JPH::BodyLockWrite` / `BodyLockRead` calls could deadlock on a single thread when two `BodyID`s hashed to the same Jolt mutex bucket (>64 bodies), and `add_constraint` released locks before `Create(*b1, *b2)`.
- **Implemented Fix:** Replaced with `JPH::BodyLockMultiWrite` (held through constraint creation, released before `AddConstraint`) and `JPH::BodyLockMultiRead` in `World::get_closest_points`.
- **Verified By:** `tests/test_audit_p0_p1.py::test_p0_2_add_constraint_and_closest_points_no_deadlock`.

#### P0.3 `[FIXED]` Unchecked Bounds Across Native Entry Points
- **Location:** `src/world.cpp` (`World::add_soft_body`, `World::add_articulation`, `World::articulation_nq`, `World::articulation_nv`), `src/python/module.cpp` (`calculate_inverse_dynamics`, `calculate_ik`)
- **Original Issue:** Missing vertex-index bounds check (`< nv`) in `add_soft_body`, missing `max_bodies` check prior to `world_group_filter_` mutation in `add_articulation`, and unchecked `qpos.shape(0)` / `q_init->shape(0)` against `art.nq`.
- **Implemented Fix:**
  - `World::add_soft_body` checks `v0 >= nv || v1 >= nv || v2 >= nv` and throws `std::out_of_range`.
  - `World::add_articulation` validates `body_ids_.size() + n_links <= config_.max_bodies` and joint link indices up front before mutating any state.
  - Added `World::articulation_nq` / `articulation_nv` (and `VecWorld` equivalents) and enforced `qpos >= nq`, `qvel/qacc >= nv`, and `q_init >= nq` in `module.cpp`.
- **Verified By:** `tests/test_audit_p0_p1.py::test_p0_3_bounds_checks_soft_body_articulation_id_ik`.

#### P0.4 `[FIXED]` Guaranteed `AttributeError` in `joltsim studio --mjcf`
- **Location:** `python/joltsim/cli.py` (`_cmd_studio`), `python/joltsim/mjcf.py` (`MjcfModel`)
- **Original Issue:** `_cmd_studio` iterated `model.articulations` and `model.bodies` instead of `model.desc`.
- **Implemented Fix:** Replaced with `art_idx = world.add_articulation(model.desc)` and `model.attach_sites(world, art_idx)`.
- **Verified By:** `tests/test_audit_p0_p1.py::test_p0_4_and_p1_8_mjcf_sites_after_ground_and_cli_mjcf`.

---

### P1 — High (All Fixed)

#### P1.1 `[FIXED]` Uncaught Worker Exceptions Abort Process via `std::terminate()`
- **Location:** `include/joltsim/vec_world.hpp`, `src/vec_world.cpp` (`VecWorld::worker_loop`, `VecWorld::step`, `VecWorld::raycast_batch`)
- **Implemented Fix:** Wrapped worker task execution in `try/catch (...)`, captured `std::exception_ptr` (`worker_exception_`) under `mutex_`, decremented `active_workers_` and notified `cv_done_` unconditionally, and rethrew on the caller thread after the barrier.
- **Verified By:** `tests/test_audit_p0_p1.py::test_p1_1_vec_world_worker_exception_propagates`.

#### P1.2 `[FIXED]` Control-State Desync in `VecWorld::save_keyframe`, `load_keyframe`, and `save_state`
- **Location:** `src/vec_world.cpp` (`VecWorld::save_state`, `VecWorld::save_keyframe`, `VecWorld::load_keyframe`)
- **Implemented Fix:** Flushed `VecWorld::ctrl_` into `worlds_[i]->ctrl_data()` before `save_state()` / `save_keyframe()`, and restored `ctrl_` from `worlds_[env]->ctrl_data()` in `load_keyframe()`.
- **Verified By:** `tests/test_audit_p0_p1.py::test_p1_2_vec_world_keyframe_and_save_state_preserve_ctrl`.

#### P1.3 `[FIXED]` Partial-Construction State Corruption on Exception
- **Location:** `src/world.cpp` (`World::add_articulation`, `World::load_state`)
- **Implemented Fix:**
  - `World::add_articulation` pre-builds all link shapes before mutating world state and rolls back created bodies, constraints, and filter entries if an exception occurs mid-construction.
  - `World::load_state` parses and validates the header, `ctrl_len`, joint counts, and total byte length into temporaries before calling `physics_system_->RestoreState(...)`.
- **Verified By:** `tests/test_audit_p0_p1.py::test_p1_3_rollback_on_bad_articulation_and_bad_load_state`.

#### P1.4 `[FIXED]` Dangling NumPy Views on `raycast_batch` Capacity Growth
- **Location:** `src/python/module.cpp` (`make_rayhit_copy_1d`, `make_rayhit_copy_2d`)
- **Implemented Fix:** Replaced internal-buffer views with freshly allocated owned NumPy structured arrays populated via `memcpy`, preventing use-after-free when subsequent `raycast_batch` calls grow `ray_hits_`.
- **Verified By:** `tests/test_audit_p0_p1.py::test_p1_4_raycast_batch_returns_owned_arrays`.

#### P1.5 `[FIXED]` `NaN` / Non-Positive `dt` and `NaN` `ctrl` Poison Physics Silently
- **Location:** `src/world.cpp` (`World::step_with`), `src/articulation.cpp` (`ArticulationRuntime::apply_controls`)
- **Implemented Fix:** Added `if (!std::isfinite(dt) || dt <= 0.0f) throw std::invalid_argument(...)` in `World::step_with`, and skipped non-finite motor targets (`if (!std::isfinite(target)) continue;`) in `ArticulationRuntime::apply_controls`.
- **Verified By:** `tests/test_audit_p0_p1.py::test_p1_5_step_dt_and_nan_ctrl_guarded`.

#### P1.6 `[FIXED]` Manual CI `workflow_dispatch` Publishes Directly to Live PyPI
- **Location:** `.github/workflows/wheels.yml` (`on.workflow_dispatch`, `jobs.publish.if`)
- **Implemented Fix:** Added a `publish` boolean `workflow_dispatch` input defaulting to `false` and updated `publish.if` to `startsWith(github.ref, 'refs/tags/v') || (github.event_name == 'workflow_dispatch' && inputs.publish)`.

#### P1.7 `[FIXED]` Silent CPU-vs-CUDA Memory Aliasing Divergence in `to_torch`
- **Location:** `python/joltsim/torch_bridge.py` (`to_torch`)
- **Implemented Fix:** Added `copy: bool = True` defaulting to `True` (`cpu_tensor.clone()` on CPU paths) so CPU fallback tensors match CUDA snapshot semantics unless `copy=False` is explicitly passed.
- **Verified By:** `tests/test_audit_p0_p1.py::test_p1_7_to_torch_cpu_defaults_to_non_aliasing_copy`.

#### P1.8 `[FIXED]` Articulation-Local `body_idx` on MJCF `<site>`s
- **Location:** `include/joltsim/world.hpp`, `src/world.cpp` (`World::add_articulation_site`), `include/joltsim/vec_world.hpp`, `src/vec_world.cpp`, `python/joltsim/mjcf.py` (`MjcfModel.attach_sites`), `src/python/module.cpp`
- **Implemented Fix:** Added `World::add_articulation_site(art_idx, desc)` / `VecWorld::add_articulation_site(art_idx, desc)` and `MjcfModel.attach_sites(world, art_idx)` to resolve articulation-local `SiteDesc.body_idx` using `art.body_idx_base` while preserving `add_site` compatibility.
- **Verified By:** `tests/test_audit_p0_p1.py::test_p0_4_and_p1_8_mjcf_sites_after_ground_and_cli_mjcf`.

#### P1.9 `[FIXED]` CSWSH & Unbounded Frame Size on `ViewerServer`
- **Location:** `python/joltsim/viewer/server.py` (`ViewerServer._is_allowed_origin`, `_process_request`, `_run_async`, `start`)
- **Implemented Fix:** Validated `Origin` headers on `Upgrade: websocket` requests (allowing absent `Origin` for non-browser clients, loopback hosts, or configured non-wildcard `self.host`; returning HTTP `403` otherwise) and set `max_size=1_048_576` on both `websockets.serve()` calls.
- **Verified By:** `tests/test_audit_p0_p1.py::test_p1_9_viewer_websocket_origin_and_max_size`.

---

### P2 — Medium (All Fixed)
1. `[FIXED]` **Redundant $O(nv^2)$ mass-matrix solve & stale docstring in `calculate_inverse_dynamics` (`src/python/module.cpp`):** Replaced `calculate_mass_matrix` lookup with `articulation_nq` / `articulation_nv` and updated docstring to describe full RNEA.
2. `[FIXED]` **GIL release parity (`src/python/module.cpp` vs. `docs/architecture/threading.md`):** Added `nb::gil_scoped_release` to `World::save_state`/`load_state` and `VecWorld::reset_all`/`reset_envs`/`save_state`/`load_state` (`tests/test_audit_p2_p3.py::test_p2_2_gil_release_state_and_reset_bindings`).
3. `[FIXED]` **Benchmarks portability (`benchmarks/bench_throughput.py`):** Replaced hardcoded `ROOT / "bullet3/..."` paths with `joltsim.get_asset_path(...)` and `pybullet_data.getDataPath()` (`test_p2_3_benchmark_uses_bundled_and_pybullet_data_paths`).
4. `[FIXED]` **Floating-base & spherical-joint RNEA (`src/ik.cpp`, `include/joltsim/ik.hpp`):** Implemented floating-base root pose/velocity/acceleration wrench recursion (`tau[0..5]`) and 3-DoF `Spherical` joint velocity/torque recursion (`test_p2_4_rnea_floating_base_and_spherical_joint`).
5. `[FIXED]` **Collision filter drift & duplicate pairs (`include/joltsim/world.hpp`, `src/world.cpp`):** Replaced `explicit_disabled_pairs_` vector with deduplicated `std::unordered_set<uint64_t>` and applied `apply_collision_filters_for_new_body` in `add_body` and `add_articulation` (`test_p2_5_collision_filter_applies_to_newly_added_bodies_and_deduplicates`).
6. `[FIXED]` **`RuntimeConstraintDesc.max_force` (`include/joltsim/world.hpp`, `src/world.cpp`):** Enforced linear constraint break threshold (`lambda_len / dt > max_force`) across `Fixed`, `Point`, `Hinge`, and `Slider` constraints in `World::step_with` (`test_p2_6_runtime_constraint_max_force_breaks_when_exceeded`).
7. `[FIXED]` **MJCF `<inertial>` `pos`/`diaginertia`/`fullinertia` (`python/joltsim/mjcf.py`):** Parsed explicit `<inertial>` `pos`, orientation, `diaginertia`, and `fullinertia` into `BodyDesc.com_offset` and `BodyDesc.inertia_3x3` (`test_p2_7_mjcf_explicit_inertial_pos_diag_and_fullinertia`).
8. `[FIXED]` **`site_idx`-mounted camera optical flow (`python/joltsim/camera.py`):** Resolved parent `body_idx` from scene site metadata so `cam_linvel` and `cam_angvel` include rigid-body lever-arm velocity (`test_p2_8_site_mounted_camera_computes_non_zero_velocity_and_flow`).
9. `[FIXED]` **Studio server & asset path containment (`python/joltsim/viewer/server.py`, `assets.py`, `urdf.py`):** Cached actuated `qpos` indices (`_get_actuated_qpos_indices`) for floating-base robots, cached `pick_demo` body IDs, switched static serving to `is_relative_to`, logged/isolated malformed JSON messages in `_ws_handler`, and enforced root containment in `get_asset_path` / `_resolve_mesh_path` (`test_p2_9_viewer_floating_base_qpos_slicing_and_http_containment`, `test_p2_path_traversal_guards_and_web_static_built`).
10. `[FIXED]` **Studio Web UI (`web/src/` & rebuilt `python/joltsim/viewer/static`):** Validated expected byte length in `parseBinaryFrame` (`web/src/types/protocol.ts`), added `try/catch` in `useJoltSocket.ts`, disposed all Three.js geometries on cleanup (`SceneMeshes.tsx`, `Overlays3D.tsx`), and guarded `MediaRecorder` `mimeType` + delayed `URL.revokeObjectURL` (`App.tsx`). Built cleanly with `tsc -b && vite build`.
11. `[FIXED]` **CI workflow hardening (`.github/workflows/wheels.yml`):** Added top-level `permissions: contents: read` and expanded `CIBW_TEST_REQUIRES` / `CIBW_TEST_COMMAND` to run the full `tests/` suite. *(Note: external GitHub Action tags `@v4`/`@v5`/`@v2.22`/`@release/v1` were kept cleanly rather than guessing unverified commit SHAs offline.)*

---

### P3 — Low (All Fixed)
1. `[FIXED]` Added `static_assert(std::is_trivially_copyable_v<T>);` and `static_cast<void*>` memset casts to `include/joltsim/aligned_buffer.hpp`.
2. `[FIXED]` Updated comments/declarations in `include/joltsim/ik.hpp` (full RNEA) and `include/joltsim/world.hpp` (`add_ground_plane(float z = 0.0f, ...)`).
3. `[FIXED]` Removed unused `group_id` in `src/world.cpp` and wired the `connected` badge (`Live`/`Offline`) in `web/src/components/TransportBar.tsx`.
4. `[FIXED]` Pinned `JoltPhysics` in `CMakeLists.txt` to commit `cf16769bb0ede9c45d57d06068ff0689e9702f5c` (`v5.7.0`) and guarded `CMP0169`.


---

## Round 2 Adversarial Audit Remediation (Verified)

All Round 2 launch blockers, high-priority regressions, and medium/low hardening items have been resolved and verified with `pytest` (**79/79 passing**) and `sphinx-build -W` (**0 warnings**):

### P0 — Launch Blockers (All Fixed)
1. `[FIXED]` **Mesh triangle OOB heap read & non-static validation (`src/world.cpp`):** Added vertex-index range validation for `ShapeType::Mesh` in `build_single_shape` and rejected `Mesh`/`HeightField` shapes on dynamic bodies (`test_r2_p0_1_mesh_oob_and_nonstatic_rejected`).
2. `[FIXED]` **Self-link & cyclic articulation guards (`src/world.cpp`, `src/ik.cpp`):** Rejected `parent_link_idx == child_link_idx` in `World::add_articulation` and added visited tracking (`std::invalid_argument` on cycles) in `solve_dls_ik`, `compute_link_jacobian_world`, and `compute_inverse_dynamics` (`test_r2_p0_2_self_link_and_cycle_articulation_rejected`).

### P1 — High (All Fixed)
1. `[FIXED]` **Retained NumPy buffer view UAF (`include/joltsim/aligned_buffer.hpp`, `world.hpp`, `vec_world.hpp`, `sensors.hpp`, `src/python/module.cpp`):** Converted `World`, `VecWorld`, `SoftBodyRuntime`, and `WorldContactListener` array backing buffers to `SharedBuffer<T, Alignment>` (`std::shared_ptr`) with nanobind capsule owners and `nb::rv_policy::automatic` on `.def_prop_ro` array views (`test_r2_p1_1_retained_views_survive_realloc`).
2. `[FIXED]` **Breakable constraint `reset()` regression (`src/world.cpp`):** Switched `max_force` break handling to `SetEnabled(false)` (preserving Jolt constraint state across `RestoreState`), cleared `has_initial_snapshot_` in `add_constraint`/`remove_constraint`, checked `RestoreState` return status, and re-enabled runtime constraints on `World::reset()` (`test_r2_p1_2_breakable_constraint_reset_restores_cleanly`).
3. `[FIXED]` **ViewerServer broadcast, bind error propagation & port origin (`python/joltsim/viewer/server.py`):** Switched WebSocket broadcast to concurrent `asyncio.gather` + `0.25s` timeout, propagated startup bind errors immediately from `start(block=False)`, and checked `Origin` port when `_actual_port > 0` (`test_r2_p1_3_viewer_server_bind_error_and_ik_floating_base`).
4. `[FIXED]` **Zero-copy `site_body_idx` (`world.hpp`, `world.cpp`, `vec_world.hpp`, `vec_world.cpp`, `src/python/module.cpp`, `python/joltsim/camera.py`, `docs/api/python.md`):** Exposed `World.site_body_idx` / `VecWorld.site_body_idx` and removed per-frame `get_scene_metadata()` mesh copies from `camera.get_camera_image` (`test_r2_p1_4_site_body_idx_and_optical_flow`).
5. `[FIXED]` **`NaN`/`Inf`, static mocap, and inverted joint limits (`src/world.cpp`):** Added finiteness checks on `force`, `torque`, `pos`, `quat`, `mass`, `friction`, `restitution`, `damping`, and `dt`; rejected `is_static` bodies in `set_mocap_pose`; and rejected non-finite or `lower_limit > upper_limit` joint limits (`test_r2_p1_5_nan_inf_and_inverted_limits_guards`).
6. `[FIXED]` **Soft-body raycast/contact tag collision with `body_idx == 0` (`sensors.hpp`, `sensors.cpp`, `world.cpp`, `camera.py`):** Tagged soft bodies via `kSoftBodyUserDataTag` (`0x80000000ULL`), mapped soft ray hits to `-2 - sb_idx`, set contact flag bit `4`, and updated `_shade_hits` to shade `seg != -1` (`test_r2_p1_6_soft_body_tag_vs_ground_zero`).

### P2 & P3 — Medium & Low (All Fixed)
- `[FIXED]` `solve_ik` actuated `qpos_offset`/`ctrl_offset` mapping and clamped `selected_env` in `ViewerServer` (`python/joltsim/viewer/server.py`).
- `[FIXED]` Floating-base & spherical columns in `compute_link_jacobian_world`, spherical RNEA angular acceleration in world frame, and `safe_normalize_quat` (`src/ik.cpp`, `test_r2_p2_2_spherical_rnea_and_floating_base_jacobian_mass`).
- `[FIXED]` Portable SIMD CMake toggle (`JOLTSIM_PORTABLE_SIMD`, `.github/workflows/wheels.yml` — *CI workflow execution on remote runners not verified locally*).
- `[FIXED]` URDF standard ROS `../meshes` package allowance + zero-diagonal inertia fallback (`python/joltsim/urdf.py`), MJCF root free-joint parity (`mjcf.py`), and SDF `world` fixed joints & `<static>` articulated models (`sdf.py`, `test_r2_p2_4_urdf_ros_meshes_and_sdf_world_joint`).
- `[FIXED]` Normalized `torch.device(device)` in `to_torch` (`python/joltsim/torch_bridge.py`, `test_r2_p2_5_to_torch_device_variants`).
- `[FIXED]` Web Studio fixes (`web/src/components/SceneMeshes.tsx`, `Overlays3D.tsx`, `Viewport3D.tsx`, `App.tsx`) and rebuilt static assets (`python/joltsim/viewer/static`).
- `[FIXED]` `VecWorld` worker rollback on spawn failure, `reset_envs`/`set_body_poses` bounds checks, and atomic two-phase `load_state` (`src/vec_world.cpp`, `test_r2_p2_7_vecworld_oob_and_atomic_load_state`).
- `[FIXED]` $O(H)$ `GetUserData` lookup in `get_overlapping_objects` (`src/world.cpp`) and body-count scaling in `ClutteredGrasp` (`python/joltsim/envs/cluttered_grasp.py`).
