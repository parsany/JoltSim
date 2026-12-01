diff --git a/.github/workflows/wheels.yml b/.github/workflows/wheels.yml
new file mode 100644
index 0000000..65daffb
--- /dev/null
+++ b/.github/workflows/wheels.yml
@@ -0,0 +1,33 @@
+name: Build Wheels
+
+on:
+  push:
+    tags:
+      - "v*"
+  pull_request:
+  workflow_dispatch:
+
+jobs:
+  build_wheels:
+    name: Build wheels on ${{ matrix.os }}
+    runs-on: ${{ matrix.os }}
+    strategy:
+      fail-fast: false
+      matrix:
+        os: [ubuntu-24.04, macos-14, windows-2022]
+
+    steps:
+      - uses: actions/checkout@v4
+
+      - name: Build wheels
+        uses: pypa/cibuildwheel@v2.22
+        env:
+          CIBW_BUILD: "cp310-* cp311-* cp312-* cp313-*"
+          CIBW_SKIP: "*-musllinux* *-win32"
+          CIBW_TEST_REQUIRES: "pytest numpy"
+          CIBW_TEST_COMMAND: "pytest {project}/tests/test_world_basics.py {project}/tests/test_urdf_panda.py"
+
+      - uses: actions/upload-artifact@v4
+        with:
+          name: wheels-${{ matrix.os }}
+          path: ./wheelhouse/*.whl
diff --git a/CMakeLists.txt b/CMakeLists.txt
index 08d235d..5f79df2 100644
--- a/CMakeLists.txt
+++ b/CMakeLists.txt
@@ -9,12 +9,25 @@ set(CMAKE_POSITION_INDEPENDENT_CODE ON)
 option(JOLTSIM_DOUBLE_PRECISION "Use double precision math in JoltPhysics" OFF)
 option(JOLTSIM_CROSS_PLATFORM_DETERMINISTIC "Enable cross-platform determinism in JoltPhysics" ON)
 
-# Resolve local workspace JoltPhysics first (no network FetchContent during local builds)
+# Resolve local workspace JoltPhysics first, then extern/JoltPhysics, then FetchContent v5.7.0
 if(NOT JOLTSIM_JOLT_DIR)
   if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/../JoltPhysics/Build/CMakeLists.txt")
     set(JOLTSIM_JOLT_DIR "${CMAKE_CURRENT_LIST_DIR}/../JoltPhysics" CACHE PATH "Path to JoltPhysics root")
+  elseif(EXISTS "${CMAKE_CURRENT_LIST_DIR}/extern/JoltPhysics/Build/CMakeLists.txt")
+    set(JOLTSIM_JOLT_DIR "${CMAKE_CURRENT_LIST_DIR}/extern/JoltPhysics" CACHE PATH "Path to JoltPhysics root")
   else()
-    message(FATAL_ERROR "JOLTSIM_JOLT_DIR not set and ../JoltPhysics not found.")
+    include(FetchContent)
+    FetchContent_Declare(
+      JoltPhysics
+      GIT_REPOSITORY https://github.com/jrouwe/JoltPhysics.git
+      GIT_TAG v5.7.0
+      GIT_SHALLOW TRUE
+    )
+    FetchContent_GetProperties(JoltPhysics)
+    if(NOT joltphysics_POPULATED)
+      FetchContent_Populate(JoltPhysics)
+    endif()
+    set(JOLTSIM_JOLT_DIR "${joltphysics_SOURCE_DIR}" CACHE PATH "Path to JoltPhysics root")
   endif()
 endif()
 
diff --git a/README.md b/README.md
index cb6ce47..f16c014 100644
--- a/README.md
+++ b/README.md
@@ -1,5 +1,66 @@
-# Pyjolt
-Python bindings for Jolt physics!
+# JoltSim
 
-check here (for now, its MIT license, okay):
-https://github.com/Evilpasture/Culverin
+A lightweight, `pip install`-able C++17 + Python (`nanobind`) robotics and reinforcement learning simulator powered by **Jolt Physics (v5.7.0)**.
+
+JoltSim targets CPU-first robotics prototyping, vectorized parallel RL rollouts (`VecWorld` / `gymnasium.vector.VectorEnv`), cluttered multi-body scenes, and optional async CUDA policy training via pinned host memory.
+
+## Key Features
+- **Multi-core vectorized stepping:** `VecWorld` steps $N$ isolated `PhysicsSystem` worlds in parallel across a persistent C++ thread pool with the Python GIL released.
+- **Zero-copy NumPy & CUDA bridge:** 64-byte aligned contiguous `qpos`, `qvel`, `ctrl`, `qfrc_motor`, `joint_error`, `body_pos`, `body_quat`, `contacts` (`CONTACT_DTYPE`), and `raycast_batch` (`RAY_HIT_DTYPE`) views, plus `joltsim.to_torch(arr, device="cuda")` (with `torch` and `gymnasium` strictly optional).
+- **Robotics-first joints & kinematics:** `SixDOFConstraint` implicit PD motors, explicit `MassProperties` & `OffsetCenterOfMassShape` link-frame alignment, URDF (`load_urdf`) + MJCF (`load_mjcf`) loaders, damped least-squares `calculate_ik()`, and `save_state()`/`load_state()`.
+- **Rigid-soft hybrid physics:** Jolt `SoftBodySharedSettings` / `SoftBodyCreationSettings` with zero-copy `(V, 3)` vertex views.
+
+## Installation
+
+```bash
+pip install -e .
+# With Gymnasium VectorEnv & PyTorch CUDA RL extras:
+pip install -e ".[rl]"
+```
+
+## Quickstart
+
+### Load a URDF / MJCF & Step Parallel Environments
+```python
+import numpy as np
+import joltsim
+
+model = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
+vw = joltsim.VecWorld(num_envs=32)
+vw.add_ground_plane(z=-0.01)
+vw.add_articulation(model.desc)
+vw.optimize_broadphase()
+
+vw.ctrl[:] = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)
+for _ in range(120):
+    vw.step(1.0 / 60.0, substeps=4)
+
+print("qpos shape:", vw.qpos.shape, "max joint sep (mm):", np.max(vw.joint_error) * 1000.0)
+```
+
+### Gymnasium `VectorEnv` & Inverse Kinematics
+```python
+import joltsim
+import joltsim.envs as jenvs
+
+env = jenvs.make("PandaReach-v0", num_envs=32)
+obs, _ = env.reset(seed=0)
+obs, rewards, terminated, truncated, infos = env.step(env.action_space.sample())
+
+# Damped Least-Squares IK on World
+w = joltsim.World()
+w.add_articulation(model.desc)
+q_sol = w.calculate_ik(0, len(model.link_names) - 3, target_pos=[0.45, 0.20, 0.45])
+```
+
+## Benchmarks vs. PyBullet (16-core `x86_64`, `dt=1/60s`, `substeps=4` / `240 Hz`)
+
+| Scene | Envs | JoltSim (steps/s) | PyBullet-1Proc | PyBullet-MultiProc (16w) | Speedup vs MP |
+| --- | ---: | ---: | ---: | ---: | ---: |
+| `panda` (9 DoF) | 32 | 66,936 | — | 36,797 | 1.82x |
+| `panda` (9 DoF) | 64 | 61,474 | — | 17,029 | 3.61x |
+| `a1` (12 DoF) | 32 | 37,958 | — | 12,500 | 3.04x |
+| `clutter` (Panda + 100 objs) | 64 | 10,869 | — | 1,676 | **6.48x** |
+
+- **Stability:** Franka Panda steady-state joint anchor separation is **0.037–0.046 mm** across 0x–20x payloads; Unitree A1 10s stand+trot steady separation is **0.390 mm**.
+- **CUDA PPO (`PandaReach-v0`, 32 envs, RTX 3070 Ti):** **8,594 SPS** end-to-end (`examples/train_ppo.py`).
diff --git a/diff.md b/diff.md
deleted file mode 100644
index 9c00f2b..0000000
--- a/diff.md
+++ /dev/null
@@ -1,2412 +0,0 @@
-diff --git a/CMakeLists.txt b/CMakeLists.txt
-index 85974d9..08d235d 100644
---- a/CMakeLists.txt
-+++ b/CMakeLists.txt
-@@ -49,6 +49,8 @@ find_package(nanobind CONFIG REQUIRED)
- nanobind_add_module(_core
-   src/jolt_context.cpp
-   src/articulation.cpp
-+  src/sensors.cpp
-+  src/ik.cpp
-   src/world.cpp
-   src/vec_world.cpp
-   src/python/module.cpp
-diff --git a/examples/train_ppo.py b/examples/train_ppo.py
-new file mode 100644
-index 0000000..6bc4d70
---- /dev/null
-+++ b/examples/train_ppo.py
-@@ -0,0 +1,144 @@
-+#!/usr/bin/env python3
-+"""Minimal PyTorch PPO smoke test running CPU JoltSim rollouts with CUDA policy updates."""
-+
-+from __future__ import annotations
-+
-+import argparse
-+import time
-+
-+import numpy as np
-+import torch
-+import torch.nn as nn
-+from torch.distributions import Normal
-+
-+import joltsim
-+import joltsim.envs as jenvs
-+
-+
-+class ActorCritic(nn.Module):
-+    def __init__(self, obs_dim: int, act_dim: int) -> None:
-+        super().__init__()
-+        self.net = nn.Sequential(
-+            nn.Linear(obs_dim, 128),
-+            nn.Tanh(),
-+            nn.Linear(128, 128),
-+            nn.Tanh(),
-+        )
-+        self.mu = nn.Linear(128, act_dim)
-+        self.log_std = nn.Parameter(torch.zeros(act_dim))
-+        self.v = nn.Linear(128, 1)
-+
-+    def forward(self, x: torch.Tensor):
-+        h = self.net(x)
-+        return self.mu(h), self.v(h).squeeze(-1)
-+
-+    def act(self, x: torch.Tensor):
-+        mu, val = self(x)
-+        std = torch.exp(self.log_std.clamp(-4.0, 1.0))
-+        dist = Normal(mu, std)
-+        a = dist.sample()
-+        logp = dist.log_prob(a).sum(dim=-1)
-+        return a, logp, val
-+
-+
-+def main() -> None:
-+    parser = argparse.ArgumentParser()
-+    parser.add_argument("--env", type=str, default="PandaReach-v0")
-+    parser.add_argument("--num-envs", type=int, default=32)
-+    parser.add_argument("--rollout-steps", type=int, default=64)
-+    parser.add_argument("--total-steps", type=int, default=32768)
-+    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
-+    parser.add_argument("--lr", type=float, default=3e-4)
-+    args = parser.parse_args()
-+
-+    device = args.device
-+    if device.startswith("cuda") and not torch.cuda.is_available():
-+        print("CUDA not available, falling back to CPU")
-+        device = "cpu"
-+
-+    env = jenvs.make(args.env, num_envs=args.num_envs)
-+    obs_dim = env.single_observation_space.shape[0]
-+    act_dim = env.single_action_space.shape[0]
-+
-+    model = ActorCritic(obs_dim, act_dim).to(device)
-+    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
-+
-+    obs_np, _ = env.reset(seed=0)
-+    obs = joltsim.to_torch(obs_np, device=device)
-+
-+    n_envs = args.num_envs
-+    T = args.rollout_steps
-+    num_updates = max(1, args.total_steps // (n_envs * T))
-+
-+    t_start = time.perf_counter()
-+    completed_returns = []
-+
-+    for upd in range(1, num_updates + 1):
-+        buf_obs = torch.zeros((T, n_envs, obs_dim), device=device)
-+        buf_act = torch.zeros((T, n_envs, act_dim), device=device)
-+        buf_logp = torch.zeros((T, n_envs), device=device)
-+        buf_rew = torch.zeros((T, n_envs), device=device)
-+        buf_done = torch.zeros((T, n_envs), device=device)
-+        buf_val = torch.zeros((T, n_envs), device=device)
-+
-+        for t in range(T):
-+            with torch.no_grad():
-+                act, logp, val = model.act(obs)
-+            act_np = act.cpu().numpy()
-+            next_obs_np, rew_np, term_np, trunc_np, infos = env.step(act_np)
-+            if "episode_returns" in infos:
-+                completed_returns.extend(infos["episode_returns"].tolist())
-+
-+            buf_obs[t] = obs
-+            buf_act[t] = act
-+            buf_logp[t] = logp
-+            buf_val[t] = val
-+            buf_rew[t] = joltsim.to_torch(rew_np, device=device)
-+            buf_done[t] = joltsim.to_torch(np.logical_or(term_np, trunc_np).astype(np.float32), device=device)
-+            obs = joltsim.to_torch(next_obs_np, device=device)
-+
-+        with torch.no_grad():
-+            _, next_val = model(obs)
-+
-+        # GAE
-+        adv = torch.zeros_like(buf_rew)
-+        last_gae = torch.zeros(n_envs, device=device)
-+        gamma, lam = 0.99, 0.95
-+        for t in reversed(range(T)):
-+            next_nonterminal = 1.0 - buf_done[t]
-+            next_v = next_val if t == T - 1 else buf_val[t + 1]
-+            delta = buf_rew[t] + gamma * next_v * next_nonterminal - buf_val[t]
-+            last_gae = delta + gamma * lam * next_nonterminal * last_gae
-+            adv[t] = last_gae
-+        ret = adv + buf_val
-+        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
-+
-+        b_obs = buf_obs.reshape(-1, obs_dim)
-+        b_act = buf_act.reshape(-1, act_dim)
-+        b_logp = buf_logp.reshape(-1)
-+        b_adv = adv.reshape(-1)
-+        b_ret = ret.reshape(-1)
-+
-+        for _ in range(4):
-+            mu, v_pred = model(b_obs)
-+            std = torch.exp(model.log_std.clamp(-4.0, 1.0))
-+            dist = Normal(mu, std)
-+            new_logp = dist.log_prob(b_act).sum(dim=-1)
-+            ratio = torch.exp(new_logp - b_logp)
-+            pg_loss = -torch.min(ratio * b_adv, torch.clamp(ratio, 0.8, 1.2) * b_adv).mean()
-+            v_loss = 0.5 * ((v_pred - b_ret) ** 2).mean()
-+            loss = pg_loss + 0.5 * v_loss
-+            opt.zero_grad()
-+            loss.backward()
-+            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
-+            opt.step()
-+
-+        if upd % 4 == 0 or upd == num_updates:
-+            elapsed = time.perf_counter() - t_start
-+            sps = (upd * n_envs * T) / elapsed
-+            mean_ret = float(np.mean(completed_returns[-32:])) if completed_returns else float("nan")
-+            print(f"[upd {upd:3d}/{num_updates}] steps={upd*n_envs*T:6d} | SPS={sps:8.1f} | mean_ret={mean_ret:7.2f} | device={device}")
-+
-+
-+if __name__ == "__main__":
-+    main()
-diff --git a/include/joltsim/ik.hpp b/include/joltsim/ik.hpp
-new file mode 100644
-index 0000000..4bfe64c
---- /dev/null
-+++ b/include/joltsim/ik.hpp
-@@ -0,0 +1,25 @@
-+#pragma once
-+
-+#include "joltsim/articulation.hpp"
-+
-+#include <Jolt/Jolt.h>
-+#include <Jolt/Physics/PhysicsSystem.h>
-+
-+#include <cstdint>
-+#include <vector>
-+
-+namespace joltsim {
-+
-+/// Damped Least-Squares Inverse Kinematics on an articulation kinematic chain.
-+std::vector<float> solve_dls_ik(const JPH::PhysicsSystem& sys,
-+                                const ArticulationRuntime& art,
-+                                uint32_t target_link_idx,
-+                                const float target_pos[3],
-+                                const float* target_quat_xyzw,
-+                                const float* q_init,
-+                                const float* qpos_world,
-+                                int max_iters,
-+                                float tol,
-+                                float damping);
-+
-+} // namespace joltsim
-diff --git a/include/joltsim/sensors.hpp b/include/joltsim/sensors.hpp
-new file mode 100644
-index 0000000..1882978
---- /dev/null
-+++ b/include/joltsim/sensors.hpp
-@@ -0,0 +1,73 @@
-+#pragma once
-+
-+#include "joltsim/aligned_buffer.hpp"
-+#include "joltsim/types.hpp"
-+
-+#include <Jolt/Jolt.h>
-+#include <Jolt/Physics/Collision/ContactListener.h>
-+#include <Jolt/Physics/PhysicsStepListener.h>
-+
-+#include <atomic>
-+#include <cstdint>
-+
-+namespace JPH {
-+class PhysicsSystem;
-+}
-+
-+namespace joltsim {
-+
-+class WorldStepListener final : public JPH::PhysicsStepListener {
-+public:
-+    explicit WorldStepListener(std::atomic<uint32_t>* contact_count)
-+        : contact_count_(contact_count) {}
-+
-+    void OnStep(const JPH::PhysicsStepListenerContext& inContext) override;
-+
-+private:
-+    std::atomic<uint32_t>* contact_count_;
-+};
-+
-+class WorldContactListener final : public JPH::ContactListener {
-+public:
-+    WorldContactListener(uint32_t env_id,
-+                         AlignedBuffer<ContactEvent, 64>* buffer,
-+                         std::atomic<uint32_t>* contact_count,
-+                         uint32_t max_contacts)
-+        : env_id_(env_id),
-+          buffer_(buffer),
-+          contact_count_(contact_count),
-+          max_contacts_(max_contacts) {}
-+
-+    void set_env_id(uint32_t env_id) { env_id_ = env_id; }
-+
-+    void OnContactAdded(const JPH::Body& inBody1,
-+                        const JPH::Body& inBody2,
-+                        const JPH::ContactManifold& inManifold,
-+                        JPH::ContactSettings& ioSettings) override;
-+
-+    void OnContactPersisted(const JPH::Body& inBody1,
-+                            const JPH::Body& inBody2,
-+                            const JPH::ContactManifold& inManifold,
-+                            JPH::ContactSettings& ioSettings) override;
-+
-+private:
-+    void record_contact(const JPH::Body& inBody1,
-+                        const JPH::Body& inBody2,
-+                        const JPH::ContactManifold& inManifold,
-+                        const JPH::ContactSettings& ioSettings,
-+                        bool persisted);
-+
-+    uint32_t env_id_ = 0;
-+    AlignedBuffer<ContactEvent, 64>* buffer_ = nullptr;
-+    std::atomic<uint32_t>* contact_count_ = nullptr;
-+    uint32_t max_contacts_ = 0;
-+};
-+
-+void cast_ray_batch(const JPH::PhysicsSystem& sys,
-+                    const float* starts,
-+                    const float* directions,
-+                    uint32_t num_rays,
-+                    float max_dist,
-+                    RayHit* out_hits);
-+
-+} // namespace joltsim
-diff --git a/include/joltsim/types.hpp b/include/joltsim/types.hpp
-index f9edbfd..4a873e1 100644
---- a/include/joltsim/types.hpp
-+++ b/include/joltsim/types.hpp
-@@ -19,8 +19,32 @@ struct SolverConfig {
-     uint32_t max_bodies = 1024;
-     uint32_t max_body_pairs = 8192;
-     uint32_t max_contact_constraints = 4096;
-+    uint32_t max_contacts = 1024;
- };
- 
-+struct alignas(64) ContactEvent {
-+    uint32_t env_id = 0;
-+    uint32_t body1 = 0;
-+    uint32_t body2 = 0;
-+    uint32_t flags = 0;       // bit 0: persisted, bit 1: sensor
-+    float px = 0.0f, py = 0.0f, pz = 0.0f;
-+    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
-+    float impulse = 0.0f;
-+    float penetration = 0.0f;
-+    uint32_t _pad[4] = {0, 0, 0, 0};
-+};
-+static_assert(sizeof(ContactEvent) == 64, "ContactEvent must be 64 bytes");
-+static_assert(alignof(ContactEvent) == 64, "ContactEvent must be 64-byte aligned");
-+
-+struct alignas(32) RayHit {
-+    int32_t body_idx = -1;
-+    float fraction = 1.0f;
-+    float px = 0.0f, py = 0.0f, pz = 0.0f;
-+    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
-+};
-+static_assert(sizeof(RayHit) == 32, "RayHit must be 32 bytes");
-+static_assert(alignof(RayHit) == 32, "RayHit must be 32-byte aligned");
-+
- enum class ShapeType : uint8_t {
-     Box = 0,
-     Sphere = 1,
-diff --git a/include/joltsim/vec_world.hpp b/include/joltsim/vec_world.hpp
-index 84e0326..e737311 100644
---- a/include/joltsim/vec_world.hpp
-+++ b/include/joltsim/vec_world.hpp
-@@ -8,6 +8,7 @@
- #include <cstdint>
- #include <memory>
- #include <mutex>
-+#include <string>
- #include <thread>
- #include <vector>
- 
-@@ -22,7 +23,7 @@ public:
-     VecWorld(const VecWorld&) = delete;
-     VecWorld& operator=(const VecWorld&) = delete;
- 
--    void add_ground_plane(float y = 0.0f, float friction = 0.8f, float restitution = 0.0f);
-+    void add_ground_plane(float z = 0.0f, float friction = 0.8f, float restitution = 0.0f);
-     uint32_t add_body(const BodyDesc& desc);
-     uint32_t add_articulation(const ArticulationDesc& desc);
- 
-@@ -37,6 +38,35 @@ public:
-     void reset_envs(const uint32_t* env_ids, uint32_t count);
- 
-     void set_articulation_motor_config(uint32_t art_idx, uint32_t joint_idx, const MotorConfig& motor);
-+    void set_body_poses(const uint32_t* env_ids,
-+                        uint32_t count,
-+                        uint32_t body_idx,
-+                        const float* pos_2d,
-+                        const float* quat_2d);
-+
-+    // Phase 2: Batched contacts, multi-threaded raycasts, IK, and state snapshots
-+    uint32_t total_contact_count() const { return total_contacts_; }
-+    const ContactEvent* contacts_data() const { return contacts_.data(); }
-+    const uint32_t* contact_counts_data() const { return contact_counts_.data(); }
-+
-+    RayHit* raycast_batch(const float* starts,
-+                          const float* directions,
-+                          uint32_t num_rays,
-+                          float max_dist,
-+                          bool per_env_rays);
-+
-+    std::vector<float> calculate_ik(uint32_t env_idx,
-+                                    uint32_t art_idx,
-+                                    uint32_t link_idx,
-+                                    const float target_pos[3],
-+                                    const float* target_quat_xyzw = nullptr,
-+                                    const float* q_init = nullptr,
-+                                    int max_iters = 64,
-+                                    float tol = 1e-4f,
-+                                    float damping = 0.05f) const;
-+
-+    std::vector<std::string> save_state() const;
-+    void load_state(const std::vector<std::string>& states);
- 
-     uint32_t num_envs() const { return num_envs_; }
-     uint32_t num_threads() const { return num_threads_; }
-@@ -58,8 +88,11 @@ public:
-     float* body_angvel_data() { return body_angvel_.data(); }
- 
- private:
-+    enum class WorkMode : uint8_t { Step, Raycast };
-+
-     void sync_dimensions_and_buffers();
-     void gather_world_state(uint32_t env_idx);
-+    void gather_contacts();
-     void worker_loop(uint32_t worker_idx);
- 
-     uint32_t num_envs_ = 1;
-@@ -69,6 +102,8 @@ private:
-     uint32_t nu_ = 0;
-     uint32_t nj_ = 0;
-     uint32_t nb_ = 0;
-+    uint32_t max_contacts_per_env_ = 1024;
-+    uint32_t total_contacts_ = 0;
- 
-     std::vector<std::unique_ptr<World>> worlds_;
- 
-@@ -81,12 +116,20 @@ private:
-     std::condition_variable cv_work_;
-     std::condition_variable cv_done_;
-     bool stop_workers_ = false;
-+    WorkMode work_mode_ = WorkMode::Step;
-     uint64_t step_generation_ = 0;
-     uint32_t active_workers_ = 0;
-     float step_dt_ = 1.0f / 60.0f;
-     int step_substeps_ = 1;
-     uint32_t step_error_mask_ = 0;
- 
-+    // Raycast task parameters
-+    const float* ray_starts_ = nullptr;
-+    const float* ray_dirs_ = nullptr;
-+    uint32_t ray_count_ = 0;
-+    float ray_max_dist_ = 10.0f;
-+    bool ray_per_env_ = false;
-+
-     AlignedBuffer<float, 64> qpos_;
-     AlignedBuffer<float, 64> qvel_;
-     AlignedBuffer<float, 64> ctrl_;
-@@ -96,6 +139,10 @@ private:
-     AlignedBuffer<float, 64> body_quat_;
-     AlignedBuffer<float, 64> body_linvel_;
-     AlignedBuffer<float, 64> body_angvel_;
-+
-+    AlignedBuffer<ContactEvent, 64> contacts_;
-+    AlignedBuffer<uint32_t, 64> contact_counts_;
-+    AlignedBuffer<RayHit, 32> ray_hits_;
- };
- 
- } // namespace joltsim
-diff --git a/include/joltsim/world.hpp b/include/joltsim/world.hpp
-index 5c94d19..222da7e 100644
---- a/include/joltsim/world.hpp
-+++ b/include/joltsim/world.hpp
-@@ -3,6 +3,7 @@
- #include "joltsim/aligned_buffer.hpp"
- #include "joltsim/articulation.hpp"
- #include "joltsim/jolt_context.hpp"
-+#include "joltsim/sensors.hpp"
- #include "joltsim/types.hpp"
- 
- #include <Jolt/Jolt.h>
-@@ -12,8 +13,10 @@
- #include <Jolt/Physics/PhysicsSystem.h>
- #include <Jolt/Physics/StateRecorderImpl.h>
- 
-+#include <atomic>
- #include <cstdint>
- #include <memory>
-+#include <string>
- #include <vector>
- 
- namespace joltsim {
-@@ -50,6 +53,33 @@ public:
- 
-     void set_articulation_motor_config(uint32_t art_idx, uint32_t joint_idx, const MotorConfig& motor);
-     void set_articulation_state(uint32_t art_idx, const float* qpos_in, const float* qvel_in);
-+    void set_body_pose(uint32_t body_idx, const float pos[3], const float quat[4]);
-+
-+    void set_env_id(uint32_t env_id);
-+
-+    // Phase 2: Sensors, IK, and State Serialization
-+    uint32_t contact_count() const;
-+    const ContactEvent* contacts_data() const { return contacts_.data(); }
-+
-+    void raycast_batch_into(const float* starts,
-+                            const float* directions,
-+                            uint32_t num_rays,
-+                            float max_dist,
-+                            RayHit* out_hits) const;
-+    RayHit* raycast_batch(const float* starts, const float* directions, uint32_t num_rays, float max_dist);
-+    uint32_t ray_hit_count() const { return last_ray_count_; }
-+
-+    std::vector<float> calculate_ik(uint32_t art_idx,
-+                                    uint32_t link_idx,
-+                                    const float target_pos[3],
-+                                    const float* target_quat_xyzw = nullptr,
-+                                    const float* q_init = nullptr,
-+                                    int max_iters = 64,
-+                                    float tol = 1e-4f,
-+                                    float damping = 0.05f) const;
-+
-+    std::string save_state() const;
-+    void load_state(const std::string& data);
- 
-     uint32_t num_bodies() const { return static_cast<uint32_t>(body_ids_.size()); }
-     uint32_t num_articulations() const { return static_cast<uint32_t>(articulations_.size()); }
-@@ -120,6 +150,14 @@ private:
-     AlignedBuffer<float, 64> body_quat_;
-     AlignedBuffer<float, 64> body_linvel_;
-     AlignedBuffer<float, 64> body_angvel_;
-+
-+    AlignedBuffer<ContactEvent, 64> contacts_;
-+    std::atomic<uint32_t> contact_count_{0};
-+    std::unique_ptr<WorldStepListener> step_listener_;
-+    std::unique_ptr<WorldContactListener> contact_listener_;
-+
-+    AlignedBuffer<RayHit, 32> ray_hits_;
-+    uint32_t last_ray_count_ = 0;
- };
- 
- } // namespace joltsim
-diff --git a/pyproject.toml b/pyproject.toml
-index 2fb5792..810b7ff 100644
---- a/pyproject.toml
-+++ b/pyproject.toml
-@@ -11,6 +11,9 @@ requires-python = ">=3.10"
- license = { text = "MIT" }
- dependencies = ["numpy>=1.26"]
- 
-+[project.optional-dependencies]
-+rl = ["gymnasium>=1.0", "torch>=2.2"]
-+
- [tool.scikit-build]
- cmake.build-type = "Release"
- cmake.args = [
-diff --git a/python/joltsim/__init__.py b/python/joltsim/__init__.py
-index 0e4f99d..3275aa7 100644
---- a/python/joltsim/__init__.py
-+++ b/python/joltsim/__init__.py
-@@ -1,4 +1,6 @@
- from joltsim._core import (
-+    CONTACT_DTYPE,
-+    RAY_HIT_DTYPE,
-     ArticulationDesc,
-     BodyDesc,
-     JointDesc,
-@@ -11,9 +13,12 @@ from joltsim._core import (
-     VecWorld,
-     World,
- )
-+from joltsim.torch_bridge import to_torch
- from joltsim.urdf import UrdfModel, load_urdf
- 
- __all__ = [
-+    "CONTACT_DTYPE",
-+    "RAY_HIT_DTYPE",
-     "ArticulationDesc",
-     "BodyDesc",
-     "JointDesc",
-@@ -27,4 +32,5 @@ __all__ = [
-     "VecWorld",
-     "World",
-     "load_urdf",
-+    "to_torch",
- ]
-diff --git a/python/joltsim/envs/__init__.py b/python/joltsim/envs/__init__.py
-new file mode 100644
-index 0000000..711f11c
---- /dev/null
-+++ b/python/joltsim/envs/__init__.py
-@@ -0,0 +1,20 @@
-+from __future__ import annotations
-+
-+from joltsim.envs.a1_walk import A1WalkEnv
-+from joltsim.envs.cluttered_grasp import ClutteredGraspEnv
-+from joltsim.envs.panda_reach import PandaReachEnv
-+
-+_REGISTRY = {
-+    "PandaReach-v0": PandaReachEnv,
-+    "A1Walk-v0": A1WalkEnv,
-+    "ClutteredGrasp-v0": ClutteredGraspEnv,
-+}
-+
-+
-+def make(env_id: str, **kwargs):
-+    if env_id not in _REGISTRY:
-+        raise KeyError(f"Unknown JoltSim env '{env_id}'. Available: {list(_REGISTRY.keys())}")
-+    return _REGISTRY[env_id](**kwargs)
-+
-+
-+__all__ = ["A1WalkEnv", "ClutteredGraspEnv", "PandaReachEnv", "make"]
-diff --git a/python/joltsim/envs/a1_walk.py b/python/joltsim/envs/a1_walk.py
-new file mode 100644
-index 0000000..161e88b
---- /dev/null
-+++ b/python/joltsim/envs/a1_walk.py
-@@ -0,0 +1,81 @@
-+from __future__ import annotations
-+
-+from pathlib import Path
-+from typing import Tuple
-+
-+import gymnasium as gym
-+import numpy as np
-+
-+import joltsim
-+from joltsim.gym import JoltVectorEnv
-+
-+_DEFAULT_A1_URDF = (
-+    Path(__file__).resolve().parents[4]
-+    / "bullet3/examples/pybullet/gym/pybullet_data/a1/a1.urdf"
-+)
-+
-+
-+class A1WalkEnv(JoltVectorEnv):
-+    """Floating-base 12-DoF Unitree A1 quadruped locomotion environment."""
-+
-+    def __init__(
-+        self,
-+        num_envs: int = 16,
-+        num_threads: int = 0,
-+        urdf_path: str | Path = _DEFAULT_A1_URDF,
-+        max_episode_steps: int = 300,
-+    ) -> None:
-+        cfg = joltsim.SolverConfig()
-+        cfg.num_velocity_steps = 16
-+        cfg.num_position_steps = 4
-+        cfg.max_bodies = 64
-+        cfg.max_body_pairs = 512
-+        cfg.max_contact_constraints = 256
-+
-+        vw = joltsim.VecWorld(num_envs=num_envs, num_threads=num_threads, config=cfg)
-+        vw.add_ground_plane(z=0.0, friction=1.0)
-+        model = joltsim.load_urdf(
-+            urdf_path, base_pos=(0.0, 0.0, 0.35), fixed_base=False, default_kp=80.0, default_kd=3.0
-+        )
-+        vw.add_articulation(model.desc)
-+        vw.optimize_broadphase()
-+
-+        self._nominal = np.tile(np.array([0.0, 0.9, -1.8], dtype=np.float32), 4)
-+        self._last_actions = np.zeros((num_envs, 12), dtype=np.float32)
-+
-+        obs_dim = 1 + 4 + 3 + 3 + 12 + 12  # trunk_z, quat, linvel, angvel, q_j, dq_j
-+        single_obs = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
-+        single_act = gym.spaces.Box(-1.0, 1.0, shape=(12,), dtype=np.float32)
-+        super().__init__(vw, single_obs, single_act, dt=1.0 / 60.0, substeps=4, max_episode_steps=max_episode_steps)
-+
-+    def _reset_task_envs(self, env_ids: np.ndarray) -> None:
-+        self._last_actions[env_ids] = 0.0
-+        self.vec_world.ctrl[env_ids] = self._nominal
-+
-+    def _apply_actions(self, actions: np.ndarray) -> None:
-+        self._last_actions[:] = actions
-+        self.vec_world.ctrl[:] = self._nominal + 0.4 * actions
-+
-+    def _compute_observations(self) -> np.ndarray:
-+        qpos = self.vec_world.qpos
-+        qvel = self.vec_world.qvel
-+        trunk_z = qpos[:, 2:3]
-+        trunk_quat = qpos[:, 3:7]
-+        linvel = np.clip(qvel[:, 0:3], -10.0, 10.0)
-+        angvel = np.clip(qvel[:, 3:6], -10.0, 10.0)
-+        jpos = qpos[:, 7:19]
-+        jvel = np.clip(qvel[:, 6:18], -20.0, 20.0)
-+        return np.concatenate([trunk_z, trunk_quat, linvel, angvel, jpos, jvel], axis=1).astype(np.float32)
-+
-+    def _compute_rewards_and_dones(self) -> Tuple[np.ndarray, np.ndarray]:
-+        qpos = self.vec_world.qpos
-+        qvel = self.vec_world.qvel
-+        vx = qvel[:, 0]
-+        trunk_z = qpos[:, 2]
-+        # Uprightness from quaternion z-axis dot world z: 1 - 2*(qx^2 + qy^2)
-+        up_z = 1.0 - 2.0 * (qpos[:, 3] ** 2 + qpos[:, 4] ** 2)
-+        act_pen = 0.01 * np.sum(self._last_actions ** 2, axis=1)
-+
-+        fallen = (trunk_z < 0.16) | (up_z < 0.35)
-+        rewards = (vx + 0.25 * up_z - act_pen - 2.0 * fallen.astype(np.float32)).astype(np.float32)
-+        return rewards, fallen
-diff --git a/python/joltsim/envs/cluttered_grasp.py b/python/joltsim/envs/cluttered_grasp.py
-new file mode 100644
-index 0000000..04ccf24
---- /dev/null
-+++ b/python/joltsim/envs/cluttered_grasp.py
-@@ -0,0 +1,111 @@
-+from __future__ import annotations
-+
-+from pathlib import Path
-+from typing import Tuple
-+
-+import gymnasium as gym
-+import numpy as np
-+
-+import joltsim
-+from joltsim.gym import JoltVectorEnv
-+
-+_DEFAULT_PANDA_URDF = (
-+    Path(__file__).resolve().parents[4]
-+    / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
-+)
-+
-+
-+class ClutteredGraspEnv(JoltVectorEnv):
-+    """Franka Panda + 30 dynamic tabletop clutter objects + target cube."""
-+
-+    def __init__(
-+        self,
-+        num_envs: int = 16,
-+        num_threads: int = 0,
-+        num_clutter: int = 30,
-+        urdf_path: str | Path = _DEFAULT_PANDA_URDF,
-+        max_episode_steps: int = 150,
-+    ) -> None:
-+        cfg = joltsim.SolverConfig()
-+        cfg.num_velocity_steps = 16
-+        cfg.num_position_steps = 4
-+        cfg.max_bodies = 256
-+        cfg.max_body_pairs = 4096
-+        cfg.max_contact_constraints = 2048
-+
-+        vw = joltsim.VecWorld(num_envs=num_envs, num_threads=num_threads, config=cfg)
-+        vw.add_ground_plane(z=0.0, friction=0.8)
-+
-+        model = joltsim.load_urdf(urdf_path, fixed_base=True, default_kp=250.0, default_kd=25.0)
-+        vw.add_articulation(model.desc)
-+        self._ee_body_idx = 1 + len(model.link_names) - 3
-+
-+        # Target cube
-+        target_bd = joltsim.BodyDesc()
-+        target_bd.name = "target_cube"
-+        target_bd.pos = [0.5, 0.0, 0.04]
-+        target_bd.mass = 0.2
-+        ts = joltsim.ShapeDesc()
-+        ts.type = joltsim.ShapeType.Box
-+        ts.half_extents = [0.025, 0.025, 0.025]
-+        target_bd.collision_shapes = [ts]
-+        self._target_body_idx = vw.add_body(target_bd)
-+
-+        # Clutter objects around the workspace
-+        for i in range(num_clutter):
-+            bd = joltsim.BodyDesc()
-+            bd.name = f"clutter_{i}"
-+            gx = 0.42 + (i % 5) * 0.07
-+            gy = -0.22 + ((i // 5) % 6) * 0.08
-+            gz = 0.04 + (i // 30) * 0.08
-+            bd.pos = [float(gx), float(gy), float(gz)]
-+            bd.mass = 0.15
-+            sd = joltsim.ShapeDesc()
-+            if i % 2 == 0:
-+                sd.type = joltsim.ShapeType.Box
-+                sd.half_extents = [0.02, 0.02, 0.02]
-+            else:
-+                sd.type = joltsim.ShapeType.Sphere
-+                sd.radius = 0.02
-+            bd.collision_shapes = [sd]
-+            vw.add_body(bd)
-+
-+        vw.optimize_broadphase()
-+
-+        self._nominal = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)
-+        obs_dim = 9 + 9 + 3 + 3  # qpos, qvel, ee_pos, target_pos
-+        single_obs = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
-+        single_act = gym.spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)  # 7 arm + 1 gripper open/close
-+        super().__init__(vw, single_obs, single_act, dt=1.0 / 60.0, substeps=4, max_episode_steps=max_episode_steps)
-+
-+    def _reset_task_envs(self, env_ids: np.ndarray) -> None:
-+        n = len(env_ids)
-+        pos = np.zeros((n, 3), dtype=np.float32)
-+        pos[:, 0] = self.np_random.uniform(0.40, 0.62, size=n).astype(np.float32)
-+        pos[:, 1] = self.np_random.uniform(-0.18, 0.18, size=n).astype(np.float32)
-+        pos[:, 2] = 0.03
-+        quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 1))
-+        self.vec_world.set_body_poses(env_ids, self._target_body_idx, pos, quat)
-+        self.vec_world.ctrl[env_ids] = self._nominal
-+
-+    def _apply_actions(self, actions: np.ndarray) -> None:
-+        self.vec_world.ctrl[:, :7] = self._nominal[:7] + 0.8 * actions[:, :7]
-+        grip = 0.02 * (actions[:, 7] + 1.0)  # [0.0, 0.04]
-+        self.vec_world.ctrl[:, 7] = grip
-+        self.vec_world.ctrl[:, 8] = grip
-+
-+    def _compute_observations(self) -> np.ndarray:
-+        q = self.vec_world.qpos[:, :9]
-+        dq = np.clip(self.vec_world.qvel[:, :9], -10.0, 10.0)
-+        ee = self.vec_world.body_pos[:, self._ee_body_idx, :]
-+        tgt = self.vec_world.body_pos[:, self._target_body_idx, :]
-+        return np.concatenate([q, dq, ee, tgt], axis=1).astype(np.float32)
-+
-+    def _compute_rewards_and_dones(self) -> Tuple[np.ndarray, np.ndarray]:
-+        ee = self.vec_world.body_pos[:, self._ee_body_idx, :]
-+        tgt = self.vec_world.body_pos[:, self._target_body_idx, :]
-+        dist = np.linalg.norm(ee - tgt, axis=1)
-+        lift = np.maximum(0.0, tgt[:, 2] - 0.03)
-+        rewards = (-dist + 5.0 * lift).astype(np.float32)
-+        terminated = np.zeros(self.num_envs, dtype=bool)
-+        return rewards, terminated
-diff --git a/python/joltsim/envs/panda_reach.py b/python/joltsim/envs/panda_reach.py
-new file mode 100644
-index 0000000..f63a853
---- /dev/null
-+++ b/python/joltsim/envs/panda_reach.py
-@@ -0,0 +1,76 @@
-+from __future__ import annotations
-+
-+from pathlib import Path
-+from typing import Tuple
-+
-+import gymnasium as gym
-+import numpy as np
-+
-+import joltsim
-+from joltsim.gym import JoltVectorEnv
-+
-+_DEFAULT_PANDA_URDF = (
-+    Path(__file__).resolve().parents[4]
-+    / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
-+)
-+
-+
-+class PandaReachEnv(JoltVectorEnv):
-+    """Fixed-base 7-DoF Franka Panda reaching randomized 3D end-effector goals."""
-+
-+    def __init__(
-+        self,
-+        num_envs: int = 16,
-+        num_threads: int = 0,
-+        urdf_path: str | Path = _DEFAULT_PANDA_URDF,
-+        max_episode_steps: int = 150,
-+    ) -> None:
-+        cfg = joltsim.SolverConfig()
-+        cfg.num_velocity_steps = 16
-+        cfg.num_position_steps = 4
-+        cfg.max_bodies = 64
-+        cfg.max_body_pairs = 512
-+        cfg.max_contact_constraints = 256
-+
-+        vw = joltsim.VecWorld(num_envs=num_envs, num_threads=num_threads, config=cfg)
-+        vw.add_ground_plane(z=-0.01)
-+        model = joltsim.load_urdf(urdf_path, fixed_base=True, default_kp=250.0, default_kd=25.0)
-+        vw.add_articulation(model.desc)
-+        vw.optimize_broadphase()
-+
-+        # Ground is body 0; links start at body 1. Last merged link is panda_hand (before 2 fingers).
-+        self._ee_body_idx = 1 + len(model.link_names) - 3
-+        self._nominal = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7], dtype=np.float32)
-+        self._goals = np.zeros((num_envs, 3), dtype=np.float32)
-+
-+        obs_dim = 7 + 7 + 3 + 3  # qpos[:7], qvel[:7], ee_pos(3), goal(3)
-+        single_obs = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
-+        single_act = gym.spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
-+        super().__init__(vw, single_obs, single_act, dt=1.0 / 60.0, substeps=4, max_episode_steps=max_episode_steps)
-+
-+    def _reset_task_envs(self, env_ids: np.ndarray) -> None:
-+        n = len(env_ids)
-+        self._goals[env_ids, 0] = self.np_random.uniform(0.30, 0.65, size=n).astype(np.float32)
-+        self._goals[env_ids, 1] = self.np_random.uniform(-0.30, 0.30, size=n).astype(np.float32)
-+        self._goals[env_ids, 2] = self.np_random.uniform(0.25, 0.65, size=n).astype(np.float32)
-+        self.vec_world.ctrl[env_ids, :7] = self._nominal
-+        self.vec_world.ctrl[env_ids, 7:9] = 0.03
-+
-+    def _apply_actions(self, actions: np.ndarray) -> None:
-+        # Residual target around nominal pose
-+        self.vec_world.ctrl[:, :7] = self._nominal + 0.8 * actions
-+        self.vec_world.ctrl[:, 7:9] = 0.03
-+
-+    def _compute_observations(self) -> np.ndarray:
-+        q = self.vec_world.qpos[:, :7]
-+        dq = np.clip(self.vec_world.qvel[:, :7], -10.0, 10.0)
-+        ee = self.vec_world.body_pos[:, self._ee_body_idx, :]
-+        return np.concatenate([q, dq, ee, self._goals], axis=1).astype(np.float32)
-+
-+    def _compute_rewards_and_dones(self) -> Tuple[np.ndarray, np.ndarray]:
-+        ee = self.vec_world.body_pos[:, self._ee_body_idx, :]
-+        dist = np.linalg.norm(ee - self._goals, axis=1)
-+        success = dist < 0.03
-+        rewards = (-dist + 1.0 * success.astype(np.float32)).astype(np.float32)
-+        terminated = np.zeros(self.num_envs, dtype=bool)
-+        return rewards, terminated
-diff --git a/python/joltsim/gym.py b/python/joltsim/gym.py
-new file mode 100644
-index 0000000..bbc6225
---- /dev/null
-+++ b/python/joltsim/gym.py
-@@ -0,0 +1,105 @@
-+from __future__ import annotations
-+
-+from typing import Any, Dict, Optional, Tuple
-+import numpy as np
-+
-+try:
-+    import gymnasium as gym
-+    from gymnasium.vector.utils import batch_space
-+except ImportError as exc:
-+    raise ImportError(
-+        "gymnasium is required for joltsim.gym. Install with `pip install joltsim[rl]`."
-+    ) from exc
-+
-+from joltsim._core import VecWorld
-+
-+
-+class JoltVectorEnv(gym.vector.VectorEnv):
-+    """Base Gymnasium VectorEnv wrapping a JoltSim VecWorld with zero-copy stepping and auto-reset."""
-+
-+    metadata = {"render_modes": []}
-+
-+    def __init__(
-+        self,
-+        vec_world: VecWorld,
-+        single_observation_space: gym.Space,
-+        single_action_space: gym.Space,
-+        dt: float = 1.0 / 60.0,
-+        substeps: int = 4,
-+        max_episode_steps: int = 200,
-+    ) -> None:
-+        self.vec_world = vec_world
-+        self.dt = float(dt)
-+        self.substeps = int(substeps)
-+        self.max_episode_steps = int(max_episode_steps)
-+
-+        self.num_envs = int(vec_world.num_envs)
-+        self.single_observation_space = single_observation_space
-+        self.single_action_space = single_action_space
-+        self.observation_space = batch_space(single_observation_space, self.num_envs)
-+        self.action_space = batch_space(single_action_space, self.num_envs)
-+
-+        self._step_counts = np.zeros(self.num_envs, dtype=np.int32)
-+        self._ep_returns = np.zeros(self.num_envs, dtype=np.float32)
-+        super().__init__()
-+
-+    # Subclass hooks
-+    def _reset_task_envs(self, env_ids: np.ndarray) -> None:
-+        pass
-+
-+    def _apply_actions(self, actions: np.ndarray) -> None:
-+        self.vec_world.ctrl[:] = actions
-+
-+    def _compute_observations(self) -> np.ndarray:
-+        raise NotImplementedError
-+
-+    def _compute_rewards_and_dones(self) -> Tuple[np.ndarray, np.ndarray]:
-+        raise NotImplementedError
-+
-+    def reset(
-+        self,
-+        *,
-+        seed: Optional[int] = None,
-+        options: Optional[Dict[str, Any]] = None,
-+    ) -> Tuple[np.ndarray, Dict[str, Any]]:
-+        super().reset(seed=seed, options=options)
-+        self.vec_world.reset_all()
-+        all_ids = np.arange(self.num_envs, dtype=np.uint32)
-+        self._reset_task_envs(all_ids)
-+        self._step_counts.fill(0)
-+        self._ep_returns.fill(0.0)
-+        obs = self._compute_observations()
-+        return obs, {}
-+
-+    def step(
-+        self, actions: np.ndarray
-+    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
-+        act = np.asarray(actions, dtype=np.float32)
-+        if act.ndim == 1:
-+            act = act.reshape(self.num_envs, -1)
-+        act = np.clip(act, self.action_space.low, self.action_space.high)
-+
-+        self._apply_actions(act)
-+        self.vec_world.step(self.dt, self.substeps)
-+        self._step_counts += 1
-+
-+        obs = self._compute_observations()
-+        rewards, terminated = self._compute_rewards_and_dones()
-+        self._ep_returns += rewards
-+        truncated = self._step_counts >= self.max_episode_steps
-+        dones = np.logical_or(terminated, truncated)
-+
-+        infos: Dict[str, Any] = {}
-+        if np.any(dones):
-+            done_ids = np.nonzero(dones)[0].astype(np.uint32)
-+            infos["final_observation"] = obs.copy()
-+            infos["_final_observation"] = dones.copy()
-+            infos["episode_returns"] = self._ep_returns[done_ids].copy()
-+
-+            self.vec_world.reset_envs(done_ids)
-+            self._reset_task_envs(done_ids)
-+            self._step_counts[done_ids] = 0
-+            self._ep_returns[done_ids] = 0.0
-+            obs = self._compute_observations()
-+
-+        return obs, rewards, terminated, truncated, infos
-diff --git a/python/joltsim/torch_bridge.py b/python/joltsim/torch_bridge.py
-new file mode 100644
-index 0000000..d8d3ded
---- /dev/null
-+++ b/python/joltsim/torch_bridge.py
-@@ -0,0 +1,31 @@
-+from __future__ import annotations
-+
-+import numpy as np
-+
-+
-+def to_torch(
-+    array: np.ndarray,
-+    device: str = "cuda",
-+    non_blocking: bool = True,
-+):
-+    """Convert a NumPy array to a PyTorch tensor, using pinned host memory for async CUDA transfer.
-+
-+    PyTorch is imported lazily so `import joltsim` never fails when torch is not installed.
-+    """
-+    try:
-+        import torch
-+    except ImportError as exc:
-+        raise ImportError(
-+            "PyTorch is required for joltsim.to_torch(). Install with `pip install joltsim[rl]`."
-+        ) from exc
-+
-+    arr = np.ascontiguousarray(array)
-+    cpu_tensor = torch.from_numpy(arr)
-+
-+    if device == "cpu" or (device.startswith("cuda") and not torch.cuda.is_available()):
-+        return cpu_tensor if device == "cpu" else cpu_tensor.to("cpu")
-+
-+    if device.startswith("cuda"):
-+        return cpu_tensor.pin_memory().to(device=device, non_blocking=non_blocking)
-+
-+    return cpu_tensor.to(device=device, non_blocking=non_blocking)
-diff --git a/src/ik.cpp b/src/ik.cpp
-new file mode 100644
-index 0000000..2bcb7fc
---- /dev/null
-+++ b/src/ik.cpp
-@@ -0,0 +1,283 @@
-+#include "joltsim/ik.hpp"
-+
-+#include <Jolt/Physics/Body/Body.h>
-+#include <Jolt/Physics/Body/BodyLock.h>
-+
-+#include <algorithm>
-+#include <array>
-+#include <cmath>
-+#include <stdexcept>
-+
-+namespace joltsim {
-+
-+namespace {
-+
-+struct Transform {
-+    JPH::Vec3 p = JPH::Vec3::sZero();
-+    JPH::Quat q = JPH::Quat::sIdentity();
-+};
-+
-+Transform compose(const Transform& a, const Transform& b) {
-+    return {a.p + a.q * b.p, (a.q * b.q).Normalized()};
-+}
-+
-+Transform inverse_tf(const Transform& a) {
-+    JPH::Quat q_inv = a.q.Conjugated();
-+    return {-(q_inv * a.p), q_inv};
-+}
-+
-+/// Solve A * x = b for m <= 6 using partial-pivoted Gaussian elimination.
-+bool solve_linear_small(int m, float A[6][6], float b[6], float x[6]) {
-+    for (int col = 0; col < m; ++col) {
-+        int pivot = col;
-+        float max_val = std::abs(A[col][col]);
-+        for (int row = col + 1; row < m; ++row) {
-+            float v = std::abs(A[row][col]);
-+            if (v > max_val) {
-+                max_val = v;
-+                pivot = row;
-+            }
-+        }
-+        if (max_val < 1e-10f) {
-+            return false;
-+        }
-+        if (pivot != col) {
-+            for (int c = col; c < m; ++c) {
-+                std::swap(A[col][c], A[pivot][c]);
-+            }
-+            std::swap(b[col], b[pivot]);
-+        }
-+        const float inv_diag = 1.0f / A[col][col];
-+        for (int row = col + 1; row < m; ++row) {
-+            const float factor = A[row][col] * inv_diag;
-+            for (int c = col; c < m; ++c) {
-+                A[row][c] -= factor * A[col][c];
-+            }
-+            b[row] -= factor * b[col];
-+        }
-+    }
-+    for (int row = m - 1; row >= 0; --row) {
-+        float sum = b[row];
-+        for (int c = row + 1; c < m; ++c) {
-+            sum -= A[row][c] * x[c];
-+        }
-+        x[row] = sum / A[row][row];
-+    }
-+    return true;
-+}
-+
-+} // namespace
-+
-+std::vector<float> solve_dls_ik(const JPH::PhysicsSystem& sys,
-+                                const ArticulationRuntime& art,
-+                                uint32_t target_link_idx,
-+                                const float target_pos[3],
-+                                const float* target_quat_xyzw,
-+                                const float* q_init,
-+                                const float* qpos_world,
-+                                int max_iters,
-+                                float tol,
-+                                float damping) {
-+    const uint32_t n_links = static_cast<uint32_t>(art.link_body_ids.size());
-+    if (target_link_idx >= n_links) {
-+        throw std::out_of_range("target_link_idx out of range");
-+    }
-+
-+    std::vector<float> q_out(art.nq, 0.0f);
-+    if (q_init != nullptr) {
-+        std::copy(q_init, q_init + art.nq, q_out.begin());
-+    } else if (qpos_world != nullptr) {
-+        std::copy(qpos_world + art.qpos_base, qpos_world + art.qpos_base + art.nq, q_out.begin());
-+    }
-+
-+    // Build parent-joint lookup for each link
-+    std::vector<int> parent_joint(n_links, -1);
-+    for (uint32_t ji = 0; ji < static_cast<uint32_t>(art.joints.size()); ++ji) {
-+        parent_joint[art.joints[ji].child_link_idx] = static_cast<int>(ji);
-+    }
-+
-+    // Trace chain from root to target_link_idx
-+    std::vector<uint32_t> chain_joints;
-+    uint32_t cur = target_link_idx;
-+    while (parent_joint[cur] >= 0) {
-+        uint32_t ji = static_cast<uint32_t>(parent_joint[cur]);
-+        chain_joints.push_back(ji);
-+        cur = art.joints[ji].parent_link_idx;
-+    }
-+    std::reverse(chain_joints.begin(), chain_joints.end());
-+
-+    if (chain_joints.empty()) {
-+        return q_out;
-+    }
-+
-+    const JPH::BodyLockInterfaceNoLock& lock_iface = sys.GetBodyLockInterfaceNoLock();
-+
-+    // Base link world transform (link cur at top of chain)
-+    Transform base_tf;
-+    {
-+        JPH::BodyLockRead lock(lock_iface, art.link_body_ids[cur]);
-+        if (lock.Succeeded()) {
-+            const JPH::Body& b = lock.GetBody();
-+            const JPH::RVec3 bp = b.GetPosition();
-+            base_tf.p = JPH::Vec3(static_cast<float>(bp.GetX()), static_cast<float>(bp.GetY()), static_cast<float>(bp.GetZ()));
-+            base_tf.q = b.GetRotation();
-+        }
-+    }
-+
-+    // Precompute local joint transforms in link frames
-+    struct ChainStep {
-+        uint32_t joint_idx;
-+        Transform t_parent_to_c1;
-+        Transform t_c2_to_child;
-+    };
-+    std::vector<ChainStep> steps;
-+    steps.reserve(chain_joints.size());
-+    for (uint32_t ji : chain_joints) {
-+        const auto& jr = art.joints[ji];
-+        JPH::BodyLockRead l1(lock_iface, art.link_body_ids[jr.parent_link_idx]);
-+        JPH::BodyLockRead l2(lock_iface, art.link_body_ids[jr.child_link_idx]);
-+        if (!l1.Succeeded() || !l2.Succeeded()) {
-+            throw std::runtime_error("Failed to lock body during IK");
-+        }
-+        const JPH::Vec3 com1 = l1.GetBody().GetShape()->GetCenterOfMass();
-+        const JPH::Vec3 com2 = l2.GetBody().GetShape()->GetCenterOfMass();
-+        const JPH::Mat44 c2b1 = jr.constraint->GetConstraintToBody1Matrix();
-+        const JPH::Mat44 c2b2 = jr.constraint->GetConstraintToBody2Matrix();
-+
-+        Transform t1{com1 + c2b1.GetTranslation(), c2b1.GetQuaternion()};
-+        Transform t2{com2 + c2b2.GetTranslation(), c2b2.GetQuaternion()};
-+        steps.push_back(ChainStep{ji, t1, inverse_tf(t2)});
-+    }
-+
-+    const JPH::Vec3 goal_p(target_pos[0], target_pos[1], target_pos[2]);
-+    const bool use_rot = (target_quat_xyzw != nullptr);
-+    JPH::Quat goal_q = JPH::Quat::sIdentity();
-+    if (use_rot) {
-+        goal_q = JPH::Quat(target_quat_xyzw[0], target_quat_xyzw[1], target_quat_xyzw[2], target_quat_xyzw[3]).Normalized();
-+    }
-+
-+    const int m = use_rot ? 6 : 3;
-+    const float lambda2 = damping * damping;
-+
-+    std::vector<JPH::Vec3> j_lin;
-+    std::vector<JPH::Vec3> j_ang;
-+    std::vector<uint32_t> active_q_idx;
-+
-+    for (int iter = 0; iter < max_iters; ++iter) {
-+        Transform tf = base_tf;
-+        j_lin.clear();
-+        j_ang.clear();
-+        active_q_idx.clear();
-+
-+        struct JointWorld {
-+            JPH::Vec3 p;
-+            JPH::Vec3 axis;
-+            JointType type;
-+            uint32_t q_idx;
-+        };
-+        std::vector<JointWorld> jw;
-+        jw.reserve(steps.size());
-+
-+        for (const auto& st : steps) {
-+            const auto& jr = art.joints[st.joint_idx];
-+            Transform t_j1 = compose(tf, st.t_parent_to_c1);
-+            const JPH::Vec3 axis_w = t_j1.q.RotateAxisX();
-+
-+            if (jr.is_actuated) {
-+                jw.push_back(JointWorld{t_j1.p, axis_w, jr.type, jr.qpos_offset});
-+                const float q_val = q_out[jr.qpos_offset];
-+                Transform t_dof;
-+                if (jr.type == JointType::Prismatic) {
-+                    t_dof.p = JPH::Vec3(q_val, 0.0f, 0.0f);
-+                } else {
-+                    t_dof.q = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), q_val - jr.zero_offset);
-+                }
-+                tf = compose(compose(t_j1, t_dof), st.t_c2_to_child);
-+            } else {
-+                tf = compose(t_j1, st.t_c2_to_child);
-+            }
-+        }
-+
-+        const JPH::Vec3 err_p = goal_p - tf.p;
-+        JPH::Vec3 err_r = JPH::Vec3::sZero();
-+        if (use_rot) {
-+            JPH::Quat dq = goal_q * tf.q.Conjugated();
-+            if (dq.GetW() < 0.0f) {
-+                dq = -dq;
-+            }
-+            err_r = 2.0f * JPH::Vec3(dq.GetX(), dq.GetY(), dq.GetZ());
-+        }
-+
-+        const float err_norm = std::sqrt(err_p.LengthSq() + (use_rot ? err_r.LengthSq() : 0.0f));
-+        if (err_norm < tol) {
-+            break;
-+        }
-+
-+        const size_t n_act = jw.size();
-+        if (n_act == 0) {
-+            break;
-+        }
-+
-+        j_lin.resize(n_act);
-+        j_ang.resize(n_act);
-+        for (size_t k = 0; k < n_act; ++k) {
-+            if (jw[k].type == JointType::Prismatic) {
-+                j_lin[k] = jw[k].axis;
-+                j_ang[k] = JPH::Vec3::sZero();
-+            } else {
-+                j_lin[k] = jw[k].axis.Cross(tf.p - jw[k].p);
-+                j_ang[k] = jw[k].axis;
-+            }
-+        }
-+
-+        // Compute A = J * J^T + lambda^2 * I (m x m)
-+        float A[6][6] = {};
-+        float b[6] = {err_p.GetX(), err_p.GetY(), err_p.GetZ(), err_r.GetX(), err_r.GetY(), err_r.GetZ()};
-+        for (int r = 0; r < m; ++r) {
-+            A[r][r] = lambda2;
-+        }
-+        for (size_t k = 0; k < n_act; ++k) {
-+            const float col[6] = {
-+                j_lin[k].GetX(), j_lin[k].GetY(), j_lin[k].GetZ(),
-+                j_ang[k].GetX(), j_ang[k].GetY(), j_ang[k].GetZ(),
-+            };
-+            for (int r = 0; r < m; ++r) {
-+                for (int c = 0; c < m; ++c) {
-+                    A[r][c] += col[r] * col[c];
-+                }
-+            }
-+        }
-+
-+        float y[6] = {};
-+        if (!solve_linear_small(m, A, b, y)) {
-+            break;
-+        }
-+
-+        for (size_t k = 0; k < n_act; ++k) {
-+            const float col[6] = {
-+                j_lin[k].GetX(), j_lin[k].GetY(), j_lin[k].GetZ(),
-+                j_ang[k].GetX(), j_ang[k].GetY(), j_ang[k].GetZ(),
-+            };
-+            float dq_k = 0.0f;
-+            for (int r = 0; r < m; ++r) {
-+                dq_k += col[r] * y[r];
-+            }
-+            const uint32_t qi = jw[k].q_idx;
-+            float next_q = q_out[qi] + dq_k;
-+
-+            // Clamp to joint limits if Revolute or Prismatic
-+            for (const auto& jr : art.joints) {
-+                if (jr.is_actuated && jr.qpos_offset == qi &&
-+                    (jr.type == JointType::Revolute || jr.type == JointType::Prismatic)) {
-+                    next_q = std::clamp(next_q, jr.lower_limit, jr.upper_limit);
-+                    break;
-+                }
-+            }
-+            q_out[qi] = next_q;
-+        }
-+    }
-+
-+    return q_out;
-+}
-+
-+} // namespace joltsim
-diff --git a/src/python/module.cpp b/src/python/module.cpp
-index 9630a03..58164f0 100644
---- a/src/python/module.cpp
-+++ b/src/python/module.cpp
-@@ -5,11 +5,13 @@
- #include <nanobind/nanobind.h>
- #include <nanobind/ndarray.h>
- #include <nanobind/stl/array.h>
-+#include <nanobind/stl/optional.h>
- #include <nanobind/stl/pair.h>
- #include <nanobind/stl/string.h>
- #include <nanobind/stl/vector.h>
- 
- #include <array>
-+#include <stdexcept>
- 
- namespace nb = nanobind;
- 
-@@ -18,7 +20,12 @@ namespace {
- using FloatArray1D = nb::ndarray<nb::numpy, float, nb::ndim<1>, nb::c_contig>;
- using FloatArray2D = nb::ndarray<nb::numpy, float, nb::ndim<2>, nb::c_contig>;
- using FloatArray3D = nb::ndarray<nb::numpy, float, nb::ndim<3>, nb::c_contig>;
-+using ConstFloatArray1D = nb::ndarray<nb::numpy, const float, nb::ndim<1>, nb::c_contig>;
-+using ConstFloatArray2D = nb::ndarray<nb::numpy, const float, nb::ndim<2>, nb::c_contig>;
- using UIntArray1D = nb::ndarray<nb::numpy, const uint32_t, nb::ndim<1>, nb::c_contig>;
-+using UIntOutArray1D = nb::ndarray<nb::numpy, uint32_t, nb::ndim<1>, nb::c_contig>;
-+using ByteArray1D = nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>, nb::c_contig>;
-+using ByteArray2D = nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>, nb::c_contig>;
- 
- std::array<float, 3> vec3_to_arr(const float v[3]) { return {v[0], v[1], v[2]}; }
- void arr_to_vec3(const std::array<float, 3>& a, float v[3]) { v[0] = a[0]; v[1] = a[1]; v[2] = a[2]; }
-@@ -33,11 +40,82 @@ void arr_to_mat3(const std::array<float, 9>& a, float m[9]) {
-     for (int i = 0; i < 9; ++i) m[i] = a[i];
- }
- 
-+nb::object get_contact_dtype() {
-+    nb::module_ np = nb::module_::import_("numpy");
-+    nb::dict d;
-+    d["names"] = nb::make_tuple(
-+        "env_id", "body1", "body2", "flags",
-+        "px", "py", "pz", "nx", "ny", "nz",
-+        "impulse", "penetration");
-+    d["formats"] = nb::make_tuple(
-+        "u4", "u4", "u4", "u4",
-+        "f4", "f4", "f4", "f4", "f4", "f4",
-+        "f4", "f4");
-+    d["offsets"] = nb::make_tuple(
-+        offsetof(joltsim::ContactEvent, env_id),
-+        offsetof(joltsim::ContactEvent, body1),
-+        offsetof(joltsim::ContactEvent, body2),
-+        offsetof(joltsim::ContactEvent, flags),
-+        offsetof(joltsim::ContactEvent, px),
-+        offsetof(joltsim::ContactEvent, py),
-+        offsetof(joltsim::ContactEvent, pz),
-+        offsetof(joltsim::ContactEvent, nx),
-+        offsetof(joltsim::ContactEvent, ny),
-+        offsetof(joltsim::ContactEvent, nz),
-+        offsetof(joltsim::ContactEvent, impulse),
-+        offsetof(joltsim::ContactEvent, penetration));
-+    d["itemsize"] = sizeof(joltsim::ContactEvent);
-+    return np.attr("dtype")(d);
-+}
-+
-+nb::object get_rayhit_dtype() {
-+    nb::module_ np = nb::module_::import_("numpy");
-+    nb::dict d;
-+    d["names"] = nb::make_tuple("body_idx", "fraction", "px", "py", "pz", "nx", "ny", "nz");
-+    d["formats"] = nb::make_tuple("i4", "f4", "f4", "f4", "f4", "f4", "f4", "f4");
-+    d["offsets"] = nb::make_tuple(
-+        offsetof(joltsim::RayHit, body_idx),
-+        offsetof(joltsim::RayHit, fraction),
-+        offsetof(joltsim::RayHit, px),
-+        offsetof(joltsim::RayHit, py),
-+        offsetof(joltsim::RayHit, pz),
-+        offsetof(joltsim::RayHit, nx),
-+        offsetof(joltsim::RayHit, ny),
-+        offsetof(joltsim::RayHit, nz));
-+    d["itemsize"] = sizeof(joltsim::RayHit);
-+    return np.attr("dtype")(d);
-+}
-+
-+nb::object make_contact_view(nb::handle owner, nb::handle contact_dtype, const joltsim::ContactEvent* ptr, size_t count) {
-+    auto u8 = ByteArray1D(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(ptr)), {count * sizeof(joltsim::ContactEvent)});
-+    nb::object py_u8 = nb::cast(u8, nb::rv_policy::reference_internal, owner);
-+    return py_u8.attr("view")(contact_dtype).attr("reshape")(nb::make_tuple(count));
-+}
-+
-+nb::object make_rayhit_view_1d(nb::handle owner, nb::handle rayhit_dtype, const joltsim::RayHit* ptr, size_t count) {
-+    auto u8 = ByteArray1D(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(ptr)), {count * sizeof(joltsim::RayHit)});
-+    nb::object py_u8 = nb::cast(u8, nb::rv_policy::reference_internal, owner);
-+    return py_u8.attr("view")(rayhit_dtype).attr("reshape")(nb::make_tuple(count));
-+}
-+
-+nb::object make_rayhit_view_2d(nb::handle owner, nb::handle rayhit_dtype, const joltsim::RayHit* ptr, size_t n_envs, size_t n_rays) {
-+    auto u8 = ByteArray1D(
-+        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(ptr)),
-+        {n_envs * n_rays * sizeof(joltsim::RayHit)});
-+    nb::object py_u8 = nb::cast(u8, nb::rv_policy::reference_internal, owner);
-+    return py_u8.attr("view")(rayhit_dtype).attr("reshape")(nb::make_tuple(n_envs, n_rays));
-+}
-+
- } // namespace
- 
- NB_MODULE(_core, m) {
-     m.doc() = "JoltSim C++17 core bindings";
- 
-+    nb::object contact_dtype = get_contact_dtype();
-+    nb::object rayhit_dtype = get_rayhit_dtype();
-+    m.attr("CONTACT_DTYPE") = contact_dtype;
-+    m.attr("RAY_HIT_DTYPE") = rayhit_dtype;
-+
-     nb::enum_<joltsim::ShapeType>(m, "ShapeType")
-         .value("Box", joltsim::ShapeType::Box)
-         .value("Sphere", joltsim::ShapeType::Sphere)
-@@ -69,7 +147,8 @@ NB_MODULE(_core, m) {
-         .def_rw("constraint_warm_start", &joltsim::SolverConfig::constraint_warm_start)
-         .def_rw("max_bodies", &joltsim::SolverConfig::max_bodies)
-         .def_rw("max_body_pairs", &joltsim::SolverConfig::max_body_pairs)
--        .def_rw("max_contact_constraints", &joltsim::SolverConfig::max_contact_constraints);
-+        .def_rw("max_contact_constraints", &joltsim::SolverConfig::max_contact_constraints)
-+        .def_rw("max_contacts", &joltsim::SolverConfig::max_contacts);
- 
-     nb::class_<joltsim::MotorConfig>(m, "MotorConfig")
-         .def(nb::init<>())
-@@ -165,6 +244,51 @@ NB_MODULE(_core, m) {
-         .def("reset", &joltsim::World::reset)
-         .def("set_articulation_motor_config", &joltsim::World::set_articulation_motor_config,
-              nb::arg("art_idx"), nb::arg("joint_idx"), nb::arg("motor"))
-+        .def("set_body_pose", [](joltsim::World& w, uint32_t body_idx, std::array<float, 3> pos, std::array<float, 4> quat) {
-+            w.set_body_pose(body_idx, pos.data(), quat.data());
-+        }, nb::arg("body_idx"), nb::arg("pos"), nb::arg("quat") = std::array<float, 4>{0, 0, 0, 1})
-+        .def("save_state", [](const joltsim::World& w) {
-+            std::string s = w.save_state();
-+            return nb::bytes(s.data(), s.size());
-+        })
-+        .def("load_state", [](joltsim::World& w, nb::bytes data) {
-+            w.load_state(std::string(data.c_str(), data.size()));
-+        }, nb::arg("data"))
-+        .def("raycast_batch", [rayhit_dtype](nb::handle self, ConstFloatArray2D starts, ConstFloatArray2D directions, float max_dist) {
-+            auto& w = nb::cast<joltsim::World&>(self);
-+            if (starts.shape(1) != 3 || directions.shape(1) != 3 || starts.shape(0) != directions.shape(0)) {
-+                throw std::invalid_argument("starts and directions must have shape (M, 3)");
-+            }
-+            const uint32_t m_rays = static_cast<uint32_t>(starts.shape(0));
-+            const joltsim::RayHit* ptr = nullptr;
-+            {
-+                nb::gil_scoped_release release;
-+                ptr = w.raycast_batch(starts.data(), directions.data(), m_rays, max_dist);
-+            }
-+            return make_rayhit_view_1d(self, rayhit_dtype, ptr, m_rays);
-+        }, nb::arg("starts"), nb::arg("directions"), nb::arg("max_dist") = 10.0f)
-+        .def("calculate_ik", [](const joltsim::World& w,
-+                                uint32_t art_idx,
-+                                uint32_t link_idx,
-+                                std::array<float, 3> target_pos,
-+                                std::optional<std::array<float, 4>> target_quat,
-+                                std::optional<ConstFloatArray1D> q_init,
-+                                int max_iters,
-+                                float tol,
-+                                float damping) {
-+            const float* tq_ptr = target_quat ? target_quat->data() : nullptr;
-+            const float* qi_ptr = q_init ? q_init->data() : nullptr;
-+            std::vector<float> res = w.calculate_ik(
-+                art_idx, link_idx, target_pos.data(), tq_ptr, qi_ptr, max_iters, tol, damping);
-+            return res;
-+        }, nb::arg("art_idx"), nb::arg("link_idx"), nb::arg("target_pos"),
-+           nb::arg("target_quat") = nb::none(), nb::arg("q_init") = nb::none(),
-+           nb::arg("max_iters") = 64, nb::arg("tol") = 1e-4f, nb::arg("damping") = 0.05f)
-+        .def_prop_ro("contact_count", &joltsim::World::contact_count)
-+        .def_prop_ro("contacts", [contact_dtype](nb::handle self) {
-+            const auto& w = nb::cast<const joltsim::World&>(self);
-+            return make_contact_view(self, contact_dtype, w.contacts_data(), w.contact_count());
-+        })
-         .def_prop_ro("num_bodies", &joltsim::World::num_bodies)
-         .def_prop_ro("num_articulations", &joltsim::World::num_articulations)
-         .def_prop_ro("nq", &joltsim::World::nq)
-@@ -217,6 +341,91 @@ NB_MODULE(_core, m) {
-         }, nb::arg("env_ids"))
-         .def("set_articulation_motor_config", &joltsim::VecWorld::set_articulation_motor_config,
-              nb::arg("art_idx"), nb::arg("joint_idx"), nb::arg("motor"))
-+        .def("set_body_poses", [](joltsim::VecWorld& vw, UIntArray1D env_ids, uint32_t body_idx,
-+                                  ConstFloatArray2D pos_2d, ConstFloatArray2D quat_2d) {
-+            const uint32_t cnt = static_cast<uint32_t>(env_ids.shape(0));
-+            if (pos_2d.shape(0) != cnt || pos_2d.shape(1) != 3 ||
-+                quat_2d.shape(0) != cnt || quat_2d.shape(1) != 4) {
-+                throw std::invalid_argument("pos_2d must be (K, 3) and quat_2d must be (K, 4)");
-+            }
-+            vw.set_body_poses(env_ids.data(), cnt, body_idx, pos_2d.data(), quat_2d.data());
-+        }, nb::arg("env_ids"), nb::arg("body_idx"), nb::arg("pos"), nb::arg("quat"))
-+        .def("save_state", [](const joltsim::VecWorld& vw) {
-+            std::vector<std::string> raw = vw.save_state();
-+            nb::list out;
-+            for (const auto& s : raw) {
-+                out.append(nb::bytes(s.data(), s.size()));
-+            }
-+            return out;
-+        })
-+        .def("load_state", [](joltsim::VecWorld& vw, nb::list states) {
-+            std::vector<std::string> raw;
-+            raw.reserve(states.size());
-+            for (nb::handle item : states) {
-+                nb::bytes b = nb::cast<nb::bytes>(item);
-+                raw.emplace_back(b.c_str(), b.size());
-+            }
-+            vw.load_state(raw);
-+        }, nb::arg("states"))
-+        .def("raycast_batch", [rayhit_dtype](nb::handle self, nb::object starts_obj, nb::object dirs_obj, float max_dist) {
-+            auto& vw = nb::cast<joltsim::VecWorld&>(self);
-+            nb::module_ np = nb::module_::import_("numpy");
-+            nb::object s_np = np.attr("ascontiguousarray")(starts_obj, np.attr("float32"));
-+            nb::object d_np = np.attr("ascontiguousarray")(dirs_obj, np.attr("float32"));
-+            int ndim = nb::cast<int>(s_np.attr("ndim"));
-+            const joltsim::RayHit* ptr = nullptr;
-+            uint32_t m_rays = 0;
-+
-+            if (ndim == 2) {
-+                auto starts = nb::cast<ConstFloatArray2D>(s_np);
-+                auto dirs = nb::cast<ConstFloatArray2D>(d_np);
-+                if (starts.shape(1) != 3 || dirs.shape(1) != 3 || starts.shape(0) != dirs.shape(0)) {
-+                    throw std::invalid_argument("starts and directions must have shape (M, 3)");
-+                }
-+                m_rays = static_cast<uint32_t>(starts.shape(0));
-+                nb::gil_scoped_release release;
-+                ptr = vw.raycast_batch(starts.data(), dirs.data(), m_rays, max_dist, false);
-+            } else if (ndim == 3) {
-+                auto starts = nb::cast<nb::ndarray<nb::numpy, const float, nb::ndim<3>, nb::c_contig>>(s_np);
-+                auto dirs = nb::cast<nb::ndarray<nb::numpy, const float, nb::ndim<3>, nb::c_contig>>(d_np);
-+                if (starts.shape(0) != vw.num_envs() || starts.shape(2) != 3 ||
-+                    dirs.shape(0) != vw.num_envs() || dirs.shape(2) != 3 ||
-+                    starts.shape(1) != dirs.shape(1)) {
-+                    throw std::invalid_argument("3D starts/directions must have shape (N, M, 3)");
-+                }
-+                m_rays = static_cast<uint32_t>(starts.shape(1));
-+                nb::gil_scoped_release release;
-+                ptr = vw.raycast_batch(starts.data(), dirs.data(), m_rays, max_dist, true);
-+            } else {
-+                throw std::invalid_argument("starts and directions must be 2D (M, 3) or 3D (N, M, 3)");
-+            }
-+            return make_rayhit_view_2d(self, rayhit_dtype, ptr, vw.num_envs(), m_rays);
-+        }, nb::arg("starts"), nb::arg("directions"), nb::arg("max_dist") = 10.0f)
-+        .def("calculate_ik", [](const joltsim::VecWorld& vw,
-+                                uint32_t env_idx,
-+                                uint32_t art_idx,
-+                                uint32_t link_idx,
-+                                std::array<float, 3> target_pos,
-+                                std::optional<std::array<float, 4>> target_quat,
-+                                std::optional<ConstFloatArray1D> q_init,
-+                                int max_iters,
-+                                float tol,
-+                                float damping) {
-+            const float* tq_ptr = target_quat ? target_quat->data() : nullptr;
-+            const float* qi_ptr = q_init ? q_init->data() : nullptr;
-+            return vw.calculate_ik(
-+                env_idx, art_idx, link_idx, target_pos.data(), tq_ptr, qi_ptr, max_iters, tol, damping);
-+        }, nb::arg("env_idx"), nb::arg("art_idx"), nb::arg("link_idx"), nb::arg("target_pos"),
-+           nb::arg("target_quat") = nb::none(), nb::arg("q_init") = nb::none(),
-+           nb::arg("max_iters") = 64, nb::arg("tol") = 1e-4f, nb::arg("damping") = 0.05f)
-+        .def_prop_ro("total_contact_count", &joltsim::VecWorld::total_contact_count)
-+        .def_prop_ro("contact_counts", [](joltsim::VecWorld& vw) {
-+            return UIntOutArray1D(const_cast<uint32_t*>(vw.contact_counts_data()), {vw.num_envs()});
-+        }, nb::rv_policy::reference_internal)
-+        .def_prop_ro("contacts", [contact_dtype](nb::handle self) {
-+            const auto& vw = nb::cast<const joltsim::VecWorld&>(self);
-+            return make_contact_view(self, contact_dtype, vw.contacts_data(), vw.total_contact_count());
-+        })
-         .def_prop_ro("num_envs", &joltsim::VecWorld::num_envs)
-         .def_prop_ro("num_threads", &joltsim::VecWorld::num_threads)
-         .def_prop_ro("num_bodies", &joltsim::VecWorld::num_bodies)
-diff --git a/src/sensors.cpp b/src/sensors.cpp
-new file mode 100644
-index 0000000..28ee867
---- /dev/null
-+++ b/src/sensors.cpp
-@@ -0,0 +1,153 @@
-+#include "joltsim/sensors.hpp"
-+
-+#include <Jolt/Physics/Body/Body.h>
-+#include <Jolt/Physics/Body/BodyLock.h>
-+#include <Jolt/Physics/Collision/CastResult.h>
-+#include <Jolt/Physics/Collision/EstimateCollisionResponse.h>
-+#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
-+#include <Jolt/Physics/Collision/RayCast.h>
-+#include <Jolt/Physics/PhysicsSystem.h>
-+
-+#include <cmath>
-+#include <cstring>
-+
-+namespace joltsim {
-+
-+void WorldStepListener::OnStep(const JPH::PhysicsStepListenerContext&) {
-+    if (contact_count_ != nullptr) {
-+        contact_count_->store(0, std::memory_order_relaxed);
-+    }
-+}
-+
-+void WorldContactListener::OnContactAdded(const JPH::Body& inBody1,
-+                                          const JPH::Body& inBody2,
-+                                          const JPH::ContactManifold& inManifold,
-+                                          JPH::ContactSettings& ioSettings) {
-+    record_contact(inBody1, inBody2, inManifold, ioSettings, false);
-+}
-+
-+void WorldContactListener::OnContactPersisted(const JPH::Body& inBody1,
-+                                              const JPH::Body& inBody2,
-+                                              const JPH::ContactManifold& inManifold,
-+                                              JPH::ContactSettings& ioSettings) {
-+    record_contact(inBody1, inBody2, inManifold, ioSettings, true);
-+}
-+
-+void WorldContactListener::record_contact(const JPH::Body& inBody1,
-+                                          const JPH::Body& inBody2,
-+                                          const JPH::ContactManifold& inManifold,
-+                                          const JPH::ContactSettings& ioSettings,
-+                                          bool persisted) {
-+    if (buffer_ == nullptr || contact_count_ == nullptr || max_contacts_ == 0) {
-+        return;
-+    }
-+    const uint32_t slot = contact_count_->fetch_add(1, std::memory_order_relaxed);
-+    if (slot >= max_contacts_) {
-+        return;
-+    }
-+
-+    const uint32_t raw_b1 = static_cast<uint32_t>(inBody1.GetUserData());
-+    const uint32_t raw_b2 = static_cast<uint32_t>(inBody2.GetUserData());
-+    const bool swapped = (raw_b1 > raw_b2);
-+
-+    ContactEvent& ev = (*buffer_)[slot];
-+    ev.env_id = env_id_;
-+    ev.body1 = swapped ? raw_b2 : raw_b1;
-+    ev.body2 = swapped ? raw_b1 : raw_b2;
-+    ev.flags = (persisted ? 1u : 0u) | ((inBody1.IsSensor() || inBody2.IsSensor()) ? 2u : 0u);
-+
-+    const JPH::RVec3 pos = !inManifold.mRelativeContactPointsOn1.empty()
-+        ? (swapped ? inManifold.GetWorldSpaceContactPointOn2(0) : inManifold.GetWorldSpaceContactPointOn1(0))
-+        : inManifold.mBaseOffset;
-+
-+    const JPH::Vec3 normal = swapped ? -inManifold.mWorldSpaceNormal : inManifold.mWorldSpaceNormal;
-+
-+    ev.px = static_cast<float>(pos.GetX());
-+    ev.py = static_cast<float>(pos.GetY());
-+    ev.pz = static_cast<float>(pos.GetZ());
-+    ev.nx = normal.GetX();
-+    ev.ny = normal.GetY();
-+    ev.nz = normal.GetZ();
-+    ev.penetration = inManifold.mPenetrationDepth;
-+
-+    if (inBody1.IsSensor() || inBody2.IsSensor()) {
-+        ev.impulse = 0.0f;
-+    } else {
-+        JPH::CollisionEstimationResult est;
-+        JPH::EstimateCollisionResponse(inBody1, inBody2, inManifold, est, ioSettings, 1.0f, 4);
-+        float total_imp = 0.0f;
-+        for (float imp : est.mContactImpulse) {
-+            total_imp += imp;
-+        }
-+        ev.impulse = total_imp;
-+    }
-+    std::memset(ev._pad, 0, sizeof(ev._pad));
-+}
-+
-+void cast_ray_batch(const JPH::PhysicsSystem& sys,
-+                    const float* starts,
-+                    const float* directions,
-+                    uint32_t num_rays,
-+                    float max_dist,
-+                    RayHit* out_hits) {
-+    const JPH::NarrowPhaseQuery& nq = sys.GetNarrowPhaseQueryNoLock();
-+    const JPH::BodyLockInterfaceNoLock& lock_iface = sys.GetBodyLockInterfaceNoLock();
-+
-+    for (uint32_t i = 0; i < num_rays; ++i) {
-+        const float sx = starts[i * 3 + 0];
-+        const float sy = starts[i * 3 + 1];
-+        const float sz = starts[i * 3 + 2];
-+        const float dx = directions[i * 3 + 0];
-+        const float dy = directions[i * 3 + 1];
-+        const float dz = directions[i * 3 + 2];
-+
-+        RayHit& out = out_hits[i];
-+        const float len_sq = dx * dx + dy * dy + dz * dz;
-+        if (len_sq < 1e-12f || max_dist <= 0.0f) {
-+            out.body_idx = -1;
-+            out.fraction = 1.0f;
-+            out.px = sx;
-+            out.py = sy;
-+            out.pz = sz;
-+            out.nx = 0.0f;
-+            out.ny = 0.0f;
-+            out.nz = 0.0f;
-+            continue;
-+        }
-+
-+        const float inv_len = 1.0f / std::sqrt(len_sq);
-+        const JPH::RVec3 origin(sx, sy, sz);
-+        const JPH::Vec3 ray_vec(dx * inv_len * max_dist, dy * inv_len * max_dist, dz * inv_len * max_dist);
-+        const JPH::RRayCast ray(origin, ray_vec);
-+
-+        JPH::RayCastResult hit;
-+        if (nq.CastRay(ray, hit)) {
-+            const JPH::RVec3 hit_pos = ray.GetPointOnRay(hit.mFraction);
-+            JPH::BodyLockRead lock(lock_iface, hit.mBodyID);
-+            if (lock.Succeeded()) {
-+                const JPH::Body& b = lock.GetBody();
-+                const JPH::Vec3 n = b.GetWorldSpaceSurfaceNormal(hit.mSubShapeID2, hit_pos);
-+                out.body_idx = static_cast<int32_t>(b.GetUserData());
-+                out.fraction = hit.mFraction;
-+                out.px = static_cast<float>(hit_pos.GetX());
-+                out.py = static_cast<float>(hit_pos.GetY());
-+                out.pz = static_cast<float>(hit_pos.GetZ());
-+                out.nx = n.GetX();
-+                out.ny = n.GetY();
-+                out.nz = n.GetZ();
-+                continue;
-+            }
-+        }
-+
-+        out.body_idx = -1;
-+        out.fraction = 1.0f;
-+        out.px = sx + ray_vec.GetX();
-+        out.py = sy + ray_vec.GetY();
-+        out.pz = sz + ray_vec.GetZ();
-+        out.nx = 0.0f;
-+        out.ny = 0.0f;
-+        out.nz = 0.0f;
-+    }
-+}
-+
-+} // namespace joltsim
-diff --git a/src/vec_world.cpp b/src/vec_world.cpp
-index 3116944..aa28d54 100644
---- a/src/vec_world.cpp
-+++ b/src/vec_world.cpp
-@@ -7,7 +7,8 @@
- namespace joltsim {
- 
- VecWorld::VecWorld(uint32_t num_envs, uint32_t num_threads, const SolverConfig& cfg)
--    : num_envs_(std::max(1u, num_envs)) {
-+    : num_envs_(std::max(1u, num_envs)),
-+      max_contacts_per_env_(cfg.max_contacts) {
-     uint32_t hw = std::thread::hardware_concurrency();
-     if (hw == 0) {
-         hw = 4;
-@@ -17,7 +18,14 @@ VecWorld::VecWorld(uint32_t num_envs, uint32_t num_threads, const SolverConfig&
- 
-     worlds_.reserve(num_envs_);
-     for (uint32_t i = 0; i < num_envs_; ++i) {
--        worlds_.push_back(std::make_unique<World>(cfg, 1));
-+        auto w = std::make_unique<World>(cfg, 1);
-+        w->set_env_id(i);
-+        worlds_.push_back(std::move(w));
-+    }
-+
-+    if (!contacts_.allocate(static_cast<size_t>(num_envs_) * max_contacts_per_env_) ||
-+        !contact_counts_.allocate(num_envs_)) {
-+        throw std::bad_alloc();
-     }
- 
-     worker_allocators_.reserve(num_threads_);
-@@ -100,6 +108,21 @@ void VecWorld::set_articulation_motor_config(uint32_t art_idx, uint32_t joint_id
-     }
- }
- 
-+void VecWorld::set_body_poses(const uint32_t* env_ids,
-+                              uint32_t count,
-+                              uint32_t body_idx,
-+                              const float* pos_2d,
-+                              const float* quat_2d) {
-+    for (uint32_t k = 0; k < count; ++k) {
-+        const uint32_t env = env_ids[k];
-+        if (env >= num_envs_) {
-+            continue;
-+        }
-+        worlds_[env]->set_body_pose(body_idx, pos_2d + k * 3, quat_2d + k * 4);
-+        gather_world_state(env);
-+    }
-+}
-+
- void VecWorld::sync_dimensions_and_buffers() {
-     const auto& w0 = *worlds_[0];
-     nq_ = w0.nq();
-@@ -147,11 +170,31 @@ void VecWorld::gather_world_state(uint32_t env_idx) {
-     }
- }
- 
-+void VecWorld::gather_contacts() {
-+    uint32_t total = 0;
-+    for (uint32_t i = 0; i < num_envs_; ++i) {
-+        const uint32_t c = worlds_[i]->contact_count();
-+        contact_counts_[i] = c;
-+        if (c > 0) {
-+            std::memcpy(contacts_.data() + total, worlds_[i]->contacts_data(), c * sizeof(ContactEvent));
-+            total += c;
-+        }
-+    }
-+    total_contacts_ = total;
-+}
-+
- void VecWorld::worker_loop(uint32_t worker_idx) {
-     uint64_t seen_gen = 0;
-     while (true) {
-+        WorkMode mode = WorkMode::Step;
-         float dt = 0.0f;
-         int substeps = 1;
-+        const float* r_starts = nullptr;
-+        const float* r_dirs = nullptr;
-+        uint32_t r_count = 0;
-+        float r_max_dist = 10.0f;
-+        bool r_per_env = false;
-+
-         {
-             std::unique_lock<std::mutex> lock(mutex_);
-             cv_work_.wait(lock, [&]() { return stop_workers_ || step_generation_ != seen_gen; });
-@@ -159,23 +202,39 @@ void VecWorld::worker_loop(uint32_t worker_idx) {
-                 return;
-             }
-             seen_gen = step_generation_;
-+            mode = work_mode_;
-             dt = step_dt_;
-             substeps = step_substeps_;
-+            r_starts = ray_starts_;
-+            r_dirs = ray_dirs_;
-+            r_count = ray_count_;
-+            r_max_dist = ray_max_dist_;
-+            r_per_env = ray_per_env_;
-         }
- 
-         uint32_t local_err = 0;
-         const uint32_t start = (num_envs_ * worker_idx) / num_threads_;
-         const uint32_t end = (num_envs_ * (worker_idx + 1)) / num_threads_;
--        for (uint32_t env = start; env < end; ++env) {
--            if (nu_ > 0) {
--                std::memcpy(
--                    worlds_[env]->ctrl_data(),
--                    ctrl_.data() + static_cast<size_t>(env) * nu_,
--                    nu_ * sizeof(float));
-+
-+        if (mode == WorkMode::Step) {
-+            for (uint32_t env = start; env < end; ++env) {
-+                if (nu_ > 0) {
-+                    std::memcpy(
-+                        worlds_[env]->ctrl_data(),
-+                        ctrl_.data() + static_cast<size_t>(env) * nu_,
-+                        nu_ * sizeof(float));
-+                }
-+                local_err |= worlds_[env]->step_with(
-+                    dt, substeps, worker_allocators_[worker_idx].get(), worker_job_systems_[worker_idx].get());
-+                gather_world_state(env);
-+            }
-+        } else {
-+            for (uint32_t env = start; env < end; ++env) {
-+                const float* s_ptr = r_per_env ? (r_starts + static_cast<size_t>(env) * r_count * 3) : r_starts;
-+                const float* d_ptr = r_per_env ? (r_dirs + static_cast<size_t>(env) * r_count * 3) : r_dirs;
-+                RayHit* out_ptr = ray_hits_.data() + static_cast<size_t>(env) * r_count;
-+                worlds_[env]->raycast_batch_into(s_ptr, d_ptr, r_count, r_max_dist, out_ptr);
-             }
--            local_err |= worlds_[env]->step_with(
--                dt, substeps, worker_allocators_[worker_idx].get(), worker_job_systems_[worker_idx].get());
--            gather_world_state(env);
-         }
- 
-         {
-@@ -189,8 +248,8 @@ void VecWorld::worker_loop(uint32_t worker_idx) {
- }
- 
- uint32_t VecWorld::step(float dt, int substeps) {
-+    uint32_t err = 0;
-     if (num_threads_ <= 1) {
--        uint32_t err = 0;
-         for (uint32_t env = 0; env < num_envs_; ++env) {
-             if (nu_ > 0) {
-                 std::memcpy(
-@@ -202,22 +261,107 @@ uint32_t VecWorld::step(float dt, int substeps) {
-                 dt, substeps, worker_allocators_[0].get(), worker_job_systems_[0].get());
-             gather_world_state(env);
-         }
--        return err;
-+    } else {
-+        {
-+            std::lock_guard<std::mutex> lock(mutex_);
-+            work_mode_ = WorkMode::Step;
-+            step_dt_ = dt;
-+            step_substeps_ = substeps;
-+            step_error_mask_ = 0;
-+            active_workers_ = num_threads_;
-+            ++step_generation_;
-+        }
-+        cv_work_.notify_all();
-+
-+        std::unique_lock<std::mutex> lock(mutex_);
-+        cv_done_.wait(lock, [&]() { return active_workers_ == 0; });
-+        err = step_error_mask_;
-+    }
-+
-+    gather_contacts();
-+    return err;
-+}
-+
-+RayHit* VecWorld::raycast_batch(const float* starts,
-+                                const float* directions,
-+                                uint32_t num_rays,
-+                                float max_dist,
-+                                bool per_env_rays) {
-+    const size_t total_hits = static_cast<size_t>(num_envs_) * num_rays;
-+    if (total_hits > ray_hits_.size()) {
-+        if (!ray_hits_.allocate(total_hits)) {
-+            throw std::bad_alloc();
-+        }
-+    }
-+    if (num_rays == 0) {
-+        return ray_hits_.data();
-+    }
-+
-+    if (num_threads_ <= 1) {
-+        for (uint32_t env = 0; env < num_envs_; ++env) {
-+            const float* s_ptr = per_env_rays ? (starts + static_cast<size_t>(env) * num_rays * 3) : starts;
-+            const float* d_ptr = per_env_rays ? (directions + static_cast<size_t>(env) * num_rays * 3) : directions;
-+            worlds_[env]->raycast_batch_into(
-+                s_ptr, d_ptr, num_rays, max_dist, ray_hits_.data() + static_cast<size_t>(env) * num_rays);
-+        }
-+    } else {
-+        {
-+            std::lock_guard<std::mutex> lock(mutex_);
-+            work_mode_ = WorkMode::Raycast;
-+            ray_starts_ = starts;
-+            ray_dirs_ = directions;
-+            ray_count_ = num_rays;
-+            ray_max_dist_ = max_dist;
-+            ray_per_env_ = per_env_rays;
-+            step_error_mask_ = 0;
-+            active_workers_ = num_threads_;
-+            ++step_generation_;
-+        }
-+        cv_work_.notify_all();
-+
-+        std::unique_lock<std::mutex> lock(mutex_);
-+        cv_done_.wait(lock, [&]() { return active_workers_ == 0; });
-     }
-+    return ray_hits_.data();
-+}
- 
--    {
--        std::lock_guard<std::mutex> lock(mutex_);
--        step_dt_ = dt;
--        step_substeps_ = substeps;
--        step_error_mask_ = 0;
--        active_workers_ = num_threads_;
--        ++step_generation_;
-+std::vector<float> VecWorld::calculate_ik(uint32_t env_idx,
-+                                          uint32_t art_idx,
-+                                          uint32_t link_idx,
-+                                          const float target_pos[3],
-+                                          const float* target_quat_xyzw,
-+                                          const float* q_init,
-+                                          int max_iters,
-+                                          float tol,
-+                                          float damping) const {
-+    if (env_idx >= num_envs_) {
-+        throw std::out_of_range("env_idx out of range");
-     }
--    cv_work_.notify_all();
-+    return worlds_[env_idx]->calculate_ik(
-+        art_idx, link_idx, target_pos, target_quat_xyzw, q_init, max_iters, tol, damping);
-+}
- 
--    std::unique_lock<std::mutex> lock(mutex_);
--    cv_done_.wait(lock, [&]() { return active_workers_ == 0; });
--    return step_error_mask_;
-+std::vector<std::string> VecWorld::save_state() const {
-+    std::vector<std::string> out;
-+    out.reserve(num_envs_);
-+    for (uint32_t i = 0; i < num_envs_; ++i) {
-+        out.push_back(worlds_[i]->save_state());
-+    }
-+    return out;
-+}
-+
-+void VecWorld::load_state(const std::vector<std::string>& states) {
-+    if (states.size() != num_envs_) {
-+        throw std::invalid_argument("states length must match num_envs");
-+    }
-+    for (uint32_t i = 0; i < num_envs_; ++i) {
-+        worlds_[i]->load_state(states[i]);
-+        if (nu_ > 0) {
-+            std::memcpy(ctrl_.data() + static_cast<size_t>(i) * nu_, worlds_[i]->ctrl_data(), nu_ * sizeof(float));
-+        }
-+        gather_world_state(i);
-+    }
-+    gather_contacts();
- }
- 
- void VecWorld::reset_all() {
-@@ -227,6 +371,7 @@ void VecWorld::reset_all() {
-         worlds_[i]->reset();
-         gather_world_state(i);
-     }
-+    gather_contacts();
- }
- 
- void VecWorld::reset_envs(const uint32_t* env_ids, uint32_t count) {
-@@ -242,6 +387,7 @@ void VecWorld::reset_envs(const uint32_t* env_ids, uint32_t count) {
-         worlds_[env]->reset();
-         gather_world_state(env);
-     }
-+    gather_contacts();
- }
- 
- } // namespace joltsim
-diff --git a/src/world.cpp b/src/world.cpp
-index ec56d6a..5379366 100644
---- a/src/world.cpp
-+++ b/src/world.cpp
-@@ -1,4 +1,5 @@
- #include "joltsim/world.hpp"
-+#include "joltsim/ik.hpp"
- 
- #include <Jolt/Physics/Body/Body.h>
- #include <Jolt/Physics/Body/BodyCreationSettings.h>
-@@ -223,9 +224,26 @@ World::World(const SolverConfig& cfg, uint32_t num_threads) : config_(cfg) {
- 
-     apply_solver_settings();
-     physics_system_->SetGravity(JPH::Vec3(0.0f, 0.0f, -9.81f)); // Robotics Z-up default
-+
-+    if (!contacts_.allocate(cfg.max_contacts)) {
-+        throw std::bad_alloc();
-+    }
-+    step_listener_ = std::make_unique<WorldStepListener>(&contact_count_);
-+    contact_listener_ = std::make_unique<WorldContactListener>(0, &contacts_, &contact_count_, cfg.max_contacts);
-+    physics_system_->AddStepListener(step_listener_.get());
-+    physics_system_->SetContactListener(contact_listener_.get());
- }
- 
--World::~World() = default;
-+World::~World() {
-+    if (physics_system_) {
-+        if (contact_listener_) {
-+            physics_system_->SetContactListener(nullptr);
-+        }
-+        if (step_listener_) {
-+            physics_system_->RemoveStepListener(step_listener_.get());
-+        }
-+    }
-+}
- 
- void World::apply_solver_settings() {
-     JPH::PhysicsSettings ps = physics_system_->GetPhysicsSettings();
-@@ -297,6 +315,7 @@ uint32_t World::add_body(const BodyDesc& desc) {
-     bcs.mLinearDamping = desc.linear_damping;
-     bcs.mAngularDamping = desc.angular_damping;
-     bcs.mAllowSleeping = config_.allow_sleeping;
-+    bcs.mUserData = static_cast<uint64_t>(body_ids_.size());
- 
-     if (!desc.is_static) {
-         if (desc.has_explicit_inertia) {
-@@ -393,6 +412,7 @@ uint32_t World::add_articulation(const ArticulationDesc& desc) {
-         bcs.mLinearDamping = link_desc.linear_damping;
-         bcs.mAngularDamping = link_desc.angular_damping;
-         bcs.mAllowSleeping = config_.allow_sleeping;
-+        bcs.mUserData = static_cast<uint64_t>(body_ids_.size());
- 
-         if (!link_desc.is_static) {
-             if (link_desc.has_explicit_inertia) {
-@@ -684,6 +704,7 @@ void World::reset() {
-     }
-     ctrl_.zero();
-     qfrc_.zero();
-+    contact_count_.store(0, std::memory_order_relaxed);
-     sync_buffers(last_substep_dt_);
- }
- 
-@@ -744,4 +765,164 @@ void World::set_articulation_state(uint32_t art_idx, const float* qpos_in, const
-     sync_buffers(last_substep_dt_);
- }
- 
-+void World::set_body_pose(uint32_t body_idx, const float pos[3], const float quat[4]) {
-+    if (body_idx >= body_ids_.size()) {
-+        throw std::out_of_range("body_idx out of range");
-+    }
-+    JPH::BodyInterface& bi = physics_system_->GetBodyInterfaceNoLock();
-+    const JPH::BodyID bid = body_ids_[body_idx];
-+    const bool is_static = (bi.GetMotionType(bid) == JPH::EMotionType::Static);
-+    bi.SetPositionAndRotation(
-+        bid,
-+        JPH::RVec3(pos[0], pos[1], pos[2]),
-+        to_jph_quat(quat),
-+        is_static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);
-+    if (!is_static) {
-+        bi.SetLinearAndAngularVelocity(bid, JPH::Vec3::sZero(), JPH::Vec3::sZero());
-+    }
-+    sync_buffers(last_substep_dt_);
-+}
-+
-+void World::set_env_id(uint32_t env_id) {
-+    if (contact_listener_) {
-+        contact_listener_->set_env_id(env_id);
-+    }
-+}
-+
-+uint32_t World::contact_count() const {
-+    const uint32_t c = contact_count_.load(std::memory_order_relaxed);
-+    return std::min(c, config_.max_contacts);
-+}
-+
-+void World::raycast_batch_into(const float* starts,
-+                               const float* directions,
-+                               uint32_t num_rays,
-+                               float max_dist,
-+                               RayHit* out_hits) const {
-+    cast_ray_batch(*physics_system_, starts, directions, num_rays, max_dist, out_hits);
-+}
-+
-+RayHit* World::raycast_batch(const float* starts,
-+                             const float* directions,
-+                             uint32_t num_rays,
-+                             float max_dist) {
-+    if (num_rays > ray_hits_.size()) {
-+        if (!ray_hits_.allocate(num_rays)) {
-+            throw std::bad_alloc();
-+        }
-+    }
-+    last_ray_count_ = num_rays;
-+    if (num_rays > 0) {
-+        cast_ray_batch(*physics_system_, starts, directions, num_rays, max_dist, ray_hits_.data());
-+    }
-+    return ray_hits_.data();
-+}
-+
-+std::vector<float> World::calculate_ik(uint32_t art_idx,
-+                                       uint32_t link_idx,
-+                                       const float target_pos[3],
-+                                       const float* target_quat_xyzw,
-+                                       const float* q_init,
-+                                       int max_iters,
-+                                       float tol,
-+                                       float damping) const {
-+    if (art_idx >= articulations_.size()) {
-+        throw std::out_of_range("art_idx out of range");
-+    }
-+    return solve_dls_ik(
-+        *physics_system_,
-+        articulations_[art_idx],
-+        link_idx,
-+        target_pos,
-+        target_quat_xyzw,
-+        q_init,
-+        qpos_.data(),
-+        max_iters,
-+        tol,
-+        damping);
-+}
-+
-+std::string World::save_state() const {
-+    JPH::StateRecorderImpl rec;
-+    physics_system_->SaveState(rec);
-+    const std::string jolt_bytes = rec.GetData();
-+
-+    std::string out;
-+    const uint32_t magic = 0x4A534D31; // 'JSM1'
-+    const uint32_t jolt_len = static_cast<uint32_t>(jolt_bytes.size());
-+    const uint32_t ctrl_len = total_nu_;
-+    const uint32_t art_count = static_cast<uint32_t>(articulations_.size());
-+
-+    auto append_raw = [&out](const void* ptr, size_t n) {
-+        out.append(reinterpret_cast<const char*>(ptr), n);
-+    };
-+    append_raw(&magic, sizeof(magic));
-+    append_raw(&jolt_len, sizeof(jolt_len));
-+    append_raw(&ctrl_len, sizeof(ctrl_len));
-+    append_raw(&art_count, sizeof(art_count));
-+    out.append(jolt_bytes);
-+    if (ctrl_len > 0) {
-+        append_raw(ctrl_.data(), ctrl_len * sizeof(float));
-+    }
-+    for (const auto& art : articulations_) {
-+        const uint32_t nj = static_cast<uint32_t>(art.joints.size());
-+        append_raw(&nj, sizeof(nj));
-+        for (const auto& j : art.joints) {
-+            append_raw(&j.last_raw_angle, sizeof(float));
-+            append_raw(&j.unwrapped_angle, sizeof(float));
-+        }
-+    }
-+    return out;
-+}
-+
-+void World::load_state(const std::string& data) {
-+    size_t offset = 0;
-+    auto read_raw = [&data, &offset](void* dst, size_t n) {
-+        if (offset + n > data.size()) {
-+            throw std::runtime_error("Corrupt state snapshot (truncated)");
-+        }
-+        std::memcpy(dst, data.data() + offset, n);
-+        offset += n;
-+    };
-+
-+    uint32_t magic = 0, jolt_len = 0, ctrl_len = 0, art_count = 0;
-+    read_raw(&magic, sizeof(magic));
-+    if (magic != 0x4A534D31) {
-+        throw std::runtime_error("Invalid state snapshot magic");
-+    }
-+    read_raw(&jolt_len, sizeof(jolt_len));
-+    read_raw(&ctrl_len, sizeof(ctrl_len));
-+    read_raw(&art_count, sizeof(art_count));
-+
-+    if (offset + jolt_len > data.size() || ctrl_len != total_nu_ || art_count != articulations_.size()) {
-+        throw std::runtime_error("State snapshot dimensions do not match World");
-+    }
-+
-+    JPH::StateRecorderImpl rec;
-+    rec.WriteBytes(data.data() + offset, jolt_len);
-+    offset += jolt_len;
-+    rec.Rewind();
-+    if (!physics_system_->RestoreState(rec)) {
-+        throw std::runtime_error("Jolt RestoreState failed");
-+    }
-+
-+    if (ctrl_len > 0) {
-+        read_raw(ctrl_.data(), ctrl_len * sizeof(float));
-+    }
-+    for (auto& art : articulations_) {
-+        uint32_t nj = 0;
-+        read_raw(&nj, sizeof(nj));
-+        if (nj != art.joints.size()) {
-+            throw std::runtime_error("Articulation joint count mismatch in snapshot");
-+        }
-+        for (auto& j : art.joints) {
-+            read_raw(&j.last_raw_angle, sizeof(float));
-+            read_raw(&j.unwrapped_angle, sizeof(float));
-+        }
-+    }
-+
-+    contact_count_.store(0, std::memory_order_relaxed);
-+    sync_buffers(last_substep_dt_);
-+}
-+
- } // namespace joltsim
-diff --git a/tests/test_phase2_gym_torch.py b/tests/test_phase2_gym_torch.py
-new file mode 100644
-index 0000000..fd12638
---- /dev/null
-+++ b/tests/test_phase2_gym_torch.py
-@@ -0,0 +1,39 @@
-+import numpy as np
-+import pytest
-+
-+import joltsim
-+import joltsim.envs as jenvs
-+
-+
-+@pytest.mark.parametrize("env_id", ["PandaReach-v0", "A1Walk-v0", "ClutteredGrasp-v0"])
-+def test_gym_vector_envs_step_and_autoreset(env_id):
-+    env = jenvs.make(env_id, num_envs=4, num_threads=2, max_episode_steps=20)
-+    obs, info = env.reset(seed=123)
-+    assert obs.shape == (4, *env.single_observation_space.shape)
-+    assert obs.dtype == np.float32
-+    assert np.all(np.isfinite(obs))
-+
-+    saw_reset = False
-+    for _ in range(25):
-+        actions = env.action_space.sample()
-+        obs, rewards, terminated, truncated, infos = env.step(actions)
-+        assert obs.shape == (4, *env.single_observation_space.shape)
-+        assert rewards.shape == (4,)
-+        assert np.all(np.isfinite(obs))
-+        assert np.all(np.isfinite(rewards))
-+        if "final_observation" in infos:
-+            saw_reset = True
-+    assert saw_reset
-+
-+
-+def test_to_torch_cuda_bridge():
-+    torch = pytest.importorskip("torch")
-+    arr1 = np.arange(24, dtype=np.float32).reshape(4, 6)
-+    arr2 = (np.arange(24, dtype=np.float32).reshape(4, 6) + 100.0)
-+    dev = "cuda" if torch.cuda.is_available() else "cpu"
-+    t1 = joltsim.to_torch(arr1, device=dev, non_blocking=True)
-+    t2 = joltsim.to_torch(arr2, device=dev, non_blocking=True)
-+    assert t1.shape == (4, 6) and t2.shape == (4, 6)
-+    assert t1.dtype == torch.float32
-+    assert np.allclose(t1.cpu().numpy(), arr1)
-+    assert np.allclose(t2.cpu().numpy(), arr2)
-diff --git a/tests/test_phase2_sensors_ik.py b/tests/test_phase2_sensors_ik.py
-new file mode 100644
-index 0000000..96a6179
---- /dev/null
-+++ b/tests/test_phase2_sensors_ik.py
-@@ -0,0 +1,143 @@
-+from pathlib import Path
-+import numpy as np
-+import joltsim
-+
-+PANDA_URDF = (
-+    Path(__file__).resolve().parents[2]
-+    / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
-+)
-+
-+
-+def test_world_and_vec_contacts():
-+    w = joltsim.World()
-+    w.add_ground_plane(z=0.0, friction=0.8)
-+    box = joltsim.BodyDesc()
-+    box.name = "crate"
-+    box.pos = [0.0, 0.0, 0.35]
-+    box.mass = 2.0
-+    s = joltsim.ShapeDesc()
-+    s.type = joltsim.ShapeType.Box
-+    s.half_extents = [0.1, 0.1, 0.1]
-+    box.collision_shapes = [s]
-+    w.add_body(box)
-+
-+    for _ in range(60):
-+        w.step(1.0 / 60.0, 2)
-+
-+    contacts = w.contacts
-+    assert len(contacts) >= 1
-+    assert contacts.dtype == joltsim.CONTACT_DTYPE
-+    assert np.any((contacts["body1"] == 0) & (contacts["body2"] == 1))
-+    assert np.any(contacts["nz"] > 0.9)
-+
-+    w.reset()
-+    assert w.contact_count == 0
-+    assert len(w.contacts) == 0
-+
-+    vw = joltsim.VecWorld(num_envs=4, num_threads=2)
-+    vw.add_ground_plane(z=0.0)
-+    vw.add_body(box)
-+    for _ in range(60):
-+        vw.step(1.0 / 60.0, 2)
-+    assert vw.total_contact_count >= 4
-+    assert np.all(vw.contact_counts >= 1)
-+    assert len(vw.contacts) == vw.total_contact_count
-+
-+
-+def test_raycast_batch_world_and_vec():
-+    w = joltsim.World()
-+    w.add_ground_plane(z=0.0)
-+    box = joltsim.BodyDesc()
-+    box.name = "target"
-+    box.is_static = True
-+    box.pos = [1.0, 0.0, 0.5]
-+    s = joltsim.ShapeDesc()
-+    s.type = joltsim.ShapeType.Box
-+    s.half_extents = [0.25, 0.25, 0.25]
-+    box.collision_shapes = [s]
-+    w.add_body(box)
-+    w.optimize_broadphase()
-+
-+    starts = np.array([
-+        [0.0, 0.0, 2.0],
-+        [1.0, 0.0, 2.0],
-+        [5.0, 5.0, 2.0],
-+    ], dtype=np.float32)
-+    dirs = np.array([
-+        [0.0, 0.0, -1.0],
-+        [0.0, 0.0, -1.0],
-+        [0.0, 0.0, 1.0],  # upward miss
-+    ], dtype=np.float32)
-+
-+    hits = w.raycast_batch(starts, dirs, max_dist=5.0)
-+    assert hits.dtype == joltsim.RAY_HIT_DTYPE
-+    assert hits.shape == (3,)
-+    assert hits["body_idx"][0] == 0 and abs(hits["pz"][0] - 0.0) < 1e-3
-+    assert hits["body_idx"][1] == 1 and abs(hits["pz"][1] - 0.75) < 1e-3
-+    assert hits["nz"][1] > 0.99
-+    assert hits["body_idx"][2] == -1
-+
-+    vw = joltsim.VecWorld(num_envs=4, num_threads=2)
-+    vw.add_ground_plane(z=0.0)
-+    vw.add_body(box)
-+    vw.optimize_broadphase()
-+
-+    vhits = vw.raycast_batch(starts, dirs, max_dist=5.0)
-+    assert vhits.shape == (4, 3)
-+    assert np.all(vhits["body_idx"][:, 0] == 0)
-+    assert np.all(vhits["body_idx"][:, 1] == 1)
-+    assert np.all(vhits["body_idx"][:, 2] == -1)
-+
-+
-+def test_save_and_load_state():
-+    model = joltsim.load_urdf(PANDA_URDF, fixed_base=True, default_kp=250.0, default_kd=25.0)
-+    w = joltsim.World()
-+    w.add_ground_plane(z=-0.01)
-+    w.add_articulation(model.desc)
-+    w.optimize_broadphase()
-+
-+    w.ctrl[:] = np.array([0.3, -0.5, 0.2, -1.5, 0.1, 1.2, 0.5, 0.02, 0.02], dtype=np.float32)
-+    for _ in range(30):
-+        w.step(1.0 / 60.0, 2)
-+
-+    snap = w.save_state()
-+
-+    w.ctrl[:] = np.array([-0.4, -0.2, 0.5, -1.0, -0.3, 1.8, -0.2, 0.01, 0.01], dtype=np.float32)
-+    for _ in range(40):
-+        w.step(1.0 / 60.0, 2)
-+    q_after = w.qpos.copy()
-+    v_after = w.qvel.copy()
-+
-+    w.load_state(snap)
-+    w.ctrl[:] = np.array([-0.4, -0.2, 0.5, -1.0, -0.3, 1.8, -0.2, 0.01, 0.01], dtype=np.float32)
-+    for _ in range(40):
-+        w.step(1.0 / 60.0, 2)
-+
-+    assert np.array_equal(w.qpos, q_after)
-+    assert np.array_equal(w.qvel, v_after)
-+
-+
-+def test_dls_ik_panda():
-+    model = joltsim.load_urdf(PANDA_URDF, fixed_base=True, default_kp=300.0, default_kd=30.0)
-+    w = joltsim.World()
-+    w.set_gravity(0.0, 0.0, 0.0)
-+    w.add_ground_plane(z=-0.01)
-+    w.add_articulation(model.desc)
-+    w.optimize_broadphase()
-+
-+    ee_link_idx = len(model.link_names) - 3  # panda_hand
-+    ee_body_idx = 1 + ee_link_idx
-+    goal = [0.45, 0.20, 0.45]
-+
-+    q_init = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)
-+    q_sol = np.array(
-+        w.calculate_ik(0, ee_link_idx, goal, q_init=q_init, max_iters=100, tol=1e-4, damping=0.05),
-+        dtype=np.float32,
-+    )
-+    w.ctrl[:] = q_sol
-+    for _ in range(180):
-+        w.step(1.0 / 60.0, 4)
-+
-+    ee_actual = w.body_pos[ee_body_idx]
-+    err_mm = float(np.linalg.norm(ee_actual - np.array(goal, dtype=np.float32))) * 1000.0
-+    assert err_mm < 1.0, f"IK reach error too high: {err_mm:.2f} mm"
diff --git a/include/joltsim/types.hpp b/include/joltsim/types.hpp
index 4a873e1..eb4c27b 100644
--- a/include/joltsim/types.hpp
+++ b/include/joltsim/types.hpp
@@ -127,4 +127,30 @@ struct ArticulationDesc {
     bool fixed_base = false;
 };
 
+enum class SoftBendType : uint8_t {
+    None = 0,
+    Distance = 1,
+    Dihedral = 2,
+};
+
+struct SoftBodyDesc {
+    std::string name;
+    float pos[3] = {0.0f, 0.0f, 0.0f};
+    float quat[4] = {0.0f, 0.0f, 0.0f, 1.0f};
+    std::vector<float> vertices;   // flat xyz (3 * V)
+    std::vector<float> inv_masses; // optional per-vertex inv_mass (V), 0 = pinned
+    std::vector<uint32_t> faces;   // triangle indices (3 * F)
+    float compliance = 1e-4f;
+    float shear_compliance = 1e-4f;
+    float bend_compliance = 1e-3f;
+    SoftBendType bend_type = SoftBendType::Distance;
+    uint32_t num_iterations = 8;
+    float linear_damping = 0.1f;
+    float friction = 0.4f;
+    float restitution = 0.0f;
+    float pressure = 0.0f;
+    float vertex_radius = 0.01f;
+    bool faces_double_sided = true;
+};
+
 } // namespace joltsim
diff --git a/include/joltsim/world.hpp b/include/joltsim/world.hpp
index 222da7e..cfdd72a 100644
--- a/include/joltsim/world.hpp
+++ b/include/joltsim/world.hpp
@@ -35,6 +35,7 @@ public:
     uint32_t add_ground_plane(float y = 0.0f, float friction = 0.8f, float restitution = 0.0f);
     uint32_t add_body(const BodyDesc& desc);
     uint32_t add_articulation(const ArticulationDesc& desc);
+    uint32_t add_soft_body(const SoftBodyDesc& desc);
 
     void set_gravity(float x, float y, float z);
     void set_solver_config(const SolverConfig& cfg);
@@ -82,7 +83,16 @@ public:
     void load_state(const std::string& data);
 
     uint32_t num_bodies() const { return static_cast<uint32_t>(body_ids_.size()); }
+    uint32_t num_soft_bodies() const { return static_cast<uint32_t>(soft_bodies_.size()); }
     uint32_t num_articulations() const { return static_cast<uint32_t>(articulations_.size()); }
+
+    // Soft body accessors
+    uint32_t soft_body_vertex_count(uint32_t sb_idx) const;
+    uint32_t soft_body_face_count(uint32_t sb_idx) const;
+    float* soft_body_vertices_data(uint32_t sb_idx);
+    const uint32_t* soft_body_faces_data(uint32_t sb_idx) const;
+    void set_soft_body_vertex_inv_mass(uint32_t sb_idx, uint32_t vert_idx, float inv_mass);
+    void set_soft_body_pressure(uint32_t sb_idx, float pressure);
     uint32_t nq() const { return total_nq_; }
     uint32_t nv() const { return total_nv_; }
     uint32_t nu() const { return total_nu_; }
@@ -156,6 +166,15 @@ private:
     std::unique_ptr<WorldStepListener> step_listener_;
     std::unique_ptr<WorldContactListener> contact_listener_;
 
+    struct SoftBodyRuntime {
+        JPH::BodyID id;
+        uint32_t num_vertices = 0;
+        uint32_t num_faces = 0;
+        AlignedBuffer<float, 64> vertices_world;
+        AlignedBuffer<uint32_t, 64> faces;
+    };
+    std::vector<SoftBodyRuntime> soft_bodies_;
+
     AlignedBuffer<RayHit, 32> ray_hits_;
     uint32_t last_ray_count_ = 0;
 };
diff --git a/pyproject.toml b/pyproject.toml
index 810b7ff..8d92349 100644
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -23,6 +23,7 @@ cmake.args = [
 ]
 wheel.packages = ["python/joltsim"]
 wheel.install-dir = "joltsim"
+sdist.include = ["CMakeLists.txt", "include/**", "src/**", "python/**"]
 
 [tool.pytest.ini_options]
 testpaths = ["tests"]
diff --git a/python/joltsim/__init__.py b/python/joltsim/__init__.py
index 3275aa7..9a7dc0f 100644
--- a/python/joltsim/__init__.py
+++ b/python/joltsim/__init__.py
@@ -9,10 +9,14 @@ from joltsim._core import (
     MotorMode,
     ShapeDesc,
     ShapeType,
+    SoftBendType,
+    SoftBodyDesc,
     SolverConfig,
     VecWorld,
     World,
 )
+from joltsim.assets import get_asset_path
+from joltsim.mjcf import MjcfModel, load_mjcf
 from joltsim.torch_bridge import to_torch
 from joltsim.urdf import UrdfModel, load_urdf
 
@@ -23,14 +27,19 @@ __all__ = [
     "BodyDesc",
     "JointDesc",
     "JointType",
+    "MjcfModel",
     "MotorConfig",
     "MotorMode",
     "ShapeDesc",
     "ShapeType",
+    "SoftBendType",
+    "SoftBodyDesc",
     "SolverConfig",
     "UrdfModel",
     "VecWorld",
     "World",
+    "get_asset_path",
+    "load_mjcf",
     "load_urdf",
     "to_torch",
 ]
diff --git a/python/joltsim/assets.py b/python/joltsim/assets.py
new file mode 100644
index 0000000..6672cfc
--- /dev/null
+++ b/python/joltsim/assets.py
@@ -0,0 +1,13 @@
+from __future__ import annotations
+
+from importlib import resources
+from pathlib import Path
+
+
+def get_asset_path(rel_path: str) -> Path:
+    """Resolve a bundled asset path inside `joltsim/assets/`."""
+    base = Path(str(resources.files("joltsim").joinpath("assets")))
+    candidate = base / rel_path
+    if candidate.exists():
+        return candidate
+    raise FileNotFoundError(f"Bundled asset not found: {rel_path} (searched {base})")
diff --git a/python/joltsim/assets/ATTRIBUTION.md b/python/joltsim/assets/ATTRIBUTION.md
new file mode 100644
index 0000000..8160cf1
--- /dev/null
+++ b/python/joltsim/assets/ATTRIBUTION.md
@@ -0,0 +1,7 @@
+# Bundled Assets Attribution
+
+JoltSim bundles minimal collision-only robot descriptions and benchmark XMLs for standalone operation:
+
+- **Franka Panda (`franka_panda/`)**: `panda.urdf` and `meshes/collision/*.obj` sourced from Bullet3 `pybullet_data`, licensed under the Apache License 2.0 (see `franka_panda/LICENSE.txt`).
+- **Unitree A1 (`a1/`)**: `a1.urdf` sourced from Bullet3 `pybullet_data`, licensed under the Mozilla Public License 2.0 (see `a1/LICENSE`).
+- **Classic MJCF Benchmarks (`mjcf/`)**: `ant.xml`, `half_cheetah.xml`, `hopper.xml`, `walker2d.xml`, and `humanoid.xml` sourced from Bullet3 `data/mjcf/` (derived from MuJoCo models; see `mjcf/license.txt`).
diff --git a/python/joltsim/assets/a1/LICENSE b/python/joltsim/assets/a1/LICENSE
new file mode 100644
index 0000000..b98a971
--- /dev/null
+++ b/python/joltsim/assets/a1/LICENSE
@@ -0,0 +1,375 @@
+
+Mozilla Public License Version 2.0
+==================================
+
+1. Definitions
+--------------
+
+1.1. "Contributor"
+    means each individual or legal entity that creates, contributes to
+    the creation of, or owns Covered Software.
+
+1.2. "Contributor Version"
+    means the combination of the Contributions of others (if any) used
+    by a Contributor and that particular Contributor's Contribution.
+
+1.3. "Contribution"
+    means Covered Software of a particular Contributor.
+
+1.4. "Covered Software"
+    means Source Code Form to which the initial Contributor has attached
+    the notice in Exhibit A, the Executable Form of such Source Code
+    Form, and Modifications of such Source Code Form, in each case
+    including portions thereof.
+
+1.5. "Incompatible With Secondary Licenses"
+    means
+
+    (a) that the initial Contributor has attached the notice described
+        in Exhibit B to the Covered Software; or
+
+    (b) that the Covered Software was made available under the terms of
+        version 1.1 or earlier of the License, but not also under the
+        terms of a Secondary License.
+
+1.6. "Executable Form"
+    means any form of the work other than Source Code Form.
+
+1.7. "Larger Work"
+    means a work that combines Covered Software with other material, in
+    a separate file or files, that is not Covered Software.
+
+1.8. "License"
+    means this document.
+
+1.9. "Licensable"
+    means having the right to grant, to the maximum extent possible,
+    whether at the time of the initial grant or subsequently, any and
+    all of the rights conveyed by this License.
+
+1.10. "Modifications"
+    means any of the following:
+
+    (a) any file in Source Code Form that results from an addition to,
+        deletion from, or modification of the contents of Covered
+        Software; or
+
+    (b) any new file in Source Code Form that contains any Covered
+        Software.
+
+1.11. "Patent Claims" of a Contributor
+    means any patent claim(s), including without limitation, method,
+    process, and apparatus claims, in any patent Licensable by such
+    Contributor that would be infringed, but for the grant of the
+    License, by the making, using, selling, offering for sale, having
+    made, import, or transfer of either its Contributions or its
+    Contributor Version.
+
+1.12. "Secondary License"
+    means either the GNU General Public License, Version 2.0, the GNU
+    Lesser General Public License, Version 2.1, the GNU Affero General
+    Public License, Version 3.0, or any later versions of those
+    licenses.
+
+1.13. "Source Code Form"
+    means the form of the work preferred for making modifications.
+
+1.14. "You" (or "Your")
+    means an individual or a legal entity exercising rights under this
+    License. For legal entities, "You" includes any entity that
+    controls, is controlled by, or is under common control with You. For
+    purposes of this definition, "control" means (a) the power, direct
+    or indirect, to cause the direction or management of such entity,
+    whether by contract or otherwise, or (b) ownership of more than
+    fifty percent (50%) of the outstanding shares or beneficial
+    ownership of such entity.
+
+2. License Grants and Conditions
+--------------------------------
+
+2.1. Grants
+
+Each Contributor hereby grants You a world-wide, royalty-free,
+non-exclusive license:
+
+(a) under intellectual property rights (other than patent or trademark)
+    Licensable by such Contributor to use, reproduce, make available,
+    modify, display, perform, distribute, and otherwise exploit its
+    Contributions, either on an unmodified basis, with Modifications, or
+    as part of a Larger Work; and
+
+(b) under Patent Claims of such Contributor to make, use, sell, offer
+    for sale, have made, import, and otherwise transfer either its
+    Contributions or its Contributor Version.
+
+2.2. Effective Date
+
+The licenses granted in Section 2.1 with respect to any Contribution
+become effective for each Contribution on the date the Contributor first
+distributes such Contribution.
+
+2.3. Limitations on Grant Scope
+
+The licenses granted in this Section 2 are the only rights granted under
+this License. No additional rights or licenses will be implied from the
+distribution or licensing of Covered Software under this License.
+Notwithstanding Section 2.1(b) above, no patent license is granted by a
+Contributor:
+
+(a) for any code that a Contributor has removed from Covered Software;
+    or
+
+(b) for infringements caused by: (i) Your and any other third party's
+    modifications of Covered Software, or (ii) the combination of its
+    Contributions with other software (except as part of its Contributor
+    Version); or
+
+(c) under Patent Claims infringed by Covered Software in the absence of
+    its Contributions.
+
+This License does not grant any rights in the trademarks, service marks,
+or logos of any Contributor (except as may be necessary to comply with
+the notice requirements in Section 3.4).
+
+2.4. Subsequent Licenses
+
+No Contributor makes additional grants as a result of Your choice to
+distribute the Covered Software under a subsequent version of this
+License (see Section 10.2) or under the terms of a Secondary License (if
+permitted under the terms of Section 3.3).
+
+2.5. Representation
+
+Each Contributor represents that the Contributor believes its
+Contributions are its original creation(s) or it has sufficient rights
+to grant the rights to its Contributions conveyed by this License.
+
+2.6. Fair Use
+
+This License is not intended to limit any rights You have under
+applicable copyright doctrines of fair use, fair dealing, or other
+equivalents.
+
+2.7. Conditions
+
+Sections 3.1, 3.2, 3.3, and 3.4 are conditions of the licenses granted
+in Section 2.1.
+
+3. Responsibilities
+-------------------
+
+3.1. Distribution of Source Form
+
+All distribution of Covered Software in Source Code Form, including any
+Modifications that You create or to which You contribute, must be under
+the terms of this License. You must inform recipients that the Source
+Code Form of the Covered Software is governed by the terms of this
+License, and how they can obtain a copy of this License. You may not
+attempt to alter or restrict the recipients' rights in the Source Code
+Form.
+
+3.2. Distribution of Executable Form
+
+If You distribute Covered Software in Executable Form then:
+
+(a) such Covered Software must also be made available in Source Code
+    Form, as described in Section 3.1, and You must inform recipients of
+    the Executable Form how they can obtain a copy of such Source Code
+    Form by reasonable means in a timely manner, at a charge no more
+    than the cost of distribution to the recipient; and
+
+(b) You may distribute such Executable Form under the terms of this
+    License, or sublicense it under different terms, provided that the
+    license for the Executable Form does not attempt to limit or alter
+    the recipients' rights in the Source Code Form under this License.
+
+3.3. Distribution of a Larger Work
+
+You may create and distribute a Larger Work under terms of Your choice,
+provided that You also comply with the requirements of this License for
+the Covered Software. If the Larger Work is a combination of Covered
+Software with a work governed by one or more Secondary Licenses, and the
+Covered Software is not Incompatible With Secondary Licenses, this
+License permits You to additionally distribute such Covered Software
+under the terms of such Secondary License(s), so that the recipient of
+the Larger Work may, at their option, further distribute the Covered
+Software under the terms of either this License or such Secondary
+License(s).
+
+3.4. Notices
+
+You may not remove or alter the substance of any license notices
+(including copyright notices, patent notices, disclaimers of warranty,
+or limitations of liability) contained within the Source Code Form of
+the Covered Software, except that You may alter any license notices to
+the extent required to remedy known factual inaccuracies.
+
+3.5. Application of Additional Terms
+
+You may choose to offer, and to charge a fee for, warranty, support,
+indemnity or liability obligations to one or more recipients of Covered
+Software. However, You may do so only on Your own behalf, and not on
+behalf of any Contributor. You must make it absolutely clear that any
+such warranty, support, indemnity, or liability obligation is offered by
+You alone, and You hereby agree to indemnify every Contributor for any
+liability incurred by such Contributor as a result of warranty, support,
+indemnity or liability terms You offer. You may include additional
+disclaimers of warranty and limitations of liability specific to any
+jurisdiction.
+
+4. Inability to Comply Due to Statute or Regulation
+---------------------------------------------------
+
+If it is impossible for You to comply with any of the terms of this
+License with respect to some or all of the Covered Software due to
+statute, judicial order, or regulation then You must: (a) comply with
+the terms of this License to the maximum extent possible; and (b)
+describe the limitations and the code they affect. Such description must
+be placed in a text file included with all distributions of the Covered
+Software under this License. Except to the extent prohibited by statute
+or regulation, such description must be sufficiently detailed for a
+recipient of ordinary skill to be able to understand it.
+
+5. Termination
+--------------
+
+5.1. The rights granted under this License will terminate automatically
+if You fail to comply with any of its terms. However, if You become
+compliant, then the rights granted under this License from a particular
+Contributor are reinstated (a) provisionally, unless and until such
+Contributor explicitly and finally terminates Your grants, and (b) on an
+ongoing basis, if such Contributor fails to notify You of the
+non-compliance by some reasonable means prior to 60 days after You have
+come back into compliance. Moreover, Your grants from a particular
+Contributor are reinstated on an ongoing basis if such Contributor
+notifies You of the non-compliance by some reasonable means, this is the
+first time You have received notice of non-compliance with this License
+from such Contributor, and You become compliant prior to 30 days after
+Your receipt of the notice.
+
+5.2. If You initiate litigation against any entity by asserting a patent
+infringement claim (excluding declaratory judgment actions,
+counter-claims, and cross-claims) alleging that a Contributor Version
+directly or indirectly infringes any patent, then the rights granted to
+You by any and all Contributors for the Covered Software under Section
+2.1 of this License shall terminate.
+
+5.3. In the event of termination under Sections 5.1 or 5.2 above, all
+end user license agreements (excluding distributors and resellers) which
+have been validly granted by You or Your distributors under this License
+prior to termination shall survive termination.
+
+************************************************************************
+*                                                                      *
+*  6. Disclaimer of Warranty                                           *
+*  -------------------------                                           *
+*                                                                      *
+*  Covered Software is provided under this License on an "as is"       *
+*  basis, without warranty of any kind, either expressed, implied, or  *
+*  statutory, including, without limitation, warranties that the       *
+*  Covered Software is free of defects, merchantable, fit for a        *
+*  particular purpose or non-infringing. The entire risk as to the     *
+*  quality and performance of the Covered Software is with You.        *
+*  Should any Covered Software prove defective in any respect, You     *
+*  (not any Contributor) assume the cost of any necessary servicing,   *
+*  repair, or correction. This disclaimer of warranty constitutes an   *
+*  essential part of this License. No use of any Covered Software is   *
+*  authorized under this License except under this disclaimer.         *
+*                                                                      *
+************************************************************************
+
+************************************************************************
+*                                                                      *
+*  7. Limitation of Liability                                          *
+*  --------------------------                                          *
+*                                                                      *
+*  Under no circumstances and under no legal theory, whether tort      *
+*  (including negligence), contract, or otherwise, shall any           *
+*  Contributor, or anyone who distributes Covered Software as          *
+*  permitted above, be liable to You for any direct, indirect,         *
+*  special, incidental, or consequential damages of any character      *
+*  including, without limitation, damages for lost profits, loss of    *
+*  goodwill, work stoppage, computer failure or malfunction, or any    *
+*  and all other commercial damages or losses, even if such party      *
+*  shall have been informed of the possibility of such damages. This   *
+*  limitation of liability shall not apply to liability for death or   *
+*  personal injury resulting from such party's negligence to the       *
+*  extent applicable law prohibits such limitation. Some               *
+*  jurisdictions do not allow the exclusion or limitation of           *
+*  incidental or consequential damages, so this exclusion and          *
+*  limitation may not apply to You.                                    *
+*                                                                      *
+************************************************************************
+
+8. Litigation
+-------------
+
+Any litigation relating to this License may be brought only in the
+courts of a jurisdiction where the defendant maintains its principal
+place of business and such litigation shall be governed by laws of that
+jurisdiction, without reference to its conflict-of-law provisions.
+Nothing in this Section shall prevent a party's ability to bring
+cross-claims or counter-claims.
+
+9. Miscellaneous
+----------------
+
+This License represents the complete agreement concerning the subject
+matter hereof. If any provision of this License is held to be
+unenforceable, such provision shall be reformed only to the extent
+necessary to make it enforceable. Any law or regulation which provides
+that the language of a contract shall be construed against the drafter
+shall not be used to construe this License against a Contributor.
+
+10. Versions of the License
+---------------------------
+
+10.1. New Versions
+
+Mozilla Foundation is the license steward. Except as provided in Section
+10.3, no one other than the license steward has the right to modify or
+publish new versions of this License. Each version will be given a
+distinguishing version number.
+
+10.2. Effect of New Versions
+
+You may distribute the Covered Software under the terms of the version
+of the License under which You originally received the Covered Software,
+or under the terms of any subsequent version published by the license
+steward.
+
+10.3. Modified Versions
+
+If you create software not governed by this License, and you want to
+create a new license for such software, you may create and use a
+modified version of this License if you rename the license and remove
+any references to the name of the license steward (except to note that
+such modified license differs from this License).
+
+10.4. Distributing Source Code Form that is Incompatible With Secondary
+Licenses
+
+If You choose to distribute Source Code Form that is Incompatible With
+Secondary Licenses under the terms of this version of the License, the
+notice described in Exhibit B of this License must be attached.
+
+Exhibit A - Source Code Form License Notice
+-------------------------------------------
+
+  This Source Code Form is subject to the terms of the Mozilla Public
+  License, v. 2.0. If a copy of the MPL was not distributed with this
+  file, You can obtain one at http://mozilla.org/MPL/2.0/.
+
+If it is not possible or desirable to put the notice in a particular
+file, then You may include the notice in a location (such as a LICENSE
+file in a relevant directory) where a recipient would be likely to look
+for such a notice.
+
+You may add additional accurate notices of copyright ownership.
+
+Exhibit B - "Incompatible With Secondary Licenses" Notice
+---------------------------------------------------------
+
+  This Source Code Form is "Incompatible With Secondary Licenses", as
+  defined by the Mozilla Public License, v. 2.0.
+
diff --git a/python/joltsim/assets/a1/a1.urdf b/python/joltsim/assets/a1/a1.urdf
new file mode 100644
index 0000000..5ac8cdf
--- /dev/null
+++ b/python/joltsim/assets/a1/a1.urdf
@@ -0,0 +1,708 @@
+<?xml version="1.0" ?>
+<!-- =================================================================================== -->
+<!-- |    This document was autogenerated by xacro from robot.xacro                    | -->
+<!-- |    EDITING THIS FILE BY HAND IS NOT RECOMMENDED                                 | -->
+<!-- =================================================================================== -->
+<robot name="a1_description" xmlns:xacro="http://www.ros.org/wiki/xacro">
+  <material name="black">
+    <color rgba="0.0 0.0 0.0 1.0"/>
+  </material>
+  <material name="blue">
+    <color rgba="0.0 0.0 0.8 1.0"/>
+  </material>
+  <material name="green">
+    <color rgba="0.0 0.8 0.0 1.0"/>
+  </material>
+  <material name="grey">
+    <color rgba="0.2 0.2 0.2 1.0"/>
+  </material>
+  <material name="silver">
+    <color rgba="0.913725490196 0.913725490196 0.847058823529 1.0"/>
+  </material>
+  <material name="orange">
+    <color rgba="1.0 0.423529411765 0.0392156862745 1.0"/>
+  </material>
+  <material name="brown">
+    <color rgba="0.870588235294 0.811764705882 0.764705882353 1.0"/>
+  </material>
+  <material name="red">
+    <color rgba="0.8 0.0 0.0 1.0"/>
+  </material>
+  <material name="white">
+    <color rgba="1.0 1.0 1.0 1.0"/>
+  </material>
+  <link name="trunk">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="meshes/trunk.obj" scale="1 1 1"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <box size="0.267 0.194 0.114"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <origin rpy="0 0 0" xyz="0.012731 0.002186 0.000515"/>
+      <mass value="4.713"/>
+      <inertia ixx="0.01683993" ixy="8.3902e-05" ixz="0.000597679" iyy="0.056579028" iyz="2.5134e-05" izz="0.064713601"/>
+    </inertial>
+  </link>
+  <joint name="imu_joint" type="fixed">
+    <parent link="trunk"/>
+    <child link="imu_link"/>
+    <origin rpy="0 0 0" xyz="0 0 0"/>
+  </joint>
+  <link name="imu_link">
+    <inertial>
+      <mass value="0.001"/>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/>
+    </inertial>
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <box size="0.001 0.001 0.001"/>
+      </geometry>
+      <material name="red"/>
+    </visual>
+    <collision>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <box size=".001 .001 .001"/>
+      </geometry>
+    </collision>
+  </link>
+  <joint name="FR_hip_joint" type="revolute">
+    <origin rpy="0 0 0" xyz="0.183 -0.047 0"/>
+    <parent link="trunk"/>
+    <child link="FR_hip"/>
+    <axis xyz="1 0 0"/>
+    <dynamics damping="0" friction="0"/>
+    <limit effort="20" lower="-0.802851455917" upper="0.802851455917" velocity="52.4"/>
+  </joint>
+  <link name="FR_hip">
+    <visual>
+      <origin rpy="3.14159265359 0 0" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="meshes/hip.obj" scale="1 1 1"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="1.57079632679 0 0" xyz="0 0 0"/>
+      <geometry>
+        <cylinder length="0.04" radius="0.046"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <origin rpy="0 0 0" xyz="-0.003311 -0.000635 3.1e-05"/>
+      <mass value="0.696"/>
+      <inertia ixx="0.000469246" ixy="9.409e-06" ixz="-3.42e-07" iyy="0.00080749" iyz="4.66e-07" izz="0.000552929"/>
+    </inertial>
+  </link>
+  <joint name="FR_hip_fixed" type="fixed">
+    <origin rpy="0 0 0" xyz="0 -0.081 0"/>
+    <parent link="FR_hip"/>
+    <child link="FR_upper_shoulder"/>
+  </joint>
+  <!-- this link is only for collision -->
+  <link name="FR_upper_shoulder">
+    <inertial>
+      <mass value="0.001"/>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/>
+    </inertial>
+    <collision>
+      <origin rpy="1.57079632679 0 0" xyz="0 0 0"/>
+      <geometry>
+        <cylinder length="0.032" radius="0.041"/>
+      </geometry>
+    </collision>
+  </link>
+  <joint name="FR_upper_joint" type="revolute">
+    <origin rpy="0 0 0" xyz="0 -0.08505 0"/>
+    <parent link="FR_hip"/>
+    <child link="FR_upper"/>
+    <axis xyz="0 1 0"/>
+    <dynamics damping="0" friction="0"/>
+    <limit effort="55" lower="-1.0471975512" upper="4.18879020479" velocity="28.6"/>
+  </joint>
+  <link name="FR_upper">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="meshes/thigh_mirror.obj" scale="1 1 1"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="0 1.57079632679 0" xyz="0 0 -0.1"/>
+      <geometry>
+        <box size="0.2 0.0245 0.034"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <origin rpy="0 0 0" xyz="-0.003237 0.022327 -0.027326"/>
+      <mass value="1.013"/>
+      <inertia ixx="0.005529065" ixy="-4.825e-06" ixz="0.000343869" iyy="0.005139339" iyz="-2.2448e-05" izz="0.001367788"/>
+    </inertial>
+  </link>
+  <joint name="FR_lower_joint" type="revolute">
+    <origin rpy="0 0 0" xyz="0 0 -0.2"/>
+    <parent link="FR_upper"/>
+    <child link="FR_lower"/>
+    <axis xyz="0 1 0"/>
+    <dynamics damping="0" friction="0"/>
+    <limit effort="55" lower="-2.69653369433" upper="-0.916297857297" velocity="28.6"/>
+  </joint>
+  <link name="FR_lower">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="meshes/calf.obj" scale="1 1 1"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="0 1.57079632679 0" xyz="0 0 -0.1"/>
+      <geometry>
+        <box size="0.2 0.016 0.016"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <origin rpy="0 0 0" xyz="0.006435 0.0 -0.107388"/>
+      <mass value="0.166"/>
+      <inertia ixx="0.002997972" ixy="0.0" ixz="-0.000141163" iyy="0.003014022" iyz="0.0" izz="3.2426e-05"/>
+    </inertial>
+  </link>
+  <joint name="FR_toe_fixed" type="fixed">
+    <origin rpy="0 0 0" xyz="0 0 -0.2"/>
+    <parent link="FR_lower"/>
+    <child link="FR_toe"/>
+  </joint>
+  <link name="FR_toe">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <sphere radius="0.01"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <sphere radius="0.02"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <mass value="0.06"/>
+      <inertia ixx="9.6e-06" ixy="0.0" ixz="0.0" iyy="9.6e-06" iyz="0.0" izz="9.6e-06"/>
+    </inertial>
+  </link>
+  <transmission name="FR_hip_tran">
+    <type>transmission_interface/SimpleTransmission</type>
+    <joint name="FR_hip_joint">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+    </joint>
+    <actuator name="FR_hip_motor">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+      <mechanicalReduction>1</mechanicalReduction>
+    </actuator>
+  </transmission>
+  <transmission name="FR_upper_tran">
+    <type>transmission_interface/SimpleTransmission</type>
+    <joint name="FR_upper_joint">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+    </joint>
+    <actuator name="FR_upper_motor">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+      <mechanicalReduction>1</mechanicalReduction>
+    </actuator>
+  </transmission>
+  <transmission name="FR_lower_tran">
+    <type>transmission_interface/SimpleTransmission</type>
+    <joint name="FR_lower_joint">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+    </joint>
+    <actuator name="FR_lower_motor">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+      <mechanicalReduction>1</mechanicalReduction>
+    </actuator>
+  </transmission>
+  <joint name="FL_hip_joint" type="revolute">
+    <origin rpy="0 0 0" xyz="0.183 0.047 0"/>
+    <parent link="trunk"/>
+    <child link="FL_hip"/>
+    <axis xyz="1 0 0"/>
+    <dynamics damping="0" friction="0"/>
+    <limit effort="20" lower="-0.802851455917" upper="0.802851455917" velocity="52.4"/>
+  </joint>
+  <link name="FL_hip">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="meshes/hip.obj" scale="1 1 1"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="1.57079632679 0 0" xyz="0 0 0"/>
+      <geometry>
+        <cylinder length="0.04" radius="0.046"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <origin rpy="0 0 0" xyz="-0.003311 0.000635 3.1e-05"/>
+      <mass value="0.696"/>
+      <inertia ixx="0.000469246" ixy="-9.409e-06" ixz="-3.42e-07" iyy="0.00080749" iyz="-4.66e-07" izz="0.000552929"/>
+    </inertial>
+  </link>
+  <joint name="FL_hip_fixed" type="fixed">
+    <origin rpy="0 0 0" xyz="0 0.081 0"/>
+    <parent link="FL_hip"/>
+    <child link="FL_upper_shoulder"/>
+  </joint>
+  <!-- this link is only for collision -->
+  <link name="FL_upper_shoulder">
+    <inertial>
+      <mass value="0.001"/>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/>
+    </inertial>
+    <collision>
+      <origin rpy="1.57079632679 0 0" xyz="0 0 0"/>
+      <geometry>
+        <cylinder length="0.032" radius="0.041"/>
+      </geometry>
+    </collision>
+  </link>
+  <joint name="FL_upper_joint" type="revolute">
+    <origin rpy="0 0 0" xyz="0 0.08505 0"/>
+    <parent link="FL_hip"/>
+    <child link="FL_upper"/>
+    <axis xyz="0 1 0"/>
+    <dynamics damping="0" friction="0"/>
+    <limit effort="55" lower="-1.0471975512" upper="4.18879020479" velocity="28.6"/>
+  </joint>
+  <link name="FL_upper">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="meshes/thigh.obj" scale="1 1 1"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="0 1.57079632679 0" xyz="0 0 -0.1"/>
+      <geometry>
+        <box size="0.2 0.0245 0.034"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <origin rpy="0 0 0" xyz="-0.003237 -0.022327 -0.027326"/>
+      <mass value="1.013"/>
+      <inertia ixx="0.005529065" ixy="4.825e-06" ixz="0.000343869" iyy="0.005139339" iyz="2.2448e-05" izz="0.001367788"/>
+    </inertial>
+  </link>
+  <joint name="FL_lower_joint" type="revolute">
+    <origin rpy="0 0 0" xyz="0 0 -0.2"/>
+    <parent link="FL_upper"/>
+    <child link="FL_lower"/>
+    <axis xyz="0 1 0"/>
+    <dynamics damping="0" friction="0"/>
+    <limit effort="55" lower="-2.69653369433" upper="-0.916297857297" velocity="28.6"/>
+  </joint>
+  <link name="FL_lower">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="meshes/calf.obj" scale="1 1 1"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="0 1.57079632679 0" xyz="0 0 -0.1"/>
+      <geometry>
+        <box size="0.2 0.016 0.016"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <origin rpy="0 0 0" xyz="0.006435 0.0 -0.107388"/>
+      <mass value="0.166"/>
+      <inertia ixx="0.002997972" ixy="0.0" ixz="-0.000141163" iyy="0.003014022" iyz="0.0" izz="3.2426e-05"/>
+    </inertial>
+  </link>
+  <joint name="FL_toe_fixed" type="fixed">
+    <origin rpy="0 0 0" xyz="0 0 -0.2"/>
+    <parent link="FL_lower"/>
+    <child link="FL_toe"/>
+  </joint>
+  <link name="FL_toe">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <sphere radius="0.01"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <sphere radius="0.02"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <mass value="0.06"/>
+      <inertia ixx="9.6e-06" ixy="0.0" ixz="0.0" iyy="9.6e-06" iyz="0.0" izz="9.6e-06"/>
+    </inertial>
+  </link>
+  <transmission name="FL_hip_tran">
+    <type>transmission_interface/SimpleTransmission</type>
+    <joint name="FL_hip_joint">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+    </joint>
+    <actuator name="FL_hip_motor">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+      <mechanicalReduction>1</mechanicalReduction>
+    </actuator>
+  </transmission>
+  <transmission name="FL_upper_tran">
+    <type>transmission_interface/SimpleTransmission</type>
+    <joint name="FL_upper_joint">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+    </joint>
+    <actuator name="FL_upper_motor">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+      <mechanicalReduction>1</mechanicalReduction>
+    </actuator>
+  </transmission>
+  <transmission name="FL_lower_tran">
+    <type>transmission_interface/SimpleTransmission</type>
+    <joint name="FL_lower_joint">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+    </joint>
+    <actuator name="FL_lower_motor">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+      <mechanicalReduction>1</mechanicalReduction>
+    </actuator>
+  </transmission>
+  <joint name="RR_hip_joint" type="revolute">
+    <origin rpy="0 0 0" xyz="-0.183 -0.047 0"/>
+    <parent link="trunk"/>
+    <child link="RR_hip"/>
+    <axis xyz="1 0 0"/>
+    <dynamics damping="0" friction="0"/>
+    <limit effort="20" lower="-0.802851455917" upper="0.802851455917" velocity="52.4"/>
+  </joint>
+  <link name="RR_hip">
+    <visual>
+      <origin rpy="3.14159265359 3.14159265359 0" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="meshes/hip.obj" scale="1 1 1"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="1.57079632679 0 0" xyz="0 0 0"/>
+      <geometry>
+        <cylinder length="0.04" radius="0.046"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <origin rpy="0 0 0" xyz="0.003311 -0.000635 3.1e-05"/>
+      <mass value="0.696"/>
+      <inertia ixx="0.000469246" ixy="-9.409e-06" ixz="3.42e-07" iyy="0.00080749" iyz="4.66e-07" izz="0.000552929"/>
+    </inertial>
+  </link>
+  <joint name="RR_hip_fixed" type="fixed">
+    <origin rpy="0 0 0" xyz="0 -0.081 0"/>
+    <parent link="RR_hip"/>
+    <child link="RR_upper_shoulder"/>
+  </joint>
+  <!-- this link is only for collision -->
+  <link name="RR_upper_shoulder">
+    <inertial>
+      <mass value="0.001"/>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/>
+    </inertial>
+    <collision>
+      <origin rpy="1.57079632679 0 0" xyz="0 0 0"/>
+      <geometry>
+        <cylinder length="0.032" radius="0.041"/>
+      </geometry>
+    </collision>
+  </link>
+  <joint name="RR_upper_joint" type="revolute">
+    <origin rpy="0 0 0" xyz="0 -0.08505 0"/>
+    <parent link="RR_hip"/>
+    <child link="RR_upper"/>
+    <axis xyz="0 1 0"/>
+    <dynamics damping="0" friction="0"/>
+    <limit effort="55" lower="-1.0471975512" upper="4.18879020479" velocity="28.6"/>
+  </joint>
+  <link name="RR_upper">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="meshes/thigh_mirror.obj" scale="1 1 1"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="0 1.57079632679 0" xyz="0 0 -0.1"/>
+      <geometry>
+        <box size="0.2 0.0245 0.034"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <origin rpy="0 0 0" xyz="-0.003237 0.022327 -0.027326"/>
+      <mass value="1.013"/>
+      <inertia ixx="0.005529065" ixy="-4.825e-06" ixz="0.000343869" iyy="0.005139339" iyz="-2.2448e-05" izz="0.001367788"/>
+    </inertial>
+  </link>
+  <joint name="RR_lower_joint" type="revolute">
+    <origin rpy="0 0 0" xyz="0 0 -0.2"/>
+    <parent link="RR_upper"/>
+    <child link="RR_lower"/>
+    <axis xyz="0 1 0"/>
+    <dynamics damping="0" friction="0"/>
+    <limit effort="55" lower="-2.69653369433" upper="-0.916297857297" velocity="28.6"/>
+  </joint>
+  <link name="RR_lower">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="meshes/calf.obj" scale="1 1 1"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="0 1.57079632679 0" xyz="0 0 -0.1"/>
+      <geometry>
+        <box size="0.2 0.016 0.016"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <origin rpy="0 0 0" xyz="0.006435 0.0 -0.107388"/>
+      <mass value="0.166"/>
+      <inertia ixx="0.002997972" ixy="0.0" ixz="-0.000141163" iyy="0.003014022" iyz="0.0" izz="3.2426e-05"/>
+    </inertial>
+  </link>
+  <joint name="RR_toe_fixed" type="fixed">
+    <origin rpy="0 0 0" xyz="0 0 -0.2"/>
+    <parent link="RR_lower"/>
+    <child link="RR_toe"/>
+  </joint>
+  <link name="RR_toe">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <sphere radius="0.01"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <sphere radius="0.02"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <mass value="0.06"/>
+      <inertia ixx="9.6e-06" ixy="0.0" ixz="0.0" iyy="9.6e-06" iyz="0.0" izz="9.6e-06"/>
+    </inertial>
+  </link>
+  <transmission name="RR_hip_tran">
+    <type>transmission_interface/SimpleTransmission</type>
+    <joint name="RR_hip_joint">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+    </joint>
+    <actuator name="RR_hip_motor">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+      <mechanicalReduction>1</mechanicalReduction>
+    </actuator>
+  </transmission>
+  <transmission name="RR_upper_tran">
+    <type>transmission_interface/SimpleTransmission</type>
+    <joint name="RR_upper_joint">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+    </joint>
+    <actuator name="RR_upper_motor">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+      <mechanicalReduction>1</mechanicalReduction>
+    </actuator>
+  </transmission>
+  <transmission name="RR_lower_tran">
+    <type>transmission_interface/SimpleTransmission</type>
+    <joint name="RR_lower_joint">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+    </joint>
+    <actuator name="RR_lower_motor">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+      <mechanicalReduction>1</mechanicalReduction>
+    </actuator>
+  </transmission>
+  <joint name="RL_hip_joint" type="revolute">
+    <origin rpy="0 0 0" xyz="-0.183 0.047 0"/>
+    <parent link="trunk"/>
+    <child link="RL_hip"/>
+    <axis xyz="1 0 0"/>
+    <dynamics damping="0" friction="0"/>
+    <limit effort="20" lower="-0.802851455917" upper="0.802851455917" velocity="52.4"/>
+  </joint>
+  <link name="RL_hip">
+    <visual>
+      <origin rpy="0 3.14159265359 0" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="meshes/hip.obj" scale="1 1 1"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="1.57079632679 0 0" xyz="0 0 0"/>
+      <geometry>
+        <cylinder length="0.04" radius="0.046"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <origin rpy="0 0 0" xyz="0.003311 0.000635 3.1e-05"/>
+      <mass value="0.696"/>
+      <inertia ixx="0.000469246" ixy="9.409e-06" ixz="3.42e-07" iyy="0.00080749" iyz="-4.66e-07" izz="0.000552929"/>
+    </inertial>
+  </link>
+  <joint name="RL_hip_fixed" type="fixed">
+    <origin rpy="0 0 0" xyz="0 0.081 0"/>
+    <parent link="RL_hip"/>
+    <child link="RL_upper_shoulder"/>
+  </joint>
+  <!-- this link is only for collision -->
+  <link name="RL_upper_shoulder">
+    <inertial>
+      <mass value="0.001"/>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/>
+    </inertial>
+    <collision>
+      <origin rpy="1.57079632679 0 0" xyz="0 0 0"/>
+      <geometry>
+        <cylinder length="0.032" radius="0.041"/>
+      </geometry>
+    </collision>
+  </link>
+  <joint name="RL_upper_joint" type="revolute">
+    <origin rpy="0 0 0" xyz="0 0.08505 0"/>
+    <parent link="RL_hip"/>
+    <child link="RL_upper"/>
+    <axis xyz="0 1 0"/>
+    <dynamics damping="0" friction="0"/>
+    <limit effort="55" lower="-1.0471975512" upper="4.18879020479" velocity="28.6"/>
+  </joint>
+  <link name="RL_upper">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="meshes/thigh.obj" scale="1 1 1"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="0 1.57079632679 0" xyz="0 0 -0.1"/>
+      <geometry>
+        <box size="0.2 0.0245 0.034"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <origin rpy="0 0 0" xyz="-0.003237 -0.022327 -0.027326"/>
+      <mass value="1.013"/>
+      <inertia ixx="0.005529065" ixy="4.825e-06" ixz="0.000343869" iyy="0.005139339" iyz="2.2448e-05" izz="0.001367788"/>
+    </inertial>
+  </link>
+  <joint name="RL_lower_joint" type="revolute">
+    <origin rpy="0 0 0" xyz="0 0 -0.2"/>
+    <parent link="RL_upper"/>
+    <child link="RL_lower"/>
+    <axis xyz="0 1 0"/>
+    <dynamics damping="0" friction="0"/>
+    <limit effort="55" lower="-2.69653369433" upper="-0.916297857297" velocity="28.6"/>
+  </joint>
+  <link name="RL_lower">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="meshes/calf.obj" scale="1 1 1"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="0 1.57079632679 0" xyz="0 0 -0.1"/>
+      <geometry>
+        <box size="0.2 0.016 0.016"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <origin rpy="0 0 0" xyz="0.006435 0.0 -0.107388"/>
+      <mass value="0.166"/>
+      <inertia ixx="0.002997972" ixy="0.0" ixz="-0.000141163" iyy="0.003014022" iyz="0.0" izz="3.2426e-05"/>
+    </inertial>
+  </link>
+  <joint name="RL_toe_fixed" type="fixed">
+    <origin rpy="0 0 0" xyz="0 0 -0.2"/>
+    <parent link="RL_lower"/>
+    <child link="RL_toe"/>
+  </joint>
+  <link name="RL_toe">
+    <visual>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <sphere radius="0.01"/>
+      </geometry>
+      <material name="orange"/>
+    </visual>
+    <collision>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+      <geometry>
+        <sphere radius="0.02"/>
+      </geometry>
+    </collision>
+    <inertial>
+      <mass value="0.06"/>
+      <inertia ixx="9.6e-06" ixy="0.0" ixz="0.0" iyy="9.6e-06" iyz="0.0" izz="9.6e-06"/>
+    </inertial>
+  </link>
+  <transmission name="RL_hip_tran">
+    <type>transmission_interface/SimpleTransmission</type>
+    <joint name="RL_hip_joint">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+    </joint>
+    <actuator name="RL_hip_motor">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+      <mechanicalReduction>1</mechanicalReduction>
+    </actuator>
+  </transmission>
+  <transmission name="RL_upper_tran">
+    <type>transmission_interface/SimpleTransmission</type>
+    <joint name="RL_upper_joint">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+    </joint>
+    <actuator name="RL_upper_motor">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+      <mechanicalReduction>1</mechanicalReduction>
+    </actuator>
+  </transmission>
+  <transmission name="RL_lower_tran">
+    <type>transmission_interface/SimpleTransmission</type>
+    <joint name="RL_lower_joint">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+    </joint>
+    <actuator name="RL_lower_motor">
+      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
+      <mechanicalReduction>1</mechanicalReduction>
+    </actuator>
+  </transmission>
+</robot>
+
diff --git a/python/joltsim/assets/franka_panda/LICENSE.txt b/python/joltsim/assets/franka_panda/LICENSE.txt
new file mode 100644
index 0000000..2bb9ad2
--- /dev/null
+++ b/python/joltsim/assets/franka_panda/LICENSE.txt
@@ -0,0 +1,176 @@
+                                 Apache License
+                           Version 2.0, January 2004
+                        http://www.apache.org/licenses/
+
+   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION
+
+   1. Definitions.
+
+      "License" shall mean the terms and conditions for use, reproduction,
+      and distribution as defined by Sections 1 through 9 of this document.
+
+      "Licensor" shall mean the copyright owner or entity authorized by
+      the copyright owner that is granting the License.
+
+      "Legal Entity" shall mean the union of the acting entity and all
+      other entities that control, are controlled by, or are under common
+      control with that entity. For the purposes of this definition,
+      "control" means (i) the power, direct or indirect, to cause the
+      direction or management of such entity, whether by contract or
+      otherwise, or (ii) ownership of fifty percent (50%) or more of the
+      outstanding shares, or (iii) beneficial ownership of such entity.
+
+      "You" (or "Your") shall mean an individual or Legal Entity
+      exercising permissions granted by this License.
+
+      "Source" form shall mean the preferred form for making modifications,
+      including but not limited to software source code, documentation
+      source, and configuration files.
+
+      "Object" form shall mean any form resulting from mechanical
+      transformation or translation of a Source form, including but
+      not limited to compiled object code, generated documentation,
+      and conversions to other media types.
+
+      "Work" shall mean the work of authorship, whether in Source or
+      Object form, made available under the License, as indicated by a
+      copyright notice that is included in or attached to the work
+      (an example is provided in the Appendix below).
+
+      "Derivative Works" shall mean any work, whether in Source or Object
+      form, that is based on (or derived from) the Work and for which the
+      editorial revisions, annotations, elaborations, or other modifications
+      represent, as a whole, an original work of authorship. For the purposes
+      of this License, Derivative Works shall not include works that remain
+      separable from, or merely link (or bind by name) to the interfaces of,
+      the Work and Derivative Works thereof.
+
+      "Contribution" shall mean any work of authorship, including
+      the original version of the Work and any modifications or additions
+      to that Work or Derivative Works thereof, that is intentionally
+      submitted to Licensor for inclusion in the Work by the copyright owner
+      or by an individual or Legal Entity authorized to submit on behalf of
+      the copyright owner. For the purposes of this definition, "submitted"
+      means any form of electronic, verbal, or written communication sent
+      to the Licensor or its representatives, including but not limited to
+      communication on electronic mailing lists, source code control systems,
+      and issue tracking systems that are managed by, or on behalf of, the
+      Licensor for the purpose of discussing and improving the Work, but
+      excluding communication that is conspicuously marked or otherwise
+      designated in writing by the copyright owner as "Not a Contribution."
+
+      "Contributor" shall mean Licensor and any individual or Legal Entity
+      on behalf of whom a Contribution has been received by Licensor and
+      subsequently incorporated within the Work.
+
+   2. Grant of Copyright License. Subject to the terms and conditions of
+      this License, each Contributor hereby grants to You a perpetual,
+      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
+      copyright license to reproduce, prepare Derivative Works of,
+      publicly display, publicly perform, sublicense, and distribute the
+      Work and such Derivative Works in Source or Object form.
+
+   3. Grant of Patent License. Subject to the terms and conditions of
+      this License, each Contributor hereby grants to You a perpetual,
+      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
+      (except as stated in this section) patent license to make, have made,
+      use, offer to sell, sell, import, and otherwise transfer the Work,
+      where such license applies only to those patent claims licensable
+      by such Contributor that are necessarily infringed by their
+      Contribution(s) alone or by combination of their Contribution(s)
+      with the Work to which such Contribution(s) was submitted. If You
+      institute patent litigation against any entity (including a
+      cross-claim or counterclaim in a lawsuit) alleging that the Work
+      or a Contribution incorporated within the Work constitutes direct
+      or contributory patent infringement, then any patent licenses
+      granted to You under this License for that Work shall terminate
+      as of the date such litigation is filed.
+
+   4. Redistribution. You may reproduce and distribute copies of the
+      Work or Derivative Works thereof in any medium, with or without
+      modifications, and in Source or Object form, provided that You
+      meet the following conditions:
+
+      (a) You must give any other recipients of the Work or
+          Derivative Works a copy of this License; and
+
+      (b) You must cause any modified files to carry prominent notices
+          stating that You changed the files; and
+
+      (c) You must retain, in the Source form of any Derivative Works
+          that You distribute, all copyright, patent, trademark, and
+          attribution notices from the Source form of the Work,
+          excluding those notices that do not pertain to any part of
+          the Derivative Works; and
+
+      (d) If the Work includes a "NOTICE" text file as part of its
+          distribution, then any Derivative Works that You distribute must
+          include a readable copy of the attribution notices contained
+          within such NOTICE file, excluding those notices that do not
+          pertain to any part of the Derivative Works, in at least one
+          of the following places: within a NOTICE text file distributed
+          as part of the Derivative Works; within the Source form or
+          documentation, if provided along with the Derivative Works; or,
+          within a display generated by the Derivative Works, if and
+          wherever such third-party notices normally appear. The contents
+          of the NOTICE file are for informational purposes only and
+          do not modify the License. You may add Your own attribution
+          notices within Derivative Works that You distribute, alongside
+          or as an addendum to the NOTICE text from the Work, provided
+          that such additional attribution notices cannot be construed
+          as modifying the License.
+
+      You may add Your own copyright statement to Your modifications and
+      may provide additional or different license terms and conditions
+      for use, reproduction, or distribution of Your modifications, or
+      for any such Derivative Works as a whole, provided Your use,
+      reproduction, and distribution of the Work otherwise complies with
+      the conditions stated in this License.
+
+   5. Submission of Contributions. Unless You explicitly state otherwise,
+      any Contribution intentionally submitted for inclusion in the Work
+      by You to the Licensor shall be under the terms and conditions of
+      this License, without any additional terms or conditions.
+      Notwithstanding the above, nothing herein shall supersede or modify
+      the terms of any separate license agreement you may have executed
+      with Licensor regarding such Contributions.
+
+   6. Trademarks. This License does not grant permission to use the trade
+      names, trademarks, service marks, or product names of the Licensor,
+      except as required for reasonable and customary use in describing the
+      origin of the Work and reproducing the content of the NOTICE file.
+
+   7. Disclaimer of Warranty. Unless required by applicable law or
+      agreed to in writing, Licensor provides the Work (and each
+      Contributor provides its Contributions) on an "AS IS" BASIS,
+      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
+      implied, including, without limitation, any warranties or conditions
+      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
+      PARTICULAR PURPOSE. You are solely responsible for determining the
+      appropriateness of using or redistributing the Work and assume any
+      risks associated with Your exercise of permissions under this License.
+
+   8. Limitation of Liability. In no event and under no legal theory,
+      whether in tort (including negligence), contract, or otherwise,
+      unless required by applicable law (such as deliberate and grossly
+      negligent acts) or agreed to in writing, shall any Contributor be
+      liable to You for damages, including any direct, indirect, special,
+      incidental, or consequential damages of any character arising as a
+      result of this License or out of the use or inability to use the
+      Work (including but not limited to damages for loss of goodwill,
+      work stoppage, computer failure or malfunction, or any and all
+      other commercial damages or losses), even if such Contributor
+      has been advised of the possibility of such damages.
+
+   9. Accepting Warranty or Additional Liability. While redistributing
+      the Work or Derivative Works thereof, You may choose to offer,
+      and charge a fee for, acceptance of support, warranty, indemnity,
+      or other liability obligations and/or rights consistent with this
+      License. However, in accepting such obligations, You may act only
+      on Your own behalf and on Your sole responsibility, not on behalf
+      of any other Contributor, and only if You agree to indemnify,
+      defend, and hold each Contributor harmless for any liability
+      incurred by, or claims asserted against, such Contributor by reason
+      of your accepting any such warranty or additional liability.
+
+   END OF TERMS AND CONDITIONS
\ No newline at end of file
diff --git a/python/joltsim/assets/franka_panda/meshes/collision/finger.obj b/python/joltsim/assets/franka_panda/meshes/collision/finger.obj
new file mode 100644
index 0000000..f26c8ec
--- /dev/null
+++ b/python/joltsim/assets/franka_panda/meshes/collision/finger.obj
@@ -0,0 +1,239 @@
+# File produced by Open Asset Import Library (http://www.assimp.sf.net)
+# (assimp v3.0.1262)
+
+mtllib finger.stl.obj.mtl
+
+# 96 vertex positions
+v  0.01036 0.0264034 0.000154629
+v  0.0104486 0.0025833 0.000146801
+v  -0.0103872 0.00253418 0.000131696
+v  -0.0103872 0.00253418 0.000131696
+v  -0.0104795 0.0161016 0.0189882
+v  -0.0104013 0.0263094 0.00016651
+v  -0.0104013 0.0263094 0.00016651
+v  -0.0104795 0.0161016 0.0189882
+v  -0.0103889 0.0252203 0.0191876
+v  0.0104486 0.0025833 0.000146801
+v  -0.0087304 -2.35252e-05 0.0361648
+v  -0.0103872 0.00253418 0.000131696
+v  0.0104005 0.0252534 0.0190366
+v  -0.0103889 0.0252203 0.0191876
+v  0.00583983 0.0142743 0.0538035
+v  -0.0103872 0.00253418 0.000131696
+v  -0.0104013 0.0263094 0.00016651
+v  0.01036 0.0264034 0.000154629
+v  0.00861608 0.0139887 0.0513279
+v  0.0104948 0.0151026 0.0184356
+v  0.0104005 0.0252534 0.0190366
+v  0.0104948 0.0151026 0.0184356
+v  0.00869277 -0.000132643 0.0501662
+v  0.0104486 0.0025833 0.000146801
+v  0.00861608 0.0139887 0.0513279
+v  0.00869277 -0.000132643 0.0501662
+v  0.0104948 0.0151026 0.0184356
+v  -0.00862294 -5.68019e-05 0.0509528
+v  -0.0103872 0.00253418 0.000131696
+v  -0.0087304 -2.35252e-05 0.0361648
+v  0.0104486 0.0025833 0.000146801
+v  0.00869277 -0.000132643 0.0501662
+v  -0.0087304 -2.35252e-05 0.0361648
+v  0.00869277 -0.000132643 0.0501662
+v  -0.00548142 -9.11208e-05 0.0537247
+v  -0.0087304 -2.35252e-05 0.0361648
+v  0.0104005 0.0252534 0.0190366
+v  0.0104948 0.0151026 0.0184356
+v  0.0104486 0.0025833 0.000146801
+v  0.0104005 0.0252534 0.0190366
+v  0.0104486 0.0025833 0.000146801
+v  0.01036 0.0264034 0.000154629
+v  0.0104005 0.0252534 0.0190366
+v  0.01036 0.0264034 0.000154629
+v  -0.0103889 0.0252203 0.0191876
+v  -0.0103889 0.0252203 0.0191876
+v  -0.00527792 0.0142931 0.053849
+v  0.00583983 0.0142743 0.0538035
+v  -0.00777838 0.0142182 0.0523659
+v  -0.00527792 0.0142931 0.053849
+v  -0.0103889 0.0252203 0.0191876
+v  -0.00862294 -5.68019e-05 0.0509528
+v  -0.00548142 -9.11208e-05 0.0537247
+v  -0.00777838 0.0142182 0.0523659
+v  -0.0103872 0.00253418 0.000131696
+v  -0.00862294 -5.68019e-05 0.0509528
+v  -0.0104795 0.0161016 0.0189882
+v  0.0104005 0.0252534 0.0190366
+v  0.00583983 0.0142743 0.0538035
+v  0.00861608 0.0139887 0.0513279
+v  0.01036 0.0264034 0.000154629
+v  -0.0104013 0.0263094 0.00016651
+v  -0.0103889 0.0252203 0.0191876
+v  -0.0104795 0.0161016 0.0189882
+v  -0.00884117 0.0139176 0.0505894
+v  -0.0103889 0.0252203 0.0191876
+v  -0.00884117 0.0139176 0.0505894
+v  -0.00777838 0.0142182 0.0523659
+v  -0.0103889 0.0252203 0.0191876
+v  0.00583983 0.0142743 0.0538035
+v  -0.00548142 -9.11208e-05 0.0537247
+v  0.00613802 -2.06026e-05 0.0535776
+v  -0.00527792 0.0142931 0.053849
+v  -0.00548142 -9.11208e-05 0.0537247
+v  0.00583983 0.0142743 0.0538035
+v  0.00869277 -0.000132643 0.0501662
+v  0.00613802 -2.06026e-05 0.0535776
+v  -0.00548142 -9.11208e-05 0.0537247
+v  0.00613802 -2.06026e-05 0.0535776
+v  0.00869277 -0.000132643 0.0501662
+v  0.00861608 0.0139887 0.0513279
+v  -0.00548142 -9.11208e-05 0.0537247
+v  -0.00862294 -5.68019e-05 0.0509528
+v  -0.0087304 -2.35252e-05 0.0361648
+v  -0.00777838 0.0142182 0.0523659
+v  -0.00548142 -9.11208e-05 0.0537247
+v  -0.00527792 0.0142931 0.053849
+v  -0.00862294 -5.68019e-05 0.0509528
+v  -0.00884117 0.0139176 0.0505894
+v  -0.0104795 0.0161016 0.0189882
+v  0.00613802 -2.06026e-05 0.0535776
+v  0.00861608 0.0139887 0.0513279
+v  0.00583983 0.0142743 0.0538035
+v  -0.00777838 0.0142182 0.0523659
+v  -0.00884117 0.0139176 0.0505894
+v  -0.00862294 -5.68019e-05 0.0509528
+
+# 0 UV coordinates
+
+# 96 vertex normals
+vn 0.000724164 0.000331308 -1
+vn 0.000724164 0.000331308 -1
+vn 0.000724164 0.000331308 -1
+vn -0.99999 -0.000585782 -0.00447174
+vn -0.99999 -0.000585782 -0.00447174
+vn -0.99999 -0.000585782 -0.00447174
+vn -0.99995 0.00990875 0.00122006
+vn -0.99995 0.00990875 0.00122006
+vn -0.99995 0.00990875 0.00122006
+vn 0.00240304 -0.997479 -0.0709137
+vn 0.00240304 -0.997479 -0.0709137
+vn 0.00240304 -0.997479 -0.0709137
+vn 0.000668274 0.953556 0.301214
+vn 0.000668274 0.953556 0.301214
+vn 0.000668274 0.953556 0.301214
+vn -0.0005789 0.00146393 -0.999999
+vn -0.0005789 0.00146393 -0.999999
+vn -0.0005789 0.00146393 -0.999999
+vn 0.998344 0.00589157 0.0572229
+vn 0.998344 0.00589157 0.0572229
+vn 0.998344 0.00589157 0.0572229
+vn 0.998185 -0.050838 0.0322792
+vn 0.998185 -0.050838 0.0322792
+vn 0.998185 -0.050838 0.0322792
+vn 0.998371 0.000729252 0.0570496
+vn 0.998371 0.000729252 0.0570496
+vn 0.998371 0.000729252 0.0570496
+vn -0.871287 -0.490747 0.00522707
+vn -0.871287 -0.490747 0.00522707
+vn -0.871287 -0.490747 0.00522707
+vn 0.0362712 -0.99794 -0.0529128
+vn 0.0362712 -0.99794 -0.0529128
+vn 0.0362712 -0.99794 -0.0529128
+vn -0.00372285 -0.999988 -0.00316058
+vn -0.00372285 -0.999988 -0.00316058
+vn -0.00372285 -0.999988 -0.00316058
+vn 0.999909 0.00984192 -0.00926313
+vn 0.999909 0.00984192 -0.00926313
+vn 0.999909 0.00984192 -0.00926313
+vn 0.999991 0.00372285 -0.00191858
+vn 0.999991 0.00372285 -0.00191858
+vn 0.999991 0.00372285 -0.00191858
+vn -0.0011495 0.99815 0.0607926
+vn -0.0011495 0.99815 0.0607926
+vn -0.0011495 0.99815 0.0607926
+vn 0.00284562 0.953846 0.300284
+vn 0.00284562 0.953846 0.300284
+vn 0.00284562 0.953846 0.300284
+vn -0.218924 0.920873 0.32259
+vn -0.218924 0.920873 0.32259
+vn -0.218924 0.920873 0.32259
+vn -0.661425 -0.0350314 0.749193
+vn -0.661425 -0.0350314 0.749193
+vn -0.661425 -0.0350314 0.749193
+vn -0.998169 -0.0513123 0.0320353
+vn -0.998169 -0.0513123 0.0320353
+vn -0.998169 -0.0513123 0.0320353
+vn 0.377717 0.867563 0.323518
+vn 0.377717 0.867563 0.323518
+vn 0.377717 0.867563 0.323518
+vn -0.00448618 0.998355 0.0571685
+vn -0.00448618 0.998355 0.0571685
+vn -0.00448618 0.998355 0.0571685
+vn -0.998589 0.0087761 0.0523757
+vn -0.998589 0.0087761 0.0523757
+vn -0.998589 0.0087761 0.0523757
+vn -0.665951 0.690851 0.281485
+vn -0.665951 0.690851 0.281485
+vn -0.665951 0.690851 0.281485
+vn 0.0127505 -0.0155288 0.999798
+vn 0.0127505 -0.0155288 0.999798
+vn 0.0127505 -0.0155288 0.999798
+vn 0.00408502 -0.00870048 0.999954
+vn 0.00408502 -0.00870048 0.999954
+vn 0.00408502 -0.00870048 0.999954
+vn 0.006542 -0.999267 0.0377181
+vn 0.006542 -0.999267 0.0377181
+vn 0.006542 -0.999267 0.0377181
+vn 0.798906 -0.0450007 0.59977
+vn 0.798906 -0.0450007 0.59977
+vn 0.798906 -0.0450007 0.59977
+vn -0.00899609 -0.999957 -0.00218479
+vn -0.00899609 -0.999957 -0.00218479
+vn -0.00899609 -0.999957 -0.00218479
+vn -0.510144 -0.000216662 0.860089
+vn -0.510144 -0.000216662 0.860089
+vn -0.510144 -0.000216662 0.860089
+vn -0.998608 -0.0142745 0.0507836
+vn -0.998608 -0.0142745 0.0507836
+vn -0.998608 -0.0142745 0.0507836
+vn 0.665648 0.00209596 0.746263
+vn 0.665648 0.00209596 0.746263
+vn 0.665648 0.00209596 0.746263
+vn -0.858159 -4.90786e-05 0.513384
+vn -0.858159 -4.90786e-05 0.513384
+vn -0.858159 -4.90786e-05 0.513384
+
+# Mesh '<STL_BINARY>' with 32 faces
+g <STL_BINARY>
+usemtl DefaultMaterial
+f  1//1 2//2 3//3
+f  4//4 5//5 6//6
+f  7//7 8//8 9//9
+f  10//10 11//11 12//12
+f  13//13 14//14 15//15
+f  16//16 17//17 18//18
+f  19//19 20//20 21//21
+f  22//22 23//23 24//24
+f  25//25 26//26 27//27
+f  28//28 29//29 30//30
+f  31//31 32//32 33//33
+f  34//34 35//35 36//36
+f  37//37 38//38 39//39
+f  40//40 41//41 42//42
+f  43//43 44//44 45//45
+f  46//46 47//47 48//48
+f  49//49 50//50 51//51
+f  52//52 53//53 54//54
+f  55//55 56//56 57//57
+f  58//58 59//59 60//60
+f  61//61 62//62 63//63
+f  64//64 65//65 66//66
+f  67//67 68//68 69//69
+f  70//70 71//71 72//72
+f  73//73 74//74 75//75
+f  76//76 77//77 78//78
+f  79//79 80//80 81//81
+f  82//82 83//83 84//84
+f  85//85 86//86 87//87
+f  88//88 89//89 90//90
+f  91//91 92//92 93//93
+f  94//94 95//95 96//96
+
diff --git a/python/joltsim/assets/franka_panda/meshes/collision/hand.obj b/python/joltsim/assets/franka_panda/meshes/collision/hand.obj
new file mode 100644
index 0000000..e13ab22
--- /dev/null
+++ b/python/joltsim/assets/franka_panda/meshes/collision/hand.obj
@@ -0,0 +1,517 @@
+# File produced by Open Asset Import Library (http://www.assimp.sf.net)
+# (assimp v3.1.187496374)
+
+mtllib hand.obj.mtl
+
+# 102 vertex positions
+v  0.0167349 0.0901289 0.0644319
+v  0.0171343 -0.0892712 0.0636144
+v  0.0315898 -0.000558518 0.00621423
+v  -0.0170537 -0.0955248 0.0221212
+v  -0.0175104 -0.0979076 0.0516662
+v  -0.0315975 -0.0019865 0.00115293
+v  -0.025981 0.0757697 -0.00508223
+v  -0.0316359 -0.000578733 0.00597307
+v  0.0170332 -0.0968023 0.030322
+v  0.0316158 -0.00186086 0.00117971
+v  0.0175851 -0.0974071 0.0519846
+v  0.0185559 0.0946019 0.0566173
+v  -0.0168042 -0.0919061 0.00629548
+v  -0.0168122 -0.0875329 -0.00120645
+v  0.0162301 -0.0995375 0.0515841
+v  -4.10844e-05 -0.10399 0.00569088
+v  -1.72733e-05 -0.103743 -0.0091993
+v  -0.00361677 -0.101158 -0.0126103
+v  -0.00342956 -0.102598 -0.0089643
+v  -0.0252704 0.0820651 0.00519704
+v  -0.0280109 0.0417843 -0.0063964
+v  -0.000112569 0.0928085 0.0659622
+v  -0.0125667 0.0937125 0.0651685
+v  -0.014422 0.0912765 0.0656897
+v  -0.0172547 -0.0907003 0.063082
+v  -0.0154717 -0.0907063 0.0651901
+v  -0.0167672 0.0902522 0.0643322
+v  0.0169555 -0.0916029 0.00556283
+v  0.0176072 -0.0938476 0.0584485
+v  0.0125057 -0.100188 0.0568941
+v  0.0155509 0.1002 0.0546726
+v  0.0192688 0.0984936 0.0449417
+v  0.0162184 0.100285 0.0458698
+v  0.00191744 -0.0455199 -0.0256594
+v  0.0280151 0.0420423 -0.0063496
+v  0.00381034 -0.0829662 -0.0244493
+v  0.0206709 0.0936918 0.0433083
+v  0.0254479 0.0811805 0.0035006
+v  -0.00363682 -0.0835859 -0.0246063
+v  -0.0165327 -0.0822363 -0.00511811
+v  -0.0140171 -0.100091 0.0560269
+v  -0.0160131 -0.0996286 0.0493014
+v  -0.00321509 -0.087766 -0.0238844
+v  -0.0129879 -0.0924958 0.0657119
+v  -0.000505639 -0.0929453 0.0659531
+v  0.0135396 0.0926721 0.0656879
+v  0.0134248 -0.091927 0.0657313
+v  -0.0192292 0.0972606 0.0505884
+v  0.0165582 -0.0851322 -0.00387274
+v  0.00349477 -0.102716 -0.00802934
+v  0.0238692 0.0904014 0.00436824
+v  0.0227078 0.0937356 0.01434
+v  0.0260343 0.0752976 -0.00503085
+v  0.0248167 0.0743775 -0.0071557
+v  -0.00150015 -0.0458698 -0.0259248
+v  -0.000833771 0.08026 -0.00732172
+v  0.0229591 0.0779014 -0.00739904
+v  -0.0227611 0.0801744 -0.00690954
+v  3.18097e-05 -0.0994514 -0.0171612
+v  -0.0166321 -0.098554 0.0547339
+v  0.00360213 -0.101195 -0.0126276
+v  -0.00161673 0.0974711 0.0623073
+v  0.0157184 -0.0917796 0.0649125
+v  -0.0184487 0.0920155 0.0583932
+v  -0.000626994 -0.0879747 -0.0249616
+v  0.003076 -0.0879729 -0.0239787
+v  0.019802 0.0970111 0.020914
+v  0.00994155 0.100035 0.0583408
+v  0.0171295 0.0990672 0.0543052
+v  -0.000314131 0.0946153 0.00757466
+v  -1.59471e-05 0.0984961 0.0270818
+v  -0.000337323 0.0865616 -0.00416328
+v  0.0223143 0.08825 -0.0019332
+v  0.022377 0.0833552 -0.00552611
+v  -0.021325 0.0909269 0.000979802
+v  -0.0227328 0.0854345 -0.00412033
+v  -0.0244953 0.0858923 -0.00183273
+v  0.00184279 -0.0840023 -0.0255249
+v  -0.0246502 0.076668 -0.00693213
+v  0.0131387 -0.0940629 0.0646832
+v  -0.00932387 -0.0999826 0.0584892
+v  -0.0190668 0.0976971 0.0246275
+v  -0.00449439 0.100426 0.0581191
+v  -0.0146231 0.100168 0.0557349
+v  0.0158049 -0.0994163 0.0549703
+v  0.0213426 0.0943331 0.00894201
+v  -0.000173406 0.090995 0.000576784
+v  0.0214829 0.0917947 0.00268413
+v  0.0245152 0.0817026 -0.00505142
+v  0.0247294 0.0857401 -0.00123169
+v  -0.0206576 0.0946679 0.00953798
+v  0.00119059 -0.100301 0.0586231
+v  0.000469602 -0.0966559 0.0630784
+v  0.0153969 0.0929056 0.0645563
+v  -0.000867829 -0.0825485 -0.0258702
+v  -0.0235558 0.0911663 0.00460792
+v  -0.014617 -0.0934417 0.0645
+v  -0.0230261 0.0928969 0.00987686
+v  -0.0218221 0.0954417 0.0217564
+v  -0.0181926 0.0995179 0.0438142
+v  -0.0160455 0.0932093 0.0636169
+v  -0.0169948 0.0993629 0.0541148
+
+# 0 UV coordinates
+
+# 200 vertex normals
+vn 0.96934 0.00103808 0.245721
+vn -0.986759 -0.159734 -0.0281361
+vn -0.997162 0.0697563 -0.0283202
+vn 0.986571 -0.160626 -0.0296212
+vn 0.99137 -0.125585 0.0376046
+vn 0.972565 0.0101093 0.232413
+vn -0.981257 -0.166939 -0.096261
+vn -0.991092 -0.129756 0.0299978
+vn -0.984842 -0.16507 -0.0532708
+vn 0.303856 -0.952595 -0.0153173
+vn -0.745916 -0.631674 -0.211181
+vn -0.996795 0.0769815 0.0217643
+vn -0.992516 0.0633187 -0.104418
+vn -0.044276 0.241169 0.969473
+vn -0.763533 -0.00240486 0.645764
+vn 0.98594 -0.162885 -0.0372967
+vn 0.986849 -0.0650596 0.147976
+vn 0.991549 -0.115042 0.0599665
+vn 0.203398 -0.97883 0.0228453
+vn 0.516573 0.854926 0.0474658
+vn 0.587131 0.00352045 -0.809484
+vn 0.99247 0.0777169 0.094674
+vn -0.832137 -0.113798 -0.542768
+vn -0.990867 -0.10289 0.0871544
+vn -0.24667 -0.969077 0.00656585
+vn -0.796752 -0.375025 -0.473859
+vn -0.0190316 -2.76701e-05 0.999819
+vn -0.0193168 -7.80837e-06 0.999813
+vn 0.0200855 -9.11851e-05 0.999798
+vn 0.0159035 0.000225346 0.999874
+vn -0.991348 0.0773534 0.106043
+vn 0.846324 -0.531423 -0.0364002
+vn 0.838336 -0.119317 -0.531936
+vn 0.713391 -0.685355 -0.146159
+vn 0.752915 -0.0507794 -0.656156
+vn 0.962439 0.234445 0.136915
+vn 0.98673 0.0540529 0.153111
+vn 0.984464 0.162241 0.0671482
+vn 0.963684 0.258201 0.0681518
+vn 0.988283 0.13579 0.0696969
+vn 0.992401 0.0632947 -0.105521
+vn 0.997132 0.0735636 0.0178061
+vn 0.997125 0.0744552 -0.0141125
+vn 0.525671 0.0308018 -0.85013
+vn 0.0112429 0.145846 -0.989244
+vn -0.0191625 0.145985 -0.989101
+vn 0.295801 0.090268 -0.950975
+vn -0.753521 -0.0512984 -0.655419
+vn -0.557064 -0.525003 -0.643468
+vn -0.826525 -0.175737 -0.534765
+vn -0.815256 -0.315571 -0.485564
+vn -0.947514 -0.156066 -0.279037
+vn -0.93384 -0.292644 0.205677
+vn 0.168928 -0.868066 -0.466825
+vn -0.713161 -0.698683 0.0569532
+vn -0.304509 -0.95237 -0.0162868
+vn 0.0219418 0.621147 0.783387
+vn -0.00551132 0.61581 0.787876
+vn 0.36612 0.000413018 0.930568
+vn 0.336199 1.25396e-05 0.941791
+vn -0.969753 -7.34049e-05 0.244089
+vn -0.962126 0.000708185 0.272604
+vn -0.988229 0.0614231 0.14011
+vn -0.360462 -0.538401 -0.761703
+vn 0.829279 -0.171621 -0.53183
+vn 0.677571 -0.00184298 0.735455
+vn 0.496348 0.867083 -0.0424839
+vn 0.0755333 0.722595 0.687133
+vn 0.904977 0.383975 0.183246
+vn 0.0127058 0.980664 -0.195286
+vn 0.851811 0.0713165 -0.518972
+vn 0.0351954 0.591653 -0.805424
+vn -0.538898 0.643215 -0.543933
+vn 0.0777842 -0.00363624 -0.996964
+vn -0.19873 0.11334 -0.973479
+vn -0.793118 -0.605993 -0.0611343
+vn 0.283571 -0.958905 -0.00945907
+vn -0.178475 -0.865689 -0.467685
+vn -0.987868 0.153186 -0.0255232
+vn -0.206645 -0.00149425 0.978415
+vn -0.501132 0.000514844 0.865371
+vn 0.0467749 -0.445101 0.894258
+vn -0.0152497 -0.997215 0.0730019
+vn -0.0160242 0.980702 -0.194854
+vn -0.10472 0.777309 0.620342
+vn -0.0162484 0.999109 -0.0389505
+vn 0.812943 -0.46373 -0.352249
+vn 0.734943 -0.648754 -0.197427
+vn 0.355505 -0.889833 -0.28603
+vn 0.77975 -0.493229 0.385637
+vn 0.264343 -0.962054 0.0676396
+vn 0.542077 -0.664141 0.514848
+vn 0.470493 -0.711825 0.52148
+vn 0.584351 -0.807368 -0.0817933
+vn 0.826668 -0.548978 0.123462
+vn 0.873315 -0.427986 0.232701
+vn 0.0134981 0.821385 0.570215
+vn 0.481279 -0.00399798 -0.876558
+vn 0.0262961 0.976262 -0.21499
+vn 0.035393 0.991525 -0.125004
+vn -0.0252692 0.468427 -0.883141
+vn 0.029533 0.795427 -0.605329
+vn 0.0095104 0.447459 -0.894254
+vn 0.0293922 0.327461 -0.944407
+vn 0.0628955 0.135567 -0.98877
+vn -0.512379 0.0361849 -0.857997
+vn -0.82575 0.0709576 -0.559555
+vn 0.671124 0.490386 -0.555981
+vn -0.583104 0.00463288 -0.812385
+vn -0.0162994 0.980639 -0.195146
+vn -0.157039 0.79873 0.580834
+vn 0.973711 -0.16665 -0.155286
+vn 0.0757908 -0.76565 0.638776
+vn -0.0242742 0.999674 0.00785851
+vn 0.0265568 0.999088 0.0334344
+vn 0.763663 0.633795 -0.122975
+vn 0.59401 0.799769 0.086723
+vn 0.277533 0.743174 0.608825
+vn 0.344643 0.752738 0.560898
+vn 0.784743 0.463667 0.411327
+vn -0.0358679 0.684935 -0.72772
+vn 0.932801 0.220325 -0.285201
+vn 0.624229 0.728724 -0.281602
+vn -0.0116186 0.888023 -0.459652
+vn 0.0118944 0.888215 -0.459274
+vn 0.12674 0.000708284 -0.991936
+vn -0.412606 -0.00846907 -0.91087
+vn -0.798626 -0.520306 -0.302452
+vn -0.541514 -0.834316 0.103337
+vn -0.319295 -0.94743 -0.0206758
+vn -0.723656 -0.67023 -0.164661
+vn 0.024012 -0.608318 0.79333
+vn -0.0315557 -0.776033 0.629902
+vn 0.0205919 -0.997403 0.0690183
+vn -0.0311286 -0.997047 0.0701972
+vn -0.982775 0.184638 -0.00783846
+vn 0.216124 -0.540324 -0.813229
+vn 0.246085 -0.284389 -0.926588
+vn 0.556314 -0.528433 -0.641306
+vn 0.792539 -0.37877 -0.477928
+vn 0.880372 -0.312129 0.3571
+vn 0.325605 -0.451322 0.830837
+vn 0.101105 -0.786037 0.609856
+vn 0.53596 -0.156588 -0.829594
+vn 0.580736 0.650676 0.489251
+vn 0.491562 0.198884 0.847828
+vn 0.828341 0.380744 0.410957
+vn 0.035746 0.926351 -0.374962
+vn 0.656777 0.749488 -0.083134
+vn 0.720531 0.692906 -0.0267625
+vn 0.572813 0.248018 -0.781263
+vn 0.990951 0.132224 -0.0230681
+vn 0.985773 0.167665 0.011866
+vn -0.0153618 0.730516 -0.682723
+vn 0.0128537 0.730055 -0.683268
+vn -0.0185446 0.449169 -0.893255
+vn -0.619205 -0.779582 -0.0940023
+vn -0.320427 -0.88655 -0.333701
+vn -0.0989435 -0.715546 0.691523
+vn -0.0841099 -0.712852 0.696252
+vn -0.60803 -0.644894 0.463045
+vn -0.423761 -0.343804 0.837989
+vn -0.605208 0.788757 -0.107633
+vn -0.0174541 0.996656 -0.0798282
+vn -0.0193589 0.998627 -0.0486783
+vn -0.634294 0.640925 -0.432304
+vn 0.0379495 -0.163387 -0.985832
+vn 0.538782 0.502971 -0.675821
+vn 0.813644 0.191216 -0.549017
+vn 0.652479 0.653287 -0.384041
+vn 0.717815 0.58535 -0.37697
+vn -0.286085 -0.763532 0.578942
+vn -0.0374327 -0.618147 0.785171
+vn -0.709079 -0.37258 0.598657
+vn -0.878489 0.351219 0.323886
+vn -0.890816 0.299973 0.341268
+vn -0.868133 0.372523 0.327981
+vn -0.605163 0.772391 -0.192849
+vn -0.984555 0.156402 0.0786764
+vn -0.982298 0.176886 0.06166
+vn -0.981595 0.187328 0.0371542
+vn -0.44589 0.832394 -0.329094
+vn -0.363723 0.729882 0.578773
+vn -0.575721 0.322294 0.751446
+vn 0.442358 0.333164 -0.832659
+vn -0.70625 0.351573 -0.614497
+vn -0.654528 0.356931 -0.666478
+vn -0.838844 0.274101 -0.47033
+vn -0.354702 0.933343 0.0552966
+vn -0.561743 0.820557 -0.105505
+vn -0.851741 0.52214 0.0436597
+vn -0.759618 0.642942 0.0980105
+vn -0.0360333 0.916716 -0.39791
+vn -0.560808 0.66826 0.488798
+vn -0.414234 0.480837 0.772791
+vn -0.390321 -0.168871 -0.905059
+vn -0.752648 -0.506645 0.420514
+vn -0.029743 0.995213 -0.0930902
+vn -0.346496 -0.193469 -0.917884
+vn -0.602128 0.796943 -0.0481963
+
+# Mesh '<STL_BINARY>' with 200 faces
+g <STL_BINARY>
+usemtl DefaultMaterial
+f  1//1 2//1 3//1
+f  4//2 5//2 6//2
+f  7//3 6//3 8//3
+f  9//4 10//4 11//4
+f  10//5 3//5 11//5
+f  12//6 1//6 3//6
+f  13//7 6//7 14//7
+f  8//8 6//8 5//8
+f  4//9 6//9 13//9
+f  15//10 16//10 17//10
+f  18//11 19//11 13//11
+f  20//12 7//12 8//12
+f  21//13 6//13 7//13
+f  22//14 23//14 24//14
+f  25//15 26//15 27//15
+f  28//16 10//16 9//16
+f  2//17 29//17 3//17
+f  29//18 11//18 3//18
+f  30//19 16//19 15//19
+f  31//20 32//20 33//20
+f  34//21 35//21 36//21
+f  37//22 3//22 38//22
+f  6//23 39//23 40//23
+f  25//24 8//24 5//24
+f  41//25 42//25 16//25
+f  18//26 14//26 43//26
+f  22//27 24//27 44//27
+f  44//28 45//28 22//28
+f  46//29 22//29 45//29
+f  45//30 47//30 46//30
+f  20//31 8//31 48//31
+f  9//32 11//32 15//32
+f  36//33 10//33 49//33
+f  50//34 28//34 9//34
+f  10//35 36//35 35//35
+f  12//36 37//36 32//36
+f  37//37 12//37 3//37
+f  37//38 38//38 51//38
+f  37//39 52//39 32//39
+f  52//40 37//40 51//40
+f  10//41 35//41 53//41
+f  10//42 53//42 38//42
+f  10//43 38//43 3//43
+f  54//44 35//44 34//44
+f  55//45 56//45 57//45
+f  56//46 55//46 58//46
+f  57//47 54//47 34//47
+f  39//48 6//48 21//48
+f  59//49 18//49 43//49
+f  40//50 39//50 43//50
+f  14//51 40//51 43//51
+f  14//52 6//52 40//52
+f  60//53 25//53 5//53
+f  59//54 61//54 17//54
+f  42//55 60//55 5//55
+f  16//56 42//56 17//56
+f  62//57 22//57 46//57
+f  22//58 62//58 23//58
+f  1//59 46//59 63//59
+f  47//60 63//60 46//60
+f  25//61 64//61 8//61
+f  64//62 25//62 27//62
+f  64//63 48//63 8//63
+f  65//64 59//64 43//64
+f  66//65 36//65 49//65
+f  63//66 2//66 1//66
+f  33//67 32//67 67//67
+f  68//68 62//68 46//68
+f  32//69 69//69 12//69
+f  70//70 71//70 67//70
+f  53//71 35//71 54//71
+f  72//72 73//72 74//72
+f  75//73 76//73 77//73
+f  78//74 55//74 34//74
+f  55//75 79//75 58//75
+f  4//76 42//76 5//76
+f  50//77 15//77 17//77
+f  59//78 17//78 18//78
+f  7//79 20//79 77//79
+f  24//80 26//80 44//80
+f  27//81 26//81 24//81
+f  45//82 80//82 47//82
+f  41//83 16//83 81//83
+f  82//84 71//84 70//84
+f  62//85 83//85 23//85
+f  33//86 84//86 83//86
+f  49//87 28//87 61//87
+f  61//88 28//88 50//88
+f  61//89 50//89 17//89
+f  63//90 85//90 29//90
+f  85//91 30//91 15//91
+f  80//92 85//92 63//92
+f  85//93 80//93 30//93
+f  9//94 15//94 50//94
+f  85//95 15//95 11//95
+f  11//96 29//96 85//96
+f  83//97 62//97 68//97
+f  34//98 36//98 78//98
+f  70//99 67//99 86//99
+f  71//100 33//100 67//100
+f  58//101 76//101 72//101
+f  73//102 87//102 88//102
+f  72//103 74//103 56//103
+f  56//104 74//104 57//104
+f  34//105 55//105 57//105
+f  21//106 79//106 55//106
+f  21//107 7//107 79//107
+f  89//108 73//108 90//108
+f  39//109 21//109 55//109
+f  91//110 82//110 70//110
+f  84//111 23//111 83//111
+f  28//112 49//112 10//112
+f  92//113 80//113 93//113
+f  31//114 33//114 68//114
+f  68//115 33//115 83//115
+f  51//116 86//116 52//116
+f  69//117 32//117 31//117
+f  46//118 94//118 68//118
+f  94//119 31//119 68//119
+f  94//120 12//120 69//120
+f  76//121 75//121 72//121
+f  90//122 53//122 89//122
+f  86//123 51//123 88//123
+f  75//124 70//124 87//124
+f  87//125 70//125 88//125
+f  95//126 55//126 78//126
+f  39//127 55//127 95//127
+f  14//128 18//128 13//128
+f  42//129 41//129 60//129
+f  19//130 17//130 42//130
+f  19//131 4//131 13//131
+f  45//132 93//132 80//132
+f  92//133 93//133 81//133
+f  16//134 30//134 92//134
+f  92//135 81//135 16//135
+f  96//136 77//136 20//136
+f  66//137 59//137 65//137
+f  65//138 78//138 66//138
+f  59//139 66//139 61//139
+f  49//140 61//140 66//140
+f  2//141 63//141 29//141
+f  80//142 63//142 47//142
+f  80//143 92//143 30//143
+f  78//144 36//144 66//144
+f  94//145 69//145 31//145
+f  94//146 46//146 1//146
+f  12//147 94//147 1//147
+f  70//148 86//148 88//148
+f  67//149 52//149 86//149
+f  52//150 67//150 32//150
+f  57//151 89//151 54//151
+f  53//152 90//152 38//152
+f  90//153 51//153 38//153
+f  75//154 87//154 72//154
+f  72//155 87//155 73//155
+f  56//156 58//156 72//156
+f  42//157 4//157 19//157
+f  19//158 18//158 17//158
+f  97//159 81//159 44//159
+f  81//160 93//160 44//160
+f  41//161 97//161 60//161
+f  26//162 97//162 44//162
+f  98//163 99//163 91//163
+f  100//164 33//164 71//164
+f  84//165 33//165 100//165
+f  96//166 75//166 77//166
+f  95//167 78//167 65//167
+f  73//168 89//168 74//168
+f  53//169 54//169 89//169
+f  73//170 88//170 51//170
+f  90//171 73//171 51//171
+f  41//172 81//172 97//172
+f  44//173 93//173 45//173
+f  25//174 97//174 26//174
+f  101//175 48//175 64//175
+f  64//176 27//176 101//176
+f  102//177 48//177 101//177
+f  96//178 98//178 91//178
+f  48//179 99//179 20//179
+f  99//180 98//180 20//180
+f  98//181 96//181 20//181
+f  96//182 91//182 75//182
+f  84//183 101//183 23//183
+f  27//184 24//184 101//184
+f  89//185 57//185 74//185
+f  77//186 76//186 79//186
+f  79//187 76//187 58//187
+f  79//188 7//188 77//188
+f  102//189 84//189 100//189
+f  91//190 99//190 82//190
+f  48//191 100//191 99//191
+f  100//192 48//192 102//192
+f  75//193 91//193 70//193
+f  84//194 102//194 101//194
+f  24//195 23//195 101//195
+f  43//196 95//196 65//196
+f  25//197 60//197 97//197
+f  82//198 100//198 71//198
+f  43//199 39//199 95//199
+f  100//200 82//200 99//200
+
diff --git a/python/joltsim/assets/franka_panda/meshes/collision/link0.obj b/python/joltsim/assets/franka_panda/meshes/collision/link0.obj
new file mode 100644
index 0000000..8c7162a
--- /dev/null
+++ b/python/joltsim/assets/franka_panda/meshes/collision/link0.obj
@@ -0,0 +1,517 @@
+# File produced by Open Asset Import Library (http://www.assimp.sf.net)
+# (assimp v3.1.187496374)
+
+mtllib link0.obj.mtl
+
+# 102 vertex positions
+v  -0.00122674 -0.0946137 -3.24928e-05
+v  0.0710809 0.00844602 0.00133993
+v  0.071567 -0.00127396 0.0013494
+v  -0.00051723 0.0946704 -6.42576e-06
+v  0.0706646 -0.0115626 0.00133336
+v  -0.135131 -0.0658707 0.00751985
+v  -0.136305 -0.0659457 3.26395e-07
+v  -0.131625 -0.0687992 -5.27309e-07
+v  0.0543353 -0.0469489 0.00104792
+v  0.0619449 -0.0359785 0.00118116
+v  0.0673593 -0.0245271 0.00127621
+v  0.0526517 -0.0163561 0.14
+v  0.0548547 0.00447165 0.14
+v  -0.0549666 0.00345713 0.14
+v  0.0391015 0.0387489 0.14
+v  0.00777804 -0.0910717 0.00846191
+v  0.0395665 -0.0384696 0.140003
+v  -0.029337 -0.0466451 0.140001
+v  0.000349224 -0.0550819 0.14
+v  0.0686186 0.0208178 0.00129774
+v  0.0635871 0.0329931 0.00120988
+v  0.0525783 0.048771 0.00101755
+v  0.05859 0.0412413 0.00112268
+v  0.0509475 0.0207886 0.14
+v  -0.0218528 0.0506849 0.14
+v  -0.0317059 0.0450099 0.14
+v  0.0317161 0.0450507 0.14
+v  -0.0400853 0.0378337 0.14
+v  -0.0477037 0.0275963 0.14
+v  0.00485769 0.0549582 0.14
+v  0.0474762 -0.0279259 0.14
+v  -0.00886536 0.0543586 0.140002
+v  0.0276805 -0.0476799 0.14
+v  -0.054766 -0.0054659 0.14
+v  -0.0528838 -0.015585 0.14
+v  -0.122615 0.00563594 0.0611487
+v  -0.122711 -0.00614431 0.060957
+v  0.0143701 -0.0532489 0.139999
+v  -0.071675 -0.0756205 0.0575204
+v  -0.111235 -0.0474773 0.0590551
+v  -0.137824 -0.0624363 0.00755269
+v  -0.133699 0.0669321 0.00741502
+v  -0.13583 0.0663151 8.33834e-07
+v  -0.136293 0.0646171 0.00756638
+v  -0.131612 0.0688472 7.4968e-07
+v  0.0031716 0.0933497 0.00863144
+v  0.00408648 0.0939818 0.000170711
+v  0.0462474 0.0300326 0.14
+v  0.0548768 -0.00456585 0.14
+v  -0.129159 0.0686836 0.00744486
+v  -0.0528609 0.0157105 0.14
+v  0.0200202 0.0514462 0.139999
+v  0.00648893 0.0735192 0.08108
+v  0.00826788 -0.0918247 0.00024289
+v  -0.0464371 -0.0299037 0.14
+v  -0.140043 0.0607227 -1.6486e-07
+v  0.00769447 0.0922715 0.000234291
+v  -0.00159938 0.0936322 0.00849181
+v  0.00734398 0.0914466 0.00831775
+v  -0.148808 -0.0420547 -7.21858e-08
+v  -0.149244 -0.0371861 0.00781712
+v  -0.152578 -0.0248176 1.68373e-07
+v  0.00907648 0.0737151 0.0784549
+v  -0.121673 -0.0147367 0.0614178
+v  0.00678171 -0.0735316 0.0809757
+v  -0.130951 -0.0681401 0.00766805
+v  -0.0189172 -0.051755 0.14
+v  -0.00908423 -0.0542971 0.14
+v  -0.0658985 -0.0765477 0.0589793
+v  -0.0376956 -0.0401377 0.14
+v  -0.143472 -0.0548617 -4.38612e-08
+v  -0.145452 -0.0485961 0.00768247
+v  -0.1203 -0.0235449 0.0615099
+v  -0.118609 -0.03105 0.06134
+v  -0.114761 -0.0419663 0.0601784
+v  -0.154079 -0.00554168 -3.75503e-07
+v  -0.152725 -0.0137992 0.00819143
+v  -0.153166 -0.00203576 0.00835078
+v  -0.142117 0.0555469 0.00762839
+v  0.0535544 0.0128185 0.14
+v  -0.109983 0.0486112 0.0588796
+v  0.00366946 -0.0932492 0.00847566
+v  0.00349566 -0.0942157 0.000177738
+v  0.00906588 -0.073708 0.0785962
+v  -0.117004 -0.0366378 0.0608364
+v  -0.151587 -0.0248333 0.00804774
+v  -0.15241 0.0258275 -1.09161e-08
+v  -0.153841 0.0105757 0
+v  -0.15202 0.0217804 0.00810954
+v  -0.121149 0.0181378 0.0615703
+v  -0.113238 0.0447149 0.0596848
+v  -0.000866581 -0.0937369 0.00817823
+v  -0.141842 -0.0559592 0.00761703
+v  -0.149634 0.0355816 0.00786878
+v  -0.14929 0.0402499 3.01802e-07
+v  -0.152949 0.0100689 0.00821985
+v  -0.145377 0.0508924 -1.27878e-07
+v  -0.11571 0.0395945 0.0607111
+v  -0.0231112 -0.0759725 0.0689683
+v  -0.117233 0.035881 0.060957
+v  -0.146172 0.0467529 0.00770437
+v  -0.119414 0.0287903 0.0611397
+
+# 0 UV coordinates
+
+# 200 vertex normals
+vn 0.0190098 -2.30831e-05 -0.999819
+vn 0.0188816 6.69136e-05 -0.999822
+vn 0.0191344 -0.000120273 -0.999817
+vn -0.518479 -0.850405 0.0893954
+vn 0.0222843 -0.00331509 -0.999746
+vn 0.0205047 -0.00139704 -0.999789
+vn 7.25974e-07 -5.81537e-06 1
+vn 9.85433e-07 -5.68784e-06 1
+vn 0.991829 0.0497189 0.11749
+vn 0.692904 -0.711464 0.11706
+vn 4.45103e-05 3.61862e-05 1
+vn 0.0193277 0.000437566 -0.999813
+vn 0.0199677 0.0010368 -0.9998
+vn 0.0232843 0.0046319 -0.999718
+vn 0.0210964 0.0022106 -0.999775
+vn 0.0197075 -0.000616531 -0.999806
+vn 6.42989e-05 2.18738e-05 1
+vn 0.91755 0.380023 0.116978
+vn 3.35708e-05 -1.87847e-05 1
+vn -7.63878e-06 1.53928e-05 1
+vn -8.50133e-06 1.24836e-05 1
+vn 8.62742e-06 2.71648e-06 1
+vn 4.31916e-06 1.10982e-05 1
+vn 0.000248513 -0.00151077 0.999999
+vn -0.000100683 -0.000160507 1
+vn 0.000441559 2.26903e-05 1
+vn -0.759017 -0.00436697 0.651056
+vn -0.758153 -0.0170388 0.651854
+vn -4.08147e-05 -6.51499e-05 1
+vn 3.63574e-05 2.96612e-05 1
+vn -0.488489 -0.714003 0.501575
+vn -0.779928 -0.612675 0.127831
+vn -0.6563 0.74377 0.126791
+vn -0.51319 0.854867 0.0764032
+vn 0.143998 0.98555 0.0891981
+vn 6.6605e-05 0.00021454 1
+vn 0.794096 -0.595678 0.120749
+vn 0.815277 -0.566949 0.117862
+vn 0.897326 -0.425249 0.118194
+vn 0.906239 -0.40539 0.119958
+vn 0.848855 0.515505 0.117047
+vn 0.992823 0.00242477 0.11957
+vn 0.000137166 -1.78568e-05 1
+vn -0.256878 0.90791 0.331229
+vn -4.88056e-05 2.05051e-05 1
+vn 1.50367e-05 -7.30032e-06 1
+vn -3.22116e-05 6.85885e-05 1
+vn -0.0415945 0.953296 0.29916
+vn 0.0339572 -0.0169327 -0.99928
+vn -9.01903e-05 -3.23136e-05 1
+vn -0.795774 0.599474 0.0858742
+vn 0.423964 0.898605 0.112979
+vn 0.047941 0.0640793 -0.996793
+vn 0.0548988 0.990257 0.12797
+vn 0.0494285 0.963916 0.261577
+vn 0.0344071 0.0175091 -0.999255
+vn 0.691328 0.715168 0.102958
+vn 0.691451 0.712649 0.118438
+vn -0.973898 -0.213048 0.0783147
+vn 7.42399e-05 3.32698e-05 1
+vn 0.884937 0.449942 0.120157
+vn 0.989315 -0.0869511 0.117026
+vn 0.962281 -0.245852 0.116503
+vn -0.192564 0.977601 0.0849446
+vn -0.191831 0.976828 0.0949088
+vn -0.123193 0.952732 0.277713
+vn -0.441485 0.766549 0.466362
+vn 0.467327 0.85467 0.22615
+vn 0.692847 -0.713157 0.106629
+vn -0.756883 -0.0565346 0.651101
+vn 0.123333 -0.943265 0.308285
+vn -0.493923 -0.720807 0.48629
+vn -0.477017 -0.8711 0.116787
+vn -0.44611 -0.794944 0.411157
+vn -6.11448e-05 -0.000331755 1
+vn -1.43156e-05 -8.03482e-05 1
+vn -0.228986 -0.885719 0.403816
+vn -0.608389 -0.519659 0.599848
+vn -0.920452 -0.383492 0.0755124
+vn -0.736949 -0.180808 0.651318
+vn -0.611742 -0.514007 0.601306
+vn 0.419302 0.901141 0.110141
+vn -0.991437 -0.0387918 0.124694
+vn -0.993276 -0.0773118 0.0861707
+vn -0.833082 0.535892 0.137092
+vn 8.17296e-05 2.2162e-05 1
+vn 0.943552 0.308615 0.120276
+vn 0.981039 0.152834 0.119183
+vn 0.973953 0.194242 0.116982
+vn 0.767761 0.629431 0.119836
+vn 0.775121 0.620511 0.118969
+vn 0.975511 -0.184098 0.120356
+vn -0.334118 0.859344 0.38716
+vn -0.186878 0.944088 0.271613
+vn -0.461627 0.746886 0.478605
+vn 0.418676 0.882839 0.21285
+vn 0.516842 0.832916 0.197804
+vn 0.465813 -0.878241 0.10822
+vn 0.444917 -0.890581 0.0944139
+vn 0.0505572 -0.0737673 -0.995993
+vn 0.458814 -0.864421 0.205587
+vn 0.516064 -0.83361 0.196908
+vn -0.387155 -0.789577 0.476109
+vn -0.244693 -0.878338 0.410666
+vn -0.208468 -0.972704 0.101918
+vn -0.193464 -0.977355 0.0857284
+vn -0.182203 -0.978184 0.0997879
+vn -0.519874 -0.667682 0.532852
+vn -0.000155222 -6.31553e-05 1
+vn -4.55781e-05 -2.14887e-05 1
+vn -0.773654 -0.387569 0.501247
+vn -0.836842 -0.541097 0.0831258
+vn -0.938711 -0.313668 0.142944
+vn 0.642112 0.752523 0.146293
+vn -0.975003 -0.187197 0.119691
+vn -0.98721 -0.103388 0.121358
+vn -0.991212 0.0930191 0.0940533
+vn -0.745994 0.128207 0.653495
+vn -0.357321 0.923722 0.138052
+vn -2.44058e-05 1.82076e-05 1
+vn -0.562279 0.66248 0.494937
+vn -0.609088 0.612822 0.50345
+vn 0.183429 0.950262 0.251704
+vn 0.21534 0.929691 0.298837
+vn 0.229004 0.927667 0.294942
+vn 0.604019 -0.779541 0.165763
+vn 0.230026 -0.929068 0.289689
+vn 0.372231 -0.889715 0.264293
+vn -0.171199 -0.978844 0.112047
+vn 0.0790207 -0.991596 0.102437
+vn -0.774998 -0.384377 0.501629
+vn -0.890148 -0.437507 0.127373
+vn -0.67661 -0.535887 0.505
+vn -0.844574 -0.525041 0.105012
+vn -0.695542 -0.313148 0.646653
+vn -0.714122 -0.263551 0.648514
+vn -0.974069 0.210719 0.082385
+vn -0.866667 0.0208868 0.498449
+vn -0.993956 0.0146296 0.108802
+vn -0.994723 0.0188777 0.100843
+vn -0.990466 0.0795982 0.112429
+vn -0.875827 0.475205 0.0843008
+vn -0.648594 0.437886 0.622561
+vn -0.631999 0.470323 0.615934
+vn -0.542549 0.633495 0.551656
+vn -0.569254 0.593159 0.569309
+vn -0.854631 -0.127937 0.503228
+vn 0.187376 -0.949866 0.250288
+vn -0.0299751 -0.962324 0.270247
+vn -0.733474 -0.46004 0.500378
+vn -0.819413 -0.278244 0.501142
+vn -0.818885 -0.280329 0.500842
+vn -0.840131 -0.200724 0.503876
+vn -0.865477 -0.0010483 0.500948
+vn -0.861767 -0.077237 0.501391
+vn -0.734892 0.455474 0.502471
+vn -0.789187 0.35685 0.499842
+vn -0.899886 0.416094 0.130652
+vn -0.934904 0.343772 0.0881805
+vn -0.750321 -0.110129 0.651836
+vn -0.744296 -0.138475 0.653336
+vn -0.0486186 -0.96337 0.263731
+vn -0.0569915 -0.952558 0.298973
+vn -0.0786935 -0.945844 0.314939
+vn 0.0865387 -0.962264 0.257989
+vn 0.0988769 -0.988653 0.113084
+vn -0.040165 -0.954927 0.294112
+vn -0.679455 -0.364641 0.636692
+vn -0.676925 -0.535527 0.504959
+vn -0.860556 -0.0952615 0.500368
+vn -0.866101 -0.0391639 0.498333
+vn -0.848661 -0.170347 0.500757
+vn -0.976331 0.171097 0.132301
+vn -0.784297 0.365988 0.500931
+vn -0.743675 0.147478 0.652072
+vn -0.75636 0.0667582 0.650741
+vn -0.726694 0.470061 0.500957
+vn -0.946042 0.295169 0.133715
+vn -0.699993 0.303725 0.646344
+vn -0.690574 0.326044 0.645603
+vn -0.722223 0.238827 0.64912
+vn -0.862635 0.0731211 0.500513
+vn -0.860436 0.0839585 0.502594
+vn -0.823144 0.266065 0.501641
+vn -0.850508 0.155797 0.502359
+vn -0.850275 0.158766 0.501823
+vn -0.824425 0.262885 0.501214
+vn -0.000104827 0.000138107 -1
+vn -6.4345e-05 4.8788e-05 -1
+vn -0.000255153 -5.05889e-05 -1
+vn 8.56579e-06 1.35717e-06 -1
+vn 3.45225e-06 -5.63502e-06 -1
+vn 0.000304041 -4.54974e-06 -1
+vn 0.0004587 -0.000166978 -1
+vn -4.30629e-05 3.84989e-05 -1
+vn -0.000206776 -3.99625e-05 -1
+vn -7.87823e-05 -3.27836e-06 -1
+vn -0.000409956 0.000110369 -1
+vn 6.31049e-05 7.3988e-06 -1
+vn -0.0003035 2.77655e-05 -1
+
+# Mesh '<STL_BINARY>' with 200 faces
+g <STL_BINARY>
+usemtl DefaultMaterial
+f  1//1 2//1 3//1
+f  4//2 2//2 1//2
+f  3//3 5//3 1//3
+f  6//4 7//4 8//4
+f  9//5 1//5 10//5
+f  1//6 11//6 10//6
+f  12//7 13//7 14//7
+f  13//7 15//8 14//7
+f  2//9 13//9 3//9
+f  16//10 9//10 17//10
+f  14//11 18//11 19//11
+f  20//12 2//12 4//12
+f  21//13 20//13 4//13
+f  22//14 23//14 4//14
+f  23//15 21//15 4//15
+f  1//16 5//16 11//16
+f  13//17 24//17 15//17
+f  20//18 21//18 24//18
+f  25//19 26//19 14//19
+f  15//20 27//20 14//20
+f  28//21 29//21 14//20
+f  14//22 30//22 25//22
+f  14//22 31//23 12//23
+f  32//24 25//24 30//24
+f  33//25 17//25 14//25
+f  34//26 35//26 14//26
+f  36//27 37//27 14//27
+f  14//28 37//28 34//28
+f  38//29 33//29 14//29
+f  19//30 38//30 14//30
+f  39//31 18//31 40//31
+f  7//32 6//32 41//32
+f  42//33 43//33 44//33
+f  45//34 43//34 42//34
+f  4//35 46//35 47//35
+f  17//36 31//36 14//36
+f  9//37 31//37 17//37
+f  10//38 31//38 9//38
+f  11//39 31//39 10//39
+f  12//40 31//40 11//40
+f  21//41 23//41 48//41
+f  13//42 49//42 3//42
+f  12//43 49//43 13//43
+f  25//44 32//44 50//44
+f  14//45 29//45 51//45
+f  52//46 30//46 14//46
+f  27//47 52//47 14//47
+f  53//48 32//48 30//48
+f  9//49 54//49 1//49
+f  35//50 55//50 14//50
+f  56//51 44//51 43//51
+f  57//52 47//52 46//52
+f  4//53 47//53 57//53
+f  58//54 46//54 4//54
+f  53//55 46//55 58//55
+f  57//56 22//56 4//56
+f  57//57 59//57 22//57
+f  59//58 15//58 22//58
+f  60//59 61//59 62//59
+f  24//60 48//60 15//60
+f  24//61 21//61 48//61
+f  49//62 5//62 3//62
+f  5//63 12//63 11//63
+f  50//64 4//64 45//64
+f  4//65 50//65 58//65
+f  32//66 53//66 58//66
+f  42//67 26//67 25//67
+f  52//68 27//68 63//68
+f  9//69 16//69 54//69
+f  37//70 64//70 34//70
+f  38//71 19//71 65//71
+f  40//72 6//72 39//72
+f  8//73 66//73 6//73
+f  6//74 66//74 39//74
+f  18//75 67//75 19//75
+f  68//76 19//76 67//76
+f  67//77 69//77 68//77
+f  40//78 70//78 55//78
+f  71//79 72//79 60//79
+f  73//80 74//80 35//80
+f  55//81 75//81 40//81
+f  57//82 46//82 59//82
+f  76//83 77//83 78//83
+f  62//84 77//84 76//84
+f  79//85 44//85 56//85
+f  80//86 24//86 13//86
+f  24//87 80//87 20//87
+f  2//88 80//88 13//88
+f  20//89 80//89 2//89
+f  15//90 48//90 22//90
+f  22//91 48//91 23//91
+f  49//92 12//92 5//92
+f  25//93 50//93 42//93
+f  58//94 50//94 32//94
+f  42//95 81//95 26//95
+f  59//96 46//96 63//96
+f  59//97 63//97 27//97
+f  82//98 54//98 16//98
+f  82//99 83//99 54//99
+f  54//100 83//100 1//100
+f  16//101 84//101 82//101
+f  33//102 84//102 16//102
+f  39//103 67//103 18//103
+f  69//104 67//104 39//104
+f  8//105 39//105 66//105
+f  1//106 39//106 8//106
+f  69//107 39//107 1//107
+f  40//108 18//108 70//108
+f  70//109 18//109 14//109
+f  55//110 70//110 14//110
+f  72//111 75//111 85//111
+f  7//112 41//112 71//112
+f  60//113 72//113 61//113
+f  59//114 27//114 15//114
+f  62//115 61//115 86//115
+f  86//116 77//116 62//116
+f  87//117 88//117 89//117
+f  51//118 90//118 14//118
+f  42//119 50//119 45//119
+f  14//120 26//120 28//120
+f  42//121 44//121 81//121
+f  44//122 91//122 81//122
+f  53//123 63//123 46//123
+f  52//124 53//124 30//124
+f  63//125 53//125 52//125
+f  33//126 16//126 17//126
+f  65//127 84//127 38//127
+f  33//128 38//128 84//128
+f  69//129 1//129 92//129
+f  83//130 92//130 1//130
+f  75//131 72//131 93//131
+f  93//132 72//132 71//132
+f  6//133 40//133 75//133
+f  41//134 93//134 71//134
+f  85//135 55//135 35//135
+f  74//136 85//136 35//136
+f  87//137 94//137 95//137
+f  36//138 96//138 78//138
+f  76//139 96//139 88//139
+f  78//140 96//140 76//140
+f  88//141 96//141 89//141
+f  97//142 79//142 56//142
+f  29//143 91//143 98//143
+f  28//144 91//144 29//144
+f  26//145 81//145 28//145
+f  91//146 28//146 81//146
+f  73//147 64//147 86//147
+f  65//148 82//148 84//148
+f  92//149 65//149 99//149
+f  93//150 41//150 75//150
+f  72//151 85//151 61//151
+f  61//152 85//152 74//152
+f  61//153 74//153 73//153
+f  36//154 78//154 37//154
+f  37//155 77//155 64//155
+f  98//156 91//156 79//156
+f  79//157 100//157 98//157
+f  97//158 101//158 79//158
+f  95//159 101//159 97//159
+f  64//160 73//160 34//160
+f  73//161 35//161 34//161
+f  69//162 92//162 99//162
+f  19//163 69//163 99//163
+f  68//164 69//164 19//164
+f  92//165 82//165 65//165
+f  92//166 83//166 82//166
+f  99//167 65//167 19//167
+f  85//168 75//168 55//168
+f  41//169 6//169 75//169
+f  64//170 77//170 86//170
+f  77//171 37//171 78//171
+f  86//172 61//172 73//172
+f  87//173 89//173 94//173
+f  79//174 101//174 100//174
+f  102//175 90//175 51//175
+f  36//176 14//176 90//176
+f  91//177 44//177 79//177
+f  95//178 94//178 101//178
+f  29//179 98//179 51//179
+f  100//180 51//180 98//180
+f  102//181 51//181 100//181
+f  89//182 96//182 36//182
+f  36//183 90//183 89//183
+f  101//184 102//184 100//184
+f  94//185 89//185 102//185
+f  90//186 102//186 89//186
+f  101//187 94//187 102//187
+f  4//188 1//188 87//188
+f  4//189 87//189 45//189
+f  1//190 8//190 87//190
+f  60//191 87//191 71//191
+f  56//192 87//191 97//192
+f  76//193 87//193 62//193
+f  56//194 43//194 87//194
+f  45//195 87//195 43//195
+f  8//196 7//196 87//196
+f  62//197 87//197 60//197
+f  97//198 87//198 95//198
+f  71//199 87//199 7//199
+f  88//200 87//200 76//200
+
diff --git a/python/joltsim/assets/franka_panda/meshes/collision/link1.obj b/python/joltsim/assets/franka_panda/meshes/collision/link1.obj
new file mode 100644
index 0000000..8a58a47
--- /dev/null
+++ b/python/joltsim/assets/franka_panda/meshes/collision/link1.obj
@@ -0,0 +1,766 @@
+# File produced by Open Asset Import Library (http://www.assimp.sf.net)
+# (assimp v3.1.187496374)
+
+mtllib link1.obj.mtl
+
+# 152 vertex positions
+v  0.0535152 -0.0622463 0.0126615
+v  0.0513749 -0.063873 0.0195316
+v  0.0482782 -0.0903983 0.0138827
+v  -0.00573017 -0.0004888 0.0549427
+v  -0.00865872 -0.0642507 0.0544349
+v  -0.00106469 -0.0654713 0.0549731
+v  0.0543824 0.00892473 -0.191997
+v  0.0517393 0.0192674 -0.119399
+v  0.054883 -0.00057262 0.00594928
+v  0.0231763 -0.0501398 -0.192
+v  0.0178591 -0.124397 -0.0166155
+v  0.00773435 -0.0545727 -0.192
+v  0.0240356 -0.0647337 0.0495459
+v  0.0322287 -0.000468131 0.0450794
+v  0.0121275 -0.000503591 0.0539034
+v  -0.0224825 -0.123341 -0.0145983
+v  -0.0286681 -0.119668 -0.0163156
+v  -0.0261078 -0.0486847 -0.192
+v  -0.0422517 -0.000479902 0.0355908
+v  -0.0503181 -0.000497323 0.0224661
+v  -0.0430818 -0.0638597 0.0345094
+v  0.0426344 -0.109893 -0.0124493
+v  0.0347273 -0.116294 -0.014648
+v  0.0371127 -0.0407306 -0.192
+v  0.000198012 0.054921 -0.125178
+v  0.0175982 0.0521884 -0.126655
+v  0.00894457 0.0542616 -0.126225
+v  -0.0448989 -0.107411 0.0120992
+v  -0.0490664 -0.0883102 0.0126515
+v  -0.0519021 -0.080543 0.00515394
+v  -0.0426656 -0.11129 0.00613524
+v  -0.0328439 -0.119203 0.00778572
+v  -0.0388703 -0.112925 0.0144681
+v  0.00770476 -0.125795 -0.0194769
+v  0.00992622 -0.0648368 0.0542297
+v  -0.0209549 -0.0646224 0.0509307
+v  -0.0142522 -0.0847554 0.0495069
+v  -0.0229603 -0.0850244 0.0461097
+v  -0.0493168 -0.0643601 0.0243321
+v  -0.0415071 -0.107025 0.0213706
+v  -0.00848543 -0.125357 -0.0205038
+v  -0.00799961 -0.0547004 -0.192
+v  -0.0257311 -0.000521429 0.0491616
+v  -0.0333099 0.0438739 -0.126128
+v  -0.0547684 -0.000602188 0.00751677
+v  -0.0531977 -0.0620308 0.0142816
+v  -0.0534048 0.0136221 -0.118476
+v  -0.054942 0.00402568 -0.192
+v  -0.054987 -0.0602758 0.00294462
+v  0.0460155 -0.000516632 0.0304275
+v  0.0518771 -0.000502056 0.0185822
+v  0.0280254 0.0474072 -0.126459
+v  0.0551612 -0.00362816 -0.192004
+v  0.0549528 -0.0606682 0.00356367
+v  -0.000355024 0.0551923 -0.192
+v  0.0122025 0.0537025 -0.192
+v  0.0043116 -0.107445 0.0462308
+v  -0.00586523 -0.0920555 0.0497369
+v  -0.00432267 -0.107417 0.0461527
+v  -0.00826549 -0.126733 0.0162014
+v  -0.00576861 -0.128742 0.00785566
+v  0.00420393 -0.127918 0.0136598
+v  0.00392783 -0.125091 0.0225939
+v  -0.0112115 -0.122478 0.0261508
+v  -0.0318289 -0.0640683 0.0450332
+v  -0.0282799 -0.120773 0.0132274
+v  -0.0192735 -0.125821 0.0080081
+v  -0.0407676 -0.113565 -0.00356635
+v  -0.0465462 -0.107219 -0.000318154
+v  -0.0536675 -0.0132066 -0.192003
+v  0.0496221 -0.0247774 -0.191999
+v  -0.0340365 -0.0837142 0.0389406
+v  -0.0309226 -0.120931 -0.0022429
+v  -0.0228922 -0.125006 -0.000735275
+v  -0.0338934 -0.117564 -0.012558
+v  -0.0155493 -0.126569 -0.0104242
+v  -0.0523345 0.0175231 -0.192
+v  -0.0254241 0.0488317 -0.126658
+v  0.0506494 -0.0876873 0.00365876
+v  0.0447891 0.0323451 -0.192
+v  0.0342917 0.0431697 -0.192
+v  0.0374778 0.0404665 -0.125702
+v  0.0464443 -0.107388 0.000103824
+v  0.0405139 -0.113037 0.00892103
+v  0.0374839 -0.116272 -0.00361497
+v  0.0454592 -0.108458 -0.00570302
+v  0.0518228 0.0188004 -0.192
+v  0.0455604 0.0309448 -0.123597
+v  0.0178707 -0.126682 -0.00476864
+v  0.0305076 -0.12122 0.00339203
+v  0.0206773 -0.12523 0.0083392
+v  0.0048776 -0.129373 0.000946878
+v  0.00894355 -0.128164 -0.00918091
+v  0.0134658 -0.127783 0.00526862
+v  -0.0112721 -0.128513 0.000250027
+v  0.0173846 -0.124411 0.0173124
+v  -0.00274381 -0.120577 0.0314614
+v  0.00326605 -0.110954 0.0434546
+v  0.00391118 -0.118217 0.0349819
+v  0.0116795 -0.113173 0.0395487
+v  -0.00890025 -0.113838 0.0396105
+v  -0.0145515 -0.107379 0.0441915
+v  -0.0181668 -0.111932 0.0383698
+v  -0.0180386 -0.118665 0.0295656
+v  -0.0282657 -0.118307 0.0206758
+v  -0.0192342 -0.123633 0.0175197
+v  -0.0255016 -0.114408 0.0308291
+v  -0.0352148 -0.111623 0.0243907
+v  -0.0423793 -0.109673 -0.0139655
+v  -0.0429418 -0.0350201 -0.191999
+v  0.025412 -0.120945 -0.0176319
+v  0.0266633 -0.122854 -0.0077201
+v  -0.0248766 -0.107484 0.0391309
+v  0.00379406 -0.0890314 0.0505244
+v  -0.0455866 -0.107758 -0.00725363
+v  -0.0120787 0.053723 -0.192
+v  -0.00885716 0.0542455 -0.126016
+v  -0.0155603 0.0527986 -0.126596
+v  -0.0215486 0.050744 -0.192
+v  0.0465276 -0.0646805 0.0292947
+v  0.0447276 -0.0911454 0.0225277
+v  0.0229131 0.0501509 -0.192
+v  0.0213236 -0.120405 0.0236989
+v  0.0293069 -0.120242 0.0131049
+v  0.0344719 -0.114389 0.0202962
+v  -0.0339947 -0.107523 0.0316768
+v  0.0405938 -0.0644057 0.0371269
+v  0.0400623 -0.0900843 0.0304051
+v  0.0393186 -0.107371 0.0246629
+v  0.0328579 -0.0643268 0.0441512
+v  0.0323157 -0.0854485 0.0399413
+v  0.0213513 -0.0843244 0.0470179
+v  0.0226619 -0.10751 0.0405119
+v  0.0217542 -0.111272 0.0372674
+v  0.0332836 -0.107291 0.032546
+v  5.19807e-05 -0.127835 -0.0143345
+v  -0.0413345 -0.0845384 0.0306315
+v  -0.0307734 0.0456359 -0.192
+v  0.042932 -0.107418 0.0176654
+v  0.0454426 -0.107338 0.00965919
+v  -0.000251755 -0.129371 -0.0041505
+v  0.0138196 -0.119368 0.0305239
+v  0.0216195 -0.116378 0.0306335
+v  0.0113042 -0.0910723 0.0489536
+v  0.0305692 -0.112895 0.028145
+v  -0.0378746 0.0400311 -0.192
+v  -0.0501335 0.0227437 -0.122074
+v  0.013692 -0.107199 0.0444347
+v  -0.00824254 -0.128335 -0.00860316
+v  -0.039695 0.0381363 -0.125178
+v  -0.0458852 0.0305509 -0.192
+v  -0.0457979 0.0305843 -0.12348
+
+# 0 UV coordinates
+
+# 299 vertex normals
+vn 0.951982 -0.165932 0.257286
+vn -0.0714427 -0.00466353 0.997434
+vn 0.979708 0.200303 0.00713292
+vn 0.256312 -0.892866 -0.370263
+vn 0.401908 0.012396 0.915596
+vn -0.405625 -0.845411 -0.347488
+vn -0.851958 0.00222477 0.523605
+vn 0.649564 -0.702577 -0.290607
+vn 0.123806 0.950244 0.285848
+vn 0.237067 0.93429 0.266272
+vn -0.966142 -0.21492 0.142753
+vn -0.635371 -0.759343 0.14036
+vn 0.228639 -0.899861 -0.37145
+vn 0.315095 -0.00596803 0.949041
+vn -0.266352 -0.155942 0.951178
+vn -0.352464 -0.182258 0.917906
+vn -0.852746 0.00189093 0.522323
+vn -0.915403 -0.209658 0.343628
+vn -0.000867286 -0.9246 -0.380939
+vn 0.00750176 -0.924305 -0.38158
+vn -0.293427 -0.883265 -0.36571
+vn -0.282191 -0.886742 -0.366139
+vn -0.277683 0.00510189 0.960659
+vn -0.274234 0.00610766 0.961644
+vn 0.0179326 0.955477 0.29452
+vn -0.587045 0.791674 0.169206
+vn -0.958423 0.00690825 0.285267
+vn -0.991603 0.129264 0.00386126
+vn -0.999993 0.00359016 0.00095353
+vn 0.435979 0.873448 0.216818
+vn 0.999998 0.00110684 0.00138852
+vn 0.106376 0.951261 0.289458
+vn 0.998081 0.0619235 0.000447089
+vn 0.0755816 0.997134 0.00342232
+vn 0.233134 0.972439 0.00328143
+vn -0.00954291 -0.228117 0.973587
+vn -0.0477259 -0.974269 0.220277
+vn -0.0717117 -0.924586 0.374163
+vn -0.634693 0.0107053 0.77269
+vn -0.683078 -0.00351467 0.730337
+vn -0.559586 -0.793127 0.240442
+vn -0.437177 -0.892743 0.109025
+vn -0.73552 -0.677337 0.014995
+vn -0.981072 -0.185767 -0.0546607
+vn 0.528868 -0.783331 -0.326637
+vn 0.76126 -0.596911 -0.253339
+vn -0.0976147 -0.175332 0.979658
+vn -0.184681 -0.181747 0.965847
+vn -0.996976 -0.0737305 -0.0245498
+vn -0.677032 -0.147522 0.721016
+vn -0.43119 -0.89423 -0.120114
+vn -0.461114 -0.885017 0.0641761
+vn -0.468947 -0.867402 -0.166441
+vn -0.255083 -0.922507 -0.289679
+vn -0.981837 0.189678 -0.00422814
+vn -0.51319 0.836727 0.191113
+vn 0.986535 -0.157288 -0.0448239
+vn 0.717862 0.696158 -0.00611324
+vn 0.963213 -0.252295 -0.0925606
+vn 0.701656 -0.712374 0.0142301
+vn 0.968635 -0.172429 0.178924
+vn 0.968015 0.250892 -0.00050001
+vn 0.746363 0.657021 0.106136
+vn 0.591624 0.806202 0.00444014
+vn 0.386054 -0.922271 0.0194456
+vn 0.184372 -0.981904 -0.0432497
+vn 0.193118 -0.980908 -0.0228919
+vn -0.0535693 -0.998526 0.00870019
+vn 0.0154024 -0.993303 0.114505
+vn 0.198601 -0.958657 0.203801
+vn 0.166041 -0.938695 0.302128
+vn -0.0584117 -0.906727 0.417653
+vn 0.104514 -0.751122 0.651838
+vn -0.233703 -0.690163 0.684878
+vn 0.0532791 -0.873125 0.484577
+vn -0.178006 -0.81394 0.553006
+vn -0.163124 -0.817316 0.552617
+vn -0.364894 -0.847384 0.385737
+vn -0.394551 -0.816709 0.42109
+vn -0.568129 -0.762588 0.309336
+vn -0.554476 -0.789718 0.262492
+vn -0.293034 -0.873266 0.38928
+vn -0.410033 -0.865624 0.287345
+vn -0.38342 -0.899723 0.208539
+vn -0.967494 -0.219881 0.12493
+vn -0.62208 -0.722744 -0.301096
+vn 0.34824 -0.866966 -0.35651
+vn 0.8109 -0.540366 -0.224602
+vn 0.341781 -0.922707 -0.178317
+vn -0.425833 -0.235152 0.87371
+vn -0.349712 -0.209894 0.913042
+vn -0.476989 -0.157443 0.864693
+vn -0.477162 -0.0113007 0.878743
+vn -0.02067 -0.189617 0.98164
+vn -0.987935 -0.00823022 0.154652
+vn -0.933181 -0.00413105 0.359383
+vn -0.206465 -0.963538 0.170196
+vn -0.208502 -0.970426 0.121654
+vn -0.291233 -0.956137 0.0313755
+vn -0.882147 -0.433791 -0.18342
+vn -0.124351 0.992237 -0.00178562
+vn -0.0854882 0.953085 0.290381
+vn -0.0977412 0.952515 0.288377
+vn -0.220749 0.936751 0.2716
+vn -0.373142 0.92776 0.00502103
+vn 0.887469 0.460863 -0.00194329
+vn 0.874364 0.482212 0.0543953
+vn 0.896267 -0.000458288 0.443516
+vn 0.888218 -0.169587 0.426977
+vn 0.978304 -0.197576 -0.0623222
+vn 0.699731 -0.714288 0.01298
+vn 0.67653 -0.725018 -0.129058
+vn 0.647609 -0.744923 -0.16029
+vn 0.613755 -0.787586 0.0548847
+vn 0.761852 0.647734 0.00466989
+vn 0.416711 0.909022 0.00554902
+vn 0.40262 0.887314 0.224879
+vn 0.314743 0.949168 -0.00399641
+vn 0.117807 0.993033 -0.00260596
+vn 0.319667 -0.946831 0.0363796
+vn 0.258556 -0.948787 0.181528
+vn 0.462369 -0.820646 0.335789
+vn -0.237803 -0.773231 0.587847
+vn -0.390173 -0.692432 0.60688
+vn -0.474985 -0.657881 0.58445
+vn -0.183631 -0.240805 0.953044
+vn -0.0090987 -0.618751 0.785534
+vn -0.0082325 -0.227297 0.973791
+vn -0.0250647 -0.75993 0.649521
+vn -0.332199 -0.751566 0.569906
+vn -0.0293358 -0.953268 0.300698
+vn -0.7018 -0.688037 0.18461
+vn -0.543336 -0.775603 -0.321289
+vn -0.599317 -0.738302 -0.309401
+vn -0.632194 -0.772668 0.0575707
+vn 0.504183 -0.797872 -0.330453
+vn 0.797002 -0.00430302 0.603961
+vn 0.728258 0.0100524 0.685229
+vn 0.829049 -0.208067 0.519024
+vn 0.058105 0.00463791 0.9983
+vn 0.0673219 0.00275692 0.997727
+vn 0.0762556 -0.169796 0.982525
+vn 0.521907 -0.00725495 0.852971
+vn 0.515977 -0.204263 0.831892
+vn 0.470032 -0.638791 0.60911
+vn -0.981757 -0.13482 0.134079
+vn -0.986924 -0.15503 -0.044111
+vn -0.521773 -0.703119 0.483091
+vn -0.00162226 -0.928713 -0.370795
+vn -0.437542 -0.893871 0.097737
+vn -0.220227 -0.918757 0.327697
+vn -0.467802 -0.871073 -0.149643
+vn -0.804257 -0.548951 -0.227646
+vn -0.949803 -0.293391 -0.108607
+vn -0.713939 -0.684883 -0.145692
+vn -0.729174 -0.185162 0.658802
+vn -0.0748226 0.997186 0.00466723
+vn -0.211211 0.977437 0.00257234
+vn -0.225456 0.935986 0.270368
+vn -0.532147 0.846649 0.00215601
+vn -0.363853 0.901034 0.23611
+vn -0.380383 0.895103 0.232593
+vn 0.8957 -0.000702915 0.444659
+vn 0.911139 -0.207014 0.356329
+vn 0.914793 -0.183437 0.359867
+vn 0.964231 -0.203694 0.169612
+vn 0.643586 0.750743 0.148939
+vn 0.951402 -0.288302 -0.10824
+vn 0.979524 -0.155564 0.127796
+vn 0.968849 -0.225342 0.102726
+vn 0.748547 -0.658008 0.0818713
+vn 0.522947 0.85235 -0.00510958
+vn 0.574362 0.800745 0.170046
+vn 0.122396 -0.985291 0.119256
+vn 0.0839426 -0.99285 -0.0848709
+vn 0.406023 -0.865743 0.292634
+vn 0.116049 -0.868422 0.482053
+vn -0.337146 -0.62853 0.700915
+vn 0.284131 -0.762578 0.581157
+vn 0.276534 -0.760464 0.587557
+vn 0.141762 -0.221011 0.964913
+vn -0.144876 -0.653575 0.742866
+vn -0.0465608 -0.786802 0.615447
+vn -0.615212 -0.231045 0.753745
+vn -0.498645 -0.755047 0.425743
+vn -0.655121 -0.679414 0.330474
+vn -0.705467 -0.648861 0.285124
+vn -0.79187 -0.603147 0.0956809
+vn -0.751734 -0.65734 -0.0529192
+vn -0.654975 -0.735406 -0.173742
+vn 0.434822 -0.889044 0.143288
+vn 0.714389 -0.191004 0.673176
+vn 0.712051 -0.196656 0.674025
+vn 0.282073 -0.664743 0.691775
+vn 0.519194 -0.179861 0.835516
+vn 0.672205 -0.00413708 0.740353
+vn 0.46445 -0.798529 0.382933
+vn 0.429269 -0.788872 0.439782
+vn 0.467029 -0.674853 0.571365
+vn -0.217988 -0.220488 0.950719
+vn -0.549193 -0.19062 0.813665
+vn -0.907194 -0.192042 0.374324
+vn -0.932201 -0.166481 0.321379
+vn -0.857691 -0.190156 0.477711
+vn -0.725858 -0.20189 0.657549
+vn -0.966844 -0.164128 0.195638
+vn 0.100177 -0.966949 -0.234464
+vn -0.283695 -0.956998 -0.060591
+vn -0.240941 -0.945622 0.218509
+vn -0.619545 0.784956 -0.00285968
+vn -0.937198 0.347581 0.0290976
+vn -0.300075 0.953912 -0.00249058
+vn 0.883947 0.467587 -0.000394642
+vn 0.929752 -0.22776 0.289287
+vn 0.660935 -0.701067 0.267715
+vn 0.658486 -0.669121 0.34449
+vn 0.27921 0.924454 0.259666
+vn 0.391463 -0.892228 0.225135
+vn 0.244302 -0.882143 0.402668
+vn 0.171053 -0.792922 0.584821
+vn -0.548799 -0.204998 0.81043
+vn 0.431331 -0.719165 0.544753
+vn 0.310681 -0.827672 0.467372
+vn 0.188651 -0.238977 0.952523
+vn -0.0646347 -0.689197 0.721685
+vn -0.657555 -0.604155 0.450132
+vn -0.588449 -0.803198 -0.0927366
+vn -0.600846 -0.799046 0.0225906
+vn 0.380618 -0.897923 -0.221052
+vn 0.535659 -0.842197 -0.0614333
+vn 0.398298 -0.917252 -0.00287295
+vn 0.49184 -0.841328 -0.22419
+vn 0.583948 -0.782201 0.217178
+vn 0.78215 -0.172891 0.598624
+vn 0.77157 -0.23018 0.59304
+vn 0.520492 -0.179049 0.834883
+vn 0.66236 -0.162763 0.731291
+vn 0.5861 -0.236419 0.774979
+vn -0.836818 -0.168404 0.520938
+vn -0.17234 -0.956405 -0.235771
+vn -0.357748 -0.925848 -0.121741
+vn -0.484428 0.874825 -0.00312875
+vn -0.777706 0.628628 0.000684221
+vn -0.869286 0.49097 0.0573582
+vn 0.723466 -0.654252 0.220342
+vn 0.987866 -0.00501397 0.155229
+vn -0.0555007 -0.996918 0.0554383
+vn -0.212112 -0.972889 -0.0921686
+vn 0.0490124 -0.987844 -0.147522
+vn 0.311897 -0.163507 0.935941
+vn 0.167702 -0.657357 0.734682
+vn 0.16048 -0.641372 0.750258
+vn -0.792156 -0.227205 0.566451
+vn 0.552106 -0.822562 -0.136271
+vn 0.574021 -0.804611 0.151993
+vn 0.383304 -0.229382 0.894685
+vn 0.319927 -0.211421 0.923552
+vn -0.107213 -0.965019 -0.239255
+vn 0.248657 -0.951015 -0.183686
+vn 0.199104 -0.949536 -0.242362
+vn -0.668137 0.744033 0.00289478
+vn -0.649445 0.746612 0.144191
+vn -0.763823 0.645421 -0.0025081
+vn -0.762794 0.638883 0.0998648
+vn -0.896187 0.443649 -0.00491388
+vn 0.864259 -0.229175 0.447811
+vn 0.833448 -0.189422 0.519118
+vn 0.598107 -0.678476 0.426543
+vn 0.597529 -0.653861 0.464139
+vn 0.972839 0.0036151 0.231454
+vn 0.954947 -0.00312198 0.29676
+vn -0.0988836 -0.993641 -0.0538403
+vn 0.2008 -0.89594 0.396196
+vn 0.280693 -0.662524 0.694459
+vn 0.297238 -0.173219 0.93896
+vn -0.940751 0.339072 0.00429645
+vn -0.0443691 -0.987648 -0.150274
+vn 0.152119 -0.187179 0.970476
+vn -0.875051 0.484031 0.000878792
+vn 3.36252e-05 3.85133e-05 -1
+vn 9.22556e-06 -1.65946e-05 -1
+vn 8.39064e-06 -1.50979e-05 -1
+vn 5.95889e-06 -1.04781e-05 -1
+vn 0 -1.03124e-07 -1
+vn 1.96831e-06 6.97027e-07 -1
+vn 4.24668e-06 6.71906e-07 -1
+vn 7.50599e-07 -8.35544e-07 -1
+vn -1.69719e-06 5.76635e-06 -1
+vn 0.000141745 0.000539471 -1
+vn -8.05578e-05 -1.995e-05 -1
+vn -5.26382e-05 3.61721e-05 -1
+vn 0.000145371 -0.000104168 -1
+vn -2.3275e-07 3.28855e-05 -1
+vn -0.000111292 -0.000209832 -1
+vn 0.000425521 2.71983e-06 -1
+vn -5.49084e-05 9.02892e-05 -1
+vn -6.38801e-05 8.97751e-05 -1
+vn -3.11318e-05 -0.000269269 -1
+vn -0.000377677 0.000146986 -1
+
+# Mesh '<STL_BINARY>' with 300 faces
+g <STL_BINARY>
+usemtl DefaultMaterial
+f  1//1 2//1 3//1
+f  4//2 5//2 6//2
+f  7//3 8//3 9//3
+f  10//4 11//4 12//4
+f  13//5 14//5 15//5
+f  16//6 17//6 18//6
+f  19//7 20//7 21//7
+f  22//8 23//8 24//8
+f  25//9 15//9 14//9
+f  26//10 27//10 14//10
+f  28//11 29//11 30//11
+f  31//12 32//12 33//12
+f  11//13 34//13 12//13
+f  35//14 13//14 15//14
+f  36//15 37//15 5//15
+f  38//16 37//16 36//16
+f  20//17 39//17 21//17
+f  40//18 29//18 28//18
+f  34//19 41//19 42//19
+f  34//20 42//20 12//20
+f  16//21 18//21 42//21
+f  41//22 16//22 42//22
+f  43//23 5//23 4//23
+f  43//24 36//24 5//24
+f  4//25 15//25 25//25
+f  20//26 44//26 45//26
+f  45//27 46//27 20//27
+f  47//28 48//28 45//28
+f  49//29 45//29 48//29
+f  50//30 51//30 52//30
+f  53//31 9//31 54//31
+f  27//32 25//32 14//32
+f  53//33 7//33 9//33
+f  27//34 55//34 25//34
+f  27//35 26//35 56//35
+f  57//36 58//36 59//36
+f  60//37 61//37 62//37
+f  63//38 64//38 60//38
+f  19//39 65//39 43//39
+f  65//40 19//40 21//40
+f  32//41 66//41 33//41
+f  67//42 66//42 32//42
+f  68//43 31//43 69//43
+f  30//44 70//44 69//44
+f  23//45 10//45 24//45
+f  22//46 24//46 71//46
+f  6//47 5//47 58//47
+f  58//48 5//48 37//48
+f  70//49 49//49 48//49
+f  72//50 65//50 21//50
+f  73//51 16//51 74//51
+f  73//52 74//52 32//52
+f  16//53 75//53 17//53
+f  16//54 41//54 76//54
+f  77//55 48//55 47//55
+f  44//56 20//56 78//56
+f  53//57 54//57 79//57
+f  80//58 81//58 82//58
+f  83//59 71//59 53//59
+f  84//60 85//60 86//60
+f  1//61 3//61 79//61
+f  87//62 8//62 7//62
+f  82//63 9//63 88//63
+f  82//64 81//64 52//64
+f  89//65 90//65 91//65
+f  92//66 93//66 89//66
+f  92//67 89//67 94//67
+f  95//68 92//68 61//68
+f  61//69 92//69 62//69
+f  94//70 96//70 62//70
+f  63//71 62//71 96//71
+f  97//72 64//72 63//72
+f  98//73 99//73 100//73
+f  101//74 102//74 103//74
+f  97//75 63//75 99//75
+f  64//76 101//76 104//76
+f  97//77 101//77 64//77
+f  104//78 105//78 106//78
+f  104//79 107//79 105//79
+f  105//80 108//80 33//80
+f  105//81 33//81 66//81
+f  106//82 64//82 104//82
+f  105//83 66//83 106//83
+f  106//84 66//84 67//84
+f  69//85 28//85 30//85
+f  109//86 110//86 75//86
+f  11//87 10//87 111//87
+f  86//88 22//88 71//88
+f  11//89 112//89 89//89
+f  113//90 102//90 38//90
+f  37//91 38//91 102//91
+f  65//92 38//92 36//92
+f  65//93 36//93 43//93
+f  114//94 6//94 58//94
+f  45//95 49//95 46//95
+f  39//96 20//96 46//96
+f  61//97 60//97 67//97
+f  95//98 61//98 67//98
+f  95//99 67//99 74//99
+f  115//100 70//100 110//100
+f  55//101 116//101 117//101
+f  25//102 43//102 4//102
+f  117//103 43//103 25//103
+f  117//104 19//104 43//104
+f  78//105 118//105 119//105
+f  80//106 8//106 87//106
+f  8//107 88//107 9//107
+f  2//108 51//108 50//108
+f  120//109 121//109 2//109
+f  83//110 53//110 79//110
+f  84//111 86//111 83//111
+f  22//112 86//112 85//112
+f  22//113 85//113 23//113
+f  90//114 85//114 84//114
+f  88//115 80//115 82//115
+f  122//116 26//116 52//116
+f  26//117 50//117 52//117
+f  122//118 56//118 26//118
+f  55//119 27//119 56//119
+f  94//120 89//120 91//120
+f  96//121 94//121 91//121
+f  123//122 124//122 125//122
+f  103//123 104//123 101//123
+f  103//124 113//124 107//124
+f  113//125 126//125 107//125
+f  58//126 102//126 59//126
+f  57//127 59//127 98//127
+f  58//128 57//128 114//128
+f  101//129 99//129 98//129
+f  107//130 104//130 103//130
+f  60//131 62//131 63//131
+f  33//132 28//132 31//132
+f  75//133 18//133 17//133
+f  75//134 110//134 18//134
+f  68//135 32//135 31//135
+f  111//136 10//136 23//136
+f  127//137 120//137 50//137
+f  127//138 50//138 14//138
+f  128//139 129//139 121//139
+f  6//140 15//140 4//140
+f  6//141 35//141 15//141
+f  35//142 6//142 114//142
+f  13//143 130//143 14//143
+f  131//144 132//144 133//144
+f  134//145 135//145 133//145
+f  46//146 49//146 30//146
+f  30//147 49//147 70//147
+f  126//148 108//148 107//148
+f  136//149 41//149 34//149
+f  74//150 67//150 32//150
+f  106//151 60//151 64//151
+f  75//152 16//152 73//152
+f  109//153 115//153 110//153
+f  115//154 69//154 70//154
+f  115//155 109//155 68//155
+f  137//156 72//156 21//156
+f  25//157 55//157 117//157
+f  118//158 117//158 116//158
+f  19//159 117//159 118//159
+f  78//160 138//160 44//160
+f  78//161 19//161 118//161
+f  20//162 19//162 78//162
+f  120//163 2//163 50//163
+f  3//164 121//164 139//164
+f  2//165 121//165 3//165
+f  140//166 79//166 3//166
+f  82//167 51//167 9//167
+f  83//168 86//168 71//168
+f  1//169 79//169 54//169
+f  140//170 83//170 79//170
+f  83//171 140//171 84//171
+f  81//172 122//172 52//172
+f  51//173 82//173 52//173
+f  62//174 92//174 94//174
+f  92//175 141//175 93//175
+f  96//176 124//176 123//176
+f  99//177 63//177 142//177
+f  113//178 103//178 102//178
+f  142//179 143//179 134//179
+f  134//180 100//180 142//180
+f  114//181 57//181 144//181
+f  101//182 59//182 102//182
+f  97//183 99//183 101//183
+f  126//184 113//184 72//184
+f  108//185 105//185 107//185
+f  40//186 33//186 108//186
+f  33//187 40//187 28//187
+f  31//188 28//188 69//188
+f  69//189 115//189 68//189
+f  75//190 68//190 109//190
+f  90//191 124//191 91//191
+f  127//192 131//192 128//192
+f  131//193 135//193 128//193
+f  100//194 134//194 133//194
+f  131//195 130//195 13//195
+f  130//196 127//196 14//196
+f  123//197 125//197 145//197
+f  123//198 145//198 143//198
+f  134//199 145//199 135//199
+f  58//200 37//200 102//200
+f  72//201 38//201 65//201
+f  29//202 40//202 39//202
+f  39//203 46//203 29//203
+f  137//204 39//204 40//204
+f  137//205 126//205 72//205
+f  46//206 30//206 29//206
+f  136//207 34//207 93//207
+f  76//208 95//208 74//208
+f  106//209 67//209 60//209
+f  138//210 146//210 44//210
+f  147//211 47//211 45//211
+f  118//212 116//212 119//212
+f  80//213 88//213 8//213
+f  3//214 139//214 140//214
+f  125//215 84//215 139//215
+f  129//216 125//216 139//216
+f  26//217 14//217 50//217
+f  96//218 91//218 124//218
+f  142//219 96//219 123//219
+f  100//220 99//220 142//220
+f  72//221 113//221 38//221
+f  143//222 145//222 134//222
+f  142//223 123//223 143//223
+f  144//224 57//224 148//224
+f  101//225 98//225 59//225
+f  126//226 40//226 108//226
+f  73//227 68//227 75//227
+f  73//228 32//228 68//228
+f  11//229 111//229 112//229
+f  90//230 112//230 85//230
+f  112//231 90//231 89//231
+f  112//232 111//232 23//232
+f  124//233 84//233 125//233
+f  127//234 128//234 120//234
+f  129//235 128//235 135//235
+f  13//236 132//236 131//236
+f  130//237 131//237 127//237
+f  131//238 133//238 135//238
+f  137//239 21//239 39//239
+f  41//240 149//240 76//240
+f  74//241 16//241 76//241
+f  119//242 138//242 78//242
+f  150//243 151//243 152//243
+f  152//244 147//244 45//244
+f  140//245 139//245 84//245
+f  1//246 54//246 9//246
+f  141//247 92//247 95//247
+f  76//248 149//248 95//248
+f  136//249 93//249 141//249
+f  132//250 13//250 35//250
+f  148//251 98//251 100//251
+f  148//252 57//252 98//252
+f  40//253 126//253 137//253
+f  112//254 23//254 85//254
+f  90//255 84//255 124//255
+f  148//256 133//256 132//256
+f  144//257 148//257 132//257
+f  136//258 149//258 41//258
+f  93//259 11//259 89//259
+f  11//260 93//260 34//260
+f  44//261 146//261 150//261
+f  44//262 150//262 45//262
+f  146//263 151//263 150//263
+f  45//264 150//264 152//264
+f  147//265 151//265 77//265
+f  129//266 139//266 121//266
+f  128//267 121//267 120//267
+f  145//268 125//268 129//268
+f  129//269 135//269 145//269
+f  1//270 9//270 51//270
+f  51//271 2//271 1//271
+f  95//272 149//272 141//272
+f  142//273 63//273 96//273
+f  100//274 133//274 148//274
+f  132//275 35//275 144//275
+f  77//276 47//276 147//276
+f  136//277 141//277 149//277
+f  144//278 35//278 114//278
+f  147//279 152//279 151//279
+f  71//280 24//280 151//280
+f  151//281 56//281 122//281
+f  116//282 55//282 151//281
+f  122//281 81//283 151//281
+f  12//284 42//284 151//284
+f  151//284 10//285 12//284
+f  42//284 18//286 151//284
+f  151//284 24//285 10//285
+f  151//284 80//287 87//287
+f  151//284 55//288 56//288
+f  7//289 53//289 151//289
+f  18//290 110//290 151//290
+f  48//291 77//291 151//291
+f  146//292 138//292 151//292
+f  81//293 80//293 151//293
+f  53//294 71//294 151//294
+f  151//295 110//295 70//295
+f  119//296 116//296 151//296
+f  151//296 138//297 119//296
+f  151//298 87//298 7//298
+f  70//299 48//299 151//299
+
diff --git a/python/joltsim/assets/franka_panda/meshes/collision/link2.obj b/python/joltsim/assets/franka_panda/meshes/collision/link2.obj
new file mode 100644
index 0000000..710ce6e
--- /dev/null
+++ b/python/joltsim/assets/franka_panda/meshes/collision/link2.obj
@@ -0,0 +1,765 @@
+# File produced by Open Asset Import Library (http://www.assimp.sf.net)
+# (assimp v3.1.187496374)
+
+mtllib link2.obj.mtl
+
+# 152 vertex positions
+v  0.0547799 0.00875545 0.000695036
+v  0.0549849 0.00179704 0.0600771
+v  0.0549358 -0.194003 -0.0050002
+v  0.0541351 0.00944441 0.0628215
+v  0.031051 -0.126082 -0.0455013
+v  0.047601 0.0280333 0.000489744
+v  0.0502436 0.0226741 0.0632384
+v  0.0212053 -0.126588 -0.0508097
+v  0.0399461 -0.124494 -0.0379263
+v  0.0484134 -0.123261 -0.026532
+v  -0.0518832 -0.194 -0.0183946
+v  -0.0500141 -0.121697 -0.0232611
+v  -0.0466703 -0.194 -0.0294255
+v  -0.0439629 0.0332954 0.000489695
+v  -0.036151 0.0416476 0.0644805
+v  -0.0320994 0.0449999 0.000508252
+v  -0.0152371 -0.0171926 0.125084
+v  -0.0237602 -0.194 0.0497122
+v  -0.010578 -0.194 0.054149
+v  -0.0254664 -0.0161975 0.121439
+v  0.0307019 -0.0160908 0.118495
+v  0.0218367 -0.194 0.0506868
+v  0.0369534 -0.194 0.041087
+v  0.016094 0.0527631 0.0641438
+v  0.0285992 0.047274 0.000499651
+v  0.013564 0.053444 0.000497281
+v  0.0287201 0.0470227 0.0647734
+v  0.00351193 -0.12558 -0.054882
+v  0.0114522 -0.126129 -0.0537865
+v  -0.0138711 -0.126413 -0.0533398
+v  0.0390762 0.0387882 0.000497352
+v  -0.0439361 -0.0117967 0.108632
+v  -0.0462278 -0.00365254 0.107627
+v  -0.0487421 -0.193999 0.0259655
+v  -0.0548289 0.00642324 0.000591963
+v  -0.0534466 -0.118112 -0.0131661
+v  -0.0551534 -0.19401 0.00510135
+v  -0.0545204 -0.194 -0.00818656
+v  -0.0358292 -0.125777 -0.0418274
+v  -0.0511798 0.0205574 0.000498796
+v  -0.00343009 -0.125759 -0.0548761
+v  -0.0179118 0.0521237 0.000504139
+v  -0.0214171 0.0509056 0.0645642
+v  -0.00776943 0.0545048 0.0645032
+v  -0.00246019 0.05522 0.000492765
+v  -0.0512272 0.0203715 0.0627504
+v  0.053404 -0.118713 -0.0135225
+v  0.000751583 -0.00741707 0.129075
+v  -0.00348431 -0.0167312 0.127099
+v  0.00626452 -0.0182407 0.126383
+v  0.00559829 -0.194 0.0549029
+v  0.0379164 -0.0147356 0.113617
+v  0.0462819 -0.00300058 0.107483
+v  0.0477805 -0.194 0.0274755
+v  0.0534314 -0.194 0.013614
+v  0.0446073 -0.0117334 0.107859
+v  -0.0100452 -0.00110755 0.128719
+v  -0.00688605 0.00774291 0.128603
+v  -0.0150385 0.0113995 0.126577
+v  -0.0366572 -0.01521 0.114621
+v  0.0445974 0.0322464 0.0639897
+v  0.0517857 0.00163012 0.0815724
+v  0.0494481 0.017366 0.0790175
+v  0.0282936 -0.194 -0.0472499
+v  0.0458178 -0.194 -0.0305876
+v  0.0373247 -0.194 -0.0405746
+v  -0.0517812 0.00221134 0.0817068
+v  -0.054916 0.00463229 0.0610593
+v  -0.0374301 -0.194 0.0406659
+v  -0.0276795 -0.126212 -0.0476675
+v  -0.0452128 0.0314492 0.0634568
+v  -0.0395945 0.0333466 0.0831425
+v  -0.00855073 0.0509026 0.0845959
+v  -0.0197877 0.0474677 0.0851107
+v  -0.0130229 0.0448056 0.107063
+v  -0.025218 0.0448655 0.0847447
+v  -0.0313187 0.0409526 0.0839825
+v  0.00337921 0.0550079 0.0644398
+v  0.0517594 -0.194 -0.0190919
+v  0.0190505 -0.0172288 0.123856
+v  -0.014125 -0.0095805 0.127168
+v  0.0298218 -0.00866372 0.120929
+v  0.0240752 -0.00408641 0.1245
+v  0.00397345 0.000518457 0.129489
+v  -0.0208855 -0.000462331 0.12582
+v  -0.0129757 -0.194 -0.0535885
+v  -4.27424e-05 -0.194 -0.0550966
+v  0.0364876 0.0411348 0.0655198
+v  -0.0430603 -0.123826 -0.0343229
+v  0.00901678 0.0126839 0.127561
+v  0.00261172 0.00856949 0.128877
+v  0.0118591 -0.00831063 0.127792
+v  0.0137665 0.0204527 0.124378
+v  0.0176171 0.00425055 0.126807
+v  0.0260309 0.00970153 0.122739
+v  0.0459354 0.00673847 0.107678
+v  0.0392982 -0.00592915 0.114605
+v  0.0363838 0.0032781 0.117268
+v  -0.0255566 0.00795001 0.123264
+v  -0.0236907 0.0215258 0.120405
+v  -0.0323034 0.015809 0.1176
+v  -0.00434828 0.0171063 0.126883
+v  -0.0144221 0.0199306 0.124302
+v  0.0486098 0.0101519 0.0933213
+v  -0.0462521 0.00699219 0.106752
+v  -0.0427638 0.00539408 0.111331
+v  -0.0267486 -0.194 -0.0482902
+v  0.016019 -0.194 -0.0528808
+v  -0.0514251 0.0132731 0.0747568
+v  -0.0465312 0.023048 0.0822049
+v  -0.0374757 0.0275452 0.107331
+v  -0.0425322 0.018274 0.107673
+v  -0.0266734 0.0324841 0.112352
+v  -0.0311617 0.0343971 0.107352
+v  0.00196963 0.0512017 0.0866911
+v  -0.0440648 0.0154429 0.10713
+v  0.000309921 0.0235193 0.124821
+v  0.0331091 0.0137207 0.117691
+v  -0.0302799 0.00225558 0.121284
+v  -0.0362039 0.00731356 0.116785
+v  -0.0313528 -0.00896166 0.119999
+v  -0.0381205 -0.194 -0.0397839
+v  0.0438507 0.0239595 0.0918484
+v  0.0399564 0.0325702 0.084039
+v  -0.017877 0.0426078 0.107975
+v  -0.00582199 0.0430587 0.110978
+v  -0.00952703 0.0376232 0.115319
+v  -0.0171561 0.0323609 0.117111
+v  -0.0244552 0.0394989 0.107471
+v  -0.0387607 0.0166246 0.112248
+v  -0.032079 0.0257153 0.113308
+v  0.0169924 0.0287418 0.119516
+v  0.00312588 0.0325689 0.119968
+v  -0.00276387 0.046319 0.107409
+v  0.0114487 0.0500631 0.0856468
+v  0.0424678 0.0187545 0.107658
+v  0.0365812 0.0285008 0.107512
+v  0.0341516 0.0224739 0.113524
+v  -0.0374517 -0.00313331 0.116357
+v  0.00294327 0.0404966 0.113812
+v  -0.0117918 0.0286979 0.120959
+v  0.01203 0.0394531 0.11315
+v  0.0204365 0.0372159 0.111937
+v  0.00874197 0.0456755 0.107309
+v  0.0277535 0.0252894 0.116309
+v  0.0242468 0.019117 0.120984
+v  0.0393956 0.0156438 0.11198
+v  0.0200004 0.0467444 0.0881052
+v  0.026041 0.038696 0.106945
+v  0.0196621 0.0420999 0.107295
+v  0.0249062 0.0313688 0.114376
+v  0.0317282 0.0340296 0.107127
+
+# 0 UV coordinates
+
+# 298 vertex normals
+vn 0.999994 0.000863099 -0.00335135
+vn 0.994196 0.1072 0.00912929
+vn 0.531767 0.189234 -0.825478
+vn 0.937121 0.348871 -0.00966981
+vn 0.455706 0.209252 -0.865185
+vn 0.795259 0.0854375 -0.600219
+vn -0.904114 -0.00538631 -0.427258
+vn -0.702299 0.711846 -0.00717604
+vn -0.297328 -0.362249 0.883386
+vn -0.344298 -0.354079 0.869533
+vn 0.50623 -0.329053 0.797155
+vn 0.379639 0.92512 -0.00519485
+vn 0.413766 0.910379 0.00278169
+vn 0.150207 0.281818 -0.947637
+vn 0.118088 0.287398 -0.950504
+vn -0.25926 0.264253 -0.928953
+vn 0.314677 0.250075 -0.915664
+vn 0.29327 0.254232 -0.921607
+vn 0.219778 0.271602 -0.936979
+vn 0.959393 0.281989 0.00682976
+vn 0.624884 0.152369 -0.765704
+vn -0.866797 -0.186891 0.462315
+vn -0.943599 0.0259913 -0.33007
+vn -0.998867 0.00054697 -0.0475853
+vn -0.623931 0.156035 -0.765744
+vn -0.156925 0.280761 -0.946862
+vn -0.142678 0.283609 -0.948266
+vn -0.448711 0.893645 -0.00756096
+vn -0.25498 0.966936 0.00443328
+vn -0.196484 0.980492 -0.00534121
+vn -0.968252 0.249977 8.6395e-06
+vn 0.990526 0.00461689 -0.137249
+vn 0.0369453 -0.223424 0.974021
+vn 0.009697 -0.376742 0.926267
+vn -0.0430879 -0.378729 0.924504
+vn 0.571795 -0.310337 0.759435
+vn 0.915645 -0.14918 0.373283
+vn 0.90661 -0.156962 0.391691
+vn 0.694927 -0.272904 0.665282
+vn -0.204033 0.0855425 0.975219
+vn -0.512723 -0.325422 0.79449
+vn 0.0328199 0.293682 -0.95534
+vn 0.861547 0.507629 0.00707201
+vn 0.987442 0.0568267 0.147407
+vn 0.951023 0.275313 0.140563
+vn 0.474434 0.00340186 -0.880284
+vn 0.76178 -0.00404598 -0.647823
+vn 0.802386 0.0047729 -0.596787
+vn 0.647875 0.00459 -0.761732
+vn -0.978746 -0.0597654 0.196172
+vn -0.988569 -0.0397853 0.145426
+vn -0.968207 -0.00271314 -0.250134
+vn -0.684587 -0.276094 0.67462
+vn -0.946467 0.00274025 -0.322788
+vn -0.989865 0.00469307 -0.141931
+vn -0.999998 0.00158798 -0.00139374
+vn -0.567546 0.173276 -0.804902
+vn -0.746469 0.648161 0.15057
+vn -0.059283 0.292332 -0.954478
+vn -0.00833902 0.292587 -0.956203
+vn -0.279998 0.942977 0.179987
+vn -0.278063 0.93959 0.199629
+vn -0.526534 0.836596 0.151228
+vn -0.547007 0.820748 0.164792
+vn -0.53205 0.846645 0.0106701
+vn 0.110161 0.993891 -0.00676278
+vn 0.173941 0.984749 0.00361981
+vn 0.975511 -0.00504341 -0.219893
+vn 0.929545 0.0309468 -0.367409
+vn 0.233598 -0.368724 0.899708
+vn 0.208231 -0.369148 0.905743
+vn -0.102318 -0.161682 0.981524
+vn 0.399687 -0.19669 0.895301
+vn 0.420176 -0.341391 0.840776
+vn 0.757259 -0.252465 0.602346
+vn 0.996386 -0.0270171 0.080536
+vn 0.988252 -0.0426667 0.146755
+vn -0.0512336 -0.0313597 0.998194
+vn -0.107676 -0.128634 0.985829
+vn -0.949783 -0.11269 0.291913
+vn -0.254295 0.0637289 0.965025
+vn -0.522082 -0.324077 0.788926
+vn -0.115824 -0.00253905 -0.993267
+vn 0.978533 -0.060234 0.197091
+vn 0.783664 0.621171 -0.00414522
+vn 0.739147 0.673525 0.00512004
+vn 0.629394 0.77708 -0.00298668
+vn -0.767806 -0.247805 0.590819
+vn -0.6978 0.125969 -0.705129
+vn -0.747757 0.663956 0.00462416
+vn -0.0450397 0.998958 0.00742623
+vn 0.932906 0.0062564 -0.360066
+vn 0.139193 0.0985125 0.985353
+vn -0.142669 -0.371777 0.917294
+vn 0.0971861 -0.19331 0.976313
+vn -0.154903 -0.239709 0.958407
+vn 0.31021 0.212658 0.926578
+vn 0.425097 -0.235974 0.873847
+vn 0.711656 0.0112243 0.702439
+vn 0.705103 0.018177 0.708871
+vn -0.442238 0.242649 0.863451
+vn -0.260852 -0.0508872 0.964037
+vn -0.168845 0.265372 0.949247
+vn 0.286162 0.208247 0.935278
+vn -0.329188 0.102325 0.938704
+vn -0.000929673 0.00318577 -0.999995
+vn 0.976601 0.0304743 0.212892
+vn 0.975681 0.0851268 0.201991
+vn 0.594393 -0.00342816 -0.804167
+vn 0.888339 -0.00627229 -0.459145
+vn -0.786216 0.0488445 0.616018
+vn -0.976984 0.0152622 0.212768
+vn -0.366464 0.234435 -0.900413
+vn -0.401575 0.226884 -0.887278
+vn 2.34947e-05 -1 -5.69195e-05
+vn 3.61495e-05 -1 -1.824e-05
+vn -5.85523e-07 -1 1.49966e-06
+vn 3.03192e-06 -1 2.42667e-06
+vn -4.71086e-07 -1 2.77471e-06
+vn -1.48549e-06 -1 8.9384e-06
+vn 3.51975e-06 -1 -4.53679e-06
+vn 4.04839e-05 -1 -4.58034e-05
+vn -9.82561e-05 -1 -1.11942e-06
+vn 2.84184e-05 -1 9.31264e-06
+vn -2.01463e-05 -1 2.9116e-05
+vn -7.02999e-05 -1 4.29144e-05
+vn 4.18487e-06 -1 -1.60743e-05
+vn -0.00105549 -0.999999 4.71011e-05
+vn -0.927549 0.328182 0.178744
+vn -0.878846 0.477105 0.000755021
+vn -0.870057 0.492942 -0.00281789
+vn -0.823025 0.537695 0.183067
+vn -0.85243 0.473119 0.222535
+vn -0.873196 0.464722 0.146839
+vn -0.379932 0.00327956 -0.925008
+vn -0.434877 0.881895 0.182049
+vn -0.542201 0.49762 0.677047
+vn -0.250985 0.954448 0.161354
+vn -0.062547 0.982799 0.173763
+vn -0.950623 0.237106 0.200242
+vn -0.970154 0.215406 0.111366
+vn -0.973732 0.227636 0.0053393
+vn 0.0549176 0.269324 0.961482
+vn 0.106643 -0.0950194 0.989747
+vn 0.169683 0.0853083 0.981799
+vn 0.403024 0.0594556 0.913256
+vn 0.525421 0.130692 0.840745
+vn 0.309201 -0.164124 0.936727
+vn 0.68757 -0.186612 0.701729
+vn -0.058787 0.0339928 0.997692
+vn -0.0347986 0.0699661 0.996942
+vn -0.528972 0.148128 0.835612
+vn -0.511188 0.15351 0.845649
+vn -0.14308 0.216216 0.965804
+vn 0.104308 0.32179 0.941048
+vn 0.0273576 0.265676 0.963674
+vn -0.126123 0.385563 0.914021
+vn -0.384405 -0.150357 0.910838
+vn 0.136665 -0.00399225 -0.990609
+vn 0.13639 -0.0040438 -0.990647
+vn -0.145676 0.00171098 -0.989331
+vn -0.838539 0.069106 -0.540441
+vn -0.719662 0.00337278 -0.694316
+vn 0.895452 0.406326 0.181834
+vn 0.742708 0.649867 0.161426
+vn 0.960091 0.223039 0.168755
+vn 0.976886 0.124038 0.174094
+vn 0.416955 -0.00415406 -0.908917
+vn 0.292217 0.00689914 -0.956327
+vn -0.755259 0.167188 0.633745
+vn -0.971282 0.14821 0.186131
+vn -1.53238e-05 -1 2.11839e-06
+vn -9.43751e-05 -1 -4.17948e-05
+vn -6.76337e-05 -1 -3.86085e-05
+vn 0.00343091 -0.999994 -0.00056314
+vn -0.000102877 -1 3.39915e-05
+vn -0.598978 -0.00386878 -0.800756
+vn -0.928173 0.320251 0.189565
+vn -0.367104 0.903141 0.222646
+vn -0.194938 0.710847 0.675793
+vn -0.198998 0.690831 0.695092
+vn -0.34802 0.610139 0.711767
+vn -0.341961 0.607215 0.717184
+vn -0.643954 0.375783 0.666416
+vn -0.625549 0.380285 0.681228
+vn -0.38876 0.47454 0.789732
+vn -0.431779 0.454863 0.778889
+vn -0.544307 0.526906 0.652763
+vn -0.820962 0.534748 0.200163
+vn -0.0435197 0.985204 0.16577
+vn -0.977211 0.134589 0.164147
+vn -0.264308 0.631408 0.729016
+vn 0.1541 0.454601 0.877264
+vn -0.136379 0.78679 0.601965
+vn 0.136436 0.974993 0.175423
+vn 0.175233 0.971466 0.159838
+vn -0.0702394 0.974396 0.213587
+vn 0.640947 0.396988 0.656954
+vn 0.487217 0.042278 0.872257
+vn 0.206759 -0.250703 0.945727
+vn 0.573957 -0.17969 0.798927
+vn 0.582319 -0.190013 0.790442
+vn -0.575564 0.336043 0.745521
+vn -0.334494 0.265346 0.904271
+vn -0.704479 -0.0206901 0.709423
+vn -0.608945 0.206044 0.765984
+vn -0.0449612 0.192288 0.980308
+vn -0.0570372 0.646519 0.760763
+vn -0.0456084 0.612006 0.789537
+vn -0.0688257 0.487991 0.870131
+vn -0.126278 0.386235 0.913716
+vn -0.518988 -0.260184 0.814221
+vn -0.771213 -0.00475059 -0.63656
+vn -0.846044 0.00632099 -0.533076
+vn 0.603962 0.79701 0.00198059
+vn -0.609696 -0.151946 0.777935
+vn -0.582506 -0.000532993 -0.812826
+vn -0.546305 0.810879 0.209823
+vn -0.433541 0.873649 0.220861
+vn -0.430493 0.874883 0.221938
+vn -0.592933 0.774279 0.221183
+vn -0.674545 0.712683 0.192542
+vn -0.196288 0.558895 0.805672
+vn 0.276421 -0.0514573 0.959658
+vn 0.196341 -0.0131192 0.980448
+vn 0.265625 0.580477 0.769733
+vn 0.181753 0.563216 0.806073
+vn 0.13212 0.714636 0.686906
+vn 0.139644 0.966955 0.2133
+vn 0.497395 0.326283 0.803827
+vn 0.494051 0.32504 0.806389
+vn 0.465971 0.246662 0.849722
+vn 0.326294 0.232587 0.916207
+vn 0.638437 0.333373 0.69373
+vn 0.732082 -0.111401 0.672046
+vn 0.565801 -0.0587605 0.822445
+vn 0.515701 -0.0207842 0.856517
+vn -0.87513 0.431818 0.218357
+vn -0.646555 0.0460771 0.761474
+vn -0.362237 0.239517 0.900786
+vn -0.304864 0.440552 0.844377
+vn -0.0868798 0.547816 0.832075
+vn -0.384864 -0.131303 0.913586
+vn -0.346098 -0.200322 0.916563
+vn 0.503112 0.841219 0.198061
+vn 0.823456 0.53742 0.181934
+vn 0.854693 0.490881 0.168927
+vn -0.66898 -0.148703 0.728253
+vn -0.697792 -0.109036 0.707953
+vn -0.359042 -0.00132172 -0.933321
+vn -0.467735 0.599727 0.64927
+vn -0.673614 0.710425 0.203813
+vn -0.717482 0.660503 0.22126
+vn -0.00182421 0.739045 0.673654
+vn -0.149619 0.961356 0.231102
+vn 0.239458 0.728761 0.641534
+vn 0.279376 0.684365 0.673494
+vn 0.468902 0.856539 0.215576
+vn 0.829645 0.504676 0.238727
+vn 0.312865 0.559373 0.767605
+vn 0.803861 0.555776 0.211944
+vn 0.528926 0.482947 0.697853
+vn -0.656801 0.216914 0.722191
+vn -0.290729 0.415762 0.861753
+vn -0.584387 0.0366406 0.810648
+vn -0.542911 -0.044139 0.838629
+vn -0.447889 -0.0593559 0.892116
+vn -0.425426 0.0383972 0.904178
+vn 0.128926 0.437161 0.890095
+vn 0.926929 0.310385 0.210866
+vn 0.90493 0.374345 0.202403
+vn 0.0481549 0.759987 0.648152
+vn 0.0562881 0.968845 0.241186
+vn 0.933093 0.269674 0.237935
+vn 0.51793 0.469893 0.714807
+vn 0.328419 0.379525 0.864929
+vn 0.726008 0.652385 0.217498
+vn 0.719844 0.208843 0.661974
+vn 0.594619 0.286757 0.751132
+vn -0.718715 0.201884 0.665351
+vn -0.659221 0.175302 0.73123
+vn -0.494093 0.355034 0.793614
+vn 0.127052 0.610153 0.78203
+vn 0.617571 0.760526 0.200515
+vn 0.580874 0.790772 0.193041
+vn 0.401827 0.901464 0.160927
+vn 0.525761 0.508862 0.681641
+vn 0.390316 0.666012 0.635674
+vn 0.309209 0.933033 0.183955
+vn 0.303165 0.92496 0.229214
+vn 0.382883 0.437987 0.813368
+vn 0.379105 0.412169 0.82849
+vn 0.681299 0.704644 0.198262
+vn 0.674255 0.145379 0.724048
+vn 0.634115 0.168265 0.754709
+vn 0.432342 0.6082 0.665713
+vn 0.465852 0.593485 0.656321
+vn 0.295628 0.928431 0.224987
+
+# Mesh '<STL_BINARY>' with 300 faces
+g <STL_BINARY>
+usemtl DefaultMaterial
+f  1//1 2//1 3//1
+f  1//2 4//2 2//2
+f  5//3 6//3 1//3
+f  6//4 7//4 1//4
+f  5//5 8//5 6//5
+f  9//6 1//6 10//6
+f  11//7 12//7 13//7
+f  14//8 15//8 16//8
+f  17//9 18//9 19//9
+f  20//10 18//10 17//10
+f  21//11 22//11 23//11
+f  24//12 25//12 26//12
+f  25//13 24//13 27//13
+f  28//14 25//14 29//14
+f  28//15 26//15 25//15
+f  16//16 30//16 14//16
+f  8//17 31//17 6//17
+f  29//18 31//18 8//18
+f  29//19 25//19 31//19
+f  7//20 4//20 1//20
+f  5//21 1//21 9//21
+f  32//22 33//22 34//22
+f  35//23 12//23 36//23
+f  37//24 35//24 38//24
+f  39//25 35//25 40//25
+f  16//26 41//26 30//26
+f  42//27 41//27 16//27
+f  16//28 43//28 42//28
+f  44//29 42//29 43//29
+f  44//30 45//30 42//30
+f  46//31 40//31 35//31
+f  3//32 47//32 1//32
+f  48//33 49//33 50//33
+f  49//34 51//34 50//34
+f  49//35 19//35 51//35
+f  52//36 21//36 23//36
+f  53//37 54//37 55//37
+f  53//38 56//38 54//38
+f  52//39 23//39 56//39
+f  57//40 58//40 59//40
+f  18//41 20//41 60//41
+f  28//42 45//42 26//42
+f  7//43 6//43 61//43
+f  2//44 4//44 62//44
+f  4//45 7//45 63//45
+f  8//46 5//46 64//46
+f  9//47 65//47 66//47
+f  10//48 65//48 9//48
+f  66//49 5//49 9//49
+f  33//50 67//50 37//50
+f  67//51 68//51 37//51
+f  36//52 11//52 38//52
+f  32//53 69//53 60//53
+f  36//54 12//54 11//54
+f  38//55 35//55 36//55
+f  68//56 35//56 37//56
+f  70//57 39//57 40//57
+f  15//58 71//58 72//58
+f  41//59 42//59 45//59
+f  41//60 45//60 28//60
+f  73//61 43//61 74//61
+f  73//62 74//62 75//62
+f  76//63 43//63 15//63
+f  15//64 77//64 76//64
+f  43//65 16//65 15//65
+f  78//66 26//66 45//66
+f  78//67 24//67 26//67
+f  79//68 47//68 3//68
+f  1//69 47//69 10//69
+f  80//70 51//70 22//70
+f  80//71 50//71 51//71
+f  81//72 49//72 48//72
+f  82//73 83//73 80//73
+f  21//74 80//74 22//74
+f  56//75 23//75 54//75
+f  55//76 3//76 2//76
+f  2//77 62//77 55//77
+f  84//78 57//78 48//78
+f  57//79 81//79 48//79
+f  33//80 37//80 34//80
+f  85//81 57//81 59//81
+f  69//82 18//82 60//82
+f  86//83 41//83 87//83
+f  53//84 55//84 62//84
+f  31//85 61//85 6//85
+f  61//86 31//86 88//86
+f  31//87 25//87 88//87
+f  32//88 34//88 69//88
+f  35//89 39//89 89//89
+f  14//90 71//90 15//90
+f  44//91 78//91 45//91
+f  79//92 10//92 47//92
+f  90//93 91//93 84//93
+f  49//94 17//94 19//94
+f  92//95 48//95 50//95
+f  49//96 81//96 17//96
+f  93//97 94//97 95//97
+f  80//98 21//98 82//98
+f  96//99 97//99 53//99
+f  96//100 98//100 97//100
+f  99//101 100//101 101//101
+f  81//102 57//102 85//102
+f  102//103 103//103 59//103
+f  90//104 94//104 93//104
+f  85//105 59//105 99//105
+f  41//106 28//106 87//106
+f  62//107 96//107 53//107
+f  62//108 104//108 96//108
+f  5//109 66//109 64//109
+f  65//110 10//110 79//110
+f  105//111 33//111 106//111
+f  67//112 33//112 105//112
+f  30//113 70//113 14//113
+f  70//114 40//114 14//114
+f  79//115 107//115 86//115
+f  66//116 65//116 79//116
+f  79//117 19//117 18//117
+f  23//118 22//118 79//117
+f  79//117 22//118 51//119
+f  79//117 51//119 19//117
+f  79//117 38//120 107//120
+f  38//121 79//117 18//117
+f  18//117 69//121 38//121
+f  79//122 108//122 64//122
+f  79//123 55//123 54//123
+f  79//124 54//124 23//124
+f  79//125 86//125 87//125
+f  79//126 64//126 66//126
+f  87//127 108//127 79//127
+f  79//128 3//128 55//128
+f  109//129 110//129 46//129
+f  71//130 40//130 46//130
+f  40//131 71//131 14//131
+f  110//132 72//132 71//132
+f  111//133 110//133 112//133
+f  110//134 71//134 46//134
+f  107//135 70//135 30//135
+f  76//136 74//136 43//136
+f  111//137 113//137 114//137
+f  43//138 73//138 44//138
+f  115//139 44//139 73//139
+f  116//140 109//140 105//140
+f  68//141 109//141 46//141
+f  68//142 46//142 35//142
+f  102//143 91//143 117//143
+f  48//144 92//144 84//144
+f  94//145 90//145 84//145
+f  94//146 83//146 95//146
+f  95//147 98//147 118//147
+f  80//148 83//148 92//148
+f  97//149 52//149 56//149
+f  84//150 58//150 57//150
+f  84//151 91//151 58//151
+f  119//152 99//152 101//152
+f  120//153 119//153 101//153
+f  58//154 102//154 59//154
+f  117//155 90//155 93//155
+f  91//156 90//156 117//156
+f  117//157 103//157 102//157
+f  85//158 121//158 81//158
+f  28//159 108//159 87//159
+f  108//160 28//160 29//160
+f  41//161 86//161 30//161
+f  89//162 12//162 35//162
+f  39//163 122//163 89//163
+f  7//164 123//164 63//164
+f  88//165 124//165 61//165
+f  4//166 63//166 104//166
+f  104//167 62//167 4//167
+f  64//168 108//168 8//168
+f  108//169 29//169 8//169
+f  116//170 105//170 106//170
+f  105//171 109//171 67//171
+f  38//172 122//172 107//172
+f  38//173 13//173 122//173
+f  38//174 11//174 13//174
+f  38//175 34//175 37//175
+f  38//176 69//176 34//176
+f  122//177 39//177 107//177
+f  110//178 109//178 116//178
+f  75//179 74//179 125//179
+f  126//180 75//180 125//180
+f  127//181 126//181 125//181
+f  113//182 128//182 125//182
+f  113//183 125//183 129//183
+f  111//184 112//184 130//184
+f  131//185 111//185 130//185
+f  100//186 128//186 113//186
+f  113//187 131//187 100//187
+f  113//188 111//188 131//188
+f  111//189 72//189 110//189
+f  44//190 115//190 78//190
+f  68//191 67//191 109//191
+f  125//192 128//192 127//192
+f  132//193 133//193 93//193
+f  126//194 134//194 75//194
+f  135//195 78//195 115//195
+f  135//196 24//196 78//196
+f  134//197 115//197 73//197
+f  136//198 137//198 138//198
+f  95//199 83//199 98//199
+f  92//200 50//200 80//200
+f  21//201 52//201 97//201
+f  97//202 82//202 21//202
+f  101//203 131//203 130//203
+f  103//204 100//204 59//204
+f  106//205 33//205 139//205
+f  120//206 101//206 130//206
+f  58//207 91//207 102//207
+f  126//208 127//208 140//208
+f  140//209 127//209 133//209
+f  141//210 117//210 133//210
+f  117//211 141//211 103//211
+f  121//212 60//212 20//212
+f  89//213 122//213 13//213
+f  89//214 13//214 12//214
+f  27//215 88//215 25//215
+f  121//216 139//216 60//216
+f  39//217 70//217 107//217
+f  77//218 129//218 76//218
+f  74//219 76//219 129//219
+f  74//220 129//220 125//220
+f  114//221 129//221 77//221
+f  77//222 15//222 72//222
+f  127//223 128//223 141//223
+f  94//224 92//224 83//224
+f  94//225 84//225 92//225
+f  142//226 132//226 143//226
+f  142//227 133//227 132//227
+f  144//228 140//228 142//228
+f  135//229 115//229 144//229
+f  145//230 146//230 118//230
+f  118//231 138//231 145//231
+f  95//232 118//232 146//232
+f  93//233 95//233 146//233
+f  136//234 138//234 147//234
+f  53//235 97//235 56//235
+f  97//236 98//236 82//236
+f  82//237 98//237 83//237
+f  112//238 110//238 116//238
+f  106//239 139//239 120//239
+f  99//240 59//240 100//240
+f  100//241 141//241 128//241
+f  141//242 133//242 127//242
+f  20//243 81//243 121//243
+f  20//244 17//244 81//244
+f  148//245 149//245 27//245
+f  124//246 123//246 61//246
+f  7//247 61//247 123//247
+f  60//248 139//248 32//248
+f  139//249 33//249 32//249
+f  107//250 30//250 86//250
+f  129//251 114//251 113//251
+f  72//252 114//252 77//252
+f  72//253 111//253 114//253
+f  140//254 134//254 126//254
+f  134//255 73//255 75//255
+f  150//256 144//256 142//256
+f  150//257 142//257 143//257
+f  150//258 149//258 148//258
+f  136//259 123//259 137//259
+f  151//260 143//260 132//260
+f  124//261 137//261 123//261
+f  151//262 138//262 137//262
+f  106//263 112//263 116//263
+f  141//264 100//264 103//264
+f  120//265 139//265 119//265
+f  121//266 119//266 139//266
+f  119//267 121//267 85//267
+f  99//268 119//268 85//268
+f  117//269 93//269 133//269
+f  63//270 136//270 104//270
+f  123//271 136//271 63//271
+f  134//272 140//272 144//272
+f  115//273 134//273 144//273
+f  136//274 96//274 104//274
+f  145//275 138//275 151//275
+f  132//276 93//276 146//276
+f  152//277 137//277 124//277
+f  96//278 136//278 147//278
+f  147//279 138//279 118//279
+f  106//280 130//280 112//280
+f  130//281 106//281 120//281
+f  101//282 100//282 131//282
+f  142//283 140//283 133//283
+f  88//284 149//284 152//284
+f  88//285 27//285 149//285
+f  24//286 148//286 27//286
+f  152//287 151//287 137//287
+f  150//288 143//288 149//288
+f  148//289 24//289 135//289
+f  144//290 150//290 148//290
+f  132//291 145//291 151//291
+f  132//292 146//292 145//292
+f  152//293 124//293 88//293
+f  98//294 96//294 147//294
+f  98//295 147//295 118//295
+f  143//296 151//296 149//296
+f  151//297 152//297 149//297
+f  148//298 135//298 144//298
+
diff --git a/python/joltsim/assets/franka_panda/meshes/collision/link3.obj b/python/joltsim/assets/franka_panda/meshes/collision/link3.obj
new file mode 100644
index 0000000..fdb83d7
--- /dev/null
+++ b/python/joltsim/assets/franka_panda/meshes/collision/link3.obj
@@ -0,0 +1,767 @@
+# File produced by Open Asset Import Library (http://www.assimp.sf.net)
+# (assimp v3.1.187496374)
+
+mtllib link3.obj.mtl
+
+# 152 vertex positions
+v  0.046301 -0.030187 -0.120999
+v  0.0549176 -0.00783486 -0.120998
+v  0.129196 0.00077646 -0.0296128
+v  0.124788 0.0913032 -0.0198981
+v  0.11444 0.101004 -0.0191103
+v  0.128178 0.0930173 -0.00466271
+v  -0.0166753 0.0527578 -0.121001
+v  0.0780204 0.101031 -0.0368324
+v  0.00950641 0.0549678 -0.120998
+v  0.0986483 0.10107 -0.0330431
+v  0.133141 0.0661252 -0.0142478
+v  0.130133 0.0867177 -0.00825564
+v  0.135174 0.065815 -0.00126348
+v  0.112032 0.000600964 0.046705
+v  0.102467 0.000564429 0.0514689
+v  0.00508165 -0.0449144 -0.0383387
+v  -0.00606089 -0.0433475 -0.0347164
+v  0.0821892 0.000567656 0.0551564
+v  0.091923 0.000611165 0.0545111
+v  0.113908 0.0915453 -0.0344387
+v  0.0511922 0.000884556 0.0454642
+v  -0.0348435 -0.0139181 -0.0261534
+v  -0.0301869 -0.0231463 -0.026645
+v  -0.0284693 -0.0295749 -0.0301705
+v  -0.022609 -0.0338033 -0.0297221
+v  -0.0496153 0.0246669 -0.120993
+v  -0.0511328 0.0166096 -0.0899536
+v  -0.0480287 0.0259029 -0.101594
+v  -0.0397191 0.0379172 -0.106977
+v  -0.0370867 0.0410233 -0.121018
+v  0.137561 0.000591337 -0.00519874
+v  0.13498 0.000581954 -0.0173093
+v  0.0971327 0.0663088 0.0504643
+v  0.106453 0.0656105 0.0468808
+v  0.104194 0.0864487 0.043301
+v  0.115961 0.0665443 0.0405958
+v  0.0351182 0.04301 -0.120998
+v  0.0747424 0.109198 -0.013768
+v  0.0822207 0.107566 -0.020426
+v  0.0498812 0.0237866 -0.121
+v  0.00193477 -0.0545336 -0.101876
+v  -0.00713005 -0.0546677 -0.120995
+v  0.00573527 -0.0549172 -0.120998
+v  0.130017 0.0653507 -0.0227708
+v  0.120542 0.000546333 0.040058
+v  0.127308 0.000507279 0.0322474
+v  0.132378 0.00060846 0.0238331
+v  0.125852 0.0659154 0.0300172
+v  0.133242 0.0661993 0.014384
+v  0.136889 0.000544185 0.0102117
+v  0.114547 0.0938091 0.0321403
+v  0.122662 0.0937473 0.0214215
+v  0.106871 0.101004 0.0279086
+v  0.124558 0.0658138 -0.0315813
+v  0.0544008 0.00896836 -0.121
+v  0.121106 0.0849743 -0.0298338
+v  0.0111526 -0.0509587 -0.0756272
+v  0.0412783 0.089486 0.0228934
+v  -0.0397562 0.0209145 -0.0371295
+v  -0.0386009 0.012569 -0.0295647
+v  0.0471173 0.10087 0.0104199
+v  -0.0368179 0.0272153 -0.0403916
+v  0.0902313 0.0922979 0.0457067
+v  0.104702 0.0934888 0.0399991
+v  0.116054 0.0861657 0.0347882
+v  0.130388 0.0868524 0.00529165
+v  0.0925838 0.108213 -0.015935
+v  0.032959 -0.0443749 -0.120999
+v  0.0188416 -0.0517891 -0.121005
+v  -0.00830475 -0.053734 -0.0988514
+v  -0.0188009 -0.0515509 -0.107901
+v  -0.0256919 -0.0489995 -0.120998
+v  -0.00388374 -0.0496752 -0.0600692
+v  0.00727984 -0.0477786 -0.0522291
+v  -0.00414224 -0.0527519 -0.0821236
+v  0.00460455 -0.0522447 -0.0788562
+v  0.052254 0.0900893 0.036272
+v  0.0531341 0.100909 0.0224573
+v  0.0637555 0.106924 -0.0125485
+v  0.0454456 0.100871 -0.00246525
+v  -0.0484019 0.0114506 -0.0598289
+v  -0.0515318 0.000953113 -0.0708783
+v  -0.0461536 0.00280875 -0.0416407
+v  0.119397 0.100939 0.000437513
+v  0.0990713 0.108666 -0.00573552
+v  0.101588 0.107713 0.00665414
+v  0.116384 0.100933 0.0142785
+v  0.124245 0.0866282 0.024384
+v  0.126814 0.0927576 0.0127863
+v  0.0829492 0.111203 -0.00159605
+v  0.0866565 0.109898 -0.0119636
+v  0.0911955 0.109398 0.0126026
+v  0.0927552 0.110336 0.000886934
+v  0.0761002 0.110146 0.00945723
+v  0.0758486 0.0923713 0.0455534
+v  0.0700872 0.101035 0.0350396
+v  0.0854362 0.0659795 0.0526127
+v  0.0777768 0.0858052 0.0483968
+v  0.0714852 0.00056804 0.0541915
+v  -0.0158556 -0.0383801 -0.0309711
+v  0.0592789 0.000605683 0.0501099
+v  -0.0520083 -0.0167704 -0.102348
+v  -0.0516073 -0.0193948 -0.121
+v  -0.0467535 -0.0295402 -0.120958
+v  -0.0131622 -0.0506731 -0.0776653
+v  -0.0444125 -0.00870769 -0.0385018
+v  -0.0477326 -0.00744948 -0.0519108
+v  -0.0454068 -0.0182906 -0.0554967
+v  -0.0405674 -0.0190017 -0.0368285
+v  -0.00406568 -0.0457879 -0.0410492
+v  -0.0289264 -0.045977 -0.0980788
+v  -0.0211533 -0.0487489 -0.0844592
+v  -0.0275328 -0.0440257 -0.0742818
+v  -0.0155338 -0.0470138 -0.0585453
+v  0.0636723 0.0905693 0.0431581
+v  0.0638159 0.108261 0.000703591
+v  -0.0449756 0.0250288 -0.0705705
+v  -0.0403664 0.0350953 -0.0866694
+v  0.0694307 0.065546 0.0510132
+v  0.0511026 0.067234 0.0420125
+v  -0.0378626 0.0027259 -0.0265011
+v  -0.0527756 0.0082402 -0.0874129
+v  -0.0546154 0.00891474 -0.120971
+v  -0.0544221 0.00201045 -0.099662
+v  0.090021 0.100948 0.0361328
+v  0.0138294 -0.0527659 -0.101191
+v  -0.0451381 -0.0295895 -0.0923903
+v  -0.0480663 -0.0215763 -0.0803416
+v  -0.0378698 -0.0403423 -0.120938
+v  -0.0367766 -0.038714 -0.0867505
+v  -0.0546458 -0.00760578 -0.120996
+v  -0.0540518 -0.00520843 -0.0978562
+v  -0.0413705 -0.0267523 -0.0569502
+v  -0.0432959 0.0127464 -0.0380932
+v  -0.0432738 0.00142168 -0.0336173
+v  -0.0195257 -0.0423117 -0.0436162
+v  -0.0131537 -0.043029 -0.0376573
+v  -0.0459187 0.0182666 -0.058169
+v  -0.0377853 0.0332669 -0.0634652
+v  -0.0393173 -0.00421665 -0.0281163
+v  -0.0252429 -0.0370233 -0.0369862
+v  0.0725801 0.110435 5.75046e-05
+v  0.0853425 0.108684 0.017137
+v  0.0763018 0.108275 0.0175586
+v  0.0593476 0.0661948 0.0471891
+v  -0.05097 -0.0116425 -0.0766108
+v  -0.038922 -0.0333926 -0.0698881
+v  -0.0294214 -0.0396236 -0.0574832
+v  -0.0337176 -0.0309051 -0.0397628
+v  0.0666353 0.10791 0.0113815
+v  -0.0360201 -0.0229382 -0.0326487
+v  -0.0396291 -0.0112274 -0.0303964
+
+# 0 UV coordinates
+
+# 300 vertex normals
+vn 0.755605 -0.29125 -0.586715
+vn 0.656821 0.719056 -0.227034
+vn -0.0758833 0.899412 -0.430465
+vn 0.0971358 0.837647 -0.537506
+vn 0.971592 0.184928 -0.147686
+vn 0.156122 -0.939062 0.306248
+vn 0.0124793 -0.903183 0.429075
+vn 0.0316437 -0.908811 0.416007
+vn 0.597628 0.672883 -0.435969
+vn -0.570419 -0.327953 0.75304
+vn -0.476985 -0.517166 0.710651
+vn -0.452596 -0.553117 0.699442
+vn -0.925875 0.37425 0.0518834
+vn -0.793799 0.608011 -0.0143223
+vn 0.977343 0.0371424 -0.208376
+vn 0.364655 0.195923 0.910297
+vn 0.547825 0.0447506 0.835396
+vn 0.879101 0.410748 -0.2418
+vn 0.315525 0.675802 -0.666135
+vn -0.103627 0.932843 -0.345058
+vn 0.543285 0.41729 -0.728499
+vn -0.0193847 -0.999681 0.0162004
+vn 0.908735 0.222211 -0.353302
+vn 0.100051 -0.927172 0.361029
+vn 0.196358 -0.945659 0.259178
+vn 0.855754 0.0366366 0.516085
+vn 0.991486 0.0473777 0.121288
+vn 0.510889 0.76994 0.382341
+vn 0.774937 0.036168 -0.631003
+vn 0.774681 0.0237721 -0.631905
+vn 0.85868 0.224041 -0.460949
+vn 0.729449 0.421435 -0.538792
+vn 0.276256 -0.948494 0.155056
+vn -0.738561 0.393793 0.547224
+vn -0.720077 0.646233 0.252728
+vn 0.26184 0.240626 0.934633
+vn 0.402295 0.743439 0.534281
+vn 0.557642 0.319139 0.766281
+vn 0.57305 0.366813 0.732845
+vn 0.973468 0.227892 -0.0206
+vn 0.975712 0.185859 0.115938
+vn 0.261137 0.920197 -0.291624
+vn 0.669562 -0.629634 -0.394016
+vn 0.463639 -0.882757 -0.0760219
+vn 0.487017 -0.86728 -0.103149
+vn 0.936806 0.0424927 -0.34726
+vn 0.915643 0.229764 -0.329858
+vn 0.445442 0.0358049 0.894595
+vn 0.731034 0.0451957 0.680843
+vn 0.233512 -0.950062 0.207013
+vn 0.673814 0.251075 -0.694936
+vn 0.695875 0.212218 -0.686092
+vn 0.710236 0.189787 -0.677898
+vn 0.430822 0.761223 -0.484697
+vn -0.0664893 -0.997044 0.0385153
+vn -0.291894 -0.955894 -0.032635
+vn 0.0658414 -0.987228 0.145074
+vn 0.312772 -0.943663 0.108044
+vn 0.00584728 -0.990401 0.138098
+vn -0.729091 0.360313 0.581894
+vn -0.650474 0.687457 0.322935
+vn -0.389733 0.906279 -0.163606
+vn -0.49631 0.86343 -0.0903602
+vn -0.978785 0.109641 0.173088
+vn 0.36136 0.043554 0.931409
+vn 0.61172 0.776228 -0.152542
+vn 0.355409 0.934711 -0.000297491
+vn 0.505882 0.78885 0.348997
+vn 0.722391 0.193125 0.663969
+vn 0.729036 0.347887 0.589475
+vn 0.951401 0.307238 -0.0209737
+vn 0.893006 0.443514 0.0763905
+vn 0.688893 0.72198 0.0645832
+vn 0.93599 0.241914 0.255735
+vn -0.0372388 0.989744 -0.137914
+vn 0.0688418 0.92062 -0.384344
+vn 0.095551 0.930167 -0.354483
+vn 0.340499 0.645652 -0.683516
+vn 0.837924 0.197375 -0.508848
+vn 0.850234 0.0447615 -0.524498
+vn 0.219382 -0.94809 0.23021
+vn 0.987113 0.0453862 -0.15345
+vn 0.0655441 0.993935 0.088302
+vn 0.21837 0.970012 0.106735
+vn 0.273566 0.961677 0.0184036
+vn 0.0260446 0.993459 0.111183
+vn -0.00285285 0.770965 0.636872
+vn 0.170168 0.220984 0.960317
+vn -0.00777008 0.395442 0.918458
+vn -0.0425883 -0.880527 0.472078
+vn -0.191748 -0.803264 0.563915
+vn -0.19091 -0.803742 0.563517
+vn -0.901377 -0.431063 0.0412731
+vn -0.266737 -0.960638 0.077632
+vn -0.940168 -0.270299 0.207418
+vn -0.923721 -0.308024 0.227728
+vn -0.227435 -0.973362 0.0289783
+vn -0.0159845 -0.934676 0.355142
+vn 0.0256441 -0.979376 0.200412
+vn 0.0321195 -0.977874 0.206717
+vn 0.103158 -0.97817 0.180393
+vn -0.484507 -0.869094 0.0996396
+vn -0.199867 -0.966637 0.160208
+vn -0.604597 0.645338 0.466907
+vn -0.389391 0.701599 0.59677
+vn -0.410574 0.73038 0.54587
+vn -0.237034 0.681993 0.691881
+vn -0.380105 0.923626 0.0493417
+vn -0.225004 0.928095 -0.296669
+vn -0.159846 0.923156 -0.349618
+vn -0.81576 0.577616 0.0299207
+vn -0.83662 0.539033 0.0975193
+vn -0.102539 0.168845 0.980294
+vn -0.100555 0.0454355 0.993894
+vn -0.0896979 0.0431475 0.995034
+vn -0.627541 0.0396046 0.777576
+vn -0.987242 0.148635 0.0571127
+vn -0.976184 0.209125 0.0577224
+vn 0.311023 0.38507 0.868899
+vn 0.198203 0.729433 0.654709
+vn 0.52672 0.199082 0.826397
+vn 0.571041 0.230517 0.787892
+vn 0.621506 0.754071 0.212383
+vn 0.623186 0.770163 0.135974
+vn 0.379448 0.921484 0.082979
+vn 0.860201 0.346861 0.37382
+vn 0.734037 0.393552 0.55345
+vn -0.0178407 0.966274 -0.256896
+vn 0.1441 -0.988376 0.0484652
+vn 0.626754 -0.716641 -0.305949
+vn 0.904694 0.033499 -0.424742
+vn 0.361994 -0.931061 0.0456714
+vn 0.179201 0.0463223 0.982721
+vn 0.277165 0.0371607 0.960103
+vn 0.615279 0.0362916 0.787474
+vn 0.755391 0.0391094 0.654106
+vn 0.902631 0.0497054 0.427535
+vn 0.998472 0.0339109 0.043638
+vn 0.280071 0.933251 0.224951
+vn 0.31357 0.925123 0.21406
+vn -0.684748 0.209793 0.697931
+vn -0.900233 -0.430173 0.0673164
+vn -0.579127 -0.814831 0.0257249
+vn -0.175665 -0.979235 0.101199
+vn -0.43901 -0.896717 0.0562968
+vn -0.593905 -0.798266 0.100238
+vn -0.771694 -0.63457 0.0425427
+vn -0.999952 0.00182509 0.00966131
+vn -0.968253 -0.249563 0.0142978
+vn -0.994748 -0.0262751 0.0989231
+vn -0.86847 -0.449997 0.207997
+vn -0.858971 0.18675 0.476753
+vn -0.831433 0.305556 0.464063
+vn -0.43428 -0.885924 0.16291
+vn -0.421 -0.894373 0.15118
+vn -0.302637 -0.929282 0.211766
+vn -0.194179 -0.961461 0.194648
+vn -0.21287 -0.955021 0.206448
+vn -0.157033 -0.977868 0.13826
+vn -0.357941 0.929189 -0.0921217
+vn -0.979499 0.146518 0.138254
+vn -0.965424 0.227908 0.12655
+vn -0.93498 0.291376 0.202268
+vn -0.859946 0.472739 0.192382
+vn -0.904463 0.366138 0.218838
+vn -0.745379 0.545784 0.382792
+vn -0.919801 0.369653 0.131619
+vn -0.940918 0.309133 0.138239
+vn -0.952637 0.30243 0.0319315
+vn -0.685479 0.715906 0.132656
+vn -0.809391 0.584647 0.0554433
+vn -0.899049 0.426162 0.100483
+vn -0.801263 0.582871 0.135053
+vn -0.812625 0.554457 0.179493
+vn -0.798111 0.0271841 0.601897
+vn -0.800706 0.12246 0.586408
+vn -0.676367 0.172172 0.71616
+vn -0.169519 -0.936355 0.307414
+vn -0.405108 -0.852406 0.330593
+vn 0.0846594 0.238439 0.967461
+vn 0.912961 0.240773 0.329438
+vn 0.150111 0.983105 -0.104743
+vn 0.109259 0.990321 -0.0856007
+vn -0.213968 0.969419 -0.120186
+vn 0.173592 0.972766 -0.153594
+vn 0.277036 0.935861 -0.217751
+vn 0.378314 0.921007 -0.0928686
+vn 0.232143 -0.972622 0.0107747
+vn 0.391938 -0.919881 0.0142741
+vn 0.948825 0.0327552 0.314098
+vn 0.161761 0.927234 0.337744
+vn 0.156134 0.924706 0.347191
+vn 0.262345 0.797744 0.542937
+vn -0.0168424 0.924567 0.380647
+vn -0.0335358 0.741207 0.670438
+vn -0.0243553 0.92665 0.375135
+vn -0.334696 0.211256 0.918341
+vn -0.269018 0.231564 0.934884
+vn -0.351934 0.0420098 0.935081
+vn -0.228949 0.329427 0.916002
+vn -0.413335 -0.601802 0.683366
+vn -0.895926 -0.441392 0.0499009
+vn -0.432859 -0.899184 0.0640383
+vn -0.339696 -0.930654 0.135978
+vn -0.632442 -0.772506 0.0570166
+vn -0.988782 -0.0961308 0.11432
+vn -0.980604 -0.190778 0.0449353
+vn -0.992859 0.0619128 0.101973
+vn -0.818837 -0.558696 0.131777
+vn -0.851157 -0.508257 0.131175
+vn -0.950813 -0.259783 0.168724
+vn -0.881386 -0.446785 0.15343
+vn -0.0563581 -0.995776 0.0724821
+vn 0.021684 -0.995103 0.096433
+vn -0.475957 -0.86239 0.172477
+vn -0.633981 0.77161 0.0518335
+vn -0.657524 0.748586 0.085328
+vn -0.847134 0.495041 0.193126
+vn 0.065954 0.0355046 0.997191
+vn -0.239675 -0.839829 0.487075
+vn -0.424632 -0.760583 0.491123
+vn -0.385842 -0.82322 0.416456
+vn -0.617472 -0.754725 0.221626
+vn 0.887396 0.183832 0.422769
+vn -0.0897502 0.99066 -0.102657
+vn 0.0701662 0.951668 -0.299006
+vn -0.34204 0.93186 0.121021
+vn -0.341756 0.924674 0.16787
+vn -0.0650266 0.996365 0.0550291
+vn -0.0334513 0.973643 0.22561
+vn -0.233156 0.967937 0.0934625
+vn -0.207773 0.972225 0.107745
+vn -0.496739 0.0391305 0.867018
+vn -0.527294 0.0434334 0.848572
+vn -0.509316 0.233686 0.828244
+vn -0.497226 0.226721 0.837475
+vn -0.316815 0.0363428 0.947791
+vn -0.299821 -0.950334 0.0835028
+vn -0.668209 -0.729656 0.145252
+vn -0.621964 -0.771785 0.13232
+vn -0.982644 -0.0317279 0.18277
+vn -0.934161 -0.326853 0.143219
+vn -0.774959 -0.530592 0.34338
+vn -0.621034 -0.129994 0.772929
+vn -0.860911 -0.122315 0.493834
+vn -0.871071 -0.130413 0.473527
+vn -0.942765 -0.0527834 0.329252
+vn -0.924231 0.138785 0.355718
+vn -0.71287 0.670441 0.20573
+vn -0.656421 0.749785 0.0832662
+vn -0.628388 -0.0489681 0.776358
+vn -0.668632 -0.593394 0.448123
+vn -0.631414 -0.495718 0.596305
+vn -0.691027 -0.700761 0.177242
+vn 0.260873 -0.949876 0.172278
+vn -0.246265 0.964418 -0.0961829
+vn 0.0129747 0.985028 0.171905
+vn -0.752925 -0.655778 0.0553095
+vn -0.764361 -0.636413 0.103593
+vn -0.975804 -0.203518 0.0799156
+vn -0.998591 -0.0436733 0.0301563
+vn -0.944154 -0.31377 0.100606
+vn -0.969115 -0.0832359 0.232138
+vn -0.982785 -0.111038 0.147664
+vn -0.816025 -0.527714 0.23584
+vn -0.708886 -0.18943 0.679409
+vn -0.778972 -0.341238 0.526078
+vn -0.671854 -0.373108 0.639846
+vn -0.956587 0.199092 0.212845
+vn 0.317957 -0.942823 0.0999454
+vn 0.141915 -0.986507 0.0816334
+vn -0.520526 -0.827345 0.211076
+vn -0.231354 0.924665 0.302441
+vn -0.228143 0.925533 0.302224
+vn -0.532463 -0.685293 0.496847
+vn -0.752665 -0.632672 0.182268
+vn 0.151273 -0.984791 0.0854585
+vn -0.616907 -0.659817 0.429032
+vn -0.865565 -0.253073 0.432147
+vn -0.723623 -0.338666 0.601395
+vn -0.180329 0.957405 0.225514
+vn 0.760732 0.224639 0.608953
+vn -0.342905 -0.682197 0.645774
+vn 5.79237e-05 2.76056e-05 -1
+vn -3.81102e-06 -3.2864e-05 -1
+vn -3.4974e-05 -8.3553e-05 -1
+vn 7.16203e-05 0.000138931 -1
+vn 1.58313e-05 -6.20828e-06 -1
+vn -0.000495227 -0.000126386 -1
+vn 7.36886e-05 0.000153226 -1
+vn 0.00124776 -0.00174906 -0.999998
+vn 0.00110945 -0.000927281 -0.999999
+vn 0.000195874 -3.95433e-05 -1
+vn 0.00430625 -0.00209649 -0.999989
+vn 0.0030331 -0.00384581 -0.999988
+vn -0.000280376 -8.16428e-05 -1
+vn 0.000322017 0.0001511 -1
+vn -0.000512111 0.000237019 -1
+vn -0.00247326 0.00147071 -0.999996
+vn -0.00469458 0.000393563 -0.999989
+
+# Mesh '<STL_BINARY>' with 300 faces
+g <STL_BINARY>
+usemtl DefaultMaterial
+f  1//1 2//1 3//1
+f  4//2 5//2 6//2
+f  7//3 8//3 9//3
+f  9//4 8//4 10//4
+f  11//5 12//5 13//5
+f  14//6 15//6 16//6
+f  17//7 16//7 18//7
+f  16//8 19//8 18//8
+f  20//9 5//9 4//9
+f  21//10 22//10 23//10
+f  23//11 24//11 21//11
+f  25//12 21//12 24//12
+f  26//13 27//13 28//13
+f  26//14 29//14 30//14
+f  11//15 31//15 32//15
+f  33//16 34//16 35//16
+f  36//17 34//17 14//17
+f  12//18 4//18 6//18
+f  37//19 9//19 20//19
+f  38//20 39//20 8//20
+f  37//21 20//21 40//21
+f  41//22 42//22 43//22
+f  11//23 44//23 4//23
+f  19//24 16//24 15//24
+f  14//25 16//25 45//25
+f  46//26 47//26 48//26
+f  13//27 49//27 50//27
+f  51//28 52//28 53//28
+f  54//29 3//29 55//29
+f  55//30 3//30 2//30
+f  44//31 56//31 4//31
+f  56//32 20//32 4//32
+f  47//33 46//33 57//33
+f  58//34 59//34 60//34
+f  58//35 61//35 62//35
+f  35//36 63//36 33//36
+f  51//37 53//37 64//37
+f  64//38 35//38 65//38
+f  64//39 65//39 51//39
+f  66//40 13//40 12//40
+f  66//41 49//41 13//41
+f  10//42 67//42 5//42
+f  1//43 3//43 68//43
+f  31//44 69//44 68//44
+f  31//45 68//45 32//45
+f  11//46 32//46 44//46
+f  12//47 11//47 4//47
+f  14//48 34//48 15//48
+f  45//49 48//49 36//49
+f  16//50 46//50 45//50
+f  40//51 20//51 56//51
+f  56//52 55//52 40//52
+f  54//53 55//53 56//53
+f  10//54 5//54 20//54
+f  41//55 70//55 42//55
+f  71//56 72//56 42//56
+f  73//57 57//57 74//57
+f  50//58 47//58 57//58
+f  75//59 76//59 73//59
+f  77//60 58//60 60//60
+f  61//61 58//61 78//61
+f  79//62 7//62 80//62
+f  7//63 30//63 80//63
+f  81//64 82//64 83//64
+f  33//65 15//65 34//65
+f  84//66 6//66 5//66
+f  85//67 86//67 84//67
+f  53//68 52//68 87//68
+f  48//69 65//69 36//69
+f  65//70 88//70 51//70
+f  12//71 6//71 66//71
+f  89//72 66//72 6//72
+f  6//73 84//73 89//73
+f  89//74 49//74 66//74
+f  38//75 90//75 91//75
+f  8//76 39//76 10//76
+f  39//77 67//77 10//77
+f  20//78 9//78 10//78
+f  54//79 56//79 44//79
+f  3//80 54//80 44//80
+f  74//81 46//81 16//81
+f  13//82 31//82 11//82
+f  90//83 92//83 93//83
+f  93//84 92//84 86//84
+f  86//85 85//85 93//85
+f  90//86 94//86 92//86
+f  95//87 63//87 96//87
+f  63//88 97//88 33//88
+f  63//89 95//89 98//89
+f  99//90 17//90 18//90
+f  100//91 17//91 101//91
+f  101//92 17//92 99//92
+f  102//93 103//93 104//93
+f  70//94 105//94 71//94
+f  106//95 107//95 108//95
+f  108//96 109//96 106//96
+f  70//97 71//97 42//97
+f  110//98 16//98 17//98
+f  74//99 110//99 73//99
+f  16//100 110//100 74//100
+f  76//101 57//101 73//101
+f  111//102 112//102 113//102
+f  105//103 73//103 114//103
+f  77//104 78//104 58//104
+f  96//105 77//105 115//105
+f  96//106 78//106 77//106
+f  95//107 96//107 115//107
+f  116//108 80//108 61//108
+f  7//109 79//109 38//109
+f  8//110 7//110 38//110
+f  28//111 29//111 26//111
+f  28//112 117//112 118//112
+f  97//113 98//113 119//113
+f  97//114 119//114 99//114
+f  97//115 99//115 18//115
+f  120//116 121//116 21//116
+f  122//117 123//117 124//117
+f  123//118 122//118 27//118
+f  63//119 35//119 64//119
+f  64//120 125//120 63//120
+f  36//121 35//121 34//121
+f  36//122 65//122 35//122
+f  52//123 89//123 87//123
+f  89//124 84//124 87//124
+f  84//125 86//125 87//125
+f  88//126 89//126 52//126
+f  51//127 88//127 52//127
+f  91//128 39//128 38//128
+f  43//129 126//129 41//129
+f  3//130 32//130 68//130
+f  44//131 32//131 3//131
+f  50//132 126//132 69//132
+f  33//133 97//133 19//133
+f  19//134 15//134 33//134
+f  45//135 36//135 14//135
+f  45//136 46//136 48//136
+f  49//137 48//137 47//137
+f  50//138 31//138 13//138
+f  86//139 92//139 53//139
+f  53//140 87//140 86//140
+f  60//141 120//141 77//141
+f  127//142 128//142 102//142
+f  129//143 72//143 111//143
+f  105//144 70//144 75//144
+f  111//145 72//145 71//145
+f  130//146 111//146 113//146
+f  129//147 127//147 104//147
+f  131//148 124//148 123//148
+f  131//149 103//149 102//149
+f  132//150 82//150 124//150
+f  133//151 109//151 108//151
+f  134//152 135//152 60//152
+f  134//153 60//153 59//153
+f  113//154 114//154 136//154
+f  113//155 112//155 114//155
+f  136//156 114//156 137//156
+f  114//157 73//157 110//157
+f  137//158 114//158 110//158
+f  105//159 75//159 73//159
+f  80//160 116//160 79//160
+f  81//161 122//161 82//161
+f  81//162 27//162 122//162
+f  134//163 138//163 81//163
+f  59//164 117//164 138//164
+f  59//165 138//165 134//165
+f  58//166 62//166 59//166
+f  117//167 27//167 138//167
+f  27//168 81//168 138//168
+f  26//169 123//169 27//169
+f  61//170 118//170 139//170
+f  29//171 28//171 118//171
+f  27//172 117//172 28//172
+f  117//173 139//173 118//173
+f  139//174 117//174 62//174
+f  140//175 121//175 135//175
+f  60//176 135//176 121//176
+f  121//177 120//177 60//177
+f  110//178 17//178 137//178
+f  136//179 137//179 141//179
+f  63//180 98//180 97//180
+f  89//181 88//181 49//181
+f  93//182 85//182 91//182
+f  93//183 91//183 90//183
+f  79//184 142//184 38//184
+f  91//185 85//185 67//185
+f  5//186 67//186 85//186
+f  85//187 84//187 5//187
+f  126//188 43//188 69//188
+f  69//189 31//189 50//189
+f  49//190 47//190 50//190
+f  53//191 143//191 125//191
+f  53//192 92//192 143//192
+f  53//193 125//193 64//193
+f  125//194 143//194 96//194
+f  96//195 63//195 125//195
+f  96//196 143//196 144//196
+f  115//197 145//197 119//197
+f  115//198 119//198 98//198
+f  145//199 101//199 119//199
+f  95//200 115//200 98//200
+f  101//201 21//201 25//201
+f  104//202 127//202 102//202
+f  112//203 111//203 71//203
+f  112//204 105//204 114//204
+f  130//205 129//205 111//205
+f  132//206 146//206 82//206
+f  102//207 132//207 131//207
+f  122//208 124//208 82//208
+f  127//209 147//209 133//209
+f  127//210 133//210 128//210
+f  108//211 107//211 146//211
+f  133//212 108//212 128//212
+f  75//213 70//213 41//213
+f  41//214 76//214 75//214
+f  113//215 136//215 148//215
+f  30//216 29//216 80//216
+f  118//217 61//217 80//217
+f  117//218 59//218 62//218
+f  97//219 18//219 19//219
+f  137//220 17//220 100//220
+f  141//221 100//221 25//221
+f  137//222 100//222 141//222
+f  149//223 148//223 141//223
+f  88//224 48//224 49//224
+f  142//225 90//225 38//225
+f  91//226 67//226 39//226
+f  150//227 116//227 61//227
+f  150//228 61//228 78//228
+f  94//229 90//229 142//229
+f  143//230 94//230 144//230
+f  116//231 150//231 142//231
+f  142//232 150//232 94//232
+f  145//233 21//233 101//233
+f  21//234 145//234 120//234
+f  115//235 77//235 120//235
+f  120//236 145//236 115//236
+f  99//237 119//237 101//237
+f  71//238 105//238 112//238
+f  148//239 147//239 130//239
+f  148//240 130//240 113//240
+f  83//241 82//241 107//241
+f  108//242 146//242 128//242
+f  149//243 151//243 109//243
+f  22//244 21//244 140//244
+f  135//245 152//245 140//245
+f  135//246 106//246 152//246
+f  135//247 83//247 106//247
+f  83//248 135//248 134//248
+f  62//249 61//249 139//249
+f  80//250 29//250 118//250
+f  121//251 140//251 21//251
+f  151//252 149//252 24//252
+f  151//253 24//253 23//253
+f  147//254 148//254 149//254
+f  46//255 74//255 57//255
+f  79//256 116//256 142//256
+f  92//257 94//257 143//257
+f  130//258 127//258 129//258
+f  130//259 147//259 127//259
+f  132//260 102//260 146//260
+f  124//261 131//261 132//261
+f  146//262 102//262 128//262
+f  106//263 83//263 107//263
+f  146//264 107//264 82//264
+f  149//265 109//265 133//265
+f  140//266 152//266 22//266
+f  152//267 109//267 151//267
+f  22//268 151//268 23//268
+f  134//269 81//269 83//269
+f  57//270 126//270 50//270
+f  126//271 76//271 41//271
+f  141//272 148//272 136//272
+f  96//273 150//273 78//273
+f  150//274 96//274 144//274
+f  141//275 25//275 24//275
+f  133//276 147//276 149//276
+f  126//277 57//277 76//277
+f  149//278 141//278 24//278
+f  152//279 106//279 109//279
+f  151//280 22//280 152//280
+f  144//281 94//281 150//281
+f  65//282 48//282 88//282
+f  25//283 100//283 101//283
+f  7//284 2//284 1//284
+f  7//285 40//285 55//285
+f  7//286 55//286 2//286
+f  7//287 37//287 40//287
+f  7//288 1//288 68//288
+f  7//289 69//289 43//289
+f  7//290 9//290 37//290
+f  7//291 123//291 26//291
+f  129//292 104//292 7//292
+f  42//293 72//293 7//293
+f  104//294 103//294 7//294
+f  7//295 26//295 30//295
+f  7//296 43//296 42//296
+f  7//297 68//297 69//297
+f  103//298 131//298 7//298
+f  131//299 123//299 7//299
+f  72//300 129//300 7//300
+
diff --git a/python/joltsim/assets/franka_panda/meshes/collision/link4.obj b/python/joltsim/assets/franka_panda/meshes/collision/link4.obj
new file mode 100644
index 0000000..e8ab05f
--- /dev/null
+++ b/python/joltsim/assets/franka_panda/meshes/collision/link4.obj
@@ -0,0 +1,2115 @@
+# File produced by Open Asset Import Library (http://www.assimp.sf.net)
+# (assimp v3.0.1262)
+
+mtllib link4.stl.obj.mtl
+
+# 900 vertex positions
+v  0.0225689 -0.0395566 0.093692
+v  0.0349857 -0.0291754 0.0937601
+v  0.0278036 -0.0243115 0.100943
+v  0.0278036 -0.0243115 0.100943
+v  0.0349857 -0.0291754 0.0937601
+v  0.0433617 -0.0139189 0.0938607
+v  -0.0277001 0.124 0.00612191
+v  -0.0723802 0.123999 0.0545288
+v  -0.0513802 0.123999 0.0457533
+v  0.0452131 0.031664 0.00111872
+v  -0.0370906 0.123998 -0.0318319
+v  -0.0281717 0.124 -0.0105193
+v  -0.0861436 0.123968 -0.0552066
+v  -0.0277001 0.124 0.00612191
+v  -0.0742379 0.123996 -0.0545801
+v  -0.0513802 0.123999 0.0457533
+v  -0.0723802 0.123999 0.0545288
+v  0.0218268 0.0299403 0.100929
+v  -0.0277001 0.124 0.00612191
+v  0.0452131 0.031664 0.00111872
+v  -0.0281717 0.124 -0.0105193
+v  -0.0548461 0.124009 -0.0479598
+v  -0.0281717 0.124 -0.0105193
+v  -0.0370906 0.123998 -0.0318319
+v  0.0379847 -0.0364881 0.0652637
+v  0.0290268 -0.0392658 0.0847768
+v  0.0264266 -0.0457158 0.0657169
+v  0.0379847 -0.0364881 0.0652637
+v  0.0264266 -0.0457158 0.0657169
+v  0.0340658 -0.0436073 0.000539473
+v  0.0379847 -0.0364881 0.0652637
+v  0.0387193 -0.0298809 0.084476
+v  0.0290268 -0.0392658 0.0847768
+v  -0.109295 0.124003 0.0484872
+v  -0.0922486 0.124 0.054293
+v  -0.0277001 0.124 0.00612191
+v  0.0352073 -0.0108453 0.100914
+v  0.0278036 -0.0243115 0.100943
+v  0.0433617 -0.0139189 0.0938607
+v  0.0165641 -0.00761799 0.108349
+v  0.0278036 -0.0243115 0.100943
+v  0.0352073 -0.0108453 0.100914
+v  0.0349857 -0.0291754 0.0937601
+v  0.0435987 -0.0202372 0.0870457
+v  0.0433617 -0.0139189 0.0938607
+v  -0.0548461 0.124009 -0.0479598
+v  -0.0742379 0.123996 -0.0545801
+v  -0.0277001 0.124 0.00612191
+v  -0.0548461 0.124009 -0.0479598
+v  -0.0277001 0.124 0.00612191
+v  -0.0281717 0.124 -0.0105193
+v  0.0225794 -0.0504143 0.00055807
+v  -0.0765705 0.0398249 -0.045276
+v  0.0340658 -0.0436073 0.000539473
+v  0.0438956 -0.033551 0.000520998
+v  0.0340658 -0.0436073 0.000539473
+v  -0.0765705 0.0398249 -0.045276
+v  -0.0723802 0.123999 0.0545288
+v  0.00204916 0.037664 0.10079
+v  0.0218268 0.0299403 0.100929
+v  -0.033068 0.123999 0.025663
+v  0.0413396 0.0323563 0.066298
+v  -0.0277001 0.124 0.00612191
+v  0.0543498 0.0103732 0.000641957
+v  0.0487373 0.0204309 0.0656663
+v  0.0528774 0.00183914 0.0649284
+v  0.0290268 -0.0392658 0.0847768
+v  0.0186238 -0.0443663 0.0869201
+v  0.0264266 -0.0457158 0.0657169
+v  0.0379847 -0.0364881 0.0652637
+v  0.0340658 -0.0436073 0.000539473
+v  0.0438956 -0.033551 0.000520998
+v  0.0379847 -0.0364881 0.0652637
+v  0.0454452 -0.0267077 0.065418
+v  0.0387193 -0.0298809 0.084476
+v  0.0454452 -0.0267077 0.065418
+v  0.0379847 -0.0364881 0.0652637
+v  0.0438956 -0.033551 0.000520998
+v  0.0225689 -0.0395566 0.093692
+v  0.0290268 -0.0392658 0.0847768
+v  0.0349857 -0.0291754 0.0937601
+v  0.0290268 -0.0392658 0.0847768
+v  0.0387193 -0.0298809 0.084476
+v  0.0349857 -0.0291754 0.0937601
+v  0.0438956 -0.033551 0.000520998
+v  -0.0765705 0.0398249 -0.045276
+v  -0.0734579 0.06948 -0.0505589
+v  -0.0734579 0.06948 -0.0505589
+v  -0.0689704 0.0884986 -0.0517807
+v  0.0504052 -0.0228559 0.000627428
+v  -0.122193 0.0955317 0.0368938
+v  -0.0349356 -0.012055 0.100886
+v  -0.0370272 0.00274428 0.100844
+v  -0.0151649 0.00910898 0.108663
+v  -0.0922486 0.124 0.054293
+v  -0.109295 0.124003 0.0484872
+v  -0.109295 0.124003 0.0484872
+v  -0.032575 0.0174211 0.100906
+v  -0.0151649 0.00910898 0.108663
+v  -0.122193 0.0955317 0.0368938
+v  -0.120391 0.123968 0.0403303
+v  -0.12909 0.123972 0.0297955
+v  -0.109295 0.124003 0.0484872
+v  -0.0370272 0.00274428 0.100844
+v  -0.032575 0.0174211 0.100906
+v  -0.0370272 0.00274428 0.100844
+v  -0.0151649 0.00910898 0.108663
+v  -0.032575 0.0174211 0.100906
+v  0.0387193 -0.0298809 0.084476
+v  0.0435987 -0.0202372 0.0870457
+v  0.0349857 -0.0291754 0.0937601
+v  0.0433617 -0.0139189 0.0938607
+v  0.0456334 0.00456764 0.0929286
+v  0.0367035 0.003599 0.100953
+v  0.0456334 0.00456764 0.0929286
+v  0.0433617 -0.0139189 0.0938607
+v  0.048049 0.00329215 0.0873991
+v  0.0191766 0.00156805 0.108031
+v  0.0352073 -0.0108453 0.100914
+v  0.0367035 0.003599 0.100953
+v  0.0352073 -0.0108453 0.100914
+v  0.0191766 0.00156805 0.108031
+v  0.0165641 -0.00761799 0.108349
+v  0.0352073 -0.0108453 0.100914
+v  0.0433617 -0.0139189 0.0938607
+v  0.0367035 0.003599 0.100953
+v  0.0278036 -0.0243115 0.100943
+v  0.0165641 -0.00761799 0.108349
+v  0.0129463 -0.015115 0.107815
+v  0.00379674 -0.00707858 0.110758
+v  0.0165641 -0.00761799 0.108349
+v  0.00885151 0.00247627 0.110543
+v  0.0134306 -0.034342 0.10098
+v  0.0225689 -0.0395566 0.093692
+v  0.0278036 -0.0243115 0.100943
+v  -0.0349356 -0.012055 0.100886
+v  -0.119318 0.0435436 0.0286429
+v  -0.0418584 -0.0209428 0.0896924
+v  -0.0287434 -0.0230392 0.100935
+v  -0.0133221 -0.0098899 0.108975
+v  -0.0349356 -0.012055 0.100886
+v  -0.0723802 0.123999 0.0545288
+v  -0.0277001 0.124 0.00612191
+v  -0.0922486 0.124 0.054293
+v  -0.0723802 0.123999 0.0545288
+v  -0.0922486 0.124 0.054293
+v  0.00204916 0.037664 0.10079
+v  0.00204916 0.037664 0.10079
+v  -0.0922486 0.124 0.054293
+v  -0.00576515 0.0182159 0.1081
+v  -0.137607 0.123998 0.0032398
+v  -0.136655 0.104576 0.00798006
+v  -0.134661 0.123981 0.0181685
+v  -0.0742379 0.123996 -0.0545801
+v  -0.0548461 0.124009 -0.0479598
+v  -0.063776 0.107927 -0.0515011
+v  -0.0724709 0.105766 -0.0538652
+v  -0.063776 0.107927 -0.0515011
+v  -0.0689704 0.0884986 -0.0517807
+v  -0.103567 0.123994 -0.0510597
+v  -0.113556 0.123983 -0.0457284
+v  -0.0277001 0.124 0.00612191
+v  -0.0277001 0.124 0.00612191
+v  -0.0861436 0.123968 -0.0552066
+v  -0.103567 0.123994 -0.0510597
+v  -0.0861436 0.123968 -0.0552066
+v  -0.0742379 0.123996 -0.0545801
+v  -0.0724709 0.105766 -0.0538652
+v  -0.0689704 0.0884986 -0.0517807
+v  -0.063776 0.107927 -0.0515011
+v  0.0540366 -0.0112615 0.000537692
+v  -0.0513802 0.123999 0.0457533
+v  -0.033068 0.123999 0.025663
+v  -0.0277001 0.124 0.00612191
+v  -0.0548461 0.124009 -0.0479598
+v  0.0543498 0.0103732 0.000641957
+v  0.0551395 -0.00281443 0.000578568
+v  0.0502325 0.0231439 0.000568287
+v  0.0543498 0.0103732 0.000641957
+v  -0.0548461 0.124009 -0.0479598
+v  0.0487373 0.0204309 0.0656663
+v  0.0452131 0.031664 0.00111872
+v  0.0413396 0.0323563 0.066298
+v  0.0540366 -0.0112615 0.000537692
+v  0.0504052 -0.0228559 0.000627428
+v  -0.0689704 0.0884986 -0.0517807
+v  -0.0871983 0.0796108 -0.0524394
+v  -0.0824021 0.0929204 -0.0539049
+v  -0.0734579 0.06948 -0.0505589
+v  0.0340658 -0.0436073 0.000539473
+v  0.0264266 -0.0457158 0.0657169
+v  0.0225794 -0.0504143 0.00055807
+v  0.0264266 -0.0457158 0.0657169
+v  0.0186238 -0.0443663 0.0869201
+v  0.00915327 -0.0520799 0.0654662
+v  0.0225689 -0.0395566 0.093692
+v  0.0186238 -0.0443663 0.0869201
+v  0.0290268 -0.0392658 0.0847768
+v  0.0454452 -0.0267077 0.065418
+v  0.0438956 -0.033551 0.000520998
+v  0.0504052 -0.0228559 0.000627428
+v  -0.109295 0.124003 0.0484872
+v  -0.120391 0.123968 0.0403303
+v  -0.0370272 0.00274428 0.100844
+v  -0.109295 0.124003 0.0484872
+v  -0.0277001 0.124 0.00612191
+v  -0.120391 0.123968 0.0403303
+v  -0.120391 0.123968 0.0403303
+v  -0.122193 0.0955317 0.0368938
+v  -0.0370272 0.00274428 0.100844
+v  -0.118237 0.0289715 -0.0185448
+v  -0.114342 0.028618 -0.0241153
+v  -0.0316712 -0.045195 0.000872734
+v  -0.0160194 0.00129525 0.109144
+v  -0.0349356 -0.012055 0.100886
+v  -0.0133221 -0.0098899 0.108975
+v  0.048049 0.00329215 0.0873991
+v  0.0424346 0.0183174 0.0921958
+v  0.0456334 0.00456764 0.0929286
+v  0.048049 0.00329215 0.0873991
+v  0.0450462 0.0183266 0.0855205
+v  0.0424346 0.0183174 0.0921958
+v  0.0435987 -0.0202372 0.0870457
+v  0.0454452 -0.0267077 0.065418
+v  0.0505718 -0.0147427 0.0665108
+v  0.0435987 -0.0202372 0.0870457
+v  0.0387193 -0.0298809 0.084476
+v  0.0454452 -0.0267077 0.065418
+v  0.0474745 -0.0095727 0.0861654
+v  0.0435987 -0.0202372 0.0870457
+v  0.0505718 -0.0147427 0.0665108
+v  0.0474745 -0.0095727 0.0861654
+v  0.048049 0.00329215 0.0873991
+v  0.0433617 -0.0139189 0.0938607
+v  0.0474745 -0.0095727 0.0861654
+v  0.0505718 -0.0147427 0.0665108
+v  0.0528774 0.00183914 0.0649284
+v  -0.0151649 0.00910898 0.108663
+v  -0.00576515 0.0182159 0.1081
+v  -0.0922486 0.124 0.054293
+v  0.00771587 0.0171866 0.108234
+v  0.0218268 0.0299403 0.100929
+v  0.00204916 0.037664 0.10079
+v  -0.0133221 -0.0098899 0.108975
+v  0.00379674 -0.00707858 0.110758
+v  -0.00434596 0.00296304 0.111052
+v  0.00885151 0.00247627 0.110543
+v  0.0191766 0.00156805 0.108031
+v  0.0152835 0.0100143 0.108356
+v  -0.0287434 -0.0230392 0.100935
+v  -0.0349356 -0.012055 0.100886
+v  -0.0418584 -0.0209428 0.0896924
+v  -0.0327777 -0.0339139 0.090005
+v  -0.0287434 -0.0230392 0.100935
+v  -0.0418584 -0.0209428 0.0896924
+v  -0.121548 0.037507 0.0222519
+v  -0.0327777 -0.0339139 0.090005
+v  -0.0418584 -0.0209428 0.0896924
+v  -0.0223471 -0.0476243 0.0661523
+v  -0.0235224 -0.0499681 0.000617043
+v  -0.0106811 -0.0542888 0.000561746
+v  0.00571549 -0.048166 0.0861433
+v  0.00915327 -0.0520799 0.0654662
+v  0.0186238 -0.0443663 0.0869201
+v  -0.0277001 0.124 0.00612191
+v  -0.134661 0.123981 0.0181685
+v  -0.12909 0.123972 0.0297955
+v  -0.0277001 0.124 0.00612191
+v  -0.12909 0.123972 0.0297955
+v  -0.120391 0.123968 0.0403303
+v  -0.137607 0.123998 0.0032398
+v  -0.134661 0.123981 0.0181685
+v  -0.0277001 0.124 0.00612191
+v  -0.0742379 0.123996 -0.0545801
+v  -0.063776 0.107927 -0.0515011
+v  -0.0724709 0.105766 -0.0538652
+v  -0.132118 0.123998 -0.0240179
+v  -0.136445 0.123998 -0.011417
+v  -0.0277001 0.124 0.00612191
+v  -0.132118 0.123998 -0.0240179
+v  -0.0277001 0.124 0.00612191
+v  -0.125335 0.124 -0.0346699
+v  -0.0765705 0.0398249 -0.045276
+v  0.01495 -0.0531372 0.000568479
+v  0.00407301 -0.0551497 0.000622712
+v  0.00407301 -0.0551497 0.000622712
+v  -0.0860069 0.0375729 -0.0448194
+v  -0.0765705 0.0398249 -0.045276
+v  -0.0765705 0.0398249 -0.045276
+v  0.0225794 -0.0504143 0.00055807
+v  0.01495 -0.0531372 0.000568479
+v  -0.0513802 0.123999 0.0457533
+v  0.0218268 0.0299403 0.100929
+v  0.0317744 0.0338598 0.0916756
+v  0.0413396 0.0323563 0.066298
+v  0.0452131 0.031664 0.00111872
+v  -0.0277001 0.124 0.00612191
+v  0.0502325 0.0231439 0.000568287
+v  -0.0370906 0.123998 -0.0318319
+v  0.0452131 0.031664 0.00111872
+v  0.0502325 0.0231439 0.000568287
+v  -0.0548461 0.124009 -0.0479598
+v  -0.0370906 0.123998 -0.0318319
+v  0.0551395 -0.00281443 0.000578568
+v  0.0528774 0.00183914 0.0649284
+v  0.0540366 -0.0112615 0.000537692
+v  0.0543498 0.0103732 0.000641957
+v  0.0502325 0.0231439 0.000568287
+v  0.0487373 0.0204309 0.0656663
+v  0.0450462 0.0183266 0.0855205
+v  0.048049 0.00329215 0.0873991
+v  0.0487373 0.0204309 0.0656663
+v  0.0487373 0.0204309 0.0656663
+v  0.048049 0.00329215 0.0873991
+v  0.0528774 0.00183914 0.0649284
+v  0.00407301 -0.0551497 0.000622712
+v  -0.0106811 -0.0542888 0.000561746
+v  -0.0860069 0.0375729 -0.0448194
+v  -0.107874 0.0301999 -0.0323392
+v  -0.0950795 0.0309477 -0.0397723
+v  -0.0235224 -0.0499681 0.000617043
+v  -0.114342 0.028618 -0.0241153
+v  -0.107874 0.0301999 -0.0323392
+v  -0.0316712 -0.045195 0.000872734
+v  -0.107874 0.0301999 -0.0323392
+v  -0.0235224 -0.0499681 0.000617043
+v  -0.0316712 -0.045195 0.000872734
+v  -0.0950795 0.0309477 -0.0397723
+v  -0.0860069 0.0375729 -0.0448194
+v  -0.0106811 -0.0542888 0.000561746
+v  -0.0824021 0.0929204 -0.0539049
+v  -0.0861436 0.123968 -0.0552066
+v  -0.0724709 0.105766 -0.0538652
+v  0.0505718 -0.0147427 0.0665108
+v  0.0504052 -0.0228559 0.000627428
+v  0.0540366 -0.0112615 0.000537692
+v  0.00915327 -0.0520799 0.0654662
+v  0.0225794 -0.0504143 0.00055807
+v  0.0264266 -0.0457158 0.0657169
+v  -0.0734579 0.06948 -0.0505589
+v  0.0504052 -0.0228559 0.000627428
+v  0.0438956 -0.033551 0.000520998
+v  -0.0319924 -0.041577 0.0668301
+v  -0.0327777 -0.0339139 0.090005
+v  -0.120676 0.026656 0.00308607
+v  -0.132852 0.08527 0.0175676
+v  -0.128322 0.0524202 0.0153927
+v  -0.12722 0.0651773 0.023866
+v  -0.129377 0.0959188 0.0271857
+v  -0.12201 0.0745207 0.0337353
+v  -0.122193 0.0955317 0.0368938
+v  -0.12359 0.0421127 -0.0211134
+v  -0.126198 0.0363929 -0.00920672
+v  -0.130713 0.06118 -0.0132701
+v  -0.123064 0.0358186 -0.0177239
+v  -0.126198 0.0363929 -0.00920672
+v  -0.12359 0.0421127 -0.0211134
+v  -0.0316712 -0.045195 0.000872734
+v  -0.120676 0.026656 0.00308607
+v  -0.120488 0.0276725 -0.00954927
+v  -0.120488 0.0276725 -0.00954927
+v  -0.118237 0.0289715 -0.0185448
+v  -0.0316712 -0.045195 0.000872734
+v  -0.120676 0.026656 0.00308607
+v  -0.0316712 -0.045195 0.000872734
+v  -0.0319924 -0.041577 0.0668301
+v  -0.0349356 -0.012055 0.100886
+v  -0.0160194 0.00129525 0.109144
+v  -0.0370272 0.00274428 0.100844
+v  0.0383281 0.0297736 0.0856361
+v  0.0487373 0.0204309 0.0656663
+v  0.0413396 0.0323563 0.066298
+v  0.0474745 -0.0095727 0.0861654
+v  0.0433617 -0.0139189 0.0938607
+v  0.0435987 -0.0202372 0.0870457
+v  -0.00434596 0.00296304 0.111052
+v  -0.0151649 0.00910898 0.108663
+v  -0.0160194 0.00129525 0.109144
+v  0.00885151 0.00247627 0.110543
+v  0.00771587 0.0171866 0.108234
+v  0.00276386 0.0122881 0.109876
+v  0.00885151 0.00247627 0.110543
+v  0.0152835 0.0100143 0.108356
+v  0.00771587 0.0171866 0.108234
+v  0.0191766 0.00156805 0.108031
+v  0.0367035 0.003599 0.100953
+v  0.0325199 0.0171497 0.100966
+v  0.0152835 0.0100143 0.108356
+v  0.0191766 0.00156805 0.108031
+v  0.0325199 0.0171497 0.100966
+v  0.0218268 0.0299403 0.100929
+v  0.00771587 0.0171866 0.108234
+v  0.0152835 0.0100143 0.108356
+v  -0.0133221 -0.0098899 0.108975
+v  -0.00480175 -0.0165821 0.108757
+v  0.00379674 -0.00707858 0.110758
+v  0.0165641 -0.00761799 0.108349
+v  0.0191766 0.00156805 0.108031
+v  0.00885151 0.00247627 0.110543
+v  -0.0161754 -0.0332713 0.100932
+v  -0.00130444 -0.0367864 0.100922
+v  -0.00480175 -0.0165821 0.108757
+v  -0.0161754 -0.0332713 0.100932
+v  -0.00662394 -0.0462178 0.0914974
+v  -0.00130444 -0.0367864 0.100922
+v  -0.0161754 -0.0332713 0.100932
+v  -0.0133221 -0.0098899 0.108975
+v  -0.0287434 -0.0230392 0.100935
+v  -0.0161754 -0.0332713 0.100932
+v  -0.00480175 -0.0165821 0.108757
+v  -0.0133221 -0.0098899 0.108975
+v  -0.00734275 -0.0521239 0.0669492
+v  -0.0223471 -0.0476243 0.0661523
+v  -0.0106811 -0.0542888 0.000561746
+v  -0.063776 0.107927 -0.0515011
+v  -0.0548461 0.124009 -0.0479598
+v  0.0551395 -0.00281443 0.000578568
+v  -0.0942551 0.106407 -0.0534897
+v  -0.103567 0.123994 -0.0510597
+v  -0.0861436 0.123968 -0.0552066
+v  -0.136806 0.0989925 -0.00369424
+v  -0.136655 0.104576 0.00798006
+v  -0.137607 0.123998 0.0032398
+v  -0.127978 0.0398431 -0.0044483
+v  -0.130818 0.0522117 -0.00148325
+v  -0.130713 0.06118 -0.0132701
+v  -0.125335 0.124 -0.0346699
+v  -0.0277001 0.124 0.00612191
+v  -0.113556 0.123983 -0.0457284
+v  -0.0734579 0.06948 -0.0505589
+v  -0.0810356 0.0566239 -0.0491713
+v  -0.0871983 0.0796108 -0.0524394
+v  0.00407301 -0.0551497 0.000622712
+v  0.01495 -0.0531372 0.000568479
+v  0.00915327 -0.0520799 0.0654662
+v  0.0317744 0.0338598 0.0916756
+v  -0.033068 0.123999 0.025663
+v  -0.0513802 0.123999 0.0457533
+v  -0.033068 0.123999 0.025663
+v  0.0317744 0.0338598 0.0916756
+v  0.0383281 0.0297736 0.0856361
+v  0.0383281 0.0297736 0.0856361
+v  0.0413396 0.0323563 0.066298
+v  -0.033068 0.123999 0.025663
+v  0.00771587 0.0171866 0.108234
+v  0.00204916 0.037664 0.10079
+v  -0.00576515 0.0182159 0.1081
+v  0.0502325 0.0231439 0.000568287
+v  0.0452131 0.031664 0.00111872
+v  0.0487373 0.0204309 0.0656663
+v  0.0551395 -0.00281443 0.000578568
+v  0.0543498 0.0103732 0.000641957
+v  0.0528774 0.00183914 0.0649284
+v  0.00407301 -0.0551497 0.000622712
+v  0.00915327 -0.0520799 0.0654662
+v  -0.00734275 -0.0521239 0.0669492
+v  -0.113825 0.0386823 -0.0327643
+v  -0.105099 0.0354588 -0.037803
+v  -0.107874 0.0301999 -0.0323392
+v  -0.0976605 0.0852413 -0.0510581
+v  -0.105004 0.073322 -0.0467454
+v  -0.105042 0.102325 -0.0496378
+v  -0.0950795 0.0309477 -0.0397723
+v  -0.0106811 -0.0542888 0.000561746
+v  -0.0235224 -0.0499681 0.000617043
+v  -0.0959132 0.0383645 -0.043246
+v  -0.0950795 0.0309477 -0.0397723
+v  -0.105099 0.0354588 -0.037803
+v  0.0454452 -0.0267077 0.065418
+v  0.0504052 -0.0228559 0.000627428
+v  0.0505718 -0.0147427 0.0665108
+v  0.0505718 -0.0147427 0.0665108
+v  0.0540366 -0.0112615 0.000537692
+v  0.0528774 0.00183914 0.0649284
+v  -0.121548 0.037507 0.0222519
+v  -0.125088 0.0380429 0.0147857
+v  -0.121732 0.0312471 0.0143147
+v  -0.121732 0.0312471 0.0143147
+v  -0.0327777 -0.0339139 0.090005
+v  -0.121548 0.037507 0.0222519
+v  -0.132852 0.08527 0.0175676
+v  -0.135274 0.084244 0.00617867
+v  -0.132355 0.0634132 0.0070059
+v  -0.119318 0.0435436 0.0286429
+v  -0.12722 0.0651773 0.023866
+v  -0.121548 0.037507 0.0222519
+v  -0.129377 0.0959188 0.0271857
+v  -0.12722 0.0651773 0.023866
+v  -0.12201 0.0745207 0.0337353
+v  -0.122193 0.0955317 0.0368938
+v  -0.12201 0.0745207 0.0337353
+v  -0.0349356 -0.012055 0.100886
+v  -0.129377 0.0959188 0.0271857
+v  -0.132852 0.08527 0.0175676
+v  -0.12722 0.0651773 0.023866
+v  -0.12909 0.123972 0.0297955
+v  -0.129377 0.0959188 0.0271857
+v  -0.122193 0.0955317 0.0368938
+v  -0.132355 0.0634132 0.0070059
+v  -0.128322 0.0524202 0.0153927
+v  -0.132852 0.08527 0.0175676
+v  -0.132852 0.08527 0.0175676
+v  -0.136655 0.104576 0.00798006
+v  -0.135274 0.084244 0.00617867
+v  -0.127128 0.0647481 -0.0238863
+v  -0.12359 0.0421127 -0.0211134
+v  -0.130713 0.06118 -0.0132701
+v  -0.0160194 0.00129525 0.109144
+v  -0.0133221 -0.0098899 0.108975
+v  -0.00434596 0.00296304 0.111052
+v  -0.0370272 0.00274428 0.100844
+v  -0.0160194 0.00129525 0.109144
+v  -0.0151649 0.00910898 0.108663
+v  0.0487373 0.0204309 0.0656663
+v  0.0383281 0.0297736 0.0856361
+v  0.0450462 0.0183266 0.0855205
+v  0.048049 0.00329215 0.0873991
+v  0.0474745 -0.0095727 0.0861654
+v  0.0528774 0.00183914 0.0649284
+v  -0.00434596 0.00296304 0.111052
+v  0.00276386 0.0122881 0.109876
+v  -0.00576515 0.0182159 0.1081
+v  -0.00576515 0.0182159 0.1081
+v  -0.0151649 0.00910898 0.108663
+v  -0.00434596 0.00296304 0.111052
+v  0.0325199 0.0171497 0.100966
+v  0.0218268 0.0299403 0.100929
+v  0.0152835 0.0100143 0.108356
+v  0.0317744 0.0338598 0.0916756
+v  0.0218268 0.0299403 0.100929
+v  0.0325199 0.0171497 0.100966
+v  0.00712987 -0.0452175 0.0930405
+v  0.0225689 -0.0395566 0.093692
+v  0.0134306 -0.034342 0.10098
+v  0.00712987 -0.0452175 0.0930405
+v  0.0186238 -0.0443663 0.0869201
+v  0.0225689 -0.0395566 0.093692
+v  0.00571549 -0.048166 0.0861433
+v  0.0186238 -0.0443663 0.0869201
+v  0.00712987 -0.0452175 0.0930405
+v  0.0129463 -0.015115 0.107815
+v  0.0134306 -0.034342 0.10098
+v  0.0278036 -0.0243115 0.100943
+v  0.0134306 -0.034342 0.10098
+v  0.0129463 -0.015115 0.107815
+v  0.00410448 -0.019016 0.107912
+v  -0.00130444 -0.0367864 0.100922
+v  -0.00662394 -0.0462178 0.0914974
+v  0.00712987 -0.0452175 0.0930405
+v  -0.00130444 -0.0367864 0.100922
+v  0.00712987 -0.0452175 0.0930405
+v  0.0134306 -0.034342 0.10098
+v  -0.00734275 -0.0521239 0.0669492
+v  -0.0176536 -0.0435023 0.0908335
+v  -0.0223471 -0.0476243 0.0661523
+v  -0.0223471 -0.0476243 0.0661523
+v  -0.0319924 -0.041577 0.0668301
+v  -0.0316712 -0.045195 0.000872734
+v  -0.0316712 -0.045195 0.000872734
+v  -0.0235224 -0.0499681 0.000617043
+v  -0.0223471 -0.0476243 0.0661523
+v  -0.00734275 -0.0521239 0.0669492
+v  0.00571549 -0.048166 0.0861433
+v  -0.00662394 -0.0462178 0.0914974
+v  -0.0161754 -0.0332713 0.100932
+v  -0.0261703 -0.0390147 0.0905425
+v  -0.0176536 -0.0435023 0.0908335
+v  -0.0261703 -0.0390147 0.0905425
+v  -0.0287434 -0.0230392 0.100935
+v  -0.0327777 -0.0339139 0.090005
+v  -0.0261703 -0.0390147 0.0905425
+v  -0.0161754 -0.0332713 0.100932
+v  -0.0287434 -0.0230392 0.100935
+v  -0.0724709 0.105766 -0.0538652
+v  -0.0734579 0.06948 -0.0505589
+v  -0.0824021 0.0929204 -0.0539049
+v  -0.136655 0.104576 0.00798006
+v  -0.132852 0.08527 0.0175676
+v  -0.134661 0.123981 0.0181685
+v  -0.127128 0.0647481 -0.0238863
+v  -0.130713 0.06118 -0.0132701
+v  -0.131688 0.0870915 -0.0208239
+v  -0.129765 0.106224 -0.0276716
+v  -0.132118 0.123998 -0.0240179
+v  -0.125335 0.124 -0.0346699
+v  -0.0724709 0.105766 -0.0538652
+v  -0.0689704 0.0884986 -0.0517807
+v  -0.0734579 0.06948 -0.0505589
+v  -0.0810356 0.0566239 -0.0491713
+v  -0.0734579 0.06948 -0.0505589
+v  -0.0765705 0.0398249 -0.045276
+v  0.0424346 0.0183174 0.0921958
+v  0.0367035 0.003599 0.100953
+v  0.0456334 0.00456764 0.0929286
+v  0.0325199 0.0171497 0.100966
+v  0.0367035 0.003599 0.100953
+v  0.0424346 0.0183174 0.0921958
+v  -0.00734275 -0.0521239 0.0669492
+v  0.00915327 -0.0520799 0.0654662
+v  0.00571549 -0.048166 0.0861433
+v  -0.0106811 -0.0542888 0.000561746
+v  0.00407301 -0.0551497 0.000622712
+v  -0.00734275 -0.0521239 0.0669492
+v  -0.105099 0.0354588 -0.037803
+v  -0.113825 0.0386823 -0.0327643
+v  -0.105467 0.0423271 -0.0402281
+v  -0.0950795 0.0309477 -0.0397723
+v  -0.107874 0.0301999 -0.0323392
+v  -0.105099 0.0354588 -0.037803
+v  -0.105042 0.102325 -0.0496378
+v  -0.113556 0.123983 -0.0457284
+v  -0.103567 0.123994 -0.0510597
+v  0.0225794 -0.0504143 0.00055807
+v  0.00915327 -0.0520799 0.0654662
+v  0.01495 -0.0531372 0.000568479
+v  -0.127336 0.0382521 0.00600866
+v  -0.126198 0.0363929 -0.00920672
+v  -0.124648 0.0319992 0.00332728
+v  -0.127978 0.0398431 -0.0044483
+v  -0.126198 0.0363929 -0.00920672
+v  -0.127336 0.0382521 0.00600866
+v  -0.121732 0.0312471 0.0143147
+v  -0.120676 0.026656 0.00308607
+v  -0.0327777 -0.0339139 0.090005
+v  -0.136655 0.104576 0.00798006
+v  -0.136806 0.0989925 -0.00369424
+v  -0.135274 0.084244 0.00617867
+v  -0.127336 0.0382521 0.00600866
+v  -0.125088 0.0380429 0.0147857
+v  -0.128322 0.0524202 0.0153927
+v  -0.0418584 -0.0209428 0.0896924
+v  -0.119318 0.0435436 0.0286429
+v  -0.121548 0.037507 0.0222519
+v  -0.119318 0.0435436 0.0286429
+v  -0.12201 0.0745207 0.0337353
+v  -0.12722 0.0651773 0.023866
+v  -0.12359 0.0421127 -0.0211134
+v  -0.118012 0.0367743 -0.0271656
+v  -0.123064 0.0358186 -0.0177239
+v  0.0317744 0.0338598 0.0916756
+v  0.0325199 0.0171497 0.100966
+v  0.0424346 0.0183174 0.0921958
+v  0.0424346 0.0183174 0.0921958
+v  0.0383281 0.0297736 0.0856361
+v  0.0317744 0.0338598 0.0916756
+v  0.0450462 0.0183266 0.0855205
+v  0.0383281 0.0297736 0.0856361
+v  0.0424346 0.0183174 0.0921958
+v  0.00379674 -0.00707858 0.110758
+v  0.00885151 0.00247627 0.110543
+v  -0.00434596 0.00296304 0.111052
+v  -0.00434596 0.00296304 0.111052
+v  0.00885151 0.00247627 0.110543
+v  0.00276386 0.0122881 0.109876
+v  0.00410448 -0.019016 0.107912
+v  0.0129463 -0.015115 0.107815
+v  0.00379674 -0.00707858 0.110758
+v  0.00379674 -0.00707858 0.110758
+v  -0.00480175 -0.0165821 0.108757
+v  0.00410448 -0.019016 0.107912
+v  0.00410448 -0.019016 0.107912
+v  -0.00130444 -0.0367864 0.100922
+v  0.0134306 -0.034342 0.10098
+v  -0.0319924 -0.041577 0.0668301
+v  -0.0261703 -0.0390147 0.0905425
+v  -0.0327777 -0.0339139 0.090005
+v  -0.0261703 -0.0390147 0.0905425
+v  -0.0223471 -0.0476243 0.0661523
+v  -0.0176536 -0.0435023 0.0908335
+v  -0.0261703 -0.0390147 0.0905425
+v  -0.0319924 -0.041577 0.0668301
+v  -0.0223471 -0.0476243 0.0661523
+v  -0.00662394 -0.0462178 0.0914974
+v  -0.0176536 -0.0435023 0.0908335
+v  -0.00734275 -0.0521239 0.0669492
+v  -0.00662394 -0.0462178 0.0914974
+v  -0.0161754 -0.0332713 0.100932
+v  -0.0176536 -0.0435023 0.0908335
+v  -0.134661 0.123981 0.0181685
+v  -0.129377 0.0959188 0.0271857
+v  -0.12909 0.123972 0.0297955
+v  -0.136445 0.123998 -0.011417
+v  -0.137607 0.123998 0.0032398
+v  -0.0277001 0.124 0.00612191
+v  -0.136445 0.123998 -0.011417
+v  -0.136806 0.0989925 -0.00369424
+v  -0.137607 0.123998 0.0032398
+v  -0.135538 0.0973064 -0.0117315
+v  -0.136806 0.0989925 -0.00369424
+v  -0.136445 0.123998 -0.011417
+v  -0.134277 0.0743398 -0.00428955
+v  -0.135274 0.084244 0.00617867
+v  -0.136806 0.0989925 -0.00369424
+v  -0.130713 0.06118 -0.0132701
+v  -0.130818 0.0522117 -0.00148325
+v  -0.134277 0.0743398 -0.00428955
+v  -0.127978 0.0398431 -0.0044483
+v  -0.130713 0.06118 -0.0132701
+v  -0.126198 0.0363929 -0.00920672
+v  -0.118012 0.0367743 -0.0271656
+v  -0.119562 0.0540339 -0.0315304
+v  -0.113825 0.0386823 -0.0327643
+v  -0.119562 0.0540339 -0.0315304
+v  -0.118012 0.0367743 -0.0271656
+v  -0.12359 0.0421127 -0.0211134
+v  -0.119562 0.0540339 -0.0315304
+v  -0.12359 0.0421127 -0.0211134
+v  -0.127128 0.0647481 -0.0238863
+v  -0.124401 0.0824655 -0.0325574
+v  -0.127128 0.0647481 -0.0238863
+v  -0.131688 0.0870915 -0.0208239
+v  -0.121956 0.10226 -0.0378733
+v  -0.125335 0.124 -0.0346699
+v  -0.113556 0.123983 -0.0457284
+v  -0.129765 0.106224 -0.0276716
+v  -0.125335 0.124 -0.0346699
+v  -0.121956 0.10226 -0.0378733
+v  -0.124401 0.0824655 -0.0325574
+v  -0.129765 0.106224 -0.0276716
+v  -0.121956 0.10226 -0.0378733
+v  -0.0976605 0.0852413 -0.0510581
+v  -0.103567 0.123994 -0.0510597
+v  -0.0942551 0.106407 -0.0534897
+v  -0.105042 0.102325 -0.0496378
+v  -0.103567 0.123994 -0.0510597
+v  -0.0976605 0.0852413 -0.0510581
+v  -0.105004 0.073322 -0.0467454
+v  -0.114429 0.0877588 -0.0429899
+v  -0.105042 0.102325 -0.0496378
+v  -0.112995 0.0602612 -0.0394249
+v  -0.105467 0.0423271 -0.0402281
+v  -0.113825 0.0386823 -0.0327643
+v  -0.124401 0.0824655 -0.0325574
+v  -0.121956 0.10226 -0.0378733
+v  -0.114429 0.0877588 -0.0429899
+v  -0.127336 0.0382521 0.00600866
+v  -0.130818 0.0522117 -0.00148325
+v  -0.127978 0.0398431 -0.0044483
+v  -0.124648 0.0319992 0.00332728
+v  -0.120676 0.026656 0.00308607
+v  -0.121732 0.0312471 0.0143147
+v  -0.130818 0.0522117 -0.00148325
+v  -0.127336 0.0382521 0.00600866
+v  -0.132355 0.0634132 0.0070059
+v  -0.132355 0.0634132 0.0070059
+v  -0.127336 0.0382521 0.00600866
+v  -0.128322 0.0524202 0.0153927
+v  -0.128322 0.0524202 0.0153927
+v  -0.121548 0.037507 0.0222519
+v  -0.12722 0.0651773 0.023866
+v  -0.128322 0.0524202 0.0153927
+v  -0.125088 0.0380429 0.0147857
+v  -0.121548 0.037507 0.0222519
+v  -0.119318 0.0435436 0.0286429
+v  -0.0349356 -0.012055 0.100886
+v  -0.12201 0.0745207 0.0337353
+v  -0.129377 0.0959188 0.0271857
+v  -0.134661 0.123981 0.0181685
+v  -0.132852 0.08527 0.0175676
+v  -0.123064 0.0358186 -0.0177239
+v  -0.120488 0.0276725 -0.00954927
+v  -0.126198 0.0363929 -0.00920672
+v  -0.120488 0.0276725 -0.00954927
+v  -0.123064 0.0358186 -0.0177239
+v  -0.118237 0.0289715 -0.0185448
+v  -0.00576515 0.0182159 0.1081
+v  0.00276386 0.0122881 0.109876
+v  0.00771587 0.0171866 0.108234
+v  0.0165641 -0.00761799 0.108349
+v  0.00379674 -0.00707858 0.110758
+v  0.0129463 -0.015115 0.107815
+v  -0.00130444 -0.0367864 0.100922
+v  0.00410448 -0.019016 0.107912
+v  -0.00480175 -0.0165821 0.108757
+v  -0.00662394 -0.0462178 0.0914974
+v  0.00571549 -0.048166 0.0861433
+v  0.00712987 -0.0452175 0.0930405
+v  -0.063776 0.107927 -0.0515011
+v  0.0551395 -0.00281443 0.000578568
+v  0.0540366 -0.0112615 0.000537692
+v  -0.132118 0.123998 -0.0240179
+v  -0.133811 0.107879 -0.019222
+v  -0.136445 0.123998 -0.011417
+v  -0.119562 0.0540339 -0.0315304
+v  -0.112995 0.0602612 -0.0394249
+v  -0.113825 0.0386823 -0.0327643
+v  -0.131688 0.0870915 -0.0208239
+v  -0.129765 0.106224 -0.0276716
+v  -0.124401 0.0824655 -0.0325574
+v  -0.105099 0.0354588 -0.037803
+v  -0.105467 0.0423271 -0.0402281
+v  -0.0959132 0.0383645 -0.043246
+v  -0.0959132 0.0383645 -0.043246
+v  -0.105467 0.0423271 -0.0402281
+v  -0.0937211 0.0530713 -0.0472531
+v  -0.0937211 0.0530713 -0.0472531
+v  -0.105467 0.0423271 -0.0402281
+v  -0.105004 0.073322 -0.0467454
+v  -0.124401 0.0824655 -0.0325574
+v  -0.112995 0.0602612 -0.0394249
+v  -0.119562 0.0540339 -0.0315304
+v  -0.124401 0.0824655 -0.0325574
+v  -0.114429 0.0877588 -0.0429899
+v  -0.112995 0.0602612 -0.0394249
+v  -0.124401 0.0824655 -0.0325574
+v  -0.119562 0.0540339 -0.0315304
+v  -0.127128 0.0647481 -0.0238863
+v  -0.132355 0.0634132 0.0070059
+v  -0.134277 0.0743398 -0.00428955
+v  -0.130818 0.0522117 -0.00148325
+v  -0.120488 0.0276725 -0.00954927
+v  -0.124648 0.0319992 0.00332728
+v  -0.126198 0.0363929 -0.00920672
+v  -0.132118 0.123998 -0.0240179
+v  -0.129765 0.106224 -0.0276716
+v  -0.133811 0.107879 -0.019222
+v  -0.0950795 0.0309477 -0.0397723
+v  -0.0959132 0.0383645 -0.043246
+v  -0.0860069 0.0375729 -0.0448194
+v  -0.0959132 0.0383645 -0.043246
+v  -0.0937211 0.0530713 -0.0472531
+v  -0.0860069 0.0375729 -0.0448194
+v  -0.112995 0.0602612 -0.0394249
+v  -0.114429 0.0877588 -0.0429899
+v  -0.105004 0.073322 -0.0467454
+v  -0.113556 0.123983 -0.0457284
+v  -0.114429 0.0877588 -0.0429899
+v  -0.121956 0.10226 -0.0378733
+v  -0.113556 0.123983 -0.0457284
+v  -0.105042 0.102325 -0.0496378
+v  -0.114429 0.0877588 -0.0429899
+v  -0.135274 0.084244 0.00617867
+v  -0.134277 0.0743398 -0.00428955
+v  -0.132355 0.0634132 0.0070059
+v  -0.130713 0.06118 -0.0132701
+v  -0.135538 0.0973064 -0.0117315
+v  -0.131688 0.0870915 -0.0208239
+v  -0.124648 0.0319992 0.00332728
+v  -0.120488 0.0276725 -0.00954927
+v  -0.120676 0.026656 0.00308607
+v  -0.0861436 0.123968 -0.0552066
+v  -0.0824021 0.0929204 -0.0539049
+v  -0.0871983 0.0796108 -0.0524394
+v  -0.0871983 0.0796108 -0.0524394
+v  -0.0942551 0.106407 -0.0534897
+v  -0.0861436 0.123968 -0.0552066
+v  -0.118237 0.0289715 -0.0185448
+v  -0.118012 0.0367743 -0.0271656
+v  -0.114342 0.028618 -0.0241153
+v  -0.118012 0.0367743 -0.0271656
+v  -0.118237 0.0289715 -0.0185448
+v  -0.123064 0.0358186 -0.0177239
+v  -0.105004 0.073322 -0.0467454
+v  -0.105467 0.0423271 -0.0402281
+v  -0.112995 0.0602612 -0.0394249
+v  -0.0937211 0.0530713 -0.0472531
+v  -0.0976605 0.0852413 -0.0510581
+v  -0.0871983 0.0796108 -0.0524394
+v  -0.121732 0.0312471 0.0143147
+v  -0.127336 0.0382521 0.00600866
+v  -0.124648 0.0319992 0.00332728
+v  -0.121732 0.0312471 0.0143147
+v  -0.125088 0.0380429 0.0147857
+v  -0.127336 0.0382521 0.00600866
+v  -0.133811 0.107879 -0.019222
+v  -0.135538 0.0973064 -0.0117315
+v  -0.136445 0.123998 -0.011417
+v  -0.130713 0.06118 -0.0132701
+v  -0.134277 0.0743398 -0.00428955
+v  -0.135538 0.0973064 -0.0117315
+v  -0.131688 0.0870915 -0.0208239
+v  -0.135538 0.0973064 -0.0117315
+v  -0.133811 0.107879 -0.019222
+v  -0.129765 0.106224 -0.0276716
+v  -0.131688 0.0870915 -0.0208239
+v  -0.133811 0.107879 -0.019222
+v  -0.105004 0.073322 -0.0467454
+v  -0.0976605 0.0852413 -0.0510581
+v  -0.0937211 0.0530713 -0.0472531
+v  -0.0871983 0.0796108 -0.0524394
+v  -0.0976605 0.0852413 -0.0510581
+v  -0.0942551 0.106407 -0.0534897
+v  -0.135538 0.0973064 -0.0117315
+v  -0.134277 0.0743398 -0.00428955
+v  -0.136806 0.0989925 -0.00369424
+v  -0.0860069 0.0375729 -0.0448194
+v  -0.0937211 0.0530713 -0.0472531
+v  -0.0810356 0.0566239 -0.0491713
+v  -0.0860069 0.0375729 -0.0448194
+v  -0.0810356 0.0566239 -0.0491713
+v  -0.0765705 0.0398249 -0.045276
+v  -0.107874 0.0301999 -0.0323392
+v  -0.118012 0.0367743 -0.0271656
+v  -0.113825 0.0386823 -0.0327643
+v  -0.118012 0.0367743 -0.0271656
+v  -0.107874 0.0301999 -0.0323392
+v  -0.114342 0.028618 -0.0241153
+v  -0.0937211 0.0530713 -0.0472531
+v  -0.0871983 0.0796108 -0.0524394
+v  -0.0810356 0.0566239 -0.0491713
+
+# 0 UV coordinates
+
+# 900 vertex normals
+vn 0.41652 -0.503163 0.757191
+vn 0.41652 -0.503163 0.757191
+vn 0.41652 -0.503163 0.757191
+vn 0.558164 -0.311505 0.769037
+vn 0.558164 -0.311505 0.769037
+vn 0.558164 -0.311505 0.769037
+vn -6.17751e-06 1 1.04399e-05
+vn -6.17751e-06 1 1.04399e-05
+vn -6.17751e-06 1 1.04399e-05
+vn 0.761222 0.564834 -0.318597
+vn 0.761222 0.564834 -0.318597
+vn 0.761222 0.564834 -0.318597
+vn -0.0025177 0.999995 0.00186789
+vn -0.0025177 0.999995 0.00186789
+vn -0.0025177 0.999995 0.00186789
+vn 0.295033 0.643793 0.706036
+vn 0.295033 0.643793 0.706036
+vn 0.295033 0.643793 0.706036
+vn 0.784035 0.620318 -0.0222353
+vn 0.784035 0.620318 -0.0222353
+vn 0.784035 0.620318 -0.0222353
+vn 0.00113157 0.999999 -0.000543934
+vn 0.00113157 0.999999 -0.000543934
+vn 0.00113157 0.999999 -0.000543934
+vn 0.618486 -0.766089 0.174877
+vn 0.618486 -0.766089 0.174877
+vn 0.618486 -0.766089 0.174877
+vn 0.624352 -0.77967 0.0479543
+vn 0.624352 -0.77967 0.0479543
+vn 0.624352 -0.77967 0.0479543
+vn 0.682908 -0.69843 0.214083
+vn 0.682908 -0.69843 0.214083
+vn 0.682908 -0.69843 0.214083
+vn 0.000118504 1 0.000151079
+vn 0.000118504 1 0.000151079
+vn 0.000118504 1 0.000151079
+vn 0.555264 -0.303589 0.774284
+vn 0.555264 -0.303589 0.774284
+vn 0.555264 -0.303589 0.774284
+vn 0.336687 -0.183089 0.923645
+vn 0.336687 -0.183089 0.923645
+vn 0.336687 -0.183089 0.923645
+vn 0.789408 -0.436239 0.431892
+vn 0.789408 -0.436239 0.431892
+vn 0.789408 -0.436239 0.431892
+vn -0.000888894 0.999999 0.000622647
+vn -0.000888894 0.999999 0.000622647
+vn -0.000888894 0.999999 0.000622647
+vn 0.000420549 1 -3.70425e-05
+vn 0.000420549 1 -3.70425e-05
+vn 0.000420549 1 -3.70425e-05
+vn 0.170709 -0.290631 -0.941484
+vn 0.170709 -0.290631 -0.941484
+vn 0.170709 -0.290631 -0.941484
+vn 0.225384 -0.222052 -0.948628
+vn 0.225384 -0.222052 -0.948628
+vn 0.225384 -0.222052 -0.948628
+vn 0.231721 0.607062 0.760119
+vn 0.231721 0.607062 0.760119
+vn 0.231721 0.607062 0.760119
+vn 0.71659 0.669128 0.196893
+vn 0.71659 0.669128 0.196893
+vn 0.71659 0.669128 0.196893
+vn 0.975253 0.215151 0.0508989
+vn 0.975253 0.215151 0.0508989
+vn 0.975253 0.215151 0.0508989
+vn 0.465979 -0.855465 0.225928
+vn 0.465979 -0.855465 0.225928
+vn 0.465979 -0.855465 0.225928
+vn 0.71474 -0.698585 0.0335626
+vn 0.71474 -0.698585 0.0335626
+vn 0.71474 -0.698585 0.0335626
+vn 0.781329 -0.598775 0.176048
+vn 0.781329 -0.598775 0.176048
+vn 0.781329 -0.598775 0.176048
+vn 0.793942 -0.606327 0.044979
+vn 0.793942 -0.606327 0.044979
+vn 0.793942 -0.606327 0.044979
+vn 0.586117 -0.703686 0.401612
+vn 0.586117 -0.703686 0.401612
+vn 0.586117 -0.703686 0.401612
+vn 0.664455 -0.676024 0.318576
+vn 0.664455 -0.676024 0.318576
+vn 0.664455 -0.676024 0.318576
+vn 0.242659 -0.19477 -0.950359
+vn 0.242659 -0.19477 -0.950359
+vn 0.242659 -0.19477 -0.950359
+vn 0.294186 -0.130243 -0.946832
+vn 0.294186 -0.130243 -0.946832
+vn 0.294186 -0.130243 -0.946832
+vn -0.659551 -0.0911437 0.746114
+vn -0.659551 -0.0911437 0.746114
+vn -0.659551 -0.0911437 0.746114
+vn -0.314043 0.22571 0.922189
+vn -0.314043 0.22571 0.922189
+vn -0.314043 0.22571 0.922189
+vn -0.296726 0.240888 0.924081
+vn -0.296726 0.240888 0.924081
+vn -0.296726 0.240888 0.924081
+vn -0.770782 -0.0280648 0.63648
+vn -0.770782 -0.0280648 0.63648
+vn -0.770782 -0.0280648 0.63648
+vn -0.432664 0.127502 0.892494
+vn -0.432664 0.127502 0.892494
+vn -0.432664 0.127502 0.892494
+vn -0.36206 0.105943 0.926115
+vn -0.36206 0.105943 0.926115
+vn -0.36206 0.105943 0.926115
+vn 0.792096 -0.495685 0.356203
+vn 0.792096 -0.495685 0.356203
+vn 0.792096 -0.495685 0.356203
+vn 0.67043 -0.045044 0.740604
+vn 0.67043 -0.045044 0.740604
+vn 0.67043 -0.045044 0.740604
+vn 0.904834 -0.0902092 0.416098
+vn 0.904834 -0.0902092 0.416098
+vn 0.904834 -0.0902092 0.416098
+vn 0.378245 -0.0417317 0.924765
+vn 0.378245 -0.0417317 0.924765
+vn 0.378245 -0.0417317 0.924765
+vn 0.359095 -0.0698546 0.930683
+vn 0.359095 -0.0698546 0.930683
+vn 0.359095 -0.0698546 0.930683
+vn 0.637828 -0.0681863 0.767155
+vn 0.637828 -0.0681863 0.767155
+vn 0.637828 -0.0681863 0.767155
+vn 0.299755 -0.210951 0.930401
+vn 0.299755 -0.210951 0.930401
+vn 0.299755 -0.210951 0.930401
+vn 0.181888 -0.0740975 0.980523
+vn 0.181888 -0.0740975 0.980523
+vn 0.181888 -0.0740975 0.980523
+vn 0.349277 -0.497579 0.793991
+vn 0.349277 -0.497579 0.793991
+vn 0.349277 -0.497579 0.793991
+vn -0.71998 -0.253041 0.646219
+vn -0.71998 -0.253041 0.646219
+vn -0.71998 -0.253041 0.646219
+vn -0.32875 -0.181148 0.926881
+vn -0.32875 -0.181148 0.926881
+vn -0.32875 -0.181148 0.926881
+vn 6.24849e-05 1 7.4712e-05
+vn 6.24849e-05 1 7.4712e-05
+vn 6.24849e-05 1 7.4712e-05
+vn -0.0104783 0.465242 0.885121
+vn -0.0104783 0.465242 0.885121
+vn -0.0104783 0.465242 0.885121
+vn -0.0998905 0.385017 0.917488
+vn -0.0998905 0.385017 0.917488
+vn -0.0998905 0.385017 0.917488
+vn -0.981084 -0.000846339 0.193579
+vn -0.981084 -0.000846339 0.193579
+vn -0.981084 -0.000846339 0.193579
+vn 0.322932 0.0289884 -0.945978
+vn 0.322932 0.0289884 -0.945978
+vn 0.322932 0.0289884 -0.945978
+vn 0.275729 -0.0599119 -0.959367
+vn 0.275729 -0.0599119 -0.959367
+vn 0.275729 -0.0599119 -0.959367
+vn -0.000669166 1 0.000778916
+vn -0.000669166 1 0.000778916
+vn -0.000669166 1 0.000778916
+vn 0.00113147 0.999998 -0.00160666
+vn 0.00113147 0.999998 -0.00160666
+vn 0.00113147 0.999998 -0.00160666
+vn 0.0526028 -0.0340405 -0.998035
+vn 0.0526028 -0.0340405 -0.998035
+vn 0.0526028 -0.0340405 -0.998035
+vn 0.337001 -0.0765963 -0.938383
+vn 0.337001 -0.0765963 -0.938383
+vn 0.337001 -0.0765963 -0.938383
+vn 0.000161887 1 0.000112692
+vn 0.000161887 1 0.000112692
+vn 0.000161887 1 0.000112692
+vn 0.432537 0.0302337 -0.901109
+vn 0.432537 0.0302337 -0.901109
+vn 0.432537 0.0302337 -0.901109
+vn 0.543237 0.170399 -0.822105
+vn 0.543237 0.170399 -0.822105
+vn 0.543237 0.170399 -0.822105
+vn 0.84998 0.524896 0.0449387
+vn 0.84998 0.524896 0.0449387
+vn 0.84998 0.524896 0.0449387
+vn 0.315156 -0.106006 -0.943101
+vn 0.315156 -0.106006 -0.943101
+vn 0.315156 -0.106006 -0.943101
+vn 0.0436013 -0.124854 -0.991217
+vn 0.0436013 -0.124854 -0.991217
+vn 0.0436013 -0.124854 -0.991217
+vn 0.509598 -0.859821 0.0319114
+vn 0.509598 -0.859821 0.0319114
+vn 0.509598 -0.859821 0.0319114
+vn 0.337539 -0.923355 0.182983
+vn 0.337539 -0.923355 0.182983
+vn 0.337539 -0.923355 0.182983
+vn 0.46932 -0.825683 0.313028
+vn 0.46932 -0.825683 0.313028
+vn 0.46932 -0.825683 0.313028
+vn 0.853554 -0.519865 0.0344383
+vn 0.853554 -0.519865 0.0344383
+vn 0.853554 -0.519865 0.0344383
+vn -0.592291 -0.0051051 0.805708
+vn -0.592291 -0.0051051 0.805708
+vn -0.592291 -0.0051051 0.805708
+vn -0.00129003 0.999996 -0.00256195
+vn -0.00129003 0.999996 -0.00256195
+vn -0.00129003 0.999996 -0.00256195
+vn -0.635748 -0.0527704 0.77009
+vn -0.635748 -0.0527704 0.77009
+vn -0.635748 -0.0527704 0.77009
+vn -0.56413 -0.74927 -0.346916
+vn -0.56413 -0.74927 -0.346916
+vn -0.56413 -0.74927 -0.346916
+vn -0.340419 -0.096248 0.935335
+vn -0.340419 -0.096248 0.935335
+vn -0.340419 -0.096248 0.935335
+vn 0.910139 0.230095 0.344533
+vn 0.910139 0.230095 0.344533
+vn 0.910139 0.230095 0.344533
+vn 0.90716 0.225568 0.355219
+vn 0.90716 0.225568 0.355219
+vn 0.90716 0.225568 0.355219
+vn 0.894648 -0.401271 0.196435
+vn 0.894648 -0.401271 0.196435
+vn 0.894648 -0.401271 0.196435
+vn 0.84629 -0.486203 0.217716
+vn 0.84629 -0.486203 0.217716
+vn 0.84629 -0.486203 0.217716
+vn 0.920947 -0.31587 0.228216
+vn 0.920947 -0.31587 0.228216
+vn 0.920947 -0.31587 0.228216
+vn 0.897433 -0.0816482 0.43353
+vn 0.897433 -0.0816482 0.43353
+vn 0.897433 -0.0816482 0.43353
+vn 0.975665 -0.118021 0.184796
+vn 0.975665 -0.118021 0.184796
+vn 0.975665 -0.118021 0.184796
+vn -0.224768 0.289499 0.930414
+vn -0.224768 0.289499 0.930414
+vn -0.224768 0.289499 0.930414
+vn 0.138836 0.372054 0.917769
+vn 0.138836 0.372054 0.917769
+vn 0.138836 0.372054 0.917769
+vn -0.0869366 -0.0995032 0.991232
+vn -0.0869366 -0.0995032 0.991232
+vn -0.0869366 -0.0995032 0.991232
+vn 0.241907 0.0742276 0.967456
+vn 0.241907 0.0742276 0.967456
+vn 0.241907 0.0742276 0.967456
+vn -0.640064 -0.357762 0.679945
+vn -0.640064 -0.357762 0.679945
+vn -0.640064 -0.357762 0.679945
+vn -0.627629 -0.423641 0.653154
+vn -0.627629 -0.423641 0.653154
+vn -0.627629 -0.423641 0.653154
+vn -0.742224 -0.509102 0.435796
+vn -0.742224 -0.509102 0.435796
+vn -0.742224 -0.509102 0.435796
+vn -0.318501 -0.947096 0.0395826
+vn -0.318501 -0.947096 0.0395826
+vn -0.318501 -0.947096 0.0395826
+vn 0.263076 -0.939008 0.221482
+vn 0.263076 -0.939008 0.221482
+vn 0.263076 -0.939008 0.221482
+vn -8.2933e-05 1 0.000823141
+vn -8.2933e-05 1 0.000823141
+vn -8.2933e-05 1 0.000823141
+vn -0.000156772 1 0.0005084
+vn -0.000156772 1 0.0005084
+vn -0.000156772 1 0.0005084
+vn -4.68832e-05 0.999999 0.00114456
+vn -4.68832e-05 0.999999 0.00114456
+vn -4.68832e-05 0.999999 0.00114456
+vn 0.265148 -0.0121105 -0.964132
+vn 0.265148 -0.0121105 -0.964132
+vn 0.265148 -0.0121105 -0.964132
+vn -1.46708e-05 1 -1.80317e-05
+vn -1.46708e-05 1 -1.80317e-05
+vn -1.46708e-05 1 -1.80317e-05
+vn -5.5139e-05 1 0.000121657
+vn -5.5139e-05 1 0.000121657
+vn -5.5139e-05 1 0.000121657
+vn 0.0670937 -0.387387 -0.919472
+vn 0.0670937 -0.387387 -0.919472
+vn 0.0670937 -0.387387 -0.919472
+vn 0.0509625 -0.399149 -0.915469
+vn 0.0509625 -0.399149 -0.915469
+vn 0.0509625 -0.399149 -0.915469
+vn 0.120477 -0.341138 -0.932261
+vn 0.120477 -0.341138 -0.932261
+vn 0.120477 -0.341138 -0.932261
+vn 0.353382 0.662485 0.660481
+vn 0.353382 0.662485 0.660481
+vn 0.353382 0.662485 0.660481
+vn 0.78524 0.617892 0.0401037
+vn 0.78524 0.617892 0.0401037
+vn 0.78524 0.617892 0.0401037
+vn 0.722052 0.45883 -0.5178
+vn 0.722052 0.45883 -0.5178
+vn 0.722052 0.45883 -0.5178
+vn 0.635816 0.325712 -0.699749
+vn 0.635816 0.325712 -0.699749
+vn 0.635816 0.325712 -0.699749
+vn 0.990587 -0.129552 0.044192
+vn 0.990587 -0.129552 0.044192
+vn 0.990587 -0.129552 0.044192
+vn 0.951128 0.306847 0.0346335
+vn 0.951128 0.306847 0.0346335
+vn 0.951128 0.306847 0.0346335
+vn 0.955596 0.215916 0.200539
+vn 0.955596 0.215916 0.200539
+vn 0.955596 0.215916 0.200539
+vn 0.95937 0.205982 0.192824
+vn 0.95937 0.205982 0.192824
+vn 0.95937 0.205982 0.192824
+vn -0.0230483 -0.457927 -0.888691
+vn -0.0230483 -0.457927 -0.888691
+vn -0.0230483 -0.457927 -0.888691
+vn -0.353497 -0.648918 -0.673755
+vn -0.353497 -0.648918 -0.673755
+vn -0.353497 -0.648918 -0.673755
+vn -0.479611 -0.711174 -0.514009
+vn -0.479611 -0.711174 -0.514009
+vn -0.479611 -0.711174 -0.514009
+vn -0.420704 -0.686475 -0.593094
+vn -0.420704 -0.686475 -0.593094
+vn -0.420704 -0.686475 -0.593094
+vn -0.104572 -0.508096 -0.854929
+vn -0.104572 -0.508096 -0.854929
+vn -0.104572 -0.508096 -0.854929
+vn 0.0502835 -0.0357879 -0.998094
+vn 0.0502835 -0.0357879 -0.998094
+vn 0.0502835 -0.0357879 -0.998094
+vn 0.953802 -0.298466 0.0343429
+vn 0.953802 -0.298466 0.0343429
+vn 0.953802 -0.298466 0.0343429
+vn 0.344726 -0.937514 0.0472484
+vn 0.344726 -0.937514 0.0472484
+vn 0.344726 -0.937514 0.0472484
+vn 0.274491 -0.157632 -0.948582
+vn 0.274491 -0.157632 -0.948582
+vn 0.274491 -0.157632 -0.948582
+vn -0.685819 -0.697586 0.207428
+vn -0.685819 -0.697586 0.207428
+vn -0.685819 -0.697586 0.207428
+vn -0.925603 -0.150636 0.347228
+vn -0.925603 -0.150636 0.347228
+vn -0.925603 -0.150636 0.347228
+vn -0.80197 -0.0956227 0.589662
+vn -0.80197 -0.0956227 0.589662
+vn -0.80197 -0.0956227 0.589662
+vn -0.92578 -0.219123 -0.308086
+vn -0.92578 -0.219123 -0.308086
+vn -0.92578 -0.219123 -0.308086
+vn -0.9143 -0.248632 -0.319746
+vn -0.9143 -0.248632 -0.319746
+vn -0.9143 -0.248632 -0.319746
+vn -0.627602 -0.775227 -0.0716766
+vn -0.627602 -0.775227 -0.0716766
+vn -0.627602 -0.775227 -0.0716766
+vn -0.594357 -0.761455 -0.258703
+vn -0.594357 -0.761455 -0.258703
+vn -0.594357 -0.761455 -0.258703
+vn -0.62705 -0.777971 0.0396204
+vn -0.62705 -0.777971 0.0396204
+vn -0.62705 -0.777971 0.0396204
+vn -0.369942 -0.0497088 0.927724
+vn -0.369942 -0.0497088 0.927724
+vn -0.369942 -0.0497088 0.927724
+vn 0.837552 0.509056 0.198416
+vn 0.837552 0.509056 0.198416
+vn 0.837552 0.509056 0.198416
+vn 0.901153 -0.301828 0.311164
+vn 0.901153 -0.301828 0.311164
+vn 0.901153 -0.301828 0.311164
+vn -0.171824 0.0791864 0.98194
+vn -0.171824 0.0791864 0.98194
+vn -0.171824 0.0791864 0.98194
+vn 0.159492 0.165057 0.973303
+vn 0.159492 0.165057 0.973303
+vn 0.159492 0.165057 0.973303
+vn 0.139732 0.164035 0.976508
+vn 0.139732 0.164035 0.976508
+vn 0.139732 0.164035 0.976508
+vn 0.361069 0.110632 0.925953
+vn 0.361069 0.110632 0.925953
+vn 0.361069 0.110632 0.925953
+vn 0.347141 0.124193 0.929553
+vn 0.347141 0.124193 0.929553
+vn 0.347141 0.124193 0.929553
+vn 0.239843 0.268921 0.932822
+vn 0.239843 0.268921 0.932822
+vn 0.239843 0.268921 0.932822
+vn -0.0807329 -0.134947 0.987558
+vn -0.0807329 -0.134947 0.987558
+vn -0.0807329 -0.134947 0.987558
+vn 0.233552 -0.0327255 0.971793
+vn 0.233552 -0.0327255 0.971793
+vn 0.233552 -0.0327255 0.971793
+vn -0.0875705 -0.373313 0.923563
+vn -0.0875705 -0.373313 0.923563
+vn -0.0875705 -0.373313 0.923563
+vn -0.153958 -0.653607 0.741009
+vn -0.153958 -0.653607 0.741009
+vn -0.153958 -0.653607 0.741009
+vn -0.236048 -0.290184 0.927402
+vn -0.236048 -0.290184 0.927402
+vn -0.236048 -0.290184 0.927402
+vn -0.208112 -0.295331 0.932453
+vn -0.208112 -0.295331 0.932453
+vn -0.208112 -0.295331 0.932453
+vn -0.289171 -0.956185 0.0457228
+vn -0.289171 -0.956185 0.0457228
+vn -0.289171 -0.956185 0.0457228
+vn 0.390203 -0.0139469 -0.920623
+vn 0.390203 -0.0139469 -0.920623
+vn 0.390203 -0.0139469 -0.920623
+vn -0.231509 0.0118284 -0.972761
+vn -0.231509 0.0118284 -0.972761
+vn -0.231509 0.0118284 -0.972761
+vn -0.998629 -0.0410166 0.0325127
+vn -0.998629 -0.0410166 0.0325127
+vn -0.998629 -0.0410166 0.0325127
+vn -0.970779 -0.186738 -0.150722
+vn -0.970779 -0.186738 -0.150722
+vn -0.970779 -0.186738 -0.150722
+vn 0.000429252 0.999999 -0.00103866
+vn 0.000429252 0.999999 -0.00103866
+vn 0.000429252 0.999999 -0.00103866
+vn 0.0395562 -0.130242 -0.990693
+vn 0.0395562 -0.130242 -0.990693
+vn 0.0395562 -0.130242 -0.990693
+vn 0.182002 -0.982769 0.0322669
+vn 0.182002 -0.982769 0.0322669
+vn 0.182002 -0.982769 0.0322669
+vn 0.516117 0.715777 0.470411
+vn 0.516117 0.715777 0.470411
+vn 0.516117 0.715777 0.470411
+vn 0.676492 0.684892 0.270707
+vn 0.676492 0.684892 0.270707
+vn 0.676492 0.684892 0.270707
+vn 0.715059 0.669609 0.200783
+vn 0.715059 0.669609 0.200783
+vn 0.715059 0.669609 0.200783
+vn 0.0171029 0.345779 0.93816
+vn 0.0171029 0.345779 0.93816
+vn 0.0171029 0.345779 0.93816
+vn 0.862032 0.505204 0.0408538
+vn 0.862032 0.505204 0.0408538
+vn 0.862032 0.505204 0.0408538
+vn 0.997748 0.059603 0.0307649
+vn 0.997748 0.059603 0.0307649
+vn 0.997748 0.059603 0.0307649
+vn 0.00686554 -0.998883 0.046751
+vn 0.00686554 -0.998883 0.046751
+vn 0.00686554 -0.998883 0.046751
+vn -0.565353 -0.431874 -0.702752
+vn -0.565353 -0.431874 -0.702752
+vn -0.565353 -0.431874 -0.702752
+vn -0.389095 -0.0919214 -0.9166
+vn -0.389095 -0.0919214 -0.9166
+vn -0.389095 -0.0919214 -0.9166
+vn -0.195536 -0.570931 -0.797373
+vn -0.195536 -0.570931 -0.797373
+vn -0.195536 -0.570931 -0.797373
+vn -0.35623 -0.428863 -0.830167
+vn -0.35623 -0.428863 -0.830167
+vn -0.35623 -0.428863 -0.830167
+vn 0.916634 -0.397005 0.0465714
+vn 0.916634 -0.397005 0.0465714
+vn 0.916634 -0.397005 0.0465714
+vn 0.990047 -0.133365 0.0449584
+vn 0.990047 -0.133365 0.0449584
+vn 0.990047 -0.133365 0.0449584
+vn -0.826083 -0.432994 0.360699
+vn -0.826083 -0.432994 0.360699
+vn -0.826083 -0.432994 0.360699
+vn -0.741816 -0.518056 0.425825
+vn -0.741816 -0.518056 0.425825
+vn -0.741816 -0.518056 0.425825
+vn -0.967821 -0.127019 0.21723
+vn -0.967821 -0.127019 0.21723
+vn -0.967821 -0.127019 0.21723
+vn -0.849241 -0.202532 0.487617
+vn -0.849241 -0.202532 0.487617
+vn -0.849241 -0.202532 0.487617
+vn -0.828098 -0.11732 0.54817
+vn -0.828098 -0.11732 0.54817
+vn -0.828098 -0.11732 0.54817
+vn -0.675957 -0.115303 0.727865
+vn -0.675957 -0.115303 0.727865
+vn -0.675957 -0.115303 0.727865
+vn -0.889455 -0.110325 0.443507
+vn -0.889455 -0.110325 0.443507
+vn -0.889455 -0.110325 0.443507
+vn -0.803841 -0.0469373 0.592989
+vn -0.803841 -0.0469373 0.592989
+vn -0.803841 -0.0469373 0.592989
+vn -0.953198 -0.148877 0.263152
+vn -0.953198 -0.148877 0.263152
+vn -0.953198 -0.148877 0.263152
+vn -0.972999 -0.0850842 0.214553
+vn -0.972999 -0.0850842 0.214553
+vn -0.972999 -0.0850842 0.214553
+vn -0.909784 -0.18756 -0.37029
+vn -0.909784 -0.18756 -0.37029
+vn -0.909784 -0.18756 -0.37029
+vn -0.153858 -0.0520368 0.986722
+vn -0.153858 -0.0520368 0.986722
+vn -0.153858 -0.0520368 0.986722
+vn -0.359957 0.0964426 0.927971
+vn -0.359957 0.0964426 0.927971
+vn -0.359957 0.0964426 0.927971
+vn 0.844268 0.493382 0.20925
+vn 0.844268 0.493382 0.20925
+vn 0.844268 0.493382 0.20925
+vn 0.974821 -0.0640133 0.213603
+vn 0.974821 -0.0640133 0.213603
+vn 0.974821 -0.0640133 0.213603
+vn -0.0772429 0.182489 0.980169
+vn -0.0772429 0.182489 0.980169
+vn -0.0772429 0.182489 0.980169
+vn -0.114394 0.178472 0.977273
+vn -0.114394 0.178472 0.977273
+vn -0.114394 0.178472 0.977273
+vn 0.293292 0.247834 0.923341
+vn 0.293292 0.247834 0.923341
+vn 0.293292 0.247834 0.923341
+vn 0.516191 0.433651 0.738575
+vn 0.516191 0.433651 0.738575
+vn 0.516191 0.433651 0.738575
+vn 0.208544 -0.652596 0.728442
+vn 0.208544 -0.652596 0.728442
+vn 0.208544 -0.652596 0.728442
+vn 0.294005 -0.851754 0.433678
+vn 0.294005 -0.851754 0.433678
+vn 0.294005 -0.851754 0.433678
+vn 0.247043 -0.908285 0.337622
+vn 0.247043 -0.908285 0.337622
+vn 0.247043 -0.908285 0.337622
+vn 0.226499 -0.321181 0.919533
+vn 0.226499 -0.321181 0.919533
+vn 0.226499 -0.321181 0.919533
+vn 0.154743 -0.327459 0.932108
+vn 0.154743 -0.327459 0.932108
+vn 0.154743 -0.327459 0.932108
+vn -0.0294828 -0.698159 0.715335
+vn -0.0294828 -0.698159 0.715335
+vn -0.0294828 -0.698159 0.715335
+vn 0.100439 -0.623946 0.774986
+vn 0.100439 -0.623946 0.774986
+vn 0.100439 -0.623946 0.774986
+vn -0.29104 -0.933111 0.211186
+vn -0.29104 -0.933111 0.211186
+vn -0.29104 -0.933111 0.211186
+vn -0.528468 -0.847816 0.0439318
+vn -0.528468 -0.847816 0.0439318
+vn -0.528468 -0.847816 0.0439318
+vn -0.504084 -0.862733 0.0398936
+vn -0.504084 -0.862733 0.0398936
+vn -0.504084 -0.862733 0.0398936
+vn -0.0512698 -0.970635 0.235028
+vn -0.0512698 -0.970635 0.235028
+vn -0.0512698 -0.970635 0.235028
+vn -0.355575 -0.63006 0.690355
+vn -0.355575 -0.63006 0.690355
+vn -0.355575 -0.63006 0.690355
+vn -0.469065 -0.533434 0.703865
+vn -0.469065 -0.533434 0.703865
+vn -0.469065 -0.533434 0.703865
+vn -0.438385 -0.538657 0.719491
+vn -0.438385 -0.538657 0.719491
+vn -0.438385 -0.538657 0.719491
+vn 0.124757 -0.0933961 -0.987782
+vn 0.124757 -0.0933961 -0.987782
+vn 0.124757 -0.0933961 -0.987782
+vn -0.958409 -0.0491455 0.281135
+vn -0.958409 -0.0491455 0.281135
+vn -0.958409 -0.0491455 0.281135
+vn -0.923067 -0.139261 -0.358544
+vn -0.923067 -0.139261 -0.358544
+vn -0.923067 -0.139261 -0.358544
+vn -0.843493 -0.00127896 -0.537139
+vn -0.843493 -0.00127896 -0.537139
+vn -0.843493 -0.00127896 -0.537139
+vn 0.127111 -0.0934325 -0.987478
+vn 0.127111 -0.0934325 -0.987478
+vn 0.127111 -0.0934325 -0.987478
+vn 0.140875 -0.187946 -0.972024
+vn 0.140875 -0.187946 -0.972024
+vn 0.140875 -0.187946 -0.972024
+vn 0.644852 0.189479 0.740449
+vn 0.644852 0.189479 0.740449
+vn 0.644852 0.189479 0.740449
+vn 0.636663 0.195881 0.745849
+vn 0.636663 0.195881 0.745849
+vn 0.636663 0.195881 0.745849
+vn 0.0196166 -0.981762 0.189097
+vn 0.0196166 -0.981762 0.189097
+vn 0.0196166 -0.981762 0.189097
+vn -0.0583614 -0.997665 0.0354689
+vn -0.0583614 -0.997665 0.0354689
+vn -0.0583614 -0.997665 0.0354689
+vn -0.557996 -0.302653 -0.772684
+vn -0.557996 -0.302653 -0.772684
+vn -0.557996 -0.302653 -0.772684
+vn -0.39366 -0.554263 -0.733365
+vn -0.39366 -0.554263 -0.733365
+vn -0.39366 -0.554263 -0.733365
+vn -0.470666 -0.0258256 -0.881934
+vn -0.470666 -0.0258256 -0.881934
+vn -0.470666 -0.0258256 -0.881934
+vn 0.335834 -0.94083 0.0453242
+vn 0.335834 -0.94083 0.0453242
+vn 0.335834 -0.94083 0.0453242
+vn -0.921865 -0.386906 -0.0216293
+vn -0.921865 -0.386906 -0.0216293
+vn -0.921865 -0.386906 -0.0216293
+vn -0.89562 -0.44464 -0.0126129
+vn -0.89562 -0.44464 -0.0126129
+vn -0.89562 -0.44464 -0.0126129
+vn -0.690346 -0.690098 0.217224
+vn -0.690346 -0.690098 0.217224
+vn -0.690346 -0.690098 0.217224
+vn -0.996298 -0.0718398 0.0472242
+vn -0.996298 -0.0718398 0.0472242
+vn -0.996298 -0.0718398 0.0472242
+vn -0.945686 -0.222702 0.236817
+vn -0.945686 -0.222702 0.236817
+vn -0.945686 -0.222702 0.236817
+vn -0.740291 -0.340345 0.579771
+vn -0.740291 -0.340345 0.579771
+vn -0.740291 -0.340345 0.579771
+vn -0.799499 -0.16447 0.577712
+vn -0.799499 -0.16447 0.577712
+vn -0.799499 -0.16447 0.577712
+vn -0.820623 -0.322624 -0.471691
+vn -0.820623 -0.322624 -0.471691
+vn -0.820623 -0.322624 -0.471691
+vn 0.574029 0.4173 0.704522
+vn 0.574029 0.4173 0.704522
+vn 0.574029 0.4173 0.704522
+vn 0.731743 0.516767 0.444414
+vn 0.731743 0.516767 0.444414
+vn 0.731743 0.516767 0.444414
+vn 0.818271 0.476997 0.320792
+vn 0.818271 0.476997 0.320792
+vn 0.818271 0.476997 0.320792
+vn 0.0386521 0.00210076 0.999251
+vn 0.0386521 0.00210076 0.999251
+vn 0.0386521 0.00210076 0.999251
+vn 0.04185 0.093524 0.994737
+vn 0.04185 0.093524 0.994737
+vn 0.04185 0.093524 0.994737
+vn 0.111144 -0.227757 0.967354
+vn 0.111144 -0.227757 0.967354
+vn 0.111144 -0.227757 0.967354
+vn 0.0290471 -0.231099 0.972496
+vn 0.0290471 -0.231099 0.972496
+vn 0.0290471 -0.231099 0.972496
+vn 0.0595662 -0.381083 0.92262
+vn 0.0595662 -0.381083 0.92262
+vn 0.0595662 -0.381083 0.92262
+vn -0.60625 -0.760962 0.23108
+vn -0.60625 -0.760962 0.23108
+vn -0.60625 -0.760962 0.23108
+vn -0.459745 -0.857574 0.230652
+vn -0.459745 -0.857574 0.230652
+vn -0.459745 -0.857574 0.230652
+vn -0.507912 -0.834186 0.214847
+vn -0.507912 -0.834186 0.214847
+vn -0.507912 -0.834186 0.214847
+vn -0.245679 -0.940797 0.233542
+vn -0.245679 -0.940797 0.233542
+vn -0.245679 -0.940797 0.233542
+vn -0.208163 -0.671706 0.71097
+vn -0.208163 -0.671706 0.71097
+vn -0.208163 -0.671706 0.71097
+vn -0.901404 -0.0309496 0.431872
+vn -0.901404 -0.0309496 0.431872
+vn -0.901404 -0.0309496 0.431872
+vn -1.6725e-05 1 -5.76946e-06
+vn -1.6725e-05 1 -5.76946e-06
+vn -1.6725e-05 1 -5.76946e-06
+vn -0.996823 -0.0100337 -0.0790101
+vn -0.996823 -0.0100337 -0.0790101
+vn -0.996823 -0.0100337 -0.0790101
+vn -0.988296 -0.0318313 -0.149188
+vn -0.988296 -0.0318313 -0.149188
+vn -0.988296 -0.0318313 -0.149188
+vn -0.994774 -0.102086 0.00180605
+vn -0.994774 -0.102086 0.00180605
+vn -0.994774 -0.102086 0.00180605
+vn -0.975722 -0.170026 -0.138047
+vn -0.975722 -0.170026 -0.138047
+vn -0.975722 -0.170026 -0.138047
+vn -0.95602 -0.208023 -0.206768
+vn -0.95602 -0.208023 -0.206768
+vn -0.95602 -0.208023 -0.206768
+vn -0.741492 -0.226306 -0.631645
+vn -0.741492 -0.226306 -0.631645
+vn -0.741492 -0.226306 -0.631645
+vn -0.804765 -0.212422 -0.554283
+vn -0.804765 -0.212422 -0.554283
+vn -0.804765 -0.212422 -0.554283
+vn -0.819573 -0.194137 -0.539083
+vn -0.819573 -0.194137 -0.539083
+vn -0.819573 -0.194137 -0.539083
+vn -0.863113 -0.10857 -0.493202
+vn -0.863113 -0.10857 -0.493202
+vn -0.863113 -0.10857 -0.493202
+vn -0.684458 0.00103634 -0.729051
+vn -0.684458 0.00103634 -0.729051
+vn -0.684458 0.00103634 -0.729051
+vn -0.800296 -0.0362054 -0.598511
+vn -0.800296 -0.0362054 -0.598511
+vn -0.800296 -0.0362054 -0.598511
+vn -0.803719 -0.0596843 -0.592008
+vn -0.803719 -0.0596843 -0.592008
+vn -0.803719 -0.0596843 -0.592008
+vn -0.343682 -0.0524203 -0.937622
+vn -0.343682 -0.0524203 -0.937622
+vn -0.343682 -0.0524203 -0.937622
+vn -0.284797 -0.0434465 -0.957603
+vn -0.284797 -0.0434465 -0.957603
+vn -0.284797 -0.0434465 -0.957603
+vn -0.481647 -0.0875936 -0.871977
+vn -0.481647 -0.0875936 -0.871977
+vn -0.481647 -0.0875936 -0.871977
+vn -0.59636 -0.215712 -0.77319
+vn -0.59636 -0.215712 -0.77319
+vn -0.59636 -0.215712 -0.77319
+vn -0.691174 -0.106563 -0.714789
+vn -0.691174 -0.106563 -0.714789
+vn -0.691174 -0.106563 -0.714789
+vn -0.973024 -0.229355 0.0248985
+vn -0.973024 -0.229355 0.0248985
+vn -0.973024 -0.229355 0.0248985
+vn -0.787385 -0.593015 0.1684
+vn -0.787385 -0.593015 0.1684
+vn -0.787385 -0.593015 0.1684
+vn -0.976509 -0.19814 0.0846802
+vn -0.976509 -0.19814 0.0846802
+vn -0.976509 -0.19814 0.0846802
+vn -0.959311 -0.199282 0.200022
+vn -0.959311 -0.199282 0.200022
+vn -0.959311 -0.199282 0.200022
+vn -0.881935 -0.205536 0.4242
+vn -0.881935 -0.205536 0.4242
+vn -0.881935 -0.205536 0.4242
+vn -0.887971 -0.216848 0.405566
+vn -0.887971 -0.216848 0.405566
+vn -0.887971 -0.216848 0.405566
+vn -0.704163 -0.174361 0.688297
+vn -0.704163 -0.174361 0.688297
+vn -0.704163 -0.174361 0.688297
+vn -0.92079 -0.0490292 0.386966
+vn -0.92079 -0.0490292 0.386966
+vn -0.92079 -0.0490292 0.386966
+vn -0.81173 -0.521153 -0.263617
+vn -0.81173 -0.521153 -0.263617
+vn -0.81173 -0.521153 -0.263617
+vn -0.800677 -0.531171 -0.277082
+vn -0.800677 -0.531171 -0.277082
+vn -0.800677 -0.531171 -0.277082
+vn 0.0138644 0.305196 0.952189
+vn 0.0138644 0.305196 0.952189
+vn 0.0138644 0.305196 0.952189
+vn 0.176878 -0.15462 0.972012
+vn 0.176878 -0.15462 0.972012
+vn 0.176878 -0.15462 0.972012
+vn -0.0109207 -0.363182 0.931654
+vn -0.0109207 -0.363182 0.931654
+vn -0.0109207 -0.363182 0.931654
+vn 0.0233442 -0.920975 0.388922
+vn 0.0233442 -0.920975 0.388922
+vn 0.0233442 -0.920975 0.388922
+vn 0.366626 -0.0433714 -0.929357
+vn 0.366626 -0.0433714 -0.929357
+vn 0.366626 -0.0433714 -0.929357
+vn -0.945791 0.00268984 -0.324766
+vn -0.945791 0.00268984 -0.324766
+vn -0.945791 0.00268984 -0.324766
+vn -0.67335 -0.194277 -0.713342
+vn -0.67335 -0.194277 -0.713342
+vn -0.67335 -0.194277 -0.713342
+vn -0.861758 -0.0919291 -0.498921
+vn -0.861758 -0.0919291 -0.498921
+vn -0.861758 -0.0919291 -0.498921
+vn -0.404452 -0.323642 -0.85538
+vn -0.404452 -0.323642 -0.85538
+vn -0.404452 -0.323642 -0.85538
+vn -0.367486 -0.193102 -0.909761
+vn -0.367486 -0.193102 -0.909761
+vn -0.367486 -0.193102 -0.909761
+vn -0.373834 -0.185505 -0.908755
+vn -0.373834 -0.185505 -0.908755
+vn -0.373834 -0.185505 -0.908755
+vn -0.701631 -0.144635 -0.697707
+vn -0.701631 -0.144635 -0.697707
+vn -0.701631 -0.144635 -0.697707
+vn -0.683378 -0.128792 -0.718615
+vn -0.683378 -0.128792 -0.718615
+vn -0.683378 -0.128792 -0.718615
+vn -0.803313 -0.157488 -0.574357
+vn -0.803313 -0.157488 -0.574357
+vn -0.803313 -0.157488 -0.574357
+vn -0.988187 -0.151758 0.0213617
+vn -0.988187 -0.151758 0.0213617
+vn -0.988187 -0.151758 0.0213617
+vn -0.83499 -0.543311 -0.0872002
+vn -0.83499 -0.543311 -0.0872002
+vn -0.83499 -0.543311 -0.0872002
+vn -0.903885 -0.0320058 -0.426577
+vn -0.903885 -0.0320058 -0.426577
+vn -0.903885 -0.0320058 -0.426577
+vn -0.175044 -0.433667 -0.883907
+vn -0.175044 -0.433667 -0.883907
+vn -0.175044 -0.433667 -0.883907
+vn -0.170769 -0.235246 -0.956816
+vn -0.170769 -0.235246 -0.956816
+vn -0.170769 -0.235246 -0.956816
+vn -0.539293 -0.135863 -0.831087
+vn -0.539293 -0.135863 -0.831087
+vn -0.539293 -0.135863 -0.831087
+vn -0.618702 -0.0443945 -0.784371
+vn -0.618702 -0.0443945 -0.784371
+vn -0.618702 -0.0443945 -0.784371
+vn -0.522465 -0.0517567 -0.851089
+vn -0.522465 -0.0517567 -0.851089
+vn -0.522465 -0.0517567 -0.851089
+vn -0.989886 -0.137325 0.0356117
+vn -0.989886 -0.137325 0.0356117
+vn -0.989886 -0.137325 0.0356117
+vn -0.9547 -0.115835 -0.274099
+vn -0.9547 -0.115835 -0.274099
+vn -0.9547 -0.115835 -0.274099
+vn -0.802359 -0.59385 -0.0596767
+vn -0.802359 -0.59385 -0.0596767
+vn -0.802359 -0.59385 -0.0596767
+vn -0.140146 -0.0583307 -0.988411
+vn -0.140146 -0.0583307 -0.988411
+vn -0.140146 -0.0583307 -0.988411
+vn -0.0803634 -0.0601598 -0.994949
+vn -0.0803634 -0.0601598 -0.994949
+vn -0.0803634 -0.0601598 -0.994949
+vn -0.72315 -0.502592 -0.473768
+vn -0.72315 -0.502592 -0.473768
+vn -0.72315 -0.502592 -0.473768
+vn -0.753848 -0.477238 -0.451617
+vn -0.753848 -0.477238 -0.451617
+vn -0.753848 -0.477238 -0.451617
+vn -0.498583 -0.171237 -0.84976
+vn -0.498583 -0.171237 -0.84976
+vn -0.498583 -0.171237 -0.84976
+vn -0.203031 -0.139494 -0.969185
+vn -0.203031 -0.139494 -0.969185
+vn -0.203031 -0.139494 -0.969185
+vn -0.866642 -0.457656 0.198702
+vn -0.866642 -0.457656 0.198702
+vn -0.866642 -0.457656 0.198702
+vn -0.870263 -0.444526 0.212221
+vn -0.870263 -0.444526 0.212221
+vn -0.870263 -0.444526 0.212221
+vn -0.96403 -0.0296515 -0.264134
+vn -0.96403 -0.0296515 -0.264134
+vn -0.96403 -0.0296515 -0.264134
+vn -0.970603 -0.120765 -0.208197
+vn -0.970603 -0.120765 -0.208197
+vn -0.970603 -0.120765 -0.208197
+vn -0.944912 -0.0718822 -0.319334
+vn -0.944912 -0.0718822 -0.319334
+vn -0.944912 -0.0718822 -0.319334
+vn -0.90482 -0.0599106 -0.421558
+vn -0.90482 -0.0599106 -0.421558
+vn -0.90482 -0.0599106 -0.421558
+vn -0.309672 -0.148995 -0.939097
+vn -0.309672 -0.148995 -0.939097
+vn -0.309672 -0.148995 -0.939097
+vn -0.175003 -0.0845341 -0.980932
+vn -0.175003 -0.0845341 -0.980932
+vn -0.175003 -0.0845341 -0.980932
+vn -0.986003 -0.0978831 -0.13497
+vn -0.986003 -0.0978831 -0.13497
+vn -0.986003 -0.0978831 -0.13497
+vn -0.09183 -0.198921 -0.975704
+vn -0.09183 -0.198921 -0.975704
+vn -0.09183 -0.198921 -0.975704
+vn 0.00637169 -0.224272 -0.974506
+vn 0.00637169 -0.224272 -0.974506
+vn 0.00637169 -0.224272 -0.974506
+vn -0.623344 -0.468712 -0.625901
+vn -0.623344 -0.468712 -0.625901
+vn -0.623344 -0.468712 -0.625901
+vn -0.628962 -0.504304 -0.591679
+vn -0.628962 -0.504304 -0.591679
+vn -0.628962 -0.504304 -0.591679
+vn -0.101624 -0.16668 -0.98076
+vn -0.101624 -0.16668 -0.98076
+vn -0.101624 -0.16668 -0.98076
+
+# Mesh '<STL_BINARY>' with 300 faces
+g <STL_BINARY>
+usemtl DefaultMaterial
+f  1//1 2//2 3//3
+f  4//4 5//5 6//6
+f  7//7 8//8 9//9
+f  10//10 11//11 12//12
+f  13//13 14//14 15//15
+f  16//16 17//17 18//18
+f  19//19 20//20 21//21
+f  22//22 23//23 24//24
+f  25//25 26//26 27//27
+f  28//28 29//29 30//30
+f  31//31 32//32 33//33
+f  34//34 35//35 36//36
+f  37//37 38//38 39//39
+f  40//40 41//41 42//42
+f  43//43 44//44 45//45
+f  46//46 47//47 48//48
+f  49//49 50//50 51//51
+f  52//52 53//53 54//54
+f  55//55 56//56 57//57
+f  58//58 59//59 60//60
+f  61//61 62//62 63//63
+f  64//64 65//65 66//66
+f  67//67 68//68 69//69
+f  70//70 71//71 72//72
+f  73//73 74//74 75//75
+f  76//76 77//77 78//78
+f  79//79 80//80 81//81
+f  82//82 83//83 84//84
+f  85//85 86//86 87//87
+f  88//88 89//89 90//90
+f  91//91 92//92 93//93
+f  94//94 95//95 96//96
+f  97//97 98//98 99//99
+f  100//100 101//101 102//102
+f  103//103 104//104 105//105
+f  106//106 107//107 108//108
+f  109//109 110//110 111//111
+f  112//112 113//113 114//114
+f  115//115 116//116 117//117
+f  118//118 119//119 120//120
+f  121//121 122//122 123//123
+f  124//124 125//125 126//126
+f  127//127 128//128 129//129
+f  130//130 131//131 132//132
+f  133//133 134//134 135//135
+f  136//136 137//137 138//138
+f  139//139 140//140 141//141
+f  142//142 143//143 144//144
+f  145//145 146//146 147//147
+f  148//148 149//149 150//150
+f  151//151 152//152 153//153
+f  154//154 155//155 156//156
+f  157//157 158//158 159//159
+f  160//160 161//161 162//162
+f  163//163 164//164 165//165
+f  166//166 167//167 168//168
+f  169//169 170//170 171//171
+f  172//172 173//173 174//174
+f  175//175 176//176 177//177
+f  178//178 179//179 180//180
+f  181//181 182//182 183//183
+f  184//184 185//185 186//186
+f  187//187 188//188 189//189
+f  190//190 191//191 192//192
+f  193//193 194//194 195//195
+f  196//196 197//197 198//198
+f  199//199 200//200 201//201
+f  202//202 203//203 204//204
+f  205//205 206//206 207//207
+f  208//208 209//209 210//210
+f  211//211 212//212 213//213
+f  214//214 215//215 216//216
+f  217//217 218//218 219//219
+f  220//220 221//221 222//222
+f  223//223 224//224 225//225
+f  226//226 227//227 228//228
+f  229//229 230//230 231//231
+f  232//232 233//233 234//234
+f  235//235 236//236 237//237
+f  238//238 239//239 240//240
+f  241//241 242//242 243//243
+f  244//244 245//245 246//246
+f  247//247 248//248 249//249
+f  250//250 251//251 252//252
+f  253//253 254//254 255//255
+f  256//256 257//257 258//258
+f  259//259 260//260 261//261
+f  262//262 263//263 264//264
+f  265//265 266//266 267//267
+f  268//268 269//269 270//270
+f  271//271 272//272 273//273
+f  274//274 275//275 276//276
+f  277//277 278//278 279//279
+f  280//280 281//281 282//282
+f  283//283 284//284 285//285
+f  286//286 287//287 288//288
+f  289//289 290//290 291//291
+f  292//292 293//293 294//294
+f  295//295 296//296 297//297
+f  298//298 299//299 300//300
+f  301//301 302//302 303//303
+f  304//304 305//305 306//306
+f  307//307 308//308 309//309
+f  310//310 311//311 312//312
+f  313//313 314//314 315//315
+f  316//316 317//317 318//318
+f  319//319 320//320 321//321
+f  322//322 323//323 324//324
+f  325//325 326//326 327//327
+f  328//328 329//329 330//330
+f  331//331 332//332 333//333
+f  334//334 335//335 336//336
+f  337//337 338//338 339//339
+f  340//340 341//341 342//342
+f  343//343 344//344 345//345
+f  346//346 347//347 348//348
+f  349//349 350//350 351//351
+f  352//352 353//353 354//354
+f  355//355 356//356 357//357
+f  358//358 359//359 360//360
+f  361//361 362//362 363//363
+f  364//364 365//365 366//366
+f  367//367 368//368 369//369
+f  370//370 371//371 372//372
+f  373//373 374//374 375//375
+f  376//376 377//377 378//378
+f  379//379 380//380 381//381
+f  382//382 383//383 384//384
+f  385//385 386//386 387//387
+f  388//388 389//389 390//390
+f  391//391 392//392 393//393
+f  394//394 395//395 396//396
+f  397//397 398//398 399//399
+f  400//400 401//401 402//402
+f  403//403 404//404 405//405
+f  406//406 407//407 408//408
+f  409//409 410//410 411//411
+f  412//412 413//413 414//414
+f  415//415 416//416 417//417
+f  418//418 419//419 420//420
+f  421//421 422//422 423//423
+f  424//424 425//425 426//426
+f  427//427 428//428 429//429
+f  430//430 431//431 432//432
+f  433//433 434//434 435//435
+f  436//436 437//437 438//438
+f  439//439 440//440 441//441
+f  442//442 443//443 444//444
+f  445//445 446//446 447//447
+f  448//448 449//449 450//450
+f  451//451 452//452 453//453
+f  454//454 455//455 456//456
+f  457//457 458//458 459//459
+f  460//460 461//461 462//462
+f  463//463 464//464 465//465
+f  466//466 467//467 468//468
+f  469//469 470//470 471//471
+f  472//472 473//473 474//474
+f  475//475 476//476 477//477
+f  478//478 479//479 480//480
+f  481//481 482//482 483//483
+f  484//484 485//485 486//486
+f  487//487 488//488 489//489
+f  490//490 491//491 492//492
+f  493//493 494//494 495//495
+f  496//496 497//497 498//498
+f  499//499 500//500 501//501
+f  502//502 503//503 504//504
+f  505//505 506//506 507//507
+f  508//508 509//509 510//510
+f  511//511 512//512 513//513
+f  514//514 515//515 516//516
+f  517//517 518//518 519//519
+f  520//520 521//521 522//522
+f  523//523 524//524 525//525
+f  526//526 527//527 528//528
+f  529//529 530//530 531//531
+f  532//532 533//533 534//534
+f  535//535 536//536 537//537
+f  538//538 539//539 540//540
+f  541//541 542//542 543//543
+f  544//544 545//545 546//546
+f  547//547 548//548 549//549
+f  550//550 551//551 552//552
+f  553//553 554//554 555//555
+f  556//556 557//557 558//558
+f  559//559 560//560 561//561
+f  562//562 563//563 564//564
+f  565//565 566//566 567//567
+f  568//568 569//569 570//570
+f  571//571 572//572 573//573
+f  574//574 575//575 576//576
+f  577//577 578//578 579//579
+f  580//580 581//581 582//582
+f  583//583 584//584 585//585
+f  586//586 587//587 588//588
+f  589//589 590//590 591//591
+f  592//592 593//593 594//594
+f  595//595 596//596 597//597
+f  598//598 599//599 600//600
+f  601//601 602//602 603//603
+f  604//604 605//605 606//606
+f  607//607 608//608 609//609
+f  610//610 611//611 612//612
+f  613//613 614//614 615//615
+f  616//616 617//617 618//618
+f  619//619 620//620 621//621
+f  622//622 623//623 624//624
+f  625//625 626//626 627//627
+f  628//628 629//629 630//630
+f  631//631 632//632 633//633
+f  634//634 635//635 636//636
+f  637//637 638//638 639//639
+f  640//640 641//641 642//642
+f  643//643 644//644 645//645
+f  646//646 647//647 648//648
+f  649//649 650//650 651//651
+f  652//652 653//653 654//654
+f  655//655 656//656 657//657
+f  658//658 659//659 660//660
+f  661//661 662//662 663//663
+f  664//664 665//665 666//666
+f  667//667 668//668 669//669
+f  670//670 671//671 672//672
+f  673//673 674//674 675//675
+f  676//676 677//677 678//678
+f  679//679 680//680 681//681
+f  682//682 683//683 684//684
+f  685//685 686//686 687//687
+f  688//688 689//689 690//690
+f  691//691 692//692 693//693
+f  694//694 695//695 696//696
+f  697//697 698//698 699//699
+f  700//700 701//701 702//702
+f  703//703 704//704 705//705
+f  706//706 707//707 708//708
+f  709//709 710//710 711//711
+f  712//712 713//713 714//714
+f  715//715 716//716 717//717
+f  718//718 719//719 720//720
+f  721//721 722//722 723//723
+f  724//724 725//725 726//726
+f  727//727 728//728 729//729
+f  730//730 731//731 732//732
+f  733//733 734//734 735//735
+f  736//736 737//737 738//738
+f  739//739 740//740 741//741
+f  742//742 743//743 744//744
+f  745//745 746//746 747//747
+f  748//748 749//749 750//750
+f  751//751 752//752 753//753
+f  754//754 755//755 756//756
+f  757//757 758//758 759//759
+f  760//760 761//761 762//762
+f  763//763 764//764 765//765
+f  766//766 767//767 768//768
+f  769//769 770//770 771//771
+f  772//772 773//773 774//774
+f  775//775 776//776 777//777
+f  778//778 779//779 780//780
+f  781//781 782//782 783//783
+f  784//784 785//785 786//786
+f  787//787 788//788 789//789
+f  790//790 791//791 792//792
+f  793//793 794//794 795//795
+f  796//796 797//797 798//798
+f  799//799 800//800 801//801
+f  802//802 803//803 804//804
+f  805//805 806//806 807//807
+f  808//808 809//809 810//810
+f  811//811 812//812 813//813
+f  814//814 815//815 816//816
+f  817//817 818//818 819//819
+f  820//820 821//821 822//822
+f  823//823 824//824 825//825
+f  826//826 827//827 828//828
+f  829//829 830//830 831//831
+f  832//832 833//833 834//834
+f  835//835 836//836 837//837
+f  838//838 839//839 840//840
+f  841//841 842//842 843//843
+f  844//844 845//845 846//846
+f  847//847 848//848 849//849
+f  850//850 851//851 852//852
+f  853//853 854//854 855//855
+f  856//856 857//857 858//858
+f  859//859 860//860 861//861
+f  862//862 863//863 864//864
+f  865//865 866//866 867//867
+f  868//868 869//869 870//870
+f  871//871 872//872 873//873
+f  874//874 875//875 876//876
+f  877//877 878//878 879//879
+f  880//880 881//881 882//882
+f  883//883 884//884 885//885
+f  886//886 887//887 888//888
+f  889//889 890//890 891//891
+f  892//892 893//893 894//894
+f  895//895 896//896 897//897
+f  898//898 899//899 900//900
+
diff --git a/python/joltsim/assets/franka_panda/meshes/collision/link5.obj b/python/joltsim/assets/franka_panda/meshes/collision/link5.obj
new file mode 100644
index 0000000..ef7db8f
--- /dev/null
+++ b/python/joltsim/assets/franka_panda/meshes/collision/link5.obj
@@ -0,0 +1,2115 @@
+# File produced by Open Asset Import Library (http://www.assimp.sf.net)
+# (assimp v3.0.1262)
+
+mtllib link5.stl.obj.mtl
+
+# 900 vertex positions
+v  -0.0431297 0.0345984 -0.258994
+v  -0.0494913 0.104632 -0.00797341
+v  -0.0275999 0.0884093 -0.173066
+v  -0.0292369 0.0157964 0.0380748
+v  -0.0389992 0.0158124 0.0282289
+v  -0.00786015 -0.0514125 -0.216166
+v  0.0114866 0.0542361 -0.258996
+v  -0.00797034 0.0545813 -0.259003
+v  -0.000706977 0.0853749 -0.19883
+v  0.0452178 0.0158122 0.0161791
+v  0.0452456 0.101018 0.0243984
+v  0.0401474 0.0158034 0.0263116
+v  0.05258 0.0174219 -0.259
+v  0.0505261 0.103338 0.003046
+v  0.0550834 -0.00232089 -0.259005
+v  0.0550834 -0.00232089 -0.259005
+v  0.0505261 0.103338 0.003046
+v  0.0476676 0.0158614 0.00572593
+v  0.031288 0.0158058 0.0365844
+v  0.0305157 0.0989522 0.0420534
+v  0.0201633 0.0982485 0.0481919
+v  -0.0490085 0.101881 0.0147023
+v  -0.0504056 0.10394 0.00026232
+v  -0.0476623 0.0158612 0.00578372
+v  -0.0454135 0.101011 0.0238831
+v  -0.0403533 0.100177 0.0322553
+v  -0.0386603 0.108339 0.0247012
+v  -0.0389992 0.0158124 0.0282289
+v  -0.0403533 0.100177 0.0322553
+v  -0.0454135 0.101011 0.0238831
+v  -0.0431297 0.0345984 -0.258994
+v  -0.0502983 0.0223771 -0.259002
+v  -0.0494913 0.104632 -0.00797341
+v  -0.0234528 -0.0479827 -0.221382
+v  -0.0389992 0.0158124 0.0282289
+v  -0.0452524 0.0158049 0.016002
+v  0.0374091 0.0998212 0.035842
+v  0.0305157 0.0989522 0.0420534
+v  0.031288 0.0158058 0.0365844
+v  -0.0176322 0.0158056 0.0447858
+v  -0.0292369 0.0157964 0.0380748
+v  -0.00786015 -0.0514125 -0.216166
+v  -0.00464902 0.097802 0.0521683
+v  -0.0198253 0.0985332 0.0482747
+v  -0.0176322 0.0158056 0.0447858
+v  -0.00464902 0.097802 0.0521683
+v  -0.0176322 0.0158056 0.0447858
+v  -0.00265461 0.0158048 0.0479836
+v  0.0151821 0.116651 0.0355168
+v  0.0103223 0.125617 0.027241
+v  0.00744547 0.117539 0.0372639
+v  0.0495139 0.104438 -0.00803525
+v  0.05258 0.0174219 -0.259
+v  0.0434737 0.034016 -0.258998
+v  -0.0113925 0.0843027 -0.199691
+v  -0.000706977 0.0853749 -0.19883
+v  -0.00797034 0.0545813 -0.259003
+v  -0.0222302 0.0840403 -0.1947
+v  -0.00797034 0.0545813 -0.259003
+v  -0.026016 0.0489773 -0.258996
+v  -0.0452524 0.0158049 0.016002
+v  -0.0490085 0.101881 0.0147023
+v  -0.0476623 0.0158612 0.00578372
+v  -0.0157678 0.128209 0.0107058
+v  -0.0164345 0.125262 0.0250506
+v  -0.00421123 0.128983 0.0165327
+v  -0.00421123 0.128983 0.0165327
+v  -0.0164345 0.125262 0.0250506
+v  -0.00297856 0.125747 0.0289296
+v  -0.0292369 0.0157964 0.0380748
+v  -0.0341411 0.0993251 0.0390974
+v  -0.0389992 0.0158124 0.0282289
+v  -0.0253971 0.0985604 0.04545
+v  -0.027126 0.105324 0.0393822
+v  -0.0341411 0.0993251 0.0390974
+v  -0.0341411 0.0993251 0.0390974
+v  -0.0292369 0.0157964 0.0380748
+v  -0.0253971 0.0985604 0.04545
+v  0.0505261 0.103338 0.003046
+v  0.0446027 0.1093 0.00972366
+v  0.0485813 0.10181 0.015875
+v  0.0485813 0.10181 0.015875
+v  0.0476676 0.0158614 0.00572593
+v  0.0505261 0.103338 0.003046
+v  0.00570225 0.129778 0.00786264
+v  -0.00680683 0.129518 0.0113243
+v  0.00823771 0.128888 0.0147072
+v  0.0103223 0.125617 0.027241
+v  0.0202673 0.117145 0.0322446
+v  0.021609 0.124624 0.021486
+v  0.00823771 0.128888 0.0147072
+v  0.0103223 0.125617 0.027241
+v  0.021609 0.124624 0.021486
+v  -0.00297856 0.125747 0.0289296
+v  0.0103223 0.125617 0.027241
+v  -0.00421123 0.128983 0.0165327
+v  0.0271491 0.0882184 -0.175367
+v  0.0495139 0.104438 -0.00803525
+v  0.0434737 0.034016 -0.258998
+v  0.0114866 0.0542361 -0.258996
+v  0.0169703 0.0828636 -0.200849
+v  0.0309746 0.0457553 -0.259001
+v  0.0169703 0.0828636 -0.200849
+v  0.0114866 0.0542361 -0.258996
+v  0.0108505 0.0851653 -0.197911
+v  0.0101799 0.129396 -0.000721459
+v  0.0182858 0.127374 -0.00525426
+v  0.00864591 0.128414 -0.00944393
+v  0.0521465 -0.0174772 -0.243011
+v  0.0543174 -0.010114 -0.258986
+v  0.0476676 0.0158614 0.00572593
+v  0.0543174 -0.010114 -0.258986
+v  0.0550834 -0.00232089 -0.259005
+v  0.0476676 0.0158614 0.00572593
+v  0.0026027 0.105303 0.0479468
+v  0.01317 0.105957 0.0454911
+v  0.00744547 0.117539 0.0372639
+v  -0.0282014 0.123798 0.0136459
+v  -0.0329027 0.122164 0.000226109
+v  -0.0414176 0.1135 0.00759432
+v  -0.0157678 0.128209 0.0107058
+v  -0.00421123 0.128983 0.0165327
+v  -0.00680683 0.129518 0.0113243
+v  -0.014582 0.128709 0.000608123
+v  -0.00680683 0.129518 0.0113243
+v  -0.00404661 0.129904 0.00255941
+v  -0.0165431 0.127324 -0.0078957
+v  -0.014582 0.128709 0.000608123
+v  -0.00633969 0.129112 -0.00677255
+v  -0.034761 0.11653 0.0171931
+v  -0.0434734 0.108215 0.0158497
+v  -0.0386603 0.108339 0.0247012
+v  -0.0282014 0.123798 0.0136459
+v  -0.0164345 0.125262 0.0250506
+v  -0.0157678 0.128209 0.0107058
+v  -0.0282014 0.123798 0.0136459
+v  -0.0284354 0.118371 0.0235507
+v  -0.0164345 0.125262 0.0250506
+v  -0.0539719 0.0115474 -0.259007
+v  -0.0494913 0.104632 -0.00797341
+v  -0.0502983 0.0223771 -0.259002
+v  -0.0431297 0.0345984 -0.258994
+v  -0.0222302 0.0840403 -0.1947
+v  -0.026016 0.0489773 -0.258996
+v  -0.0222302 0.0840403 -0.1947
+v  -0.0113925 0.0843027 -0.199691
+v  -0.00797034 0.0545813 -0.259003
+v  0.00845737 0.0978552 0.0515797
+v  0.0026027 0.105303 0.0479468
+v  -0.00464902 0.097802 0.0521683
+v  -0.00464902 0.097802 0.0521683
+v  -0.00265461 0.0158048 0.0479836
+v  0.00845737 0.0978552 0.0515797
+v  0.00845737 0.0978552 0.0515797
+v  -0.00265461 0.0158048 0.0479836
+v  0.014791 0.0157738 0.045936
+v  -0.0234528 -0.0479827 -0.221382
+v  -0.0148123 -0.0506939 -0.219569
+v  -0.0389992 0.0158124 0.0282289
+v  -0.00786015 -0.0514125 -0.216166
+v  -0.0389992 0.0158124 0.0282289
+v  -0.0148123 -0.0506939 -0.219569
+v  -0.00514606 -0.0545972 -0.245451
+v  -0.0111501 -0.0530911 -0.233902
+v  -0.0115895 -0.0538088 -0.248529
+v  -0.0292369 0.0157964 0.0380748
+v  -0.0176322 0.0158056 0.0447858
+v  -0.0253971 0.0985604 0.04545
+v  0.0485813 0.10181 0.015875
+v  0.0452456 0.101018 0.0243984
+v  0.0452178 0.0158122 0.0161791
+v  0.0330692 0.121645 -0.00294267
+v  0.0245115 0.125729 -0.00205197
+v  0.0314263 0.122907 0.00690866
+v  0.0314263 0.122907 0.00690866
+v  0.0401915 0.115285 0.00394908
+v  0.0330692 0.121645 -0.00294267
+v  0.0330692 0.121645 -0.00294267
+v  0.0401915 0.115285 0.00394908
+v  0.0425233 0.112999 -0.00625599
+v  -0.0253971 0.0985604 0.04545
+v  -0.0176322 0.0158056 0.0447858
+v  -0.0198253 0.0985332 0.0482747
+v  -0.0198253 0.0985332 0.0482747
+v  -0.027126 0.105324 0.0393822
+v  -0.0253971 0.0985604 0.04545
+v  -0.00464902 0.097802 0.0521683
+v  -0.00800155 0.106305 0.0465022
+v  -0.0198253 0.0985332 0.0482747
+v  -0.00800155 0.106305 0.0465022
+v  -0.00464902 0.097802 0.0521683
+v  0.0026027 0.105303 0.0479468
+v  0.0026027 0.105303 0.0479468
+v  -0.000100997 0.117598 0.0381533
+v  -0.00800155 0.106305 0.0465022
+v  0.0026027 0.105303 0.0479468
+v  0.00845737 0.0978552 0.0515797
+v  0.01317 0.105957 0.0454911
+v  0.0182157 0.127911 0.00818936
+v  0.00823771 0.128888 0.0147072
+v  0.021609 0.124624 0.021486
+v  0.0182157 0.127911 0.00818936
+v  0.00570225 0.129778 0.00786264
+v  0.00823771 0.128888 0.0147072
+v  0.023166 0.0849566 -0.191089
+v  0.0434737 0.034016 -0.258998
+v  0.0309746 0.0457553 -0.259001
+v  0.0271491 0.0882184 -0.175367
+v  0.0434737 0.034016 -0.258998
+v  0.023166 0.0849566 -0.191089
+v  0.0473394 0.107777 -1.51997e-05
+v  0.0446027 0.1093 0.00972366
+v  0.0505261 0.103338 0.003046
+v  -0.000706977 0.0853749 -0.19883
+v  0.0108505 0.0851653 -0.197911
+v  0.0114866 0.0542361 -0.258996
+v  0.023166 0.0849566 -0.191089
+v  0.0309746 0.0457553 -0.259001
+v  0.0169703 0.0828636 -0.200849
+v  0.023166 0.0849566 -0.191089
+v  0.0108505 0.0851653 -0.197911
+v  0.0146662 0.0894052 -0.183272
+v  -0.00633969 0.129112 -0.00677255
+v  -0.0202999 0.089922 -0.17715
+v  -0.0165431 0.127324 -0.0078957
+v  -0.00514606 -0.0545972 -0.245451
+v  0.00313473 -0.0551279 -0.258948
+v  -0.0015008 -0.0540861 -0.234891
+v  0.0369915 -0.0408355 -0.231671
+v  0.0476676 0.0158614 0.00572593
+v  0.0452178 0.0158122 0.0161791
+v  0.026981 0.106874 0.0380555
+v  0.0202673 0.117145 0.0322446
+v  0.0207982 0.10501 0.0432091
+v  0.0207982 0.10501 0.0432091
+v  0.0202673 0.117145 0.0322446
+v  0.0151821 0.116651 0.0355168
+v  -0.014582 0.128709 0.000608123
+v  -0.0157678 0.128209 0.0107058
+v  -0.00680683 0.129518 0.0113243
+v  -0.0157678 0.128209 0.0107058
+v  -0.0209443 0.127182 0.00468544
+v  -0.0282014 0.123798 0.0136459
+v  -0.0209443 0.127182 0.00468544
+v  -0.0329027 0.122164 0.000226109
+v  -0.0282014 0.123798 0.0136459
+v  0.00570225 0.129778 0.00786264
+v  -0.00404661 0.129904 0.00255941
+v  -0.00680683 0.129518 0.0113243
+v  -0.010877 0.0890852 -0.186003
+v  0.000366808 0.0898177 -0.185536
+v  -0.0113925 0.0843027 -0.199691
+v  -0.0165431 0.127324 -0.0078957
+v  -0.0234611 0.125996 -0.00338629
+v  -0.014582 0.128709 0.000608123
+v  -0.0157678 0.128209 0.0107058
+v  -0.014582 0.128709 0.000608123
+v  -0.0209443 0.127182 0.00468544
+v  -0.0209443 0.127182 0.00468544
+v  -0.014582 0.128709 0.000608123
+v  -0.0234611 0.125996 -0.00338629
+v  -0.0275999 0.0884093 -0.173066
+v  -0.0234611 0.125996 -0.00338629
+v  -0.0202999 0.089922 -0.17715
+v  -0.034761 0.11653 0.0171931
+v  -0.0414176 0.1135 0.00759432
+v  -0.0434734 0.108215 0.0158497
+v  -0.0454135 0.101011 0.0238831
+v  -0.0452524 0.0158049 0.016002
+v  -0.0389992 0.0158124 0.0282289
+v  -0.0414176 0.1135 0.00759432
+v  -0.034761 0.11653 0.0171931
+v  -0.0282014 0.123798 0.0136459
+v  -0.0490085 0.101881 0.0147023
+v  -0.0434734 0.108215 0.0158497
+v  -0.0414176 0.1135 0.00759432
+v  -0.0490085 0.101881 0.0147023
+v  -0.0414176 0.1135 0.00759432
+v  -0.0504056 0.10394 0.00026232
+v  -0.0284354 0.118371 0.0235507
+v  -0.0218753 0.11739 0.0308766
+v  -0.0164345 0.125262 0.0250506
+v  -0.0284354 0.118371 0.0235507
+v  -0.0386603 0.108339 0.0247012
+v  -0.0308965 0.110555 0.0311087
+v  -0.0341411 0.0993251 0.0390974
+v  -0.0403533 0.100177 0.0322553
+v  -0.0389992 0.0158124 0.0282289
+v  -0.0308965 0.110555 0.0311087
+v  -0.0386603 0.108339 0.0247012
+v  -0.0403533 0.100177 0.0322553
+v  -0.0539719 0.0115474 -0.259007
+v  -0.0550165 -0.00438795 -0.258986
+v  -0.0504056 0.10394 0.00026232
+v  -0.0431297 0.0345984 -0.258994
+v  -0.0275999 0.0884093 -0.173066
+v  -0.0222302 0.0840403 -0.1947
+v  0.0201633 0.0982485 0.0481919
+v  0.00845737 0.0978552 0.0515797
+v  0.014791 0.0157738 0.045936
+v  0.00845737 0.0978552 0.0515797
+v  0.0201633 0.0982485 0.0481919
+v  0.01317 0.105957 0.0454911
+v  -0.0550165 -0.00438795 -0.258986
+v  -0.0532127 -0.0139108 -0.245524
+v  -0.0476623 0.0158612 0.00578372
+v  0.014791 0.0157738 0.045936
+v  0.031288 0.0158058 0.0365844
+v  0.0201633 0.0982485 0.0481919
+v  0.0374091 0.0998212 0.035842
+v  0.031288 0.0158058 0.0365844
+v  0.0401474 0.0158034 0.0263116
+v  0.0485813 0.10181 0.015875
+v  0.0446027 0.1093 0.00972366
+v  0.0411203 0.112056 0.0135454
+v  0.0325105 0.117444 0.0194622
+v  0.0386729 0.107987 0.0252563
+v  0.0411203 0.112056 0.0135454
+v  0.0446027 0.1093 0.00972366
+v  0.0401915 0.115285 0.00394908
+v  0.0411203 0.112056 0.0135454
+v  0.00823771 0.128888 0.0147072
+v  -0.00421123 0.128983 0.0165327
+v  0.0103223 0.125617 0.027241
+v  0.0314263 0.122907 0.00690866
+v  0.0265211 0.124106 0.0157984
+v  0.0411203 0.112056 0.0135454
+v  0.0265211 0.124106 0.0157984
+v  0.0325105 0.117444 0.0194622
+v  0.0411203 0.112056 0.0135454
+v  0.0182157 0.127911 0.00818936
+v  0.0265211 0.124106 0.0157984
+v  0.0314263 0.122907 0.00690866
+v  0.0245115 0.125729 -0.00205197
+v  0.0182157 0.127911 0.00818936
+v  0.0314263 0.122907 0.00690866
+v  0.0411203 0.112056 0.0135454
+v  0.0401915 0.115285 0.00394908
+v  0.0314263 0.122907 0.00690866
+v  -0.00599286 0.115866 0.039041
+v  -0.0158787 0.111456 0.0401963
+v  -0.00800155 0.106305 0.0465022
+v  -0.0132128 0.118951 0.0338964
+v  -0.0164345 0.125262 0.0250506
+v  -0.0218753 0.11739 0.0308766
+v  -0.00297856 0.125747 0.0289296
+v  0.00744547 0.117539 0.0372639
+v  0.0103223 0.125617 0.027241
+v  0.00744547 0.117539 0.0372639
+v  -0.00297856 0.125747 0.0289296
+v  -0.000100997 0.117598 0.0381533
+v  0.0182157 0.127911 0.00818936
+v  0.0101799 0.129396 -0.000721459
+v  0.00570225 0.129778 0.00786264
+v  0.0271491 0.0882184 -0.175367
+v  0.0330692 0.121645 -0.00294267
+v  0.0425233 0.112999 -0.00625599
+v  0.0245115 0.125729 -0.00205197
+v  0.0330692 0.121645 -0.00294267
+v  0.0271491 0.0882184 -0.175367
+v  0.0495139 0.104438 -0.00803525
+v  0.0505261 0.103338 0.003046
+v  0.05258 0.0174219 -0.259
+v  0.0473394 0.107777 -1.51997e-05
+v  0.0401915 0.115285 0.00394908
+v  0.0446027 0.1093 0.00972366
+v  0.0108505 0.0851653 -0.197911
+v  -0.000706977 0.0853749 -0.19883
+v  0.0146662 0.0894052 -0.183272
+v  0.000366808 0.0898177 -0.185536
+v  0.0146662 0.0894052 -0.183272
+v  -0.000706977 0.0853749 -0.19883
+v  0.0108505 0.0851653 -0.197911
+v  0.023166 0.0849566 -0.191089
+v  0.0169703 0.0828636 -0.200849
+v  0.0146662 0.0894052 -0.183272
+v  0.0271491 0.0882184 -0.175367
+v  0.023166 0.0849566 -0.191089
+v  0.00570225 0.129778 0.00786264
+v  0.0101799 0.129396 -0.000721459
+v  -0.00404661 0.129904 0.00255941
+v  -0.00633969 0.129112 -0.00677255
+v  -0.00404661 0.129904 0.00255941
+v  0.0101799 0.129396 -0.000721459
+v  0.00995996 -0.0507371 -0.214368
+v  0.0174026 -0.0501811 -0.220985
+v  0.0401474 0.0158034 0.0263116
+v  0.00995996 -0.0507371 -0.214368
+v  0.0401474 0.0158034 0.0263116
+v  0.031288 0.0158058 0.0365844
+v  0.00744547 0.117539 0.0372639
+v  0.01317 0.105957 0.0454911
+v  0.0151821 0.116651 0.0355168
+v  -0.00680683 0.129518 0.0113243
+v  -0.00421123 0.128983 0.0165327
+v  0.00823771 0.128888 0.0147072
+v  -0.00633969 0.129112 -0.00677255
+v  -0.014582 0.128709 0.000608123
+v  -0.00404661 0.129904 0.00255941
+v  -0.0234611 0.125996 -0.00338629
+v  -0.0165431 0.127324 -0.0078957
+v  -0.0202999 0.089922 -0.17715
+v  -0.034761 0.11653 0.0171931
+v  -0.0284354 0.118371 0.0235507
+v  -0.0282014 0.123798 0.0136459
+v  -0.034761 0.11653 0.0171931
+v  -0.0386603 0.108339 0.0247012
+v  -0.0284354 0.118371 0.0235507
+v  -0.0218753 0.11739 0.0308766
+v  -0.0284354 0.118371 0.0235507
+v  -0.0308965 0.110555 0.0311087
+v  -0.0504056 0.10394 0.00026232
+v  -0.0410612 0.114696 -0.00403508
+v  -0.0494913 0.104632 -0.00797341
+v  0.00313473 -0.0551279 -0.258948
+v  -0.00514606 -0.0545972 -0.245451
+v  -0.0117632 -0.0538961 -0.259001
+v  -0.0117632 -0.0538961 -0.259001
+v  -0.00514606 -0.0545972 -0.245451
+v  -0.0115895 -0.0538088 -0.248529
+v  -0.0550165 -0.00438795 -0.258986
+v  -0.0476623 0.0158612 0.00578372
+v  -0.0504056 0.10394 0.00026232
+v  0.00343462 -0.0515255 -0.2143
+v  -0.00786015 -0.0514125 -0.216166
+v  -0.0015008 -0.0540861 -0.234891
+v  0.0386729 0.107987 0.0252563
+v  0.0325105 0.117444 0.0194622
+v  0.0296286 0.112933 0.0296168
+v  0.0296286 0.112933 0.0296168
+v  0.0325105 0.117444 0.0194622
+v  0.021609 0.124624 0.021486
+v  0.0452456 0.101018 0.0243984
+v  0.0485813 0.10181 0.015875
+v  0.0411203 0.112056 0.0135454
+v  0.0386729 0.107987 0.0252563
+v  0.0452456 0.101018 0.0243984
+v  0.0411203 0.112056 0.0135454
+v  0.0485813 0.10181 0.015875
+v  0.0452178 0.0158122 0.0161791
+v  0.0476676 0.0158614 0.00572593
+v  0.0473394 0.107777 -1.51997e-05
+v  0.0495139 0.104438 -0.00803525
+v  0.0425233 0.112999 -0.00625599
+v  -0.0158787 0.111456 0.0401963
+v  -0.00599286 0.115866 0.039041
+v  -0.0132128 0.118951 0.0338964
+v  -0.0132128 0.118951 0.0338964
+v  -0.00599286 0.115866 0.039041
+v  -0.00297856 0.125747 0.0289296
+v  -0.0132128 0.118951 0.0338964
+v  -0.00297856 0.125747 0.0289296
+v  -0.0164345 0.125262 0.0250506
+v  -0.00800155 0.106305 0.0465022
+v  -0.000100997 0.117598 0.0381533
+v  -0.00599286 0.115866 0.039041
+v  -0.0158787 0.111456 0.0401963
+v  -0.0198253 0.0985332 0.0482747
+v  -0.00800155 0.106305 0.0465022
+v  -0.0218753 0.11739 0.0308766
+v  -0.0158787 0.111456 0.0401963
+v  -0.0132128 0.118951 0.0338964
+v  0.021609 0.124624 0.021486
+v  0.0202673 0.117145 0.0322446
+v  0.0296286 0.112933 0.0296168
+v  0.0151821 0.116651 0.0355168
+v  0.0202673 0.117145 0.0322446
+v  0.0103223 0.125617 0.027241
+v  -0.000100997 0.117598 0.0381533
+v  0.0026027 0.105303 0.0479468
+v  0.00744547 0.117539 0.0372639
+v  0.0201633 0.0982485 0.0481919
+v  0.0305157 0.0989522 0.0420534
+v  0.0207982 0.10501 0.0432091
+v  0.026981 0.106874 0.0380555
+v  0.0207982 0.10501 0.0432091
+v  0.0305157 0.0989522 0.0420534
+v  0.0207982 0.10501 0.0432091
+v  0.01317 0.105957 0.0454911
+v  0.0201633 0.0982485 0.0481919
+v  0.01317 0.105957 0.0454911
+v  0.0207982 0.10501 0.0432091
+v  0.0151821 0.116651 0.0355168
+v  0.0182157 0.127911 0.00818936
+v  0.0245115 0.125729 -0.00205197
+v  0.0182858 0.127374 -0.00525426
+v  0.0265211 0.124106 0.0157984
+v  0.0182157 0.127911 0.00818936
+v  0.021609 0.124624 0.021486
+v  0.0473394 0.107777 -1.51997e-05
+v  0.0505261 0.103338 0.003046
+v  0.0495139 0.104438 -0.00803525
+v  -0.00633969 0.129112 -0.00677255
+v  0.00864591 0.128414 -0.00944393
+v  0.000366808 0.0898177 -0.185536
+v  -0.000706977 0.0853749 -0.19883
+v  -0.0113925 0.0843027 -0.199691
+v  0.000366808 0.0898177 -0.185536
+v  -0.010877 0.0890852 -0.186003
+v  -0.0202999 0.089922 -0.17715
+v  -0.00633969 0.129112 -0.00677255
+v  0.0488723 -0.0254256 -0.239856
+v  0.0521465 -0.0174772 -0.243011
+v  0.0476676 0.0158614 0.00572593
+v  0.0408193 -0.0371286 -0.234122
+v  0.0429261 -0.0344745 -0.259
+v  0.0451441 -0.0316053 -0.235642
+v  0.0408193 -0.0371286 -0.234122
+v  0.0340123 -0.0434612 -0.258999
+v  0.0429261 -0.0344745 -0.259
+v  0.0408193 -0.0371286 -0.234122
+v  0.0369915 -0.0408355 -0.231671
+v  0.0340123 -0.0434612 -0.258999
+v  0.00313473 -0.0551279 -0.258948
+v  0.0112114 -0.0539775 -0.259006
+v  0.0128038 -0.0534418 -0.244006
+v  0.0267557 -0.0481624 -0.237477
+v  0.0200073 -0.0512251 -0.239239
+v  0.0225281 -0.0502768 -0.258997
+v  0.014791 0.0157738 0.045936
+v  0.00995996 -0.0507371 -0.214368
+v  0.031288 0.0158058 0.0365844
+v  0.0267557 -0.0481624 -0.237477
+v  0.0225281 -0.0502768 -0.258997
+v  0.0340123 -0.0434612 -0.258999
+v  0.0315654 -0.0452086 -0.23463
+v  0.0267557 -0.0481624 -0.237477
+v  0.0340123 -0.0434612 -0.258999
+v  0.0374091 0.0998212 0.035842
+v  0.026981 0.106874 0.0380555
+v  0.0305157 0.0989522 0.0420534
+v  0.0101799 0.129396 -0.000721459
+v  0.00864591 0.128414 -0.00944393
+v  -0.00633969 0.129112 -0.00677255
+v  -0.0410612 0.114696 -0.00403508
+v  -0.0414176 0.1135 0.00759432
+v  -0.0329027 0.122164 0.000226109
+v  -0.0410612 0.114696 -0.00403508
+v  -0.0504056 0.10394 0.00026232
+v  -0.0414176 0.1135 0.00759432
+v  -0.0386603 0.108339 0.0247012
+v  -0.0434734 0.108215 0.0158497
+v  -0.0454135 0.101011 0.0238831
+v  -0.0218753 0.11739 0.0308766
+v  -0.0308965 0.110555 0.0311087
+v  -0.027126 0.105324 0.0393822
+v  -0.0308965 0.110555 0.0311087
+v  -0.0341411 0.0993251 0.0390974
+v  -0.027126 0.105324 0.0393822
+v  -0.0234611 0.125996 -0.00338629
+v  -0.0275999 0.0884093 -0.173066
+v  -0.0329027 0.122164 0.000226109
+v  -0.0504056 0.10394 0.00026232
+v  -0.0494913 0.104632 -0.00797341
+v  -0.0539719 0.0115474 -0.259007
+v  -0.0460709 -0.0302314 -0.2364
+v  -0.0464919 -0.0297098 -0.259049
+v  -0.0423511 -0.0353167 -0.234111
+v  -0.0498712 -0.0235233 -0.241469
+v  -0.0520371 -0.0180928 -0.259016
+v  -0.0464919 -0.0297098 -0.259049
+v  -0.0321645 -0.0448436 -0.237578
+v  -0.036886 -0.0408478 -0.259013
+v  -0.0255127 -0.048914 -0.259017
+v  -0.0254716 -0.0487866 -0.236436
+v  -0.0234528 -0.0479827 -0.221382
+v  -0.0313379 -0.0446826 -0.22725
+v  -0.0452524 0.0158049 0.016002
+v  -0.0313379 -0.0446826 -0.22725
+v  -0.0234528 -0.0479827 -0.221382
+v  -0.0254716 -0.0487866 -0.236436
+v  -0.0313379 -0.0446826 -0.22725
+v  -0.0321645 -0.0448436 -0.237578
+v  0.00343462 -0.0515255 -0.2143
+v  0.014791 0.0157738 0.045936
+v  -0.00265461 0.0158048 0.0479836
+v  0.0325105 0.117444 0.0194622
+v  0.0265211 0.124106 0.0157984
+v  0.021609 0.124624 0.021486
+v  0.0452456 0.101018 0.0243984
+v  0.0386729 0.107987 0.0252563
+v  0.0374091 0.0998212 0.035842
+v  0.0452456 0.101018 0.0243984
+v  0.0374091 0.0998212 0.035842
+v  0.0401474 0.0158034 0.0263116
+v  0.0495139 0.104438 -0.00803525
+v  0.0271491 0.0882184 -0.175367
+v  0.0425233 0.112999 -0.00625599
+v  -0.00297856 0.125747 0.0289296
+v  -0.00599286 0.115866 0.039041
+v  -0.000100997 0.117598 0.0381533
+v  0.0101799 0.129396 -0.000721459
+v  0.0182157 0.127911 0.00818936
+v  0.0182858 0.127374 -0.00525426
+v  0.0182858 0.127374 -0.00525426
+v  0.0245115 0.125729 -0.00205197
+v  0.0271491 0.0882184 -0.175367
+v  0.00864591 0.128414 -0.00944393
+v  0.0182858 0.127374 -0.00525426
+v  0.0146662 0.0894052 -0.183272
+v  0.0146662 0.0894052 -0.183272
+v  0.0182858 0.127374 -0.00525426
+v  0.0271491 0.0882184 -0.175367
+v  0.0146662 0.0894052 -0.183272
+v  0.000366808 0.0898177 -0.185536
+v  0.00864591 0.128414 -0.00944393
+v  0.0521465 -0.0174772 -0.243011
+v  0.0488723 -0.0254256 -0.239856
+v  0.0487483 -0.0257148 -0.259002
+v  0.0521465 -0.0174772 -0.243011
+v  0.0487483 -0.0257148 -0.259002
+v  0.0543174 -0.010114 -0.258986
+v  0.0369915 -0.0408355 -0.231671
+v  0.0408193 -0.0371286 -0.234122
+v  0.0476676 0.0158614 0.00572593
+v  0.0369915 -0.0408355 -0.231671
+v  0.0315654 -0.0452086 -0.23463
+v  0.0340123 -0.0434612 -0.258999
+v  -0.0015008 -0.0540861 -0.234891
+v  0.00818003 -0.0534604 -0.232618
+v  0.00343462 -0.0515255 -0.2143
+v  0.0225281 -0.0502768 -0.258997
+v  0.0200073 -0.0512251 -0.239239
+v  0.0112114 -0.0539775 -0.259006
+v  0.0315654 -0.0452086 -0.23463
+v  0.0241036 -0.0481842 -0.223965
+v  0.0267557 -0.0481624 -0.237477
+v  0.0310893 -0.0441283 -0.223477
+v  0.0369915 -0.0408355 -0.231671
+v  0.0452178 0.0158122 0.0161791
+v  0.0452178 0.0158122 0.0161791
+v  0.0241036 -0.0481842 -0.223965
+v  0.0310893 -0.0441283 -0.223477
+v  0.0315654 -0.0452086 -0.23463
+v  0.0369915 -0.0408355 -0.231671
+v  0.0310893 -0.0441283 -0.223477
+v  -0.0329027 0.122164 0.000226109
+v  -0.0209443 0.127182 0.00468544
+v  -0.0234611 0.125996 -0.00338629
+v  -0.0178172 0.0870815 -0.188987
+v  -0.0202999 0.089922 -0.17715
+v  -0.010877 0.0890852 -0.186003
+v  -0.0403533 0.100177 0.0322553
+v  -0.0341411 0.0993251 0.0390974
+v  -0.0308965 0.110555 0.0311087
+v  -0.0410612 0.114696 -0.00403508
+v  -0.0329027 0.122164 0.000226109
+v  -0.0275999 0.0884093 -0.173066
+v  -0.0494913 0.104632 -0.00797341
+v  -0.0410612 0.114696 -0.00403508
+v  -0.0275999 0.0884093 -0.173066
+v  -0.0178172 0.0870815 -0.188987
+v  -0.0113925 0.0843027 -0.199691
+v  -0.0222302 0.0840403 -0.1947
+v  -0.0113925 0.0843027 -0.199691
+v  -0.0178172 0.0870815 -0.188987
+v  -0.010877 0.0890852 -0.186003
+v  0.00313473 -0.0551279 -0.258948
+v  -0.0117632 -0.0538961 -0.259001
+v  -0.0497202 -0.00335146 -0.264554
+v  0.0112114 -0.0539775 -0.259006
+v  0.00313473 -0.0551279 -0.258948
+v  -0.0497202 -0.00335146 -0.264554
+v  -0.0497202 -0.00335146 -0.264554
+v  -0.0117632 -0.0538961 -0.259001
+v  -0.0255127 -0.048914 -0.259017
+v  0.0225281 -0.0502768 -0.258997
+v  0.0112114 -0.0539775 -0.259006
+v  -0.0497202 -0.00335146 -0.264554
+v  -0.0497202 -0.00335146 -0.264554
+v  -0.0255127 -0.048914 -0.259017
+v  -0.036886 -0.0408478 -0.259013
+v  0.0340123 -0.0434612 -0.258999
+v  0.0225281 -0.0502768 -0.258997
+v  -0.0497202 -0.00335146 -0.264554
+v  -0.0497202 -0.00335146 -0.264554
+v  0.0429261 -0.0344745 -0.259
+v  0.0340123 -0.0434612 -0.258999
+v  -0.0497202 -0.00335146 -0.264554
+v  -0.0464919 -0.0297098 -0.259049
+v  -0.0520371 -0.0180928 -0.259016
+v  -0.0497202 -0.00335146 -0.264554
+v  0.0487483 -0.0257148 -0.259002
+v  0.0429261 -0.0344745 -0.259
+v  -0.0497202 -0.00335146 -0.264554
+v  0.0543174 -0.010114 -0.258986
+v  0.0487483 -0.0257148 -0.259002
+v  -0.0497202 -0.00335146 -0.264554
+v  0.0550834 -0.00232089 -0.259005
+v  0.0543174 -0.010114 -0.258986
+v  -0.0497018 0.00347233 -0.264544
+v  -0.026016 0.0489773 -0.258996
+v  -0.00797034 0.0545813 -0.259003
+v  -0.0431297 0.0345984 -0.258994
+v  -0.026016 0.0489773 -0.258996
+v  -0.0497018 0.00347233 -0.264544
+v  -0.0497018 0.00347233 -0.264544
+v  -0.00797034 0.0545813 -0.259003
+v  0.0114866 0.0542361 -0.258996
+v  -0.0497018 0.00347233 -0.264544
+v  -0.0502983 0.0223771 -0.259002
+v  -0.0431297 0.0345984 -0.258994
+v  -0.0539719 0.0115474 -0.259007
+v  -0.0502983 0.0223771 -0.259002
+v  -0.0497018 0.00347233 -0.264544
+v  0.0114866 0.0542361 -0.258996
+v  0.0309746 0.0457553 -0.259001
+v  -0.0497018 0.00347233 -0.264544
+v  -0.0497018 0.00347233 -0.264544
+v  -0.0550165 -0.00438795 -0.258986
+v  -0.0539719 0.0115474 -0.259007
+v  -0.0497018 0.00347233 -0.264544
+v  -0.0497202 -0.00335146 -0.264554
+v  -0.0550165 -0.00438795 -0.258986
+v  0.0309746 0.0457553 -0.259001
+v  0.0434737 0.034016 -0.258998
+v  -0.0497018 0.00347233 -0.264544
+v  -0.0497018 0.00347233 -0.264544
+v  0.0434737 0.034016 -0.258998
+v  0.05258 0.0174219 -0.259
+v  0.05258 0.0174219 -0.259
+v  0.0550834 -0.00232089 -0.259005
+v  -0.0497018 0.00347233 -0.264544
+v  0.0550834 -0.00232089 -0.259005
+v  -0.0497202 -0.00335146 -0.264554
+v  -0.0497018 0.00347233 -0.264544
+v  -0.0380371 -0.0398825 -0.232196
+v  -0.0423511 -0.0353167 -0.234111
+v  -0.036886 -0.0408478 -0.259013
+v  -0.0498712 -0.0235233 -0.241469
+v  -0.0532127 -0.0139108 -0.245524
+v  -0.0520371 -0.0180928 -0.259016
+v  -0.0015008 -0.0540861 -0.234891
+v  -0.00786015 -0.0514125 -0.216166
+v  -0.0111501 -0.0530911 -0.233902
+v  -0.0111501 -0.0530911 -0.233902
+v  -0.00786015 -0.0514125 -0.216166
+v  -0.0148123 -0.0506939 -0.219569
+v  -0.0321645 -0.0448436 -0.237578
+v  -0.0380371 -0.0398825 -0.232196
+v  -0.036886 -0.0408478 -0.259013
+v  -0.0321645 -0.0448436 -0.237578
+v  -0.0313379 -0.0446826 -0.22725
+v  -0.0380371 -0.0398825 -0.232196
+v  -0.0255127 -0.048914 -0.259017
+v  -0.0196949 -0.0513601 -0.242356
+v  -0.0254716 -0.0487866 -0.236436
+v  -0.0176322 0.0158056 0.0447858
+v  -0.00786015 -0.0514125 -0.216166
+v  0.00343462 -0.0515255 -0.2143
+v  0.00343462 -0.0515255 -0.2143
+v  -0.00265461 0.0158048 0.0479836
+v  -0.0176322 0.0158056 0.0447858
+v  0.0374091 0.0998212 0.035842
+v  0.0386729 0.107987 0.0252563
+v  0.0296286 0.112933 0.0296168
+v  -0.0158787 0.111456 0.0401963
+v  -0.027126 0.105324 0.0393822
+v  -0.0198253 0.0985332 0.0482747
+v  0.026981 0.106874 0.0380555
+v  0.0296286 0.112933 0.0296168
+v  0.0202673 0.117145 0.0322446
+v  0.0425233 0.112999 -0.00625599
+v  0.0401915 0.115285 0.00394908
+v  0.0473394 0.107777 -1.51997e-05
+v  0.0429261 -0.0344745 -0.259
+v  0.0487483 -0.0257148 -0.259002
+v  0.0451441 -0.0316053 -0.235642
+v  0.00313473 -0.0551279 -0.258948
+v  0.00818003 -0.0534604 -0.232618
+v  -0.0015008 -0.0540861 -0.234891
+v  -0.0202999 0.089922 -0.17715
+v  -0.0222302 0.0840403 -0.1947
+v  -0.0275999 0.0884093 -0.173066
+v  -0.0490085 0.101881 0.0147023
+v  -0.0454135 0.101011 0.0238831
+v  -0.0434734 0.108215 0.0158497
+v  -0.0490085 0.101881 0.0147023
+v  -0.0452524 0.0158049 0.016002
+v  -0.0454135 0.101011 0.0238831
+v  -0.0520371 -0.0180928 -0.259016
+v  -0.0550165 -0.00438795 -0.258986
+v  -0.0497202 -0.00335146 -0.264554
+v  -0.0520371 -0.0180928 -0.259016
+v  -0.0532127 -0.0139108 -0.245524
+v  -0.0550165 -0.00438795 -0.258986
+v  -0.0460709 -0.0302314 -0.2364
+v  -0.0498712 -0.0235233 -0.241469
+v  -0.0464919 -0.0297098 -0.259049
+v  -0.0015008 -0.0540861 -0.234891
+v  -0.0111501 -0.0530911 -0.233902
+v  -0.00514606 -0.0545972 -0.245451
+v  -0.0184352 -0.0512724 -0.232533
+v  -0.0111501 -0.0530911 -0.233902
+v  -0.0148123 -0.0506939 -0.219569
+v  -0.0313379 -0.0446826 -0.22725
+v  -0.0452524 0.0158049 0.016002
+v  -0.0476623 0.0158612 0.00578372
+v  -0.0313379 -0.0446826 -0.22725
+v  -0.0476623 0.0158612 0.00578372
+v  -0.0380371 -0.0398825 -0.232196
+v  -0.0321645 -0.0448436 -0.237578
+v  -0.0255127 -0.048914 -0.259017
+v  -0.0254716 -0.0487866 -0.236436
+v  0.00343462 -0.0515255 -0.2143
+v  0.00995996 -0.0507371 -0.214368
+v  0.014791 0.0157738 0.045936
+v  0.0374091 0.0998212 0.035842
+v  0.0296286 0.112933 0.0296168
+v  0.026981 0.106874 0.0380555
+v  -0.0158787 0.111456 0.0401963
+v  -0.0218753 0.11739 0.0308766
+v  -0.027126 0.105324 0.0393822
+v  0.0476676 0.0158614 0.00572593
+v  0.0408193 -0.0371286 -0.234122
+v  0.0451441 -0.0316053 -0.235642
+v  0.0488723 -0.0254256 -0.239856
+v  0.0451441 -0.0316053 -0.235642
+v  0.0487483 -0.0257148 -0.259002
+v  0.0128038 -0.0534418 -0.244006
+v  0.00818003 -0.0534604 -0.232618
+v  0.00313473 -0.0551279 -0.258948
+v  0.00818003 -0.0534604 -0.232618
+v  0.00995996 -0.0507371 -0.214368
+v  0.00343462 -0.0515255 -0.2143
+v  0.0128038 -0.0534418 -0.244006
+v  0.0112114 -0.0539775 -0.259006
+v  0.0200073 -0.0512251 -0.239239
+v  0.000366808 0.0898177 -0.185536
+v  -0.010877 0.0890852 -0.186003
+v  -0.00633969 0.129112 -0.00677255
+v  -0.0202999 0.089922 -0.17715
+v  -0.0178172 0.0870815 -0.188987
+v  -0.0222302 0.0840403 -0.1947
+v  -0.0423511 -0.0353167 -0.234111
+v  -0.0380371 -0.0398825 -0.232196
+v  -0.0476623 0.0158612 0.00578372
+v  -0.036886 -0.0408478 -0.259013
+v  -0.0423511 -0.0353167 -0.234111
+v  -0.0464919 -0.0297098 -0.259049
+v  -0.0464919 -0.0297098 -0.259049
+v  -0.0497202 -0.00335146 -0.264554
+v  -0.036886 -0.0408478 -0.259013
+v  -0.0196949 -0.0513601 -0.242356
+v  -0.0117632 -0.0538961 -0.259001
+v  -0.0115895 -0.0538088 -0.248529
+v  0.0451441 -0.0316053 -0.235642
+v  0.0488723 -0.0254256 -0.239856
+v  0.0476676 0.0158614 0.00572593
+v  0.0452178 0.0158122 0.0161791
+v  0.0401474 0.0158034 0.0263116
+v  0.0241036 -0.0481842 -0.223965
+v  0.0401474 0.0158034 0.0263116
+v  0.0174026 -0.0501811 -0.220985
+v  0.0241036 -0.0481842 -0.223965
+v  0.00995996 -0.0507371 -0.214368
+v  0.00818003 -0.0534604 -0.232618
+v  0.0174026 -0.0501811 -0.220985
+v  0.0315654 -0.0452086 -0.23463
+v  0.0310893 -0.0441283 -0.223477
+v  0.0241036 -0.0481842 -0.223965
+v  -0.0234528 -0.0479827 -0.221382
+v  -0.0254716 -0.0487866 -0.236436
+v  -0.0184352 -0.0512724 -0.232533
+v  -0.0254716 -0.0487866 -0.236436
+v  -0.0196949 -0.0513601 -0.242356
+v  -0.0184352 -0.0512724 -0.232533
+v  -0.0184352 -0.0512724 -0.232533
+v  -0.0196949 -0.0513601 -0.242356
+v  -0.0115895 -0.0538088 -0.248529
+v  -0.0184352 -0.0512724 -0.232533
+v  -0.0115895 -0.0538088 -0.248529
+v  -0.0111501 -0.0530911 -0.233902
+v  0.0241036 -0.0481842 -0.223965
+v  0.0200073 -0.0512251 -0.239239
+v  0.0267557 -0.0481624 -0.237477
+v  -0.0460709 -0.0302314 -0.2364
+v  -0.0423511 -0.0353167 -0.234111
+v  -0.0476623 0.0158612 0.00578372
+v  -0.0498712 -0.0235233 -0.241469
+v  -0.0460709 -0.0302314 -0.2364
+v  -0.0476623 0.0158612 0.00578372
+v  -0.0196949 -0.0513601 -0.242356
+v  -0.0255127 -0.048914 -0.259017
+v  -0.0117632 -0.0538961 -0.259001
+v  -0.0532127 -0.0139108 -0.245524
+v  -0.0498712 -0.0235233 -0.241469
+v  -0.0476623 0.0158612 0.00578372
+v  -0.0184352 -0.0512724 -0.232533
+v  -0.0148123 -0.0506939 -0.219569
+v  -0.0234528 -0.0479827 -0.221382
+v  0.0174026 -0.0501811 -0.220985
+v  0.0200073 -0.0512251 -0.239239
+v  0.0241036 -0.0481842 -0.223965
+v  0.0200073 -0.0512251 -0.239239
+v  0.00818003 -0.0534604 -0.232618
+v  0.0128038 -0.0534418 -0.244006
+v  0.00818003 -0.0534604 -0.232618
+v  0.0200073 -0.0512251 -0.239239
+v  0.0174026 -0.0501811 -0.220985
+
+# 0 UV coordinates
+
+# 900 vertex normals
+vn -0.848602 0.503614 -0.162011
+vn -0.848602 0.503614 -0.162011
+vn -0.848602 0.503614 -0.162011
+vn -0.233617 -0.944712 0.230093
+vn -0.233617 -0.944712 0.230093
+vn -0.233617 -0.944712 0.230093
+vn 0.0159383 0.889307 -0.457032
+vn 0.0159383 0.889307 -0.457032
+vn 0.0159383 0.889307 -0.457032
+vn 0.893452 -0.0434174 0.447054
+vn 0.893452 -0.0434174 0.447054
+vn 0.893452 -0.0434174 0.447054
+vn 0.9915 0.125732 -0.0334516
+vn 0.9915 0.125732 -0.0334516
+vn 0.9915 0.125732 -0.0334516
+vn 0.999041 -0.0317211 0.0301643
+vn 0.999041 -0.0317211 0.0301643
+vn 0.999041 -0.0317211 0.0301643
+vn 0.511943 -0.0516448 0.857466
+vn 0.511943 -0.0516448 0.857466
+vn 0.511943 -0.0516448 0.857466
+vn -0.995374 -0.0251901 0.0927138
+vn -0.995374 -0.0251901 0.0927138
+vn -0.995374 -0.0251901 0.0927138
+vn -0.676073 0.571133 0.465544
+vn -0.676073 0.571133 0.465544
+vn -0.676073 0.571133 0.465544
+vn -0.856885 -0.0382889 0.514083
+vn -0.856885 -0.0382889 0.514083
+vn -0.856885 -0.0382889 0.514083
+vn -0.851277 0.499434 -0.160912
+vn -0.851277 0.499434 -0.160912
+vn -0.851277 0.499434 -0.160912
+vn -0.397585 -0.894627 0.203885
+vn -0.397585 -0.894627 0.203885
+vn -0.397585 -0.894627 0.203885
+vn 0.671749 -0.0424055 0.739564
+vn 0.671749 -0.0424055 0.739564
+vn 0.671749 -0.0424055 0.739564
+vn -0.139258 -0.9602 0.242122
+vn -0.139258 -0.9602 0.242122
+vn -0.139258 -0.9602 0.242122
+vn -0.250374 -0.0474182 0.966987
+vn -0.250374 -0.0474182 0.966987
+vn -0.250374 -0.0474182 0.966987
+vn -0.208482 -0.0549064 0.976484
+vn -0.208482 -0.0549064 0.976484
+vn -0.208482 -0.0549064 0.976484
+vn 0.229885 0.724441 0.649875
+vn 0.229885 0.724441 0.649875
+vn 0.229885 0.724441 0.649875
+vn 0.866175 0.475346 -0.154234
+vn 0.866175 0.475346 -0.154234
+vn 0.866175 0.475346 -0.154234
+vn -0.0532264 0.891531 -0.449822
+vn -0.0532264 0.891531 -0.449822
+vn -0.0532264 0.891531 -0.449822
+vn -0.265062 0.853013 -0.449568
+vn -0.265062 0.853013 -0.449568
+vn -0.265062 0.853013 -0.449568
+vn -0.972606 -0.0389814 0.229167
+vn -0.972606 -0.0389814 0.229167
+vn -0.972606 -0.0389814 0.229167
+vn -0.161353 0.968154 0.191424
+vn -0.161353 0.968154 0.191424
+vn -0.161353 0.968154 0.191424
+vn -0.109889 0.95899 0.261272
+vn -0.109889 0.95899 0.261272
+vn -0.109889 0.95899 0.261272
+vn -0.709256 -0.0502518 0.703158
+vn -0.709256 -0.0502518 0.703158
+vn -0.709256 -0.0502518 0.703158
+vn -0.472415 0.518564 0.712682
+vn -0.472415 0.518564 0.712682
+vn -0.472415 0.518564 0.712682
+vn -0.589724 -0.0444974 0.806378
+vn -0.589724 -0.0444974 0.806378
+vn -0.589724 -0.0444974 0.806378
+vn 0.794332 0.577283 0.189158
+vn 0.794332 0.577283 0.189158
+vn 0.794332 0.577283 0.189158
+vn 0.988807 -0.0278199 0.146585
+vn 0.988807 -0.0278199 0.146585
+vn 0.988807 -0.0278199 0.146585
+vn 0.0136672 0.992207 0.123845
+vn 0.0136672 0.992207 0.123845
+vn 0.0136672 0.992207 0.123845
+vn 0.352958 0.747029 0.563354
+vn 0.352958 0.747029 0.563354
+vn 0.352958 0.747029 0.563354
+vn 0.194896 0.956463 0.217241
+vn 0.194896 0.956463 0.217241
+vn 0.194896 0.956463 0.217241
+vn 0.0409931 0.96775 0.248556
+vn 0.0409931 0.96775 0.248556
+vn 0.0409931 0.96775 0.248556
+vn 0.847384 0.50558 -0.162265
+vn 0.847384 0.50558 -0.162265
+vn 0.847384 0.50558 -0.162265
+vn 0.358357 0.823742 -0.439352
+vn 0.358357 0.823742 -0.439352
+vn 0.358357 0.823742 -0.439352
+vn 0.118451 0.886373 -0.447562
+vn 0.118451 0.886373 -0.447562
+vn 0.118451 0.886373 -0.447562
+vn 0.16577 0.976311 -0.139058
+vn 0.16577 0.976311 -0.139058
+vn 0.16577 0.976311 -0.139058
+vn 0.979992 -0.194186 0.0436733
+vn 0.979992 -0.194186 0.0436733
+vn 0.979992 -0.194186 0.0436733
+vn 0.994618 -0.0976757 0.0345703
+vn 0.994618 -0.0976757 0.0345703
+vn 0.994618 -0.0976757 0.0345703
+vn 0.14126 0.618774 0.772764
+vn 0.14126 0.618774 0.772764
+vn 0.14126 0.618774 0.772764
+vn -0.64676 0.750616 0.135193
+vn -0.64676 0.750616 0.135193
+vn -0.64676 0.750616 0.135193
+vn -0.154203 0.972107 0.17672
+vn -0.154203 0.972107 0.17672
+vn -0.154203 0.972107 0.17672
+vn -0.114145 0.993433 0.00784241
+vn -0.114145 0.993433 0.00784241
+vn -0.114145 0.993433 0.00784241
+vn -0.158086 0.979724 -0.123081
+vn -0.158086 0.979724 -0.123081
+vn -0.158086 0.979724 -0.123081
+vn -0.673137 0.647638 0.357003
+vn -0.673137 0.647638 0.357003
+vn -0.673137 0.647638 0.357003
+vn -0.290915 0.939747 0.179565
+vn -0.290915 0.939747 0.179565
+vn -0.290915 0.939747 0.179565
+vn -0.49224 0.768232 0.409292
+vn -0.49224 0.768232 0.409292
+vn -0.49224 0.768232 0.409292
+vn -0.942074 0.319614 -0.101699
+vn -0.942074 0.319614 -0.101699
+vn -0.942074 0.319614 -0.101699
+vn -0.601429 0.715764 -0.354916
+vn -0.601429 0.715764 -0.354916
+vn -0.601429 0.715764 -0.354916
+vn -0.226721 0.865449 -0.446762
+vn -0.226721 0.865449 -0.446762
+vn -0.226721 0.865449 -0.446762
+vn 0.0379137 0.462031 0.886053
+vn 0.0379137 0.462031 0.886053
+vn 0.0379137 0.462031 0.886053
+vn 0.0450098 -0.0498257 0.997743
+vn 0.0450098 -0.0498257 0.997743
+vn 0.0450098 -0.0498257 0.997743
+vn 0.116261 -0.0591994 0.991453
+vn 0.116261 -0.0591994 0.991453
+vn 0.116261 -0.0591994 0.991453
+vn -0.333034 -0.918319 0.21396
+vn -0.333034 -0.918319 0.21396
+vn -0.333034 -0.918319 0.21396
+vn -0.212577 -0.948741 0.233883
+vn -0.212577 -0.948741 0.233883
+vn -0.212577 -0.948741 0.233883
+vn -0.146117 -0.987854 0.052861
+vn -0.146117 -0.987854 0.052861
+vn -0.146117 -0.987854 0.052861
+vn -0.499865 -0.0538393 0.864428
+vn -0.499865 -0.0538393 0.864428
+vn -0.499865 -0.0538393 0.864428
+vn 0.931759 -0.0351643 0.36137
+vn 0.931759 -0.0351643 0.36137
+vn 0.931759 -0.0351643 0.36137
+vn 0.426481 0.903399 -0.0445504
+vn 0.426481 0.903399 -0.0445504
+vn 0.426481 0.903399 -0.0445504
+vn 0.658688 0.752295 0.0135248
+vn 0.658688 0.752295 0.0135248
+vn 0.658688 0.752295 0.0135248
+vn 0.672506 0.739992 -0.0121114
+vn 0.672506 0.739992 -0.0121114
+vn 0.672506 0.739992 -0.0121114
+vn -0.451821 -0.0495424 0.890732
+vn -0.451821 -0.0495424 0.890732
+vn -0.451821 -0.0495424 0.890732
+vn -0.370608 0.56592 0.736467
+vn -0.370608 0.56592 0.736467
+vn -0.370608 0.56592 0.736467
+vn -0.194462 0.489697 0.84993
+vn -0.194462 0.489697 0.84993
+vn -0.194462 0.489697 0.84993
+vn -0.0640548 0.535779 0.841925
+vn -0.0640548 0.535779 0.841925
+vn -0.0640548 0.535779 0.841925
+vn -0.048948 0.615697 0.786461
+vn -0.048948 0.615697 0.786461
+vn -0.048948 0.615697 0.786461
+vn 0.160326 0.531708 0.831614
+vn 0.160326 0.531708 0.831614
+vn 0.160326 0.531708 0.831614
+vn 0.213395 0.959713 0.182794
+vn 0.213395 0.959713 0.182794
+vn 0.213395 0.959713 0.182794
+vn 0.145215 0.9866 0.0743857
+vn 0.145215 0.9866 0.0743857
+vn 0.145215 0.9866 0.0743857
+vn 0.647809 0.689654 -0.323606
+vn 0.647809 0.689654 -0.323606
+vn 0.647809 0.689654 -0.323606
+vn 0.666378 0.67832 -0.309552
+vn 0.666378 0.67832 -0.309552
+vn 0.666378 0.67832 -0.309552
+vn 0.766878 0.63108 0.116772
+vn 0.766878 0.63108 0.116772
+vn 0.766878 0.63108 0.116772
+vn 0.0520267 0.891168 -0.450681
+vn 0.0520267 0.891168 -0.450681
+vn 0.0520267 0.891168 -0.450681
+vn 0.394278 0.814811 -0.425003
+vn 0.394278 0.814811 -0.425003
+vn 0.394278 0.814811 -0.425003
+vn 0.192397 0.928038 -0.318949
+vn 0.192397 0.928038 -0.318949
+vn 0.192397 0.928038 -0.318949
+vn -0.146185 0.966632 -0.210365
+vn -0.146185 0.966632 -0.210365
+vn -0.146185 0.966632 -0.210365
+vn 0.00944996 -0.998939 0.0450788
+vn 0.00944996 -0.998939 0.0450788
+vn 0.00944996 -0.998939 0.0450788
+vn 0.649836 -0.745368 0.148791
+vn 0.649836 -0.745368 0.148791
+vn 0.649836 -0.745368 0.148791
+vn 0.376175 0.630199 0.679221
+vn 0.376175 0.630199 0.679221
+vn 0.376175 0.630199 0.679221
+vn 0.375903 0.630267 0.679309
+vn 0.375903 0.630267 0.679309
+vn 0.375903 0.630267 0.679309
+vn -0.146619 0.988683 0.0317619
+vn -0.146619 0.988683 0.0317619
+vn -0.146619 0.988683 0.0317619
+vn -0.310202 0.944791 0.105568
+vn -0.310202 0.944791 0.105568
+vn -0.310202 0.944791 0.105568
+vn -0.39522 0.918199 0.0266698
+vn -0.39522 0.918199 0.0266698
+vn -0.39522 0.918199 0.0266698
+vn -0.00937847 0.999112 0.0410845
+vn -0.00937847 0.999112 0.0410845
+vn -0.00937847 0.999112 0.0410845
+vn -0.047848 0.943515 -0.327857
+vn -0.047848 0.943515 -0.327857
+vn -0.047848 0.943515 -0.327857
+vn -0.249671 0.963228 -0.099278
+vn -0.249671 0.963228 -0.099278
+vn -0.249671 0.963228 -0.099278
+vn -0.219674 0.975313 0.0225193
+vn -0.219674 0.975313 0.0225193
+vn -0.219674 0.975313 0.0225193
+vn -0.267876 0.961719 -0.0577886
+vn -0.267876 0.961719 -0.0577886
+vn -0.267876 0.961719 -0.0577886
+vn -0.304322 0.931565 -0.198933
+vn -0.304322 0.931565 -0.198933
+vn -0.304322 0.931565 -0.198933
+vn -0.687062 0.677475 0.262627
+vn -0.687062 0.677475 0.262627
+vn -0.687062 0.677475 0.262627
+vn -0.889458 -0.0437591 0.454917
+vn -0.889458 -0.0437591 0.454917
+vn -0.889458 -0.0437591 0.454917
+vn -0.662014 0.711897 0.234394
+vn -0.662014 0.711897 0.234394
+vn -0.662014 0.711897 0.234394
+vn -0.754777 0.621486 0.209921
+vn -0.754777 0.621486 0.209921
+vn -0.754777 0.621486 0.209921
+vn -0.777905 0.607183 0.161843
+vn -0.777905 0.607183 0.161843
+vn -0.777905 0.607183 0.161843
+vn -0.473427 0.71154 0.519208
+vn -0.473427 0.71154 0.519208
+vn -0.473427 0.71154 0.519208
+vn -0.584846 0.651478 0.483251
+vn -0.584846 0.651478 0.483251
+vn -0.584846 0.651478 0.483251
+vn -0.742363 -0.0438236 0.668563
+vn -0.742363 -0.0438236 0.668563
+vn -0.742363 -0.0438236 0.668563
+vn -0.602067 0.606037 0.519841
+vn -0.602067 0.606037 0.519841
+vn -0.602067 0.606037 0.519841
+vn -0.997813 0.0653965 -0.00957902
+vn -0.997813 0.0653965 -0.00957902
+vn -0.997813 0.0653965 -0.00957902
+vn -0.670131 0.677507 -0.303164
+vn -0.670131 0.677507 -0.303164
+vn -0.670131 0.677507 -0.303164
+vn 0.279108 -0.0444182 0.959232
+vn 0.279108 -0.0444182 0.959232
+vn 0.279108 -0.0444182 0.959232
+vn 0.225598 0.49802 0.837306
+vn 0.225598 0.49802 0.837306
+vn 0.225598 0.49802 0.837306
+vn -0.990237 -0.134178 0.0377667
+vn -0.990237 -0.134178 0.0377667
+vn -0.990237 -0.134178 0.0377667
+vn 0.492454 -0.0558347 0.868546
+vn 0.492454 -0.0558347 0.868546
+vn 0.492454 -0.0558347 0.868546
+vn 0.756356 -0.0493408 0.652296
+vn 0.756356 -0.0493408 0.652296
+vn 0.756356 -0.0493408 0.652296
+vn 0.754653 0.606477 0.250369
+vn 0.754653 0.606477 0.250369
+vn 0.754653 0.606477 0.250369
+vn 0.661249 0.654969 0.365739
+vn 0.661249 0.654969 0.365739
+vn 0.661249 0.654969 0.365739
+vn 0.714543 0.681035 0.160062
+vn 0.714543 0.681035 0.160062
+vn 0.714543 0.681035 0.160062
+vn 0.0433512 0.968412 0.24556
+vn 0.0433512 0.968412 0.24556
+vn 0.0433512 0.968412 0.24556
+vn 0.638686 0.726185 0.254434
+vn 0.638686 0.726185 0.254434
+vn 0.638686 0.726185 0.254434
+vn 0.637357 0.721612 0.270282
+vn 0.637357 0.721612 0.270282
+vn 0.637357 0.721612 0.270282
+vn 0.359477 0.930308 0.0728274
+vn 0.359477 0.930308 0.0728274
+vn 0.359477 0.930308 0.0728274
+vn 0.355852 0.934335 0.0196988
+vn 0.355852 0.934335 0.0196988
+vn 0.355852 0.934335 0.0196988
+vn 0.678966 0.713174 0.174323
+vn 0.678966 0.713174 0.174323
+vn 0.678966 0.713174 0.174323
+vn -0.192318 0.628532 0.753632
+vn -0.192318 0.628532 0.753632
+vn -0.192318 0.628532 0.753632
+vn -0.344125 0.700564 0.62513
+vn -0.344125 0.700564 0.62513
+vn -0.344125 0.700564 0.62513
+vn 0.0887389 0.762918 0.640376
+vn 0.0887389 0.762918 0.640376
+vn 0.0887389 0.762918 0.640376
+vn 0.0819918 0.759443 0.645387
+vn 0.0819918 0.759443 0.645387
+vn 0.0819918 0.759443 0.645387
+vn 0.146616 0.988659 0.0324991
+vn 0.146616 0.988659 0.0324991
+vn 0.146616 0.988659 0.0324991
+vn 0.632478 0.756075 -0.168292
+vn 0.632478 0.756075 -0.168292
+vn 0.632478 0.756075 -0.168292
+vn 0.407122 0.893966 -0.187287
+vn 0.407122 0.893966 -0.187287
+vn 0.407122 0.893966 -0.187287
+vn 0.971948 0.225638 -0.0663607
+vn 0.971948 0.225638 -0.0663607
+vn 0.971948 0.225638 -0.0663607
+vn 0.747867 0.655058 0.107678
+vn 0.747867 0.655058 0.107678
+vn 0.747867 0.655058 0.107678
+vn 0.0402435 0.956891 -0.287646
+vn 0.0402435 0.956891 -0.287646
+vn 0.0402435 0.956891 -0.287646
+vn 0.0781451 0.943625 -0.321659
+vn 0.0781451 0.943625 -0.321659
+vn 0.0781451 0.943625 -0.321659
+vn 0.193984 0.926704 -0.321854
+vn 0.193984 0.926704 -0.321854
+vn 0.193984 0.926704 -0.321854
+vn 0.25166 0.932981 -0.257319
+vn 0.25166 0.932981 -0.257319
+vn 0.25166 0.932981 -0.257319
+vn 0.0289388 0.99915 -0.0293522
+vn 0.0289388 0.99915 -0.0293522
+vn 0.0289388 0.99915 -0.0293522
+vn 0.0152276 0.995976 -0.0883129
+vn 0.0152276 0.995976 -0.0883129
+vn 0.0152276 0.995976 -0.0883129
+vn 0.269939 -0.936225 0.224979
+vn 0.269939 -0.936225 0.224979
+vn 0.269939 -0.936225 0.224979
+vn 0.262309 -0.93804 0.226438
+vn 0.262309 -0.93804 0.226438
+vn 0.262309 -0.93804 0.226438
+vn 0.238547 0.638009 0.732147
+vn 0.238547 0.638009 0.732147
+vn 0.238547 0.638009 0.732147
+vn 0.0210113 0.995554 0.0918163
+vn 0.0210113 0.995554 0.0918163
+vn 0.0210113 0.995554 0.0918163
+vn -0.101657 0.993048 -0.0593471
+vn -0.101657 0.993048 -0.0593471
+vn -0.101657 0.993048 -0.0593471
+vn -0.308191 0.930332 -0.198747
+vn -0.308191 0.930332 -0.198747
+vn -0.308191 0.930332 -0.198747
+vn -0.587986 0.715144 0.377944
+vn -0.587986 0.715144 0.377944
+vn -0.587986 0.715144 0.377944
+vn -0.612922 0.672284 0.415163
+vn -0.612922 0.672284 0.415163
+vn -0.612922 0.672284 0.415163
+vn -0.499993 0.678222 0.538537
+vn -0.499993 0.678222 0.538537
+vn -0.499993 0.678222 0.538537
+vn -0.760479 0.648673 -0.0299225
+vn -0.760479 0.648673 -0.0299225
+vn -0.760479 0.648673 -0.0299225
+vn -0.0823605 -0.996538 -0.0113417
+vn -0.0823605 -0.996538 -0.0113417
+vn -0.0823605 -0.996538 -0.0113417
+vn -0.126309 -0.991937 0.0103579
+vn -0.126309 -0.991937 0.0103579
+vn -0.126309 -0.991937 0.0103579
+vn -0.999123 -0.0292392 0.0299879
+vn -0.999123 -0.0292392 0.0299879
+vn -0.999123 -0.0292392 0.0299879
+vn -0.0315112 -0.99091 0.130784
+vn -0.0315112 -0.99091 0.130784
+vn -0.0315112 -0.99091 0.130784
+vn 0.586547 0.665246 0.461963
+vn 0.586547 0.665246 0.461963
+vn 0.586547 0.665246 0.461963
+vn 0.545617 0.69743 0.464643
+vn 0.545617 0.69743 0.464643
+vn 0.545617 0.69743 0.464643
+vn 0.722273 0.602987 0.338716
+vn 0.722273 0.602987 0.338716
+vn 0.722273 0.602987 0.338716
+vn 0.700347 0.616129 0.360416
+vn 0.700347 0.616129 0.360416
+vn 0.700347 0.616129 0.360416
+vn 0.972981 -0.0372487 0.227859
+vn 0.972981 -0.0372487 0.227859
+vn 0.972981 -0.0372487 0.227859
+vn 0.767361 0.638611 -0.0577364
+vn 0.767361 0.638611 -0.0577364
+vn 0.767361 0.638611 -0.0577364
+vn -0.217147 0.672187 0.707822
+vn -0.217147 0.672187 0.707822
+vn -0.217147 0.672187 0.707822
+vn -0.161863 0.72947 0.664586
+vn -0.161863 0.72947 0.664586
+vn -0.161863 0.72947 0.664586
+vn -0.205215 0.759862 0.616844
+vn -0.205215 0.759862 0.616844
+vn -0.205215 0.759862 0.616844
+vn -0.065425 0.622412 0.779951
+vn -0.065425 0.622412 0.779951
+vn -0.065425 0.622412 0.779951
+vn -0.255608 0.567405 0.782762
+vn -0.255608 0.567405 0.782762
+vn -0.255608 0.567405 0.782762
+vn -0.348694 0.672625 0.652678
+vn -0.348694 0.672625 0.652678
+vn -0.348694 0.672625 0.652678
+vn 0.466513 0.697927 0.543381
+vn 0.466513 0.697927 0.543381
+vn 0.466513 0.697927 0.543381
+vn 0.318046 0.730353 0.604509
+vn 0.318046 0.730353 0.604509
+vn 0.318046 0.730353 0.604509
+vn 0.0954842 0.632967 0.768268
+vn 0.0954842 0.632967 0.768268
+vn 0.0954842 0.632967 0.768268
+vn 0.410829 0.515534 0.75196
+vn 0.410829 0.515534 0.75196
+vn 0.410829 0.515534 0.75196
+vn 0.429263 0.552208 0.714703
+vn 0.429263 0.552208 0.714703
+vn 0.429263 0.552208 0.714703
+vn 0.301502 0.547109 0.780877
+vn 0.301502 0.547109 0.780877
+vn 0.301502 0.547109 0.780877
+vn 0.294302 0.621675 0.725883
+vn 0.294302 0.621675 0.725883
+vn 0.294302 0.621675 0.725883
+vn 0.272971 0.961311 -0.0369979
+vn 0.272971 0.961311 -0.0369979
+vn 0.272971 0.961311 -0.0369979
+vn 0.285633 0.944776 0.160665
+vn 0.285633 0.944776 0.160665
+vn 0.285633 0.944776 0.160665
+vn 0.817917 0.575067 -0.0175819
+vn 0.817917 0.575067 -0.0175819
+vn 0.817917 0.575067 -0.0175819
+vn 0.00726454 0.976715 -0.21442
+vn 0.00726454 0.976715 -0.21442
+vn 0.00726454 0.976715 -0.21442
+vn -0.0700477 0.947798 -0.311083
+vn -0.0700477 0.947798 -0.311083
+vn -0.0700477 0.947798 -0.311083
+vn -0.114677 0.970134 -0.213752
+vn -0.114677 0.970134 -0.213752
+vn -0.114677 0.970134 -0.213752
+vn 0.931475 -0.357996 0.0647552
+vn 0.931475 -0.357996 0.0647552
+vn 0.931475 -0.357996 0.0647552
+vn 0.787485 -0.616333 0.000932212
+vn 0.787485 -0.616333 0.000932212
+vn 0.787485 -0.616333 0.000932212
+vn 0.709899 -0.704144 -0.0150061
+vn 0.709899 -0.704144 -0.0150061
+vn 0.709899 -0.704144 -0.0150061
+vn 0.693537 -0.720393 -0.00639169
+vn 0.693537 -0.720393 -0.00639169
+vn 0.693537 -0.720393 -0.00639169
+vn 0.14113 -0.989782 0.0203659
+vn 0.14113 -0.989782 0.0203659
+vn 0.14113 -0.989782 0.0203659
+vn 0.411357 -0.911433 0.00874189
+vn 0.411357 -0.911433 0.00874189
+vn 0.411357 -0.911433 0.00874189
+vn 0.139445 -0.960025 0.24271
+vn 0.139445 -0.960025 0.24271
+vn 0.139445 -0.960025 0.24271
+vn 0.510302 -0.859851 -0.0157637
+vn 0.510302 -0.859851 -0.0157637
+vn 0.510302 -0.859851 -0.0157637
+vn 0.526758 -0.849977 -0.00805915
+vn 0.526758 -0.849977 -0.00805915
+vn 0.526758 -0.849977 -0.00805915
+vn 0.515507 0.558131 0.650186
+vn 0.515507 0.558131 0.650186
+vn 0.515507 0.558131 0.650186
+vn 0.0255165 0.992891 -0.116259
+vn 0.0255165 0.992891 -0.116259
+vn 0.0255165 0.992891 -0.116259
+vn -0.689214 0.722603 0.05319
+vn -0.689214 0.722603 0.05319
+vn -0.689214 0.722603 0.05319
+vn -0.745053 0.665444 0.0456011
+vn -0.745053 0.665444 0.0456011
+vn -0.745053 0.665444 0.0456011
+vn -0.702502 0.605763 0.373553
+vn -0.702502 0.605763 0.373553
+vn -0.702502 0.605763 0.373553
+vn -0.466209 0.636218 0.614716
+vn -0.466209 0.636218 0.614716
+vn -0.466209 0.636218 0.614716
+vn -0.527958 0.588265 0.612539
+vn -0.527958 0.588265 0.612539
+vn -0.527958 0.588265 0.612539
+vn -0.429577 0.883814 -0.1853
+vn -0.429577 0.883814 -0.1853
+vn -0.429577 0.883814 -0.1853
+vn -0.958757 0.271649 -0.083616
+vn -0.958757 0.271649 -0.083616
+vn -0.958757 0.271649 -0.083616
+vn -0.807419 -0.589977 0.00141879
+vn -0.807419 -0.589977 0.00141879
+vn -0.807419 -0.589977 0.00141879
+vn -0.902267 -0.430621 -0.0218969
+vn -0.902267 -0.430621 -0.0218969
+vn -0.902267 -0.430621 -0.0218969
+vn -0.578332 -0.815429 -0.0246207
+vn -0.578332 -0.815429 -0.0246207
+vn -0.578332 -0.815429 -0.0246207
+vn -0.45102 -0.88598 0.107795
+vn -0.45102 -0.88598 0.107795
+vn -0.45102 -0.88598 0.107795
+vn -0.492523 -0.85076 0.183379
+vn -0.492523 -0.85076 0.183379
+vn -0.492523 -0.85076 0.183379
+vn -0.513719 -0.856228 0.0544642
+vn -0.513719 -0.856228 0.0544642
+vn -0.513719 -0.856228 0.0544642
+vn 0.0275203 -0.968074 0.249151
+vn 0.0275203 -0.968074 0.249151
+vn 0.0275203 -0.968074 0.249151
+vn 0.553316 0.723971 0.411956
+vn 0.553316 0.723971 0.411956
+vn 0.553316 0.723971 0.411956
+vn 0.656937 0.557009 0.508108
+vn 0.656937 0.557009 0.508108
+vn 0.656937 0.557009 0.508108
+vn 0.82631 -0.0368194 0.56201
+vn 0.82631 -0.0368194 0.56201
+vn 0.82631 -0.0368194 0.56201
+vn 0.747492 0.644128 -0.162344
+vn 0.747492 0.644128 -0.162344
+vn 0.747492 0.644128 -0.162344
+vn -0.111684 0.727176 0.677305
+vn -0.111684 0.727176 0.677305
+vn -0.111684 0.727176 0.677305
+vn 0.221907 0.974335 -0.0377868
+vn 0.221907 0.974335 -0.0377868
+vn 0.221907 0.974335 -0.0377868
+vn 0.342509 0.919318 -0.193758
+vn 0.342509 0.919318 -0.193758
+vn 0.342509 0.919318 -0.193758
+vn 0.193999 0.95861 -0.208402
+vn 0.193999 0.95861 -0.208402
+vn 0.193999 0.95861 -0.208402
+vn 0.222107 0.952643 -0.207701
+vn 0.222107 0.952643 -0.207701
+vn 0.222107 0.952643 -0.207701
+vn 0.0623772 0.974292 -0.21648
+vn 0.0623772 0.974292 -0.21648
+vn 0.0623772 0.974292 -0.21648
+vn 0.924591 -0.380962 -0.000235392
+vn 0.924591 -0.380962 -0.000235392
+vn 0.924591 -0.380962 -0.000235392
+vn 0.941457 -0.336055 -0.0269543
+vn 0.941457 -0.336055 -0.0269543
+vn 0.941457 -0.336055 -0.0269543
+vn 0.730863 -0.670552 0.127278
+vn 0.730863 -0.670552 0.127278
+vn 0.730863 -0.670552 0.127278
+vn 0.625243 -0.7804 0.0068183
+vn 0.625243 -0.7804 0.0068183
+vn 0.625243 -0.7804 0.0068183
+vn 0.0372867 -0.992721 0.114517
+vn 0.0372867 -0.992721 0.114517
+vn 0.0372867 -0.992721 0.114517
+vn 0.310811 -0.950453 -0.00595897
+vn 0.310811 -0.950453 -0.00595897
+vn 0.310811 -0.950453 -0.00595897
+vn 0.480534 -0.87204 0.0929139
+vn 0.480534 -0.87204 0.0929139
+vn 0.480534 -0.87204 0.0929139
+vn 0.634203 -0.758037 0.152205
+vn 0.634203 -0.758037 0.152205
+vn 0.634203 -0.758037 0.152205
+vn 0.483673 -0.855382 0.185426
+vn 0.483673 -0.855382 0.185426
+vn 0.483673 -0.855382 0.185426
+vn 0.589619 -0.801116 0.102776
+vn 0.589619 -0.801116 0.102776
+vn 0.589619 -0.801116 0.102776
+vn -0.381517 0.924209 -0.0168392
+vn -0.381517 0.924209 -0.0168392
+vn -0.381517 0.924209 -0.0168392
+vn -0.161907 0.951323 -0.262243
+vn -0.161907 0.951323 -0.262243
+vn -0.161907 0.951323 -0.262243
+vn -0.565736 0.580229 0.585898
+vn -0.565736 0.580229 0.585898
+vn -0.565736 0.580229 0.585898
+vn -0.616121 0.76937 -0.168716
+vn -0.616121 0.76937 -0.168716
+vn -0.616121 0.76937 -0.168716
+vn -0.724402 0.670097 -0.161901
+vn -0.724402 0.670097 -0.161901
+vn -0.724402 0.670097 -0.161901
+vn -0.182692 0.919396 -0.348331
+vn -0.182692 0.919396 -0.348331
+vn -0.182692 0.919396 -0.348331
+vn -0.131943 0.93732 -0.322525
+vn -0.131943 0.93732 -0.322525
+vn -0.131943 0.93732 -0.322525
+vn -0.00585366 -0.113557 -0.993514
+vn -0.00585366 -0.113557 -0.993514
+vn -0.00585366 -0.113557 -0.993514
+vn 0.00715365 -0.100429 -0.994919
+vn 0.00715365 -0.100429 -0.994919
+vn 0.00715365 -0.100429 -0.994919
+vn -0.052384 -0.147853 -0.987621
+vn -0.052384 -0.147853 -0.987621
+vn -0.052384 -0.147853 -0.987621
+vn 0.0261667 -0.0777381 -0.99663
+vn 0.0261667 -0.0777381 -0.99663
+vn 0.0261667 -0.0777381 -0.99663
+vn -0.135099 -0.189959 -0.972452
+vn -0.135099 -0.189959 -0.972452
+vn -0.135099 -0.189959 -0.972452
+vn 0.0365308 -0.0618727 -0.997415
+vn 0.0365308 -0.0618727 -0.997415
+vn 0.0365308 -0.0618727 -0.997415
+vn 0.0448731 -0.0445414 -0.997999
+vn 0.0448731 -0.0445414 -0.997999
+vn 0.0448731 -0.0445414 -0.997999
+vn -0.49804 -0.235316 -0.834615
+vn -0.49804 -0.235316 -0.834615
+vn -0.49804 -0.235316 -0.834615
+vn 0.0488686 -0.0326944 -0.99827
+vn 0.0488686 -0.0326944 -0.99827
+vn 0.0488686 -0.0326944 -0.99827
+vn 0.0522897 -0.0176803 -0.998475
+vn 0.0522897 -0.0176803 -0.998475
+vn 0.0522897 -0.0176803 -0.998475
+vn 0.0529451 -0.00767091 -0.998568
+vn 0.0529451 -0.00767091 -0.998568
+vn 0.0529451 -0.00767091 -0.998568
+vn -0.0450631 0.143968 -0.988556
+vn -0.0450631 0.143968 -0.988556
+vn -0.0450631 0.143968 -0.988556
+vn -0.175366 0.208569 -0.962157
+vn -0.175366 0.208569 -0.962157
+vn -0.175366 0.208569 -0.962157
+vn 0.0022296 0.105979 -0.994366
+vn 0.0022296 0.105979 -0.994366
+vn 0.0022296 0.105979 -0.994366
+vn -0.414828 0.243878 -0.876608
+vn -0.414828 0.243878 -0.876608
+vn -0.414828 0.243878 -0.876608
+vn -0.606306 0.206022 -0.768081
+vn -0.606306 0.206022 -0.768081
+vn -0.606306 0.206022 -0.768081
+vn 0.0309286 0.0716725 -0.996949
+vn 0.0309286 0.0716725 -0.996949
+vn 0.0309286 0.0716725 -0.996949
+vn -0.75534 0.0486657 -0.653523
+vn -0.75534 0.0486657 -0.653523
+vn -0.75534 0.0486657 -0.653523
+vn -0.724847 0.00303946 -0.688903
+vn -0.724847 0.00303946 -0.688903
+vn -0.724847 0.00303946 -0.688903
+vn 0.0440808 0.0467031 -0.997936
+vn 0.0440808 0.0467031 -0.997936
+vn 0.0440808 0.0467031 -0.997936
+vn 0.050331 0.0277102 -0.998348
+vn 0.050331 0.0277102 -0.998348
+vn 0.050331 0.0277102 -0.998348
+vn 0.0531648 0.00702168 -0.998561
+vn 0.0531648 0.00702168 -0.998561
+vn 0.0531648 0.00702168 -0.998561
+vn 0.0528575 0.00142743 -0.998601
+vn 0.0528575 0.00142743 -0.998601
+vn 0.0528575 0.00142743 -0.998601
+vn -0.72551 -0.688183 -0.00637038
+vn -0.72551 -0.688183 -0.00637038
+vn -0.72551 -0.688183 -0.00637038
+vn -0.94665 -0.321802 0.0172607
+vn -0.94665 -0.321802 0.0172607
+vn -0.94665 -0.321802 0.0172607
+vn -0.0907362 -0.989726 0.1105
+vn -0.0907362 -0.989726 0.1105
+vn -0.0907362 -0.989726 0.1105
+vn -0.161245 -0.979271 0.12259
+vn -0.161245 -0.979271 0.12259
+vn -0.161245 -0.979271 0.12259
+vn -0.645451 -0.763802 -0.000212029
+vn -0.645451 -0.763802 -0.000212029
+vn -0.645451 -0.763802 -0.000212029
+vn -0.61081 -0.789409 0.061192
+vn -0.61081 -0.789409 0.061192
+vn -0.61081 -0.789409 0.061192
+vn -0.401887 -0.91567 0.00589893
+vn -0.401887 -0.91567 0.00589893
+vn -0.401887 -0.91567 0.00589893
+vn -0.0505286 -0.967607 0.247352
+vn -0.0505286 -0.967607 0.247352
+vn -0.0505286 -0.967607 0.247352
+vn -0.052814 -0.967537 0.247148
+vn -0.052814 -0.967537 0.247148
+vn -0.052814 -0.967537 0.247148
+vn 0.58912 0.60427 0.536466
+vn 0.58912 0.60427 0.536466
+vn 0.58912 0.60427 0.536466
+vn -0.364563 0.571118 0.735471
+vn -0.364563 0.571118 0.735471
+vn -0.364563 0.571118 0.735471
+vn 0.461308 0.645784 0.608405
+vn 0.461308 0.645784 0.608405
+vn 0.461308 0.645784 0.608405
+vn 0.727558 0.685931 0.0125795
+vn 0.727558 0.685931 0.0125795
+vn 0.727558 0.685931 0.0125795
+vn 0.832771 -0.553506 -0.0110853
+vn 0.832771 -0.553506 -0.0110853
+vn 0.832771 -0.553506 -0.0110853
+vn 0.0519704 -0.997231 0.0531995
+vn 0.0519704 -0.997231 0.0531995
+vn 0.0519704 -0.997231 0.0531995
+vn -0.335969 0.903568 -0.265875
+vn -0.335969 0.903568 -0.265875
+vn -0.335969 0.903568 -0.265875
+vn -0.737117 0.58182 0.343722
+vn -0.737117 0.58182 0.343722
+vn -0.737117 0.58182 0.343722
+vn -0.931707 -0.0351985 0.361502
+vn -0.931707 -0.0351985 0.361502
+vn -0.931707 -0.0351985 0.361502
+vn -0.702042 -0.151135 -0.695913
+vn -0.702042 -0.151135 -0.695913
+vn -0.702042 -0.151135 -0.695913
+vn -0.977001 -0.212359 -0.019308
+vn -0.977001 -0.212359 -0.019308
+vn -0.977001 -0.212359 -0.019308
+vn -0.871659 -0.490088 0.00491344
+vn -0.871659 -0.490088 0.00491344
+vn -0.871659 -0.490088 0.00491344
+vn -0.0940774 -0.992305 0.0804957
+vn -0.0940774 -0.992305 0.0804957
+vn -0.0940774 -0.992305 0.0804957
+vn -0.222195 -0.969294 0.105347
+vn -0.222195 -0.969294 0.105347
+vn -0.222195 -0.969294 0.105347
+vn -0.647934 -0.747042 0.148697
+vn -0.647934 -0.747042 0.148697
+vn -0.647934 -0.747042 0.148697
+vn -0.646329 -0.74834 0.149148
+vn -0.646329 -0.74834 0.149148
+vn -0.646329 -0.74834 0.149148
+vn -0.508314 -0.861153 0.0057846
+vn -0.508314 -0.861153 0.0057846
+vn -0.508314 -0.861153 0.0057846
+vn 0.118836 -0.962534 0.243734
+vn 0.118836 -0.962534 0.243734
+vn 0.118836 -0.962534 0.243734
+vn 0.532378 0.599596 0.597543
+vn 0.532378 0.599596 0.597543
+vn 0.532378 0.599596 0.597543
+vn -0.395571 0.637923 0.660741
+vn -0.395571 0.637923 0.660741
+vn -0.395571 0.637923 0.660741
+vn 0.796984 -0.594172 0.108515
+vn 0.796984 -0.594172 0.108515
+vn 0.796984 -0.594172 0.108515
+vn 0.856912 -0.515458 0.00223381
+vn 0.856912 -0.515458 0.00223381
+vn 0.856912 -0.515458 0.00223381
+vn 0.10797 -0.993257 0.0422168
+vn 0.10797 -0.993257 0.0422168
+vn 0.10797 -0.993257 0.0422168
+vn 0.120241 -0.983518 0.135036
+vn 0.120241 -0.983518 0.135036
+vn 0.120241 -0.983518 0.135036
+vn 0.292221 -0.956346 0.0031334
+vn 0.292221 -0.956346 0.0031334
+vn 0.292221 -0.956346 0.0031334
+vn -0.0545189 0.9748 -0.216317
+vn -0.0545189 0.9748 -0.216317
+vn -0.0545189 0.9748 -0.216317
+vn -0.274039 0.920548 -0.278376
+vn -0.274039 0.920548 -0.278376
+vn -0.274039 0.920548 -0.278376
+vn -0.746571 -0.653844 0.122959
+vn -0.746571 -0.653844 0.122959
+vn -0.746571 -0.653844 0.122959
+vn -0.757066 -0.652997 -0.0211106
+vn -0.757066 -0.652997 -0.0211106
+vn -0.757066 -0.652997 -0.0211106
+vn -0.260676 -0.227869 -0.938149
+vn -0.260676 -0.227869 -0.938149
+vn -0.260676 -0.227869 -0.938149
+vn -0.280339 -0.959818 0.012647
+vn -0.280339 -0.959818 0.012647
+vn -0.280339 -0.959818 0.012647
+vn 0.877457 -0.472294 0.0837058
+vn 0.877457 -0.472294 0.0837058
+vn 0.877457 -0.472294 0.0837058
+vn 0.405199 -0.891636 0.201987
+vn 0.405199 -0.891636 0.201987
+vn 0.405199 -0.891636 0.201987
+vn 0.363443 -0.907911 0.208825
+vn 0.363443 -0.907911 0.208825
+vn 0.363443 -0.907911 0.208825
+vn 0.185909 -0.974291 0.127256
+vn 0.185909 -0.974291 0.127256
+vn 0.185909 -0.974291 0.127256
+vn 0.493859 -0.863215 0.104702
+vn 0.493859 -0.863215 0.104702
+vn 0.493859 -0.863215 0.104702
+vn -0.380331 -0.919417 0.100102
+vn -0.380331 -0.919417 0.100102
+vn -0.380331 -0.919417 0.100102
+vn -0.359298 -0.931636 0.0543967
+vn -0.359298 -0.931636 0.0543967
+vn -0.359298 -0.931636 0.0543967
+vn -0.259566 -0.964816 0.041903
+vn -0.259566 -0.964816 0.041903
+vn -0.259566 -0.964816 0.041903
+vn -0.232182 -0.971137 0.0546254
+vn -0.232182 -0.971137 0.0546254
+vn -0.232182 -0.971137 0.0546254
+vn 0.395505 -0.915301 0.0761546
+vn 0.395505 -0.915301 0.0761546
+vn 0.395505 -0.915301 0.0761546
+vn -0.824065 -0.557476 0.100685
+vn -0.824065 -0.557476 0.100685
+vn -0.824065 -0.557476 0.100685
+vn -0.891774 -0.445543 0.0789364
+vn -0.891774 -0.445543 0.0789364
+vn -0.891774 -0.445543 0.0789364
+vn -0.340588 -0.940019 -0.0190805
+vn -0.340588 -0.940019 -0.0190805
+vn -0.340588 -0.940019 -0.0190805
+vn -0.950249 -0.306182 0.0572603
+vn -0.950249 -0.306182 0.0572603
+vn -0.950249 -0.306182 0.0572603
+vn -0.321838 -0.937579 0.131778
+vn -0.321838 -0.937579 0.131778
+vn -0.321838 -0.937579 0.131778
+vn 0.324798 -0.940468 0.100129
+vn 0.324798 -0.940468 0.100129
+vn 0.324798 -0.940468 0.100129
+vn 0.23546 -0.967325 0.0940247
+vn 0.23546 -0.967325 0.0940247
+vn 0.23546 -0.967325 0.0940247
+vn 0.232639 -0.96852 0.0885842
+vn 0.232639 -0.96852 0.0885842
+vn 0.232639 -0.96852 0.0885842
+
+# Mesh '<STL_BINARY>' with 300 faces
+g <STL_BINARY>
+usemtl DefaultMaterial
+f  1//1 2//2 3//3
+f  4//4 5//5 6//6
+f  7//7 8//8 9//9
+f  10//10 11//11 12//12
+f  13//13 14//14 15//15
+f  16//16 17//17 18//18
+f  19//19 20//20 21//21
+f  22//22 23//23 24//24
+f  25//25 26//26 27//27
+f  28//28 29//29 30//30
+f  31//31 32//32 33//33
+f  34//34 35//35 36//36
+f  37//37 38//38 39//39
+f  40//40 41//41 42//42
+f  43//43 44//44 45//45
+f  46//46 47//47 48//48
+f  49//49 50//50 51//51
+f  52//52 53//53 54//54
+f  55//55 56//56 57//57
+f  58//58 59//59 60//60
+f  61//61 62//62 63//63
+f  64//64 65//65 66//66
+f  67//67 68//68 69//69
+f  70//70 71//71 72//72
+f  73//73 74//74 75//75
+f  76//76 77//77 78//78
+f  79//79 80//80 81//81
+f  82//82 83//83 84//84
+f  85//85 86//86 87//87
+f  88//88 89//89 90//90
+f  91//91 92//92 93//93
+f  94//94 95//95 96//96
+f  97//97 98//98 99//99
+f  100//100 101//101 102//102
+f  103//103 104//104 105//105
+f  106//106 107//107 108//108
+f  109//109 110//110 111//111
+f  112//112 113//113 114//114
+f  115//115 116//116 117//117
+f  118//118 119//119 120//120
+f  121//121 122//122 123//123
+f  124//124 125//125 126//126
+f  127//127 128//128 129//129
+f  130//130 131//131 132//132
+f  133//133 134//134 135//135
+f  136//136 137//137 138//138
+f  139//139 140//140 141//141
+f  142//142 143//143 144//144
+f  145//145 146//146 147//147
+f  148//148 149//149 150//150
+f  151//151 152//152 153//153
+f  154//154 155//155 156//156
+f  157//157 158//158 159//159
+f  160//160 161//161 162//162
+f  163//163 164//164 165//165
+f  166//166 167//167 168//168
+f  169//169 170//170 171//171
+f  172//172 173//173 174//174
+f  175//175 176//176 177//177
+f  178//178 179//179 180//180
+f  181//181 182//182 183//183
+f  184//184 185//185 186//186
+f  187//187 188//188 189//189
+f  190//190 191//191 192//192
+f  193//193 194//194 195//195
+f  196//196 197//197 198//198
+f  199//199 200//200 201//201
+f  202//202 203//203 204//204
+f  205//205 206//206 207//207
+f  208//208 209//209 210//210
+f  211//211 212//212 213//213
+f  214//214 215//215 216//216
+f  217//217 218//218 219//219
+f  220//220 221//221 222//222
+f  223//223 224//224 225//225
+f  226//226 227//227 228//228
+f  229//229 230//230 231//231
+f  232//232 233//233 234//234
+f  235//235 236//236 237//237
+f  238//238 239//239 240//240
+f  241//241 242//242 243//243
+f  244//244 245//245 246//246
+f  247//247 248//248 249//249
+f  250//250 251//251 252//252
+f  253//253 254//254 255//255
+f  256//256 257//257 258//258
+f  259//259 260//260 261//261
+f  262//262 263//263 264//264
+f  265//265 266//266 267//267
+f  268//268 269//269 270//270
+f  271//271 272//272 273//273
+f  274//274 275//275 276//276
+f  277//277 278//278 279//279
+f  280//280 281//281 282//282
+f  283//283 284//284 285//285
+f  286//286 287//287 288//288
+f  289//289 290//290 291//291
+f  292//292 293//293 294//294
+f  295//295 296//296 297//297
+f  298//298 299//299 300//300
+f  301//301 302//302 303//303
+f  304//304 305//305 306//306
+f  307//307 308//308 309//309
+f  310//310 311//311 312//312
+f  313//313 314//314 315//315
+f  316//316 317//317 318//318
+f  319//319 320//320 321//321
+f  322//322 323//323 324//324
+f  325//325 326//326 327//327
+f  328//328 329//329 330//330
+f  331//331 332//332 333//333
+f  334//334 335//335 336//336
+f  337//337 338//338 339//339
+f  340//340 341//341 342//342
+f  343//343 344//344 345//345
+f  346//346 347//347 348//348
+f  349//349 350//350 351//351
+f  352//352 353//353 354//354
+f  355//355 356//356 357//357
+f  358//358 359//359 360//360
+f  361//361 362//362 363//363
+f  364//364 365//365 366//366
+f  367//367 368//368 369//369
+f  370//370 371//371 372//372
+f  373//373 374//374 375//375
+f  376//376 377//377 378//378
+f  379//379 380//380 381//381
+f  382//382 383//383 384//384
+f  385//385 386//386 387//387
+f  388//388 389//389 390//390
+f  391//391 392//392 393//393
+f  394//394 395//395 396//396
+f  397//397 398//398 399//399
+f  400//400 401//401 402//402
+f  403//403 404//404 405//405
+f  406//406 407//407 408//408
+f  409//409 410//410 411//411
+f  412//412 413//413 414//414
+f  415//415 416//416 417//417
+f  418//418 419//419 420//420
+f  421//421 422//422 423//423
+f  424//424 425//425 426//426
+f  427//427 428//428 429//429
+f  430//430 431//431 432//432
+f  433//433 434//434 435//435
+f  436//436 437//437 438//438
+f  439//439 440//440 441//441
+f  442//442 443//443 444//444
+f  445//445 446//446 447//447
+f  448//448 449//449 450//450
+f  451//451 452//452 453//453
+f  454//454 455//455 456//456
+f  457//457 458//458 459//459
+f  460//460 461//461 462//462
+f  463//463 464//464 465//465
+f  466//466 467//467 468//468
+f  469//469 470//470 471//471
+f  472//472 473//473 474//474
+f  475//475 476//476 477//477
+f  478//478 479//479 480//480
+f  481//481 482//482 483//483
+f  484//484 485//485 486//486
+f  487//487 488//488 489//489
+f  490//490 491//491 492//492
+f  493//493 494//494 495//495
+f  496//496 497//497 498//498
+f  499//499 500//500 501//501
+f  502//502 503//503 504//504
+f  505//505 506//506 507//507
+f  508//508 509//509 510//510
+f  511//511 512//512 513//513
+f  514//514 515//515 516//516
+f  517//517 518//518 519//519
+f  520//520 521//521 522//522
+f  523//523 524//524 525//525
+f  526//526 527//527 528//528
+f  529//529 530//530 531//531
+f  532//532 533//533 534//534
+f  535//535 536//536 537//537
+f  538//538 539//539 540//540
+f  541//541 542//542 543//543
+f  544//544 545//545 546//546
+f  547//547 548//548 549//549
+f  550//550 551//551 552//552
+f  553//553 554//554 555//555
+f  556//556 557//557 558//558
+f  559//559 560//560 561//561
+f  562//562 563//563 564//564
+f  565//565 566//566 567//567
+f  568//568 569//569 570//570
+f  571//571 572//572 573//573
+f  574//574 575//575 576//576
+f  577//577 578//578 579//579
+f  580//580 581//581 582//582
+f  583//583 584//584 585//585
+f  586//586 587//587 588//588
+f  589//589 590//590 591//591
+f  592//592 593//593 594//594
+f  595//595 596//596 597//597
+f  598//598 599//599 600//600
+f  601//601 602//602 603//603
+f  604//604 605//605 606//606
+f  607//607 608//608 609//609
+f  610//610 611//611 612//612
+f  613//613 614//614 615//615
+f  616//616 617//617 618//618
+f  619//619 620//620 621//621
+f  622//622 623//623 624//624
+f  625//625 626//626 627//627
+f  628//628 629//629 630//630
+f  631//631 632//632 633//633
+f  634//634 635//635 636//636
+f  637//637 638//638 639//639
+f  640//640 641//641 642//642
+f  643//643 644//644 645//645
+f  646//646 647//647 648//648
+f  649//649 650//650 651//651
+f  652//652 653//653 654//654
+f  655//655 656//656 657//657
+f  658//658 659//659 660//660
+f  661//661 662//662 663//663
+f  664//664 665//665 666//666
+f  667//667 668//668 669//669
+f  670//670 671//671 672//672
+f  673//673 674//674 675//675
+f  676//676 677//677 678//678
+f  679//679 680//680 681//681
+f  682//682 683//683 684//684
+f  685//685 686//686 687//687
+f  688//688 689//689 690//690
+f  691//691 692//692 693//693
+f  694//694 695//695 696//696
+f  697//697 698//698 699//699
+f  700//700 701//701 702//702
+f  703//703 704//704 705//705
+f  706//706 707//707 708//708
+f  709//709 710//710 711//711
+f  712//712 713//713 714//714
+f  715//715 716//716 717//717
+f  718//718 719//719 720//720
+f  721//721 722//722 723//723
+f  724//724 725//725 726//726
+f  727//727 728//728 729//729
+f  730//730 731//731 732//732
+f  733//733 734//734 735//735
+f  736//736 737//737 738//738
+f  739//739 740//740 741//741
+f  742//742 743//743 744//744
+f  745//745 746//746 747//747
+f  748//748 749//749 750//750
+f  751//751 752//752 753//753
+f  754//754 755//755 756//756
+f  757//757 758//758 759//759
+f  760//760 761//761 762//762
+f  763//763 764//764 765//765
+f  766//766 767//767 768//768
+f  769//769 770//770 771//771
+f  772//772 773//773 774//774
+f  775//775 776//776 777//777
+f  778//778 779//779 780//780
+f  781//781 782//782 783//783
+f  784//784 785//785 786//786
+f  787//787 788//788 789//789
+f  790//790 791//791 792//792
+f  793//793 794//794 795//795
+f  796//796 797//797 798//798
+f  799//799 800//800 801//801
+f  802//802 803//803 804//804
+f  805//805 806//806 807//807
+f  808//808 809//809 810//810
+f  811//811 812//812 813//813
+f  814//814 815//815 816//816
+f  817//817 818//818 819//819
+f  820//820 821//821 822//822
+f  823//823 824//824 825//825
+f  826//826 827//827 828//828
+f  829//829 830//830 831//831
+f  832//832 833//833 834//834
+f  835//835 836//836 837//837
+f  838//838 839//839 840//840
+f  841//841 842//842 843//843
+f  844//844 845//845 846//846
+f  847//847 848//848 849//849
+f  850//850 851//851 852//852
+f  853//853 854//854 855//855
+f  856//856 857//857 858//858
+f  859//859 860//860 861//861
+f  862//862 863//863 864//864
+f  865//865 866//866 867//867
+f  868//868 869//869 870//870
+f  871//871 872//872 873//873
+f  874//874 875//875 876//876
+f  877//877 878//878 879//879
+f  880//880 881//881 882//882
+f  883//883 884//884 885//885
+f  886//886 887//887 888//888
+f  889//889 890//890 891//891
+f  892//892 893//893 894//894
+f  895//895 896//896 897//897
+f  898//898 899//899 900//900
+
diff --git a/python/joltsim/assets/franka_panda/meshes/collision/link6.obj b/python/joltsim/assets/franka_panda/meshes/collision/link6.obj
new file mode 100644
index 0000000..2aeb4ad
--- /dev/null
+++ b/python/joltsim/assets/franka_panda/meshes/collision/link6.obj
@@ -0,0 +1,4916 @@
+# Blender v2.79 (sub 0) OBJ File: 'link2.blend'
+# www.blender.org
+mtllib link6.mtl
+o node6_Shell.003
+v 0.114782 0.070733 0.000808
+v 0.115188 0.070383 -0.000318
+v 0.113772 0.071392 0.000540
+v 0.113932 0.071257 -0.000770
+v 0.087290 0.076886 -0.002163
+v 0.086935 0.076943 -0.001758
+v 0.088626 0.076659 0.002480
+v 0.088580 0.076647 0.001758
+v 0.085698 0.077169 0.000137
+v 0.085209 0.077274 -0.000729
+v 0.086547 0.077000 -0.000363
+v 0.086058 0.077105 -0.001230
+v 0.085277 0.077323 0.000372
+v 0.085867 0.077212 0.001411
+v 0.090106 0.076386 -0.000267
+v 0.090501 0.076330 -0.000871
+v 0.089366 0.076501 -0.000453
+v 0.088770 0.076612 0.001791
+v 0.088137 0.076706 0.000425
+v 0.086619 0.076985 0.000137
+v 0.087080 0.076910 -0.001597
+v 0.088043 0.076722 0.000525
+v 0.087694 0.077106 0.005073
+v 0.093074 0.076027 -0.000729
+v 0.085097 0.077389 0.004045
+v 0.092168 0.075989 0.002868
+v 0.083472 0.077492 0.002147
+v 0.090418 0.076452 0.004438
+v 0.083225 0.078069 -0.000913
+v 0.088759 0.076750 -0.005051
+v 0.091417 0.076276 -0.003725
+v 0.085081 0.077511 -0.004129
+v 0.088793 0.077050 -0.008616
+v 0.096812 0.075663 -0.000832
+v 0.079297 0.078740 -0.000891
+v 0.087277 0.077314 -0.008844
+v 0.073427 0.080076 -0.005507
+v 0.087416 0.077273 0.008617
+v 0.079782 0.078654 0.000259
+v 0.096589 0.075658 0.000703
+v 0.088927 0.077044 0.008835
+v 0.075960 0.079811 -0.000860
+v 0.089143 0.077430 0.012064
+v 0.079079 0.078820 0.000963
+v 0.088730 0.077594 0.012676
+v 0.075715 0.079924 0.000728
+v 0.087470 0.077811 0.012611
+v 0.089116 0.077486 -0.012216
+v 0.088239 0.077688 -0.012863
+v 0.100708 0.075503 -0.000716
+v 0.100426 0.075479 0.000852
+v 0.087273 0.077772 -0.012264
+v 0.073332 0.079890 0.004934
+v 0.072444 0.080062 0.000176
+v 0.086542 0.077545 0.015661
+v 0.103796 0.074550 -0.002229
+v 0.082486 0.078369 -0.014870
+v 0.086285 0.077688 -0.015733
+v 0.092088 0.076759 -0.015641
+v 0.075371 0.079531 0.009001
+v 0.079851 0.078858 0.013834
+v 0.093028 0.076299 0.014973
+v 0.094850 0.076770 0.014046
+v 0.100277 0.075097 0.009696
+v 0.102937 0.074749 0.004804
+v 0.103405 0.075301 0.002573
+v 0.073584 0.080531 0.006134
+v 0.101427 0.075124 -0.008690
+v 0.098154 0.075478 -0.012102
+v 0.079421 0.079484 -0.012773
+v 0.075944 0.079343 -0.009578
+v 0.063180 0.081607 0.000000
+v 0.063820 0.081627 -0.000738
+v 0.063282 0.079899 -0.016882
+v 0.058828 0.080831 -0.008063
+v 0.058065 0.080680 -0.001754
+v 0.064535 0.080580 -0.016623
+v 0.065971 0.079952 -0.016412
+v 0.065476 0.079908 0.016935
+v 0.062812 0.079856 0.016121
+v 0.071460 0.080366 -0.010203
+v 0.071625 0.080191 -0.012325
+v 0.067525 0.081625 -0.000610
+v 0.068553 0.080713 -0.002228
+v 0.069073 0.080682 0.004643
+v 0.071758 0.080170 0.011326
+v 0.059305 0.080610 0.009298
+v 0.071182 0.081059 0.011660
+v 0.064546 0.081648 0.000250
+v 0.063820 0.081627 0.000738
+v 0.062203 0.081396 0.000382
+v 0.063653 0.081618 0.001350
+v 0.062203 0.081415 -0.000381
+v 0.063646 0.081622 -0.001351
+v 0.064541 0.081596 -0.000252
+v 0.112935 0.071868 0.000570
+v 0.115915 0.070007 -0.000688
+v 0.115521 0.070173 0.001211
+v 0.114108 0.071178 0.001654
+v 0.113154 0.071721 -0.000971
+v 0.114386 0.070910 -0.001708
+v 0.111065 0.070924 -0.017029
+v 0.104527 0.074225 -0.011488
+v 0.107585 0.073626 0.002990
+v 0.106088 0.074004 -0.007668
+v 0.111945 0.070014 0.017678
+v 0.113566 0.069568 0.017291
+v 0.119848 0.065940 0.010555
+v 0.109642 0.071964 0.016249
+v 0.104733 0.074288 0.011659
+v 0.105585 0.075040 0.012318
+v 0.108910 0.074021 0.001229
+v 0.110796 0.072474 -0.016169
+v 0.113132 0.069809 -0.017098
+v 0.112547 0.070389 0.017902
+v 0.104890 0.074692 -0.012929
+v 0.118085 0.067631 0.013054
+v 0.119895 0.066091 -0.010928
+v 0.120654 0.065400 -0.006345
+v 0.121218 0.065184 0.002718
+v 0.104398 0.072656 -0.023703
+v 0.102587 0.072679 -0.026448
+v 0.071273 0.079018 -0.022957
+v 0.071848 0.078332 -0.025629
+v 0.088406 0.077843 -0.023155
+v 0.087076 0.077789 -0.025915
+v 0.088449 0.075265 -0.030667
+v 0.089814 0.077504 -0.024625
+v 0.076480 0.080167 -0.017647
+v 0.087718 0.077188 -0.026543
+v 0.099821 0.075499 -0.016536
+v 0.088427 0.077563 -0.024495
+v 0.087752 0.077826 -0.023800
+v 0.076580 0.079278 -0.016654
+v 0.080734 0.076713 -0.029281
+v 0.083168 0.078294 -0.019389
+v 0.092346 0.076753 -0.019437
+v 0.086556 0.077552 0.025895
+v 0.087221 0.077244 0.026609
+v 0.087465 0.077609 0.025010
+v 0.088187 0.077632 0.024299
+v 0.089761 0.077386 0.024126
+v 0.086625 0.077942 0.024126
+v 0.088854 0.077353 0.025004
+v 0.088963 0.076921 0.026611
+v 0.089706 0.077053 0.025916
+v 0.088129 0.077319 0.025717
+v 0.092857 0.077357 0.020560
+v 0.075353 0.078917 0.026307
+v 0.075967 0.079658 0.016717
+v 0.083262 0.078433 0.019182
+v 0.071568 0.078597 0.024285
+v 0.103391 0.072562 0.025511
+v 0.087344 0.077947 0.023423
+v 0.089084 0.077630 0.023422
+v 0.100286 0.075325 0.016590
+v 0.098192 0.075660 0.016868
+v 0.071774 0.076718 0.025341
+v 0.071961 0.076469 0.023460
+v 0.070967 0.075144 0.022503
+v 0.071811 0.078851 0.022041
+v 0.078024 0.079087 0.017105
+v 0.096722 0.076030 0.017787
+v 0.090060 0.077184 0.019742
+v 0.072258 0.078274 0.025589
+v 0.104032 0.072548 0.023361
+v 0.103462 0.074086 0.020734
+v 0.087518 0.075682 0.030246
+v 0.079544 0.077024 0.029039
+v 0.094795 0.074327 0.029386
+v -0.035142 -0.030092 0.029750
+v -0.043682 0.016499 0.028797
+v 0.062577 0.009696 0.040866
+v 0.064418 -0.000010 0.041081
+v -0.016227 -0.041631 0.031896
+v 0.048397 0.033338 0.039238
+v 0.012456 0.040157 0.035200
+v -0.002978 0.043678 0.033400
+v -0.042401 -0.019205 0.028909
+v 0.061271 0.018828 0.040718
+v 0.037619 0.035213 0.038010
+v 0.021879 0.040094 0.036216
+v 0.060588 0.025004 0.040639
+v -0.004094 -0.043684 0.033279
+v 0.061319 -0.023225 0.040739
+v 0.051909 -0.031674 0.039643
+v -0.014726 0.042512 0.032084
+v 0.060308 0.022082 0.040608
+v 0.061176 -0.019189 0.040726
+v 0.057080 0.026877 0.040244
+v -0.034180 0.031093 0.029855
+v -0.046250 -0.006981 0.028486
+v 0.025486 -0.039354 0.036639
+v 0.064765 -0.000006 0.041090
+v 0.062875 -0.004365 0.040904
+v 0.033489 0.036027 0.037973
+v 0.040319 0.034791 0.038804
+v 0.061668 0.016214 0.041799
+v 0.061027 0.019759 0.041552
+v 0.060451 0.021706 0.041356
+v 0.059371 0.024520 0.041103
+v 0.063364 0.005610 0.041825
+v 0.062291 -0.010393 0.041709
+v -0.040797 0.015052 0.034630
+v 0.058060 0.027251 0.041649
+v -0.014613 0.020235 0.052859
+v -0.018212 0.032661 0.042361
+v -0.033009 0.011986 0.043234
+v -0.026341 0.036818 0.031998
+v 0.062483 0.019829 0.042066
+v 0.001805 0.024967 0.055447
+v 0.037917 0.019863 0.055675
+v 0.055976 0.021319 0.047383
+v -0.025130 -0.001527 0.050250
+v 0.048470 -0.010009 0.054236
+v 0.039840 0.029679 0.046559
+v -0.031071 0.024459 0.039339
+v -0.001945 0.037617 0.042455
+v -0.046418 0.003074 0.029831
+v 0.058881 -0.000007 0.047568
+v 0.047830 0.012134 0.054323
+v 0.034784 -0.037172 0.038988
+v -0.023546 -0.038272 0.032985
+v 0.020646 -0.023619 0.056396
+v -0.032578 -0.012664 0.043400
+v -0.040873 -0.007247 0.037333
+v -0.031488 -0.023644 0.039709
+v 0.049094 -0.026992 0.046311
+v -0.016214 -0.034672 0.041861
+v 0.059523 -0.025930 0.041250
+v -0.017435 -0.017780 0.052197
+v 0.055420 -0.020660 0.047693
+v 0.043097 -0.017576 0.054983
+v 0.061995 -0.021041 0.041508
+v -0.005236 -0.024112 0.054450
+v 0.000030 -0.036514 0.043779
+v 0.045886 -0.010634 0.053238
+v 0.046746 0.005497 0.053088
+v 0.046775 -0.004213 0.053091
+v 0.029369 -0.019459 0.054572
+v 0.040243 -0.016391 0.053933
+v 0.043583 -0.014320 0.053550
+v -0.014354 0.017338 0.051424
+v -0.019161 0.011918 0.050408
+v -0.022384 0.003721 0.049565
+v 0.042184 0.015500 0.053780
+v 0.033526 0.018384 0.054388
+v 0.023082 0.020826 0.054607
+v 0.045479 0.011672 0.053283
+v 0.011435 0.022004 0.054233
+v -0.003469 0.021880 0.052990
+v -0.008816 0.020518 0.052300
+v 0.016337 -0.021735 0.054469
+v -0.010681 -0.019673 0.052019
+v -0.003875 -0.021919 0.052968
+v -0.021947 -0.005338 0.049685
+v -0.019019 -0.012157 0.050456
+v -0.014872 -0.016803 0.051332
+v -0.021483 0.012055 0.051205
+v 0.061350 -0.022501 0.041431
+v 0.083507 0.077984 0.015422
+v 0.079163 0.078689 0.013467
+v 0.075957 0.079282 0.010420
+v 0.072673 0.080019 0.003679
+v 0.098177 0.075356 0.012536
+v 0.093671 0.076201 0.015092
+v 0.089040 0.077040 0.016090
+v 0.104167 0.074257 -0.000699
+v 0.102357 0.074692 0.007312
+v 0.102894 0.074564 -0.005851
+v 0.099175 0.075240 -0.011652
+v 0.086662 0.077478 -0.016069
+v 0.081440 0.078311 -0.014685
+v 0.077504 0.078983 -0.012072
+v 0.074400 0.079608 -0.008174
+v 0.072415 0.079962 -0.002579
+v 0.093403 0.076250 -0.015212
+v 0.107369 0.074193 0.003277
+v 0.104450 0.074624 0.010590
+v 0.069009 0.080912 -0.002187
+v 0.071926 0.080537 0.011038
+v 0.071069 0.080405 0.013120
+v 0.065544 0.079847 0.017035
+v 0.057585 0.080403 0.000275
+v 0.058329 0.080370 0.005857
+v 0.060091 0.080055 0.011933
+v 0.119634 0.065308 0.011113
+v 0.115943 0.067975 0.015286
+v 0.112793 0.069679 0.018097
+v 0.105058 0.074413 0.013096
+v 0.073501 0.079599 0.019502
+v 0.085711 0.078022 0.019300
+v 0.094561 0.076478 0.018347
+v 0.082214 0.078657 0.018517
+v 0.090371 0.077288 0.019369
+v 0.099048 0.075621 0.016496
+v 0.101246 0.074999 0.017381
+v 0.104559 0.072934 0.022791
+v 0.103425 0.072057 0.026043
+v 0.088448 0.074929 0.030575
+v 0.072161 0.077927 0.026073
+v 0.079432 0.076587 0.029343
+v 0.096208 0.073408 0.029251
+v 0.071060 0.078810 0.023001
+v 0.104525 0.074683 -0.010298
+v 0.107055 0.074222 -0.004599
+v 0.104925 0.074460 -0.012996
+v 0.110909 0.071321 -0.017684
+v 0.113430 0.069264 -0.017861
+v 0.117365 0.067087 -0.013624
+v 0.121489 0.064228 -0.000806
+v 0.121084 0.064366 0.005199
+v 0.119999 0.065102 -0.010345
+v 0.058879 0.080237 -0.008635
+v 0.065350 0.079697 -0.017069
+v 0.063198 0.079623 -0.016739
+v 0.067979 0.080274 -0.015456
+v 0.071771 0.080424 -0.010162
+v 0.071532 0.080207 -0.012685
+v 0.070526 0.080636 -0.007429
+v 0.076808 0.079450 0.016147
+v 0.069616 0.080871 0.005315
+v 0.098362 0.075784 -0.016599
+v 0.104079 0.074956 0.011271
+v 0.087672 0.077738 -0.019522
+v 0.092926 0.076765 -0.018851
+v 0.082585 0.078544 -0.018610
+v 0.075511 0.079585 -0.017023
+v 0.077864 0.079397 -0.016548
+v 0.072263 0.079443 -0.021109
+v 0.070907 0.078583 -0.023639
+v 0.071853 0.077862 -0.025882
+v 0.103522 0.071881 -0.026014
+v 0.084592 0.075614 -0.030356
+v 0.092420 0.074133 -0.030141
+v 0.078674 0.076784 -0.029048
+v 0.074119 0.077591 -0.027131
+v 0.102986 0.074205 -0.019903
+v 0.100098 0.075384 -0.016555
+v 0.062161 0.079554 0.015993
+v 0.110107 0.071712 0.017290
+v 0.106954 0.073642 -0.014781
+v 0.061417 0.079802 -0.014639
+v 0.098438 0.072983 -0.028438
+v 0.104505 0.072928 -0.023082
+v 0.071469 0.076424 0.029953
+v 0.123145 0.062284 0.005787
+v 0.080873 0.074586 0.033548
+v 0.053877 0.079810 -0.000743
+v 0.114231 0.067899 0.020946
+v 0.059285 0.078751 0.018744
+v 0.101175 0.070644 0.031121
+v 0.108115 0.069310 0.026683
+v 0.112815 0.068479 -0.022258
+v 0.062022 0.078213 -0.022101
+v 0.054817 0.079601 -0.007974
+v 0.110985 0.068662 -0.024043
+v 0.067327 0.077222 -0.027383
+v 0.120493 0.064326 -0.014112
+v 0.095762 0.071727 -0.033111
+v 0.120045 0.064610 0.014800
+v 0.121894 0.063137 0.011449
+v 0.055429 0.079542 0.009874
+v 0.123384 0.062090 -0.002122
+v 0.062191 0.078234 0.022453
+v 0.065687 0.077447 0.025818
+v 0.091740 0.072500 0.033867
+v 0.074172 0.075915 -0.031351
+v 0.058203 0.079030 -0.016757
+v 0.122275 0.062880 -0.010818
+v 0.112779 0.068178 -0.022154
+v 0.087702 0.073201 -0.034144
+v 0.103318 0.070177 -0.030060
+v 0.082851 0.074189 -0.033762
+v 0.110992 0.068621 -0.024082
+v -0.001021 0.049391 0.003526
+v -0.000545 0.049736 -0.004295
+v 0.048213 -0.045150 -0.019241
+v 0.043739 -0.039918 -0.017227
+v 0.042329 -0.039877 -0.014796
+v 0.046461 -0.045399 -0.014802
+v 0.049890 -0.027305 -0.014890
+v 0.049115 -0.042583 -0.016065
+v 0.047585 -0.041606 -0.014871
+v 0.048887 -0.045725 -0.015767
+v 0.036007 -0.036886 -0.014897
+v 0.030454 -0.038883 -0.014802
+v 0.041035 -0.027303 -0.014798
+v 0.048890 0.004448 -0.019525
+v 0.028561 0.040266 -0.014537
+v 0.018347 0.045975 -0.014142
+v 0.045894 0.018367 -0.017149
+v 0.038405 0.030983 -0.014785
+v 0.044450 0.021728 -0.000000
+v 0.044294 -0.021699 -0.016525
+v 0.031159 0.038198 -0.000000
+v 0.047571 -0.012479 -0.018242
+v 0.048352 -0.009535 -0.015117
+v 0.017864 0.045737 0.000000
+v 0.017334 0.046459 0.003800
+v 0.008381 0.048701 -0.012802
+v 0.049654 -0.009116 -0.016416
+v 0.048949 0.001414 -0.015215
+v 0.048839 0.008760 -0.014802
+v 0.048838 0.008753 -0.000000
+v 0.051286 0.000709 -0.021449
+v 0.051142 -0.009215 -0.020356
+v 0.057707 -0.009056 -0.028343
+v 0.062198 -0.032061 -0.027109
+v 0.061211 -0.018025 0.000000
+v 0.050819 0.001843 0.000000
+v 0.054721 -0.004921 -0.026973
+v 0.061386 -0.021131 -0.027022
+v 0.048882 -0.005081 -0.016697
+v 0.030634 -0.038850 -0.017858
+v 0.036533 -0.033114 -0.017359
+v 0.071096 -0.046843 -0.040323
+v 0.125226 -0.050680 -0.024634
+v 0.117609 -0.045406 -0.032015
+v 0.081525 -0.035971 -0.040427
+v 0.127283 -0.034520 -0.010207
+v 0.078890 -0.046197 -0.042855
+v 0.120428 -0.051177 -0.030244
+v 0.108117 -0.036072 -0.035711
+v 0.095042 -0.035964 -0.040254
+v 0.083501 -0.051192 -0.044242
+v 0.131280 -0.044414 -0.000376
+v 0.106671 -0.046339 -0.039840
+v 0.129930 -0.046257 -0.012841
+v 0.102775 -0.051187 -0.041820
+v 0.060991 -0.032328 -0.029650
+v 0.063559 -0.050942 -0.037257
+v 0.121534 -0.034631 -0.022999
+v 0.090641 -0.046374 -0.043828
+v 0.123958 0.060885 -0.000626
+v 0.126547 0.057068 -0.000305
+v 0.130211 0.038363 -0.000377
+v 0.132276 -0.007541 -0.000324
+v 0.123826 0.060798 0.000085
+v 0.066830 -0.014278 0.039356
+v 0.087677 -0.008070 0.044296
+v 0.108227 -0.008546 0.039192
+v 0.097637 -0.008710 0.043071
+v 0.119218 -0.009729 0.031009
+v 0.124126 -0.020110 0.019277
+v 0.122887 0.061770 0.011368
+v 0.112644 0.067465 0.023576
+v 0.116996 0.065737 0.019724
+v 0.125247 0.055241 0.013096
+v 0.129823 0.038743 0.006179
+v 0.109449 0.065364 0.030170
+v 0.117555 0.036554 0.030909
+v 0.120722 0.013595 0.029638
+v 0.125654 0.031189 0.020895
+v 0.119613 0.049988 0.025947
+v 0.053252 0.079144 -0.000847
+v 0.053546 0.079047 0.000031
+v 0.053265 0.079909 0.000102
+v 0.048181 0.074471 -0.000309
+v 0.011967 0.054860 -0.000329
+v 0.030568 0.063557 -0.000412
+v 0.000338 0.045172 0.029284
+v 0.066890 0.071904 0.033171
+v 0.054920 0.078674 0.013983
+v 0.017386 0.051859 0.024994
+v 0.046777 0.067343 0.021062
+v 0.051804 0.048658 0.034561
+v 0.038692 0.059592 0.024154
+v 0.076376 0.071276 0.036524
+v 0.058289 0.074600 0.025784
+v 0.086158 0.072688 0.035238
+v 0.062377 0.040138 0.038078
+v 0.038404 0.037388 0.036342
+v 0.012153 0.053923 0.015169
+v 0.091987 0.048948 0.040601
+v 0.082224 0.034488 0.042232
+v 0.045479 0.071470 0.010589
+v 0.032842 0.062839 0.014698
+v 0.059312 0.077859 0.020751
+v 0.038894 0.052953 0.029652
+v 0.053296 0.059317 0.031087
+v 0.022864 0.043431 0.032690
+v 0.073290 0.075144 0.032313
+v 0.008298 0.053301 0.003493
+v 0.090981 0.071027 0.036319
+v 0.058433 0.029506 0.038807
+v 0.068724 0.076210 0.030498
+v 0.100749 0.066208 0.035198
+v 0.097870 0.018824 0.042572
+v 0.106099 0.046076 0.037091
+v 0.110655 0.019754 0.037398
+v 0.099184 0.070160 0.033122
+v 0.101129 -0.022855 0.038229
+v 0.109598 -0.028352 0.033732
+v 0.126310 -0.033608 0.012515
+v 0.087840 -0.034572 0.040633
+v 0.127997 -0.032894 -0.000387
+v 0.116960 -0.031380 0.027519
+v 0.121155 -0.045828 0.028572
+v 0.127556 -0.024018 0.005860
+v 0.122677 -0.029474 0.019948
+v 0.115417 -0.018892 0.030787
+v 0.127979 -0.023031 -0.000333
+v 0.087677 -0.023144 0.040257
+v 0.103005 -0.036350 0.038191
+v 0.107913 -0.046593 0.039248
+v 0.132309 -0.051199 -0.000474
+v 0.131710 -0.009547 -0.000486
+v 0.129738 -0.051014 0.000023
+v 0.052525 -0.051199 0.026382
+v 0.048493 -0.050914 0.016774
+v 0.090719 -0.050943 0.041401
+v 0.087028 -0.051177 0.044297
+v 0.095823 -0.050988 -0.040754
+v 0.077337 -0.050928 -0.040130
+v 0.121548 -0.050920 0.025124
+v 0.109365 -0.051195 0.039420
+v 0.125677 -0.051192 0.023245
+v 0.071987 -0.050951 0.038362
+v 0.047911 -0.051201 -0.014911
+v 0.126251 -0.050879 -0.015870
+v 0.051049 -0.051198 -0.024367
+v 0.106824 -0.050952 0.036873
+v 0.063402 -0.050894 -0.033197
+v 0.067003 -0.051209 0.039200
+v 0.116054 -0.050966 -0.031038
+v 0.057117 -0.050919 0.027626
+v 0.131960 -0.050900 0.007218
+v 0.047561 -0.044885 0.016871
+v 0.070722 -0.034063 -0.036460
+v 0.102525 -0.022594 -0.037596
+v 0.084655 -0.023597 -0.040045
+v 0.074664 -0.023322 -0.037934
+v 0.115522 -0.020279 -0.030361
+v 0.123358 -0.022025 -0.019453
+v 0.093486 -0.022482 -0.039847
+v 0.112669 -0.029354 -0.031508
+v 0.062884 -0.020294 -0.032256
+v 0.126985 -0.024311 -0.008824
+v 0.126654 -0.009491 -0.020926
+v 0.085630 -0.008755 -0.044040
+v 0.096179 -0.009210 -0.043190
+v 0.130806 -0.008355 -0.010744
+v 0.106042 -0.008261 -0.040315
+v 0.117536 -0.009140 -0.032813
+v 0.048031 -0.050500 -0.000000
+v 0.041522 -0.038360 0.000000
+v 0.047601 -0.043537 -0.000000
+v 0.033057 -0.038650 0.016830
+v 0.042572 -0.038860 0.016914
+v 0.032762 -0.038482 0.003800
+v 0.032376 -0.038225 -0.000000
+v 0.096774 -0.045968 0.042827
+v 0.123511 0.061177 -0.004181
+v 0.122482 0.062358 -0.011303
+v -0.036061 -0.032857 0.003800
+v -0.044808 0.019319 0.003800
+v 0.010233 -0.047397 0.003800
+v -0.037737 -0.029044 0.021515
+v -0.025430 0.041243 0.003799
+v -0.047579 -0.008232 0.003800
+v -0.011721 -0.046152 0.021443
+v -0.013832 -0.046145 0.003800
+v -0.020816 0.040564 0.031305
+v -0.028140 0.038330 0.021543
+v -0.037906 0.028948 0.020793
+v -0.043701 0.018033 0.028665
+v -0.032243 0.033550 0.030016
+v -0.016585 0.044428 0.021726
+v -0.047550 0.001929 0.028294
+v 0.064843 -0.008578 0.040655
+v 0.062748 -0.009889 0.041086
+v 0.051471 -0.001385 0.050044
+v 0.053434 0.000486 0.048740
+v 0.051023 0.001062 0.050302
+v 0.046348 0.011354 0.053135
+v 0.062900 0.001817 0.042810
+v 0.011368 0.033356 0.043812
+v 0.019814 0.021741 0.054528
+v 0.042137 0.015985 0.053881
+v -0.003823 0.032053 0.044666
+v 0.039769 0.034626 0.038476
+v 0.005447 0.041523 0.034310
+v -0.004904 0.022065 0.052875
+v -0.015356 0.017525 0.051250
+v -0.026429 0.018549 0.043424
+v -0.034295 0.010752 0.039564
+v -0.038735 0.001219 0.036387
+v -0.026952 -0.001112 0.047174
+v -0.014148 0.032474 0.040968
+v -0.020609 0.038227 0.031394
+v -0.044525 -0.001834 0.028667
+v -0.024804 0.028982 0.037697
+v -0.039747 0.020295 0.029232
+v 0.044867 -0.013971 0.053559
+v 0.021864 -0.021054 0.054642
+v -0.016489 0.001156 0.050529
+v -0.002844 -0.022428 0.053102
+v -0.016645 -0.015853 0.051070
+v -0.004775 0.015873 0.052327
+v 0.014450 0.008131 0.053845
+v -0.007918 -0.014656 0.051944
+v -0.013462 0.009701 0.051109
+v 0.016558 -0.003185 0.053916
+v 0.001751 -0.016457 0.053004
+v 0.009938 -0.013278 0.053629
+v -0.013894 -0.009173 0.051043
+v 0.006986 0.015255 0.053469
+v 0.052592 0.031888 0.039558
+v 0.057081 0.026927 0.040425
+v -0.006572 -0.044117 0.032931
+v 0.040917 -0.036024 0.038253
+v 0.059070 0.027353 0.040338
+v -0.001615 -0.041280 0.033561
+v -0.038082 -0.023029 0.029411
+v 0.014228 -0.041927 0.035305
+v -0.033058 -0.033032 0.029927
+v 0.064910 0.005336 0.040841
+v -0.019867 -0.041055 0.031442
+v -0.009058 0.043789 0.032644
+v 0.039739 0.034438 0.038271
+v 0.062560 -0.021723 0.040523
+v 0.060818 0.021501 0.040944
+v -0.021144 -0.037560 0.031338
+v 0.032671 0.038112 0.037417
+v -0.044591 -0.015976 0.028567
+v 0.050650 0.030785 0.040117
+v 0.062507 0.022412 0.040812
+v 0.039813 0.034327 0.038389
+v 0.002339 0.043750 0.033975
+v 0.077103 -0.001480 0.043192
+v 0.066316 0.000875 0.040414
+v 0.055581 -0.046968 -0.029760
+v 0.058963 -0.027362 0.040284
+v 0.052140 -0.031910 0.039633
+v 0.053855 -0.035675 0.032592
+v 0.061550 -0.028913 0.037351
+v 0.045499 -0.037918 0.027785
+v 0.044109 -0.040730 0.016936
+v 0.053578 -0.041032 0.028560
+v 0.051270 -0.038594 0.028867
+v 0.048237 -0.030517 -0.016940
+v 0.048750 -0.020971 -0.017688
+v 0.039871 -0.037672 0.023776
+v 0.031723 -0.038120 0.037407
+v 0.021254 -0.042189 0.024787
+v 0.056043 -0.050842 -0.027111
+v -0.026301 -0.039832 0.021243
+v 0.003597 -0.047335 0.022592
+v 0.059773 -0.023829 0.040523
+v 0.049879 -0.030612 0.039426
+v 0.129410 -0.050504 -0.000162
+v 0.055900 -0.050516 -0.000000
+v 0.015936 -0.031113 0.045264
+v 0.073479 -0.008950 -0.041574
+v 0.054155 0.079204 -0.008634
+v 0.047851 0.073014 -0.008234
+v 0.049389 -0.013354 -0.016376
+v 0.002897 0.049606 -0.010358
+v -0.015822 -0.027305 0.044860
+v -0.003411 -0.033231 0.043712
+v -0.027072 -0.022018 0.041355
+v -0.037701 -0.012527 0.035227
+v 0.122720 0.025127 -0.026782
+v 0.125378 0.040386 -0.019084
+v 0.117792 0.051811 -0.027600
+v 0.113783 0.064159 -0.026076
+v 0.109930 0.068229 -0.025931
+v 0.102427 0.069615 -0.031369
+v 0.099109 0.062372 -0.036756
+v 0.071964 0.058170 -0.036871
+v 0.082556 0.073132 -0.035845
+v 0.072701 0.073787 -0.033425
+v 0.054566 0.017099 -0.028156
+v 0.062623 0.071024 -0.028648
+v 0.092698 0.070204 -0.036386
+v 0.102627 0.068853 -0.032858
+v 0.086389 0.049511 -0.040874
+v 0.111079 0.048916 -0.033993
+v 0.074775 0.020891 -0.041469
+v 0.086076 0.010664 -0.043970
+v 0.063247 0.031747 -0.035431
+v 0.115123 0.017291 -0.034538
+v 0.069033 0.076125 -0.029399
+v 0.105497 0.031038 -0.039176
+v 0.096203 0.022127 -0.042788
+v 0.062495 0.077393 -0.025123
+v 0.087775 0.072515 -0.035092
+v -0.007567 0.045254 0.026772
+v 0.063633 0.020969 0.039475
+v 0.016902 0.041843 0.034023
+v 0.126890 -0.007975 0.020958
+v 0.131212 -0.007730 0.009992
+v 0.061114 0.077578 -0.021954
+v 0.057317 0.078724 -0.016641
+v 0.120638 0.063790 -0.014995
+v 0.114401 0.066865 -0.021032
+v 0.115845 0.066241 -0.000000
+v 0.088566 0.072279 -0.000000
+v 0.123509 0.061205 -0.000003
+v 0.112325 0.067564 -0.000000
+v 0.054070 -0.008353 -0.028322
+v 0.063070 -0.009060 -0.036173
+v 0.127927 -0.045565 0.017854
+v 0.122579 0.058508 -0.016604
+v 0.127734 0.051404 -0.006656
+v 0.130335 0.020509 -0.011013
+v 0.061051 -0.038978 0.000000
+v 0.123573 0.061106 0.004697
+v 0.070581 -0.037464 0.037510
+v 0.055182 -0.045046 0.028704
+v 0.067013 -0.031896 0.036775
+v 0.084478 -0.045955 0.043637
+v 0.049609 -0.044665 0.021975
+v 0.011052 0.053212 -0.007252
+v 0.032543 0.060632 -0.011153
+v 0.030144 0.053438 -0.013383
+v 0.050038 0.067079 -0.017630
+v 0.029457 0.061965 -0.006422
+v 0.048940 0.043205 -0.020330
+v 0.020806 0.053611 -0.011158
+v 0.050533 0.059786 -0.019938
+v 0.036266 0.047213 -0.015145
+v 0.048894 0.071024 -0.013518
+v -0.038994 -0.028524 -0.014800
+v 0.047552 -0.004319 -0.014800
+v -0.022261 -0.042878 -0.014800
+v -0.003728 -0.047978 -0.014800
+v 0.046552 -0.046187 -0.014806
+v 0.048625 -0.046200 -0.014800
+v 0.014757 -0.045920 -0.014800
+v 0.042406 -0.039980 -0.014796
+v -0.046822 0.012491 -0.014800
+v -0.047169 -0.009841 -0.014800
+v -0.003094 0.048454 -0.014800
+v -0.031287 0.037503 -0.014800
+v 0.047558 0.006208 -0.014801
+v 0.021145 0.043445 -0.014800
+v 0.038211 0.029571 -0.014800
+v 0.028777 -0.039002 -0.014800
+v 0.047602 -0.010000 -0.014800
+v 0.048625 -0.010000 -0.014800
+v 0.041412 -0.041336 -0.003953
+v 0.037575 -0.039299 -0.004323
+v 0.044012 -0.044680 -0.005441
+v 0.046913 -0.044522 0.016715
+v 0.042820 -0.040078 0.016713
+v 0.043962 -0.045058 0.005479
+v -0.047922 0.001071 -0.005300
+v -0.047848 -0.005669 0.003700
+v 0.047775 0.006220 0.003700
+v 0.037904 0.031102 0.003701
+v -0.041095 -0.025404 0.003700
+v -0.025538 -0.041011 0.003700
+v 0.015786 0.045472 0.003700
+v -0.000042 -0.048741 0.003700
+v -0.003264 0.048207 0.003700
+v 0.029017 -0.039336 0.003700
+v -0.021791 0.042919 0.003700
+v -0.036978 0.031101 0.003700
+v -0.046436 0.012956 0.003700
+v 0.046695 -0.051200 -0.014777
+v 0.043018 -0.051199 0.000705
+v 0.048247 -0.051202 0.016656
+v 0.058814 -0.051200 -0.028850
+v 0.058476 -0.051200 0.028561
+v 0.064768 -0.051200 0.033852
+v 0.119463 -0.051200 0.026494
+v 0.063524 -0.051200 -0.032940
+v 0.111936 -0.051200 0.033385
+v 0.054494 -0.051200 0.023652
+v 0.069897 -0.051200 -0.036871
+v 0.124049 -0.051200 0.019584
+v 0.126908 -0.051200 0.013179
+v 0.076899 -0.051200 -0.039508
+v 0.073123 -0.051200 0.038345
+v 0.083020 -0.051200 -0.040735
+v 0.128529 -0.051200 0.006358
+v 0.051100 -0.051200 0.018210
+v 0.129058 -0.051200 -0.000000
+v 0.089295 -0.051200 -0.041019
+v 0.128529 -0.051200 -0.006358
+v 0.096874 -0.051200 -0.040109
+v 0.084201 -0.051200 0.040954
+v 0.126908 -0.051200 -0.013179
+v 0.104734 -0.051200 -0.037493
+v 0.124049 -0.051200 -0.019584
+v 0.111936 -0.051200 -0.033385
+v 0.119463 -0.051200 -0.026494
+v 0.095632 -0.051200 0.040418
+v 0.048840 -0.051200 -0.015332
+v 0.104734 -0.051200 0.037493
+v 0.050486 -0.051200 -0.016767
+v 0.053681 -0.051200 -0.022612
+v -0.047514 -0.000001 -0.010300
+v 0.033096 -0.038746 0.016700
+v 0.033558 -0.038707 0.003746
+v 0.002732 -0.008037 0.053089
+v -0.000608 -0.001346 0.052775
+v -0.007329 -0.004629 0.052020
+v 0.003828 -0.012865 0.053186
+v 0.001016 -0.010658 0.052908
+v -0.009087 -0.002612 0.051755
+v -0.011071 -0.005783 0.051482
+v 0.007095 0.003439 0.053454
+v -0.002336 -0.001278 0.052613
+v 0.000091 0.005808 0.052836
+v 0.009270 0.003013 0.053566
+v 0.007349 0.005024 0.053460
+v 0.005873 0.007788 0.053351
+v 0.003886 0.011684 0.053193
+v 0.001971 0.005797 0.053022
+v -0.000006 0.009706 0.052823
+v -0.000053 0.011463 0.052823
+v -0.004075 0.009494 0.052355
+v 0.083151 0.073392 -0.034455
+v 0.102323 0.069633 -0.031108
+v 0.093837 0.071321 -0.034098
+v 0.107607 0.068644 -0.027742
+v 0.059901 0.077848 -0.020500
+v 0.066973 0.076505 -0.027802
+v 0.074430 0.075079 -0.032081
+v 0.053592 0.079162 -0.000001
+v 0.056000 0.078598 -0.013329
+v 0.053716 0.079614 -0.005227
+v 0.124317 0.061247 -0.000022
+v 0.120518 0.063687 -0.014615
+v 0.122485 0.062710 -0.011138
+v 0.123546 0.061107 -0.004094
+v 0.053537 0.078620 -0.000001
+v 0.062104 0.077302 0.023317
+v 0.075219 0.074780 0.032360
+v 0.057120 0.078293 0.016042
+v 0.052941 0.077906 0.005578
+v 0.068593 0.076054 0.028994
+v 0.088647 0.072255 0.034636
+v 0.081142 0.073617 0.034067
+v 0.110355 0.069050 0.025603
+v 0.103289 0.069304 0.030634
+v 0.096058 0.070784 0.033469
+v 0.123858 0.060833 0.000000
+v 0.121800 0.062981 0.013187
+v 0.114984 0.066652 -0.000000
+v 0.123997 0.061659 0.005443
+v 0.088911 0.077088 -0.008682
+v 0.089238 0.077602 -0.012536
+v 0.087678 0.077480 -0.012468
+v 0.087658 0.077095 -0.008809
+v 0.096848 0.075740 -0.001033
+v 0.096726 0.075529 0.000624
+v 0.101012 0.075585 0.000825
+v 0.100629 0.075364 -0.000472
+v 0.087363 0.077325 0.008497
+v 0.087233 0.077791 0.012341
+v 0.088972 0.077058 0.008802
+v 0.089059 0.077543 0.012606
+v 0.075631 0.079905 0.000676
+v 0.075953 0.079820 -0.000932
+v 0.079278 0.078797 0.000990
+v 0.079787 0.078609 -0.000648
+v 0.062200 0.081505 -0.000382
+v 0.062064 0.081514 0.000355
+v 0.063641 0.081600 -0.001141
+v 0.063172 0.081615 -0.000000
+v 0.064664 0.081619 -0.000250
+v 0.063641 0.081600 0.001140
+v 0.064664 0.081619 0.000250
+v 0.113335 0.071642 -0.001229
+v 0.113857 0.071324 -0.000622
+v 0.115212 0.070438 -0.000055
+v 0.115759 0.070046 -0.000921
+v 0.114765 0.070710 -0.000840
+v 0.114566 0.070853 -0.001676
+v 0.112892 0.071922 0.000023
+v 0.113677 0.071426 0.000476
+v 0.113443 0.071563 0.001357
+v 0.114846 0.070658 0.000797
+v 0.114956 0.070594 0.001592
+v 0.115839 0.069998 0.000655
+v 0.003902 0.011686 0.053192
+v -0.015203 0.006323 0.050892
+v 0.005822 0.015366 0.053353
+v 0.001394 -0.007988 0.052959
+v 0.002738 -0.008036 0.053086
+v -0.007368 -0.004632 0.052015
+v 0.001264 0.010984 0.052947
+v -0.002741 0.008988 0.052533
+v -0.008294 -0.014179 0.051797
+v -0.011824 0.011272 0.051351
+v -0.015568 -0.005014 0.050740
+v -0.000001 0.009705 0.052821
+v 0.007361 0.005021 0.053460
+v -0.008208 0.014187 0.051865
+v -0.001333 0.011927 0.052687
+v 0.012148 -0.011066 0.053714
+v 0.008110 -0.014233 0.053485
+v 0.014818 -0.006981 0.053856
+v 0.013616 0.009285 0.053756
+v 0.008741 0.002232 0.053545
+v 0.003466 -0.016051 0.053147
+v 0.001218 0.016305 0.052936
+v 0.016211 -0.002655 0.053921
+v 0.003846 -0.012869 0.053184
+v 0.011458 0.003640 0.053702
+v -0.000584 -0.001339 0.052762
+v -0.011037 -0.005773 0.051478
+v 0.009870 0.013050 0.053614
+v -0.016333 -0.000206 0.050464
+v 0.005883 0.007793 0.053348
+v -0.002314 -0.016237 0.052559
+v -0.013146 -0.009777 0.051130
+v -0.002345 -0.001297 0.052575
+v -0.005331 -0.003445 0.051968
+v 0.007172 0.003419 0.053469
+v -0.002987 0.016121 0.052499
+v 0.016116 0.003225 0.053934
+v 0.000162 -0.011648 0.052838
+v 0.001991 0.005803 0.053020
+v 0.000105 0.005806 0.052834
+v -0.009779 -0.002010 0.051655
+v -0.005403 0.009902 0.052224
+v 0.090295 0.076353 -0.000098
+v 0.088053 0.076875 -0.005075
+v 0.083597 0.077653 -0.002354
+v 0.089347 0.076510 -0.000330
+v 0.090152 0.076510 0.004564
+v 0.085567 0.077278 -0.004366
+v 0.085488 0.077248 0.000139
+v 0.087446 0.076849 -0.002058
+v 0.088377 0.076688 0.002532
+v 0.085859 0.077174 0.001411
+v 0.087155 0.076922 -0.002577
+v 0.085184 0.077278 0.000680
+v 0.087417 0.077066 0.005051
+v 0.091859 0.076231 0.003234
+v 0.088715 0.076654 0.001853
+v 0.088086 0.076722 0.000498
+v 0.087026 0.076962 -0.001784
+v 0.083074 0.077391 0.001339
+v 0.084864 0.077443 0.003857
+v 0.090332 0.076450 -0.004458
+v 0.092279 0.076052 -0.002745
+v 0.093035 0.076025 0.000665
+v 0.086586 0.077008 -0.000113
+v 0.086058 0.077103 -0.001230
+v 0.090501 0.076330 -0.000871
+v 0.085208 0.077273 -0.000729
+v 0.089142 0.076579 0.002738
+v 0.087053 0.077503 -0.025843
+v 0.087717 0.077199 -0.026552
+v 0.089746 0.077300 -0.024570
+v 0.088429 0.077565 -0.024500
+v 0.088403 0.077823 -0.023157
+v 0.087757 0.077826 -0.023793
+v 0.089687 0.076975 0.025884
+v 0.088855 0.077354 0.025000
+v 0.087221 0.077247 0.026591
+v 0.088132 0.077321 0.025708
+v 0.087465 0.077610 0.025000
+v 0.086557 0.077553 0.025884
+v 0.088187 0.077632 0.024293
+v 0.087345 0.077948 0.023409
+v 0.086626 0.077943 0.024116
+v 0.088960 0.076924 0.026591
+v 0.089756 0.077369 0.024116
+v 0.089084 0.077632 0.023409
+vt 0.173465 0.961592
+vt 0.172829 0.960839
+vt 0.173531 0.960813
+vt 0.172761 0.961480
+vt 0.165105 0.961394
+vt 0.165105 0.960788
+vt 0.165734 0.961394
+vt 0.165734 0.960788
+vt 0.164492 0.961398
+vt 0.165105 0.960700
+vt 0.165105 0.962107
+vt 0.164447 0.962115
+vt 0.163723 0.961281
+vt 0.164447 0.960700
+vt 0.157418 0.941171
+vt 0.157095 0.938040
+vt 0.158686 0.942925
+vt 0.156784 0.935052
+vt 0.155454 0.933977
+vt 0.158822 0.933744
+vt 0.159288 0.934373
+vt 0.149203 0.939198
+vt 0.151165 0.936523
+vt 0.149677 0.939832
+vt 0.150883 0.932392
+vt 0.147901 0.932453
+vt 0.149805 0.930620
+vt 0.161059 0.933489
+vt 0.153357 0.939729
+vt 0.155462 0.939545
+vt 0.153427 0.945918
+vt 0.156758 0.941620
+vt 0.151839 0.938690
+vt 0.151575 0.932274
+vt 0.153915 0.933813
+vt 0.163559 0.936168
+vt 0.151762 0.931742
+vt 0.161222 0.933076
+vt 0.150525 0.930133
+vt 0.152940 0.928152
+vt 0.144823 0.936244
+vt 0.159702 0.929305
+vt 0.160767 0.932555
+vt 0.148335 0.929582
+vt 0.148173 0.943793
+vt 0.160194 0.943471
+vt 0.158020 0.943391
+vt 0.147388 0.940780
+vt 0.147960 0.941056
+vt 0.152176 0.934549
+vt 0.147360 0.940153
+vt 0.157427 0.936648
+vt 0.177548 0.953490
+vt 0.178018 0.952442
+vt 0.177534 0.955472
+vt 0.178199 0.949861
+vt 0.164890 0.949506
+vt 0.164142 0.950469
+vt 0.164727 0.948659
+vt 0.164233 0.954695
+vt 0.177963 0.958567
+vt 0.177742 0.958824
+vt 0.177410 0.956316
+vt 0.172967 0.958410
+vt 0.172930 0.959832
+vt 0.172112 0.955858
+vt 0.162578 0.931997
+vt 0.164472 0.959551
+vt 0.163807 0.955856
+vt 0.172039 0.948415
+vt 0.171318 0.951455
+vt 0.171352 0.949120
+vt 0.170789 0.955663
+vt 0.170699 0.953336
+vt 0.150438 0.945357
+vt 0.145623 0.940748
+vt 0.155918 0.945957
+vt 0.165441 0.956901
+vt 0.166445 0.960702
+vt 0.167311 0.960267
+vt 0.165762 0.957317
+vt 0.166423 0.949044
+vt 0.165699 0.953194
+vt 0.165929 0.949474
+vt 0.152331 0.946014
+vt 0.149333 0.950487
+vt 0.150564 0.947109
+vt 0.146134 0.960318
+vt 0.150320 0.955552
+vt 0.150324 0.956159
+vt 0.151751 0.955692
+vt 0.151749 0.955994
+vt 0.150919 0.955850
+vt 0.151307 0.955401
+vt 0.151204 0.955031
+vt 0.155658 0.948912
+vt 0.154037 0.955904
+vt 0.144798 0.957368
+vt 0.144776 0.951214
+vt 0.180581 0.957053
+vt 0.180943 0.953593
+vt 0.180975 0.956554
+vt 0.151207 0.956666
+vt 0.151312 0.956294
+vt 0.152024 0.965816
+vt 0.155314 0.963294
+vt 0.151083 0.965230
+vt 0.180491 0.947861
+vt 0.180933 0.947598
+vt 0.180504 0.951955
+vt 0.169215 0.948290
+vt 0.166740 0.949768
+vt 0.166534 0.948411
+vt 0.167049 0.950822
+vt 0.166484 0.953785
+vt 0.166889 0.954077
+vt 0.167713 0.956712
+vt 0.173037 0.945000
+vt 0.171633 0.938834
+vt 0.172187 0.940675
+vt 0.168317 0.948889
+vt 0.167963 0.951156
+vt 0.167877 0.949260
+vt 0.167354 0.954247
+vt 0.172652 0.933494
+vt 0.173276 0.931020
+vt 0.171035 0.929014
+vt 0.173941 0.952394
+vt 0.174370 0.960398
+vt 0.173694 0.955041
+vt 0.164472 0.944723
+vt 0.163723 0.938135
+vt 0.165993 0.930480
+vt 0.166465 0.937514
+vt 0.167422 0.936920
+vt 0.168110 0.927553
+vt 0.168382 0.938208
+vt 0.168270 0.937329
+vt 0.166641 0.959814
+vt 0.166935 0.955916
+vt 0.167072 0.959576
+vt 0.166900 0.961391
+vt 0.167644 0.938848
+vt 0.168078 0.948224
+vt 0.166676 0.938568
+vt 0.176143 0.964538
+vt 0.175673 0.964640
+vt 0.163406 0.948724
+vt 0.159628 0.955544
+vt 0.158341 0.955165
+vt 0.162487 0.959113
+vt 0.160037 0.955929
+vt 0.163322 0.963062
+vt 0.159143 0.956802
+vt 0.159717 0.946139
+vt 0.157666 0.948427
+vt 0.159978 0.965603
+vt 0.158113 0.964069
+vt 0.157894 0.955610
+vt 0.156315 0.955305
+vt 0.159189 0.955978
+vt 0.170561 0.956184
+vt 0.170146 0.960519
+vt 0.170208 0.955946
+vt 0.156679 0.950462
+vt 0.180007 0.951363
+vt 0.179992 0.947623
+vt 0.180439 0.947641
+vt 0.180352 0.956380
+vt 0.179187 0.934692
+vt 0.177604 0.938013
+vt 0.177603 0.936944
+vt 0.181299 0.930494
+vt 0.178254 0.928073
+vt 0.175898 0.944840
+vt 0.174178 0.941320
+vt 0.173746 0.938459
+vt 0.177163 0.936511
+vt 0.175601 0.936918
+vt 0.176051 0.936497
+vt 0.174041 0.934183
+vt 0.176680 0.927909
+vt 0.180094 0.940845
+vt 0.181138 0.944740
+vt 0.175604 0.937990
+vt 0.176052 0.938424
+vt 0.176607 0.937896
+vt 0.177163 0.938437
+vt 0.176163 0.937464
+vt 0.177704 0.946956
+vt 0.176610 0.937042
+vt 0.177053 0.937473
+vt 0.169519 0.949871
+vt 0.170704 0.950134
+vt 0.169878 0.950645
+vt 0.170704 0.948409
+vt 0.170225 0.949016
+vt 0.168535 0.949099
+vt 0.178298 0.947256
+vt 0.181458 0.943625
+vt 0.179871 0.935721
+vt 0.181445 0.931397
+vt 0.180603 0.932602
+vt 0.169674 0.951853
+vt 0.170019 0.961119
+vt 0.169492 0.960339
+vt 0.169609 0.958426
+vt 0.170417 0.954867
+vt 0.173894 0.954026
+vt 0.173897 0.961912
+vt 0.173782 0.960639
+vt 0.173776 0.953871
+vt 0.173719 0.959423
+vt 0.173621 0.954670
+vt 0.161237 0.962985
+vt 0.160983 0.962711
+vt 0.161021 0.962107
+vt 0.161237 0.961980
+vt 0.170530 0.962439
+vt 0.170544 0.963679
+vt 0.170341 0.963029
+vt 0.173642 0.959677
+vt 0.174114 0.953860
+vt 0.174114 0.958253
+vt 0.173901 0.955142
+vt 0.170849 0.961980
+vt 0.170849 0.964814
+vt 0.170544 0.962800
+vt 0.173751 0.959838
+vt 0.173750 0.964497
+vt 0.173478 0.961732
+vt 0.170646 0.958898
+vt 0.167792 0.961222
+vt 0.167875 0.957120
+vt 0.169353 0.937906
+vt 0.165308 0.935554
+vt 0.166700 0.932473
+vt 0.173495 0.938591
+vt 0.175174 0.944737
+vt 0.171004 0.941191
+vt 0.164337 0.958544
+vt 0.162380 0.960498
+vt 0.161589 0.959033
+vt 0.163107 0.953267
+vt 0.160620 0.947238
+vt 0.163532 0.940236
+vt 0.168561 0.932935
+vt 0.170879 0.938495
+vt 0.177439 0.933101
+vt 0.177458 0.937765
+vt 0.175872 0.937985
+vt 0.161267 0.935892
+vt 0.162672 0.932631
+vt 0.167244 0.953718
+vt 0.168354 0.942281
+vt 0.175058 0.934917
+vt 0.160999 0.955591
+vt 0.164008 0.961070
+vt 0.160452 0.939271
+vt 0.171993 0.964335
+vt 0.172927 0.963965
+vt 0.173058 0.969977
+vt 0.177303 0.941779
+vt 0.163875 0.931043
+vt 0.157988 0.951385
+vt 0.152669 0.950152
+vt 0.156608 0.942985
+vt 0.157739 0.934977
+vt 0.152934 0.933506
+vt 0.155659 0.931890
+vt 0.156724 0.958210
+vt 0.159350 0.958231
+vt 0.152940 0.957178
+vt 0.150036 0.938748
+vt 0.146550 0.937119
+vt 0.149535 0.934181
+vt 0.155586 0.938451
+vt 0.158308 0.961265
+vt 0.173553 0.945424
+vt 0.175064 0.948828
+vt 0.176901 0.948444
+vt 0.155711 0.960521
+vt 0.153648 0.930878
+vt 0.157616 0.962122
+vt 0.151326 0.931491
+vt 0.171503 0.958101
+vt 0.172929 0.957300
+vt 0.172923 0.963896
+vt 0.151804 0.958972
+vt 0.151587 0.941970
+vt 0.158913 0.936995
+vt 0.153890 0.960736
+vt 0.159742 0.940644
+vt 0.177176 0.944858
+vt 0.145009 0.957474
+vt 0.141827 0.946339
+vt 0.143846 0.952712
+vt 0.145764 0.937922
+vt 0.143737 0.938575
+vt 0.147126 0.959700
+vt 0.148717 0.959232
+vt 0.144972 0.955821
+vt 0.144043 0.939214
+vt 0.147308 0.959122
+vt 0.143000 0.940972
+vt 0.142110 0.941511
+vt 0.146258 0.958268
+vt 0.142459 0.942825
+vt 0.142377 0.944551
+vt 0.142958 0.949186
+vt 0.181820 0.952527
+vt 0.182842 0.953059
+vt 0.182114 0.953406
+vt 0.178542 0.938128
+vt 0.179837 0.935973
+vt 0.178985 0.939833
+vt 0.150785 0.958861
+vt 0.180440 0.951215
+vt 0.179092 0.950195
+vt 0.151655 0.958538
+vt 0.180955 0.932833
+vt 0.180624 0.932010
+vt 0.179481 0.949684
+vt 0.178933 0.948217
+vt 0.181975 0.930930
+vt 0.182403 0.931501
+vt 0.181548 0.931947
+vt 0.177872 0.946473
+vt 0.178590 0.946003
+vt 0.173231 0.956659
+vt 0.173030 0.955768
+vt 0.173010 0.956828
+vt 0.173256 0.954313
+vt 0.159992 0.950051
+vt 0.162189 0.932794
+vt 0.173419 0.971330
+vt 0.173186 0.971859
+vt 0.161216 0.958828
+vt 0.152777 0.952314
+vt 0.156266 0.943839
+vt 0.154302 0.948702
+vt 0.166202 0.947862
+vt 0.168003 0.949065
+vt 0.168198 0.951892
+vt 0.163688 0.944783
+vt 0.161829 0.942016
+vt 0.165038 0.944149
+vt 0.162339 0.944129
+vt 0.154491 0.953229
+vt 0.155697 0.955310
+vt 0.164777 0.955620
+vt 0.166338 0.953058
+vt 0.164367 0.957629
+vt 0.155254 0.946671
+vt 0.157047 0.944907
+vt 0.159805 0.943849
+vt 0.158723 0.958809
+vt 0.157708 0.956885
+vt 0.160689 0.957530
+vt 0.154704 0.956120
+vt 0.165039 0.946004
+vt 0.162772 0.957053
+vt 0.154012 0.950965
+vt 0.166691 0.949864
+vt 0.177981 0.956575
+vt 0.177958 0.959121
+vt 0.178043 0.955065
+vt 0.147163 0.965273
+vt 0.147186 0.965335
+vt 0.147115 0.965656
+vt 0.166715 0.946108
+vt 0.167447 0.947642
+vt 0.162121 0.958766
+vt 0.148659 0.953349
+vt 0.149772 0.952129
+vt 0.149195 0.952408
+vt 0.148930 0.954562
+vt 0.149618 0.956415
+vt 0.172603 0.953216
+vt 0.171245 0.952386
+vt 0.174588 0.948557
+vt 0.171301 0.949182
+vt 0.162198 0.938498
+vt 0.158832 0.938605
+vt 0.163118 0.938163
+vt 0.161714 0.940090
+vt 0.172679 0.955379
+vt 0.173444 0.955475
+vt 0.158766 0.942646
+vt 0.168971 0.949450
+vt 0.172522 0.957675
+vt 0.174176 0.943475
+vt 0.173884 0.944810
+vt 0.173678 0.943172
+vt 0.165645 0.939018
+vt 0.163752 0.936793
+vt 0.159339 0.941232
+vt 0.167501 0.938614
+vt 0.168992 0.952019
+vt 0.170183 0.961250
+vt 0.173053 0.958737
+vt 0.174410 0.941629
+vt 0.173987 0.941059
+vt 0.169626 0.942217
+vt 0.166708 0.955166
+vt 0.167873 0.952604
+vt 0.171145 0.942346
+vt 0.153781 0.939862
+vt 0.152106 0.941319
+vt 0.150458 0.941127
+vt 0.154141 0.938000
+vt 0.155997 0.938640
+vt 0.157653 0.936706
+vt 0.170978 0.944467
+vt 0.173031 0.946377
+vt 0.157616 0.938078
+vt 0.163301 0.943115
+vt 0.172035 0.948257
+vt 0.173530 0.948510
+vt 0.160909 0.936311
+vt 0.175231 0.948058
+vt 0.158525 0.962872
+vt 0.161333 0.965071
+vt 0.160262 0.965091
+vt 0.162899 0.964009
+vt 0.150969 0.960746
+vt 0.152917 0.960897
+vt 0.153461 0.962894
+vt 0.150628 0.958369
+vt 0.161773 0.962672
+vt 0.149545 0.959074
+vt 0.148301 0.956535
+vt 0.147354 0.953055
+vt 0.161550 0.960935
+vt 0.149061 0.946409
+vt 0.147205 0.949665
+vt 0.147859 0.945820
+vt 0.156159 0.957437
+vt 0.161452 0.959706
+vt 0.152255 0.949329
+vt 0.150139 0.949116
+vt 0.149410 0.942808
+vt 0.149877 0.944330
+vt 0.153614 0.954396
+vt 0.152981 0.948725
+vt 0.157367 0.964735
+vt 0.157640 0.963217
+vt 0.159062 0.961185
+vt 0.153480 0.947315
+vt 0.154404 0.945655
+vt 0.169698 0.962998
+vt 0.170835 0.961870
+vt 0.167299 0.964700
+vt 0.159133 0.959415
+vt 0.166496 0.964051
+vt 0.166088 0.965046
+vt 0.165050 0.964088
+vt 0.156117 0.962807
+vt 0.148776 0.948219
+vt 0.149066 0.948717
+vt 0.152075 0.951837
+vt 0.178735 0.942698
+vt 0.178646 0.947089
+vt 0.178605 0.945009
+vt 0.181026 0.850422
+vt 0.181042 0.849818
+vt 0.181414 0.850075
+vt 0.181597 0.850797
+vt 0.157639 0.848505
+vt 0.157370 0.848210
+vt 0.157984 0.846057
+vt 0.159177 0.848177
+vt 0.159336 0.846597
+vt 0.160008 0.848861
+vt 0.158332 0.848433
+vt 0.159305 0.843730
+vt 0.157188 0.848861
+vt 0.157430 0.848882
+vt 0.148509 0.836158
+vt 0.148173 0.837226
+vt 0.148088 0.836172
+vt 0.148581 0.838411
+vt 0.148343 0.839530
+vt 0.183695 0.847988
+vt 0.181298 0.847594
+vt 0.183569 0.846976
+vt 0.181420 0.845424
+vt 0.148610 0.841326
+vt 0.183635 0.845094
+vt 0.148106 0.840926
+vt 0.183678 0.843486
+vt 0.181602 0.843238
+vt 0.181036 0.843067
+vt 0.183596 0.841745
+vt 0.148374 0.841426
+vt 0.181332 0.840276
+vt 0.183222 0.840935
+vt 0.182604 0.840525
+vt 0.148384 0.842076
+vt 0.148606 0.842891
+vt 0.147996 0.843416
+vt 0.148691 0.843967
+vt 0.148252 0.845183
+vt 0.150949 0.843910
+vt 0.150954 0.844936
+vt 0.173923 0.816905
+vt 0.172760 0.821351
+vt 0.173682 0.817085
+vt 0.151402 0.845941
+vt 0.155564 0.847784
+vt 0.151351 0.847856
+vt 0.172961 0.817993
+vt 0.155544 0.849108
+vt 0.151244 0.848912
+vt 0.172616 0.818972
+vt 0.158274 0.850134
+vt 0.155575 0.848915
+vt 0.157272 0.850214
+vt 0.157533 0.848923
+vt 0.157439 0.851159
+vt 0.157488 0.850567
+vt 0.157679 0.849022
+vt 0.158519 0.850664
+vt 0.157417 0.849042
+vt 0.139246 0.820512
+vt 0.138233 0.819385
+vt 0.140023 0.819026
+vt 0.137418 0.820247
+vt 0.139449 0.817629
+vt 0.141041 0.822245
+vt 0.141670 0.821587
+vt 0.142527 0.822247
+vt 0.144947 0.821679
+vt 0.145354 0.820116
+vt 0.146750 0.821741
+vt 0.148424 0.822369
+vt 0.145672 0.822477
+vt 0.175117 0.820353
+vt 0.176695 0.820692
+vt 0.175530 0.821028
+vt 0.150589 0.821460
+vt 0.149369 0.820110
+vt 0.150594 0.820473
+vt 0.179592 0.820273
+vt 0.178286 0.818830
+vt 0.179797 0.818037
+vt 0.149110 0.821709
+vt 0.143803 0.821777
+vt 0.143522 0.819750
+vt 0.177998 0.820429
+vt 0.150645 0.822347
+vt 0.179798 0.821181
+vt 0.147395 0.820147
+vt 0.142181 0.819451
+vt 0.176408 0.818382
+vt 0.150990 0.851190
+vt 0.151026 0.850639
+vt 0.151082 0.851206
+vt 0.156723 0.814999
+vt 0.158273 0.814016
+vt 0.159490 0.816056
+vt 0.159641 0.813764
+vt 0.156518 0.817463
+vt 0.154322 0.817291
+vt 0.154962 0.815336
+vt 0.151617 0.815314
+vt 0.153144 0.815199
+vt 0.152159 0.816934
+vt 0.177529 0.827035
+vt 0.178766 0.826751
+vt 0.177410 0.828345
+vt 0.179168 0.840006
+vt 0.179086 0.840750
+vt 0.177804 0.837592
+vt 0.179652 0.838236
+vt 0.180687 0.835836
+vt 0.181562 0.835055
+vt 0.181657 0.838480
+vt 0.178525 0.834668
+vt 0.177307 0.834040
+vt 0.177379 0.831104
+vt 0.179822 0.841057
+vt 0.180340 0.839524
+vt 0.180120 0.828616
+vt 0.151580 0.806497
+vt 0.152840 0.803848
+vt 0.151859 0.808262
+vt 0.181697 0.839422
+vt 0.164324 0.821994
+vt 0.163661 0.822744
+vt 0.164315 0.821864
+vt 0.158490 0.802452
+vt 0.159471 0.802802
+vt 0.157981 0.803079
+vt 0.170782 0.808043
+vt 0.170040 0.810824
+vt 0.167919 0.810379
+vt 0.163728 0.805514
+vt 0.161836 0.806283
+vt 0.161354 0.804425
+vt 0.170645 0.820958
+vt 0.168999 0.819432
+vt 0.170424 0.818706
+vt 0.166025 0.806969
+vt 0.177819 0.848606
+vt 0.177619 0.847175
+vt 0.180513 0.848909
+vt 0.172126 0.808965
+vt 0.171194 0.812058
+vt 0.160525 0.807539
+vt 0.163560 0.808022
+vt 0.155812 0.806342
+vt 0.157326 0.808662
+vt 0.168772 0.817631
+vt 0.179517 0.849867
+vt 0.173439 0.805620
+vt 0.172871 0.804062
+vt 0.170201 0.816993
+vt 0.172105 0.812293
+vt 0.171246 0.813899
+vt 0.170522 0.813344
+vt 0.173653 0.806676
+vt 0.177203 0.847590
+vt 0.167574 0.806707
+vt 0.160223 0.802548
+vt 0.177328 0.845400
+vt 0.177746 0.846279
+vt 0.170552 0.802715
+vt 0.169322 0.807219
+vt 0.177733 0.844207
+vt 0.155829 0.803034
+vt 0.156326 0.802688
+vt 0.160880 0.809355
+vt 0.160018 0.810580
+vt 0.169671 0.820950
+vt 0.167574 0.820973
+vt 0.168527 0.811823
+vt 0.168612 0.807714
+vt 0.168674 0.816706
+vt 0.181071 0.819123
+vt 0.180838 0.818192
+vt 0.181014 0.818161
+vt 0.153479 0.806847
+vt 0.154741 0.810984
+vt 0.154251 0.803843
+vt 0.152839 0.810856
+vt 0.178524 0.842478
+vt 0.178004 0.842990
+vt 0.178402 0.842027
+vt 0.151343 0.811893
+vt 0.181647 0.824395
+vt 0.180799 0.826104
+vt 0.179684 0.824407
+vt 0.178664 0.825231
+vt 0.177564 0.822688
+vt 0.177718 0.824909
+vt 0.152976 0.818225
+vt 0.181691 0.826440
+vt 0.154032 0.819376
+vt 0.156443 0.819455
+vt 0.151932 0.818707
+vt 0.153343 0.821088
+vt 0.176005 0.842307
+vt 0.176692 0.839712
+vt 0.176100 0.841982
+vt 0.164759 0.828471
+vt 0.164342 0.828525
+vt 0.164547 0.826976
+vt 0.168844 0.835072
+vt 0.166557 0.832981
+vt 0.169648 0.834845
+vt 0.166093 0.824828
+vt 0.165434 0.824910
+vt 0.167973 0.822690
+vt 0.174573 0.834365
+vt 0.171454 0.835434
+vt 0.172378 0.834870
+vt 0.173645 0.823034
+vt 0.170683 0.822363
+vt 0.171528 0.821942
+vt 0.165040 0.830501
+vt 0.174132 0.822820
+vt 0.168111 0.823025
+vt 0.164880 0.831339
+vt 0.174326 0.834056
+vt 0.176395 0.832577
+vt 0.175391 0.833168
+vt 0.176961 0.831277
+vt 0.165904 0.832985
+vt 0.175669 0.824637
+vt 0.176336 0.824820
+vt 0.177005 0.826239
+vt 0.144293 0.818171
+vt 0.176833 0.816627
+vt 0.178522 0.816943
+vt 0.149976 0.819037
+vt 0.148710 0.818002
+vt 0.150231 0.817493
+vt 0.147293 0.817991
+vt 0.175462 0.816493
+vt 0.175051 0.819013
+vt 0.175360 0.817767
+vt 0.142539 0.817568
+vt 0.145942 0.818190
+vt 0.179755 0.816108
+vt 0.146256 0.815843
+vt 0.147711 0.815974
+vt 0.149090 0.815831
+vt 0.150572 0.816118
+vt 0.176718 0.814676
+vt 0.178319 0.814516
+vt 0.179653 0.814684
+vt 0.175118 0.814570
+vt 0.179624 0.811516
+vt 0.178007 0.809893
+vt 0.175930 0.809391
+vt 0.172648 0.850539
+vt 0.173402 0.847937
+vt 0.173402 0.850559
+vt 0.172559 0.847926
+vt 0.170573 0.850512
+vt 0.169681 0.850545
+vt 0.170365 0.847931
+vt 0.169592 0.847948
+vt 0.171873 0.849961
+vt 0.171862 0.847946
+vt 0.171928 0.850551
+vt 0.153200 0.821844
+vt 0.151429 0.820878
+vt 0.155065 0.821033
+vt 0.156937 0.821034
+vt 0.156656 0.821754
+vt 0.151100 0.821822
+vt 0.181950 0.851905
+vt 0.181965 0.850490
+vt 0.181971 0.851369
+vt 0.169341 0.839915
+vt 0.167578 0.841416
+vt 0.164304 0.840496
+vt 0.166297 0.839728
+vt 0.162566 0.842548
+vt 0.165514 0.850399
+vt 0.167868 0.848607
+vt 0.168295 0.850580
+vt 0.143543 0.844164
+vt 0.139864 0.844020
+vt 0.140916 0.842365
+vt 0.167619 0.843888
+vt 0.143559 0.840623
+vt 0.169445 0.851172
+vt 0.140860 0.840404
+vt 0.143476 0.848179
+vt 0.143426 0.849868
+vt 0.139769 0.849197
+vt 0.173199 0.802673
+vt 0.164615 0.843287
+vt 0.167682 0.846239
+vt 0.165009 0.846898
+vt 0.139786 0.846773
+vt 0.139551 0.841391
+vt 0.174505 0.803488
+vt 0.174698 0.802680
+vt 0.139712 0.839111
+vt 0.139840 0.837695
+vt 0.140005 0.837438
+vt 0.138056 0.836696
+vt 0.139732 0.837410
+vt 0.141792 0.836224
+vt 0.136566 0.838834
+vt 0.148617 0.830083
+vt 0.148363 0.832117
+vt 0.146915 0.828419
+vt 0.137214 0.835742
+vt 0.149996 0.825684
+vt 0.135857 0.838440
+vt 0.150284 0.831063
+vt 0.149659 0.823285
+vt 0.149725 0.824468
+vt 0.149103 0.823417
+vt 0.146776 0.826720
+vt 0.146734 0.832023
+vt 0.183838 0.824595
+vt 0.181945 0.824105
+vt 0.182627 0.822867
+vt 0.137038 0.825706
+vt 0.138946 0.824666
+vt 0.140146 0.825349
+vt 0.137302 0.826946
+vt 0.183770 0.828249
+vt 0.182822 0.827446
+vt 0.150191 0.834846
+vt 0.148931 0.835406
+vt 0.148739 0.833827
+vt 0.182438 0.825782
+vt 0.183809 0.822267
+vt 0.140384 0.824277
+vt 0.147537 0.834300
+vt 0.136031 0.826253
+vt 0.139650 0.826998
+vt 0.142326 0.827002
+vt 0.136700 0.832388
+vt 0.138546 0.831462
+vt 0.140265 0.831852
+vt 0.136605 0.828796
+vt 0.137651 0.828560
+vt 0.137651 0.830223
+vt 0.138416 0.827493
+vt 0.141765 0.831127
+vt 0.142394 0.829707
+vt 0.143387 0.829235
+vt 0.143132 0.832692
+vt 0.142025 0.828123
+vt 0.141000 0.827199
+vt 0.134972 0.837572
+vt 0.135018 0.837040
+vt 0.144490 0.836646
+vt 0.145696 0.834583
+vt 0.145362 0.835861
+vt 0.136427 0.839156
+vt 0.136941 0.839023
+vt 0.144738 0.837623
+vt 0.144042 0.838716
+vt 0.135643 0.838676
+vt 0.143484 0.838687
+vt 0.141219 0.839588
+vt 0.141381 0.839249
+vt 0.143194 0.839270
+vt 0.146132 0.829327
+vt 0.146561 0.828833
+vt 0.146192 0.832177
+vt 0.133264 0.828139
+vt 0.133688 0.826610
+vt 0.134284 0.826635
+vt 0.136688 0.823878
+vt 0.139746 0.822588
+vt 0.140336 0.822999
+vt 0.145460 0.826529
+vt 0.143361 0.824118
+vt 0.144808 0.824769
+vt 0.136939 0.823209
+vt 0.139109 0.839599
+vt 0.142634 0.823161
+vt 0.146119 0.826856
+vt 0.134033 0.834563
+vt 0.133242 0.830067
+vt 0.133669 0.830693
+vt 0.134591 0.835728
+vt 0.134892 0.824773
+vt 0.150019 0.825683
+vt 0.146597 0.847534
+vt 0.147372 0.847676
+vt 0.147382 0.848365
+vt 0.146678 0.848971
+vt 0.147215 0.849629
+vt 0.168463 0.836493
+vt 0.168980 0.835883
+vt 0.169529 0.835885
+vt 0.169568 0.836663
+vt 0.169365 0.838233
+vt 0.167813 0.837590
+vt 0.167835 0.836698
+vt 0.167435 0.836756
+vt 0.166090 0.837958
+vt 0.139959 0.816384
+vt 0.140357 0.817825
+vt 0.139979 0.821157
+vt 0.159866 0.814789
+vt 0.159885 0.812692
+vt 0.166194 0.838560
+vt 0.167189 0.838589
+vt 0.169184 0.842170
+vt 0.156564 0.849856
+vt 0.169346 0.847359
+vt 0.169437 0.849621
+vt 0.169320 0.845307
+vt 0.176828 0.838798
+vt 0.177054 0.837213
+vt 0.176987 0.842032
+vt 0.168934 0.821176
+vt 0.168697 0.821361
+vt 0.168690 0.821048
+vt 0.150854 0.849800
+vt 0.149495 0.849487
+vt 0.150754 0.849023
+vt 0.172161 0.850345
+vt 0.172440 0.852776
+vt 0.172341 0.852770
+vt 0.139417 0.839647
+vt 0.139439 0.850872
+vt 0.136911 0.840244
+vt 0.133447 0.847643
+vt 0.133309 0.844836
+vt 0.134507 0.849855
+vt 0.135524 0.850912
+vt 0.134596 0.842124
+vt 0.150000 0.825668
+vt 0.144987 0.845908
+vt 0.145268 0.848965
+vt 0.143691 0.849351
+vt 0.146280 0.852787
+vt 0.146425 0.812702
+vt 0.147803 0.811172
+vt 0.144546 0.811237
+vt 0.144333 0.815800
+vt 0.142692 0.809570
+vt 0.142635 0.815826
+vt 0.141186 0.815653
+vt 0.161761 0.845434
+vt 0.160422 0.845523
+vt 0.161081 0.844399
+vt 0.160053 0.844680
+vt 0.181565 0.848159
+vt 0.181148 0.848058
+vt 0.158899 0.844082
+vt 0.156011 0.845953
+vt 0.156978 0.844248
+vt 0.149404 0.848065
+vt 0.150613 0.847883
+vt 0.174806 0.849223
+vt 0.175735 0.848293
+vt 0.175841 0.850302
+vt 0.174966 0.849920
+vt 0.144832 0.843844
+vt 0.146337 0.843033
+vt 0.144082 0.830625
+vt 0.146399 0.846012
+vt 0.143898 0.827365
+vt 0.144106 0.845525
+vt 0.145194 0.841911
+vt 0.142079 0.824246
+vt 0.143149 0.825279
+vt 0.182861 0.829220
+vt 0.146177 0.840713
+vt 0.183423 0.830263
+vt 0.150571 0.811952
+vt 0.149814 0.807071
+vt 0.150990 0.808873
+vt 0.175939 0.803191
+vt 0.177321 0.804202
+vt 0.175802 0.805091
+vt 0.175160 0.806739
+vt 0.177126 0.803127
+vt 0.175798 0.802498
+vt 0.177017 0.806923
+vt 0.144275 0.803038
+vt 0.145742 0.803311
+vt 0.144223 0.805455
+vt 0.148500 0.804942
+vt 0.148817 0.803882
+vt 0.146226 0.806932
+vt 0.142846 0.803552
+vt 0.147242 0.803761
+vt 0.149194 0.809681
+vt 0.140485 0.807292
+vt 0.141398 0.811750
+vt 0.175271 0.802585
+vt 0.173929 0.819103
+vt 0.174148 0.820369
+vt 0.174116 0.820507
+vt 0.144241 0.802637
+vt 0.173981 0.818920
+vt 0.142933 0.802646
+vt 0.150618 0.806703
+vt 0.174462 0.821356
+vt 0.149877 0.804270
+vt 0.174170 0.817418
+vt 0.174351 0.811782
+vt 0.174008 0.809192
+vt 0.174232 0.807008
+vt 0.174312 0.805214
+vt 0.174592 0.814896
+vt 0.174248 0.812658
+vt 0.174707 0.816021
+vt 0.174511 0.815900
+vt 0.160495 0.809890
+vt 0.176897 0.850408
+vt 0.176979 0.850370
+vt 0.176977 0.851108
+vt 0.176819 0.847869
+vt 0.173576 0.808903
+vt 0.166005 0.807418
+vt 0.162285 0.808572
+vt 0.167747 0.821010
+vt 0.168063 0.821844
+vt 0.167574 0.821861
+vt 0.172557 0.817676
+vt 0.171396 0.816820
+vt 0.172279 0.816393
+vt 0.172157 0.818432
+vt 0.174630 0.849745
+vt 0.174486 0.849580
+vt 0.148801 0.849447
+vt 0.178407 0.828696
+vt 0.181648 0.828470
+vt 0.172004 0.851229
+vt 0.171994 0.850242
+vt 0.172094 0.851129
+vt 0.181958 0.849525
+vt 0.182020 0.848121
+vt 0.181928 0.848706
+vt 0.183377 0.833925
+vt 0.183483 0.831684
+vt 0.183449 0.834705
+vt 0.183450 0.830682
+vt 0.183544 0.830646
+vt 0.147140 0.841794
+vt 0.146870 0.845624
+vt 0.175841 0.836709
+vt 0.169614 0.842057
+vt 0.170017 0.839496
+vt 0.173192 0.835674
+vt 0.175841 0.835503
+vt 0.171680 0.837010
+vt 0.170110 0.844194
+vt 0.175843 0.847923
+vt 0.172118 0.846600
+vt 0.164325 0.853861
+vt 0.163745 0.842895
+vt 0.164325 0.842891
+vt 0.163745 0.853871
+vt 0.179936 0.820248
+vt 0.180089 0.819115
+vt 0.179937 0.819887
+vt 0.180291 0.822035
+vt 0.178190 0.821891
+vt 0.178999 0.822756
+vt 0.181655 0.822812
+vt 0.174989 0.810497
+vt 0.178271 0.803762
+vt 0.179764 0.804291
+vt 0.178877 0.805320
+vt 0.179651 0.806942
+vt 0.179781 0.803625
+vt 0.182550 0.803621
+vt 0.181414 0.802357
+vt 0.182597 0.802561
+vt 0.180446 0.804031
+vt 0.183305 0.804537
+vt 0.179884 0.807177
+vt 0.180883 0.810450
+vt 0.184629 0.804843
+vt 0.180939 0.811603
+vt 0.184634 0.818038
+vt 0.181391 0.813651
+vt 0.182886 0.816499
+vt 0.159063 0.850666
+vt 0.159079 0.849727
+vt 0.159074 0.851384
+vt 0.181662 0.852102
+vt 0.180375 0.850199
+vt 0.181807 0.852119
+vt 0.182663 0.839379
+vt 0.182544 0.839211
+vt 0.182575 0.837886
+vt 0.153575 0.829994
+vt 0.151411 0.833800
+vt 0.158221 0.827086
+vt 0.156972 0.827969
+vt 0.159725 0.827998
+vt 0.157509 0.842796
+vt 0.153990 0.841250
+vt 0.151563 0.837977
+vt 0.160278 0.817592
+vt 0.160730 0.818212
+vt 0.160403 0.818295
+vt 0.173445 0.849219
+vt 0.174145 0.848708
+vt 0.174329 0.849788
+vt 0.161552 0.819871
+vt 0.161142 0.820263
+vt 0.159103 0.819826
+vt 0.161251 0.819319
+vt 0.159528 0.818750
+vt 0.166027 0.837600
+vt 0.166806 0.837047
+vt 0.159394 0.821821
+vt 0.161129 0.820824
+vt 0.174285 0.850546
+vt 0.173420 0.850733
+vt 0.173596 0.848018
+vt 0.161791 0.820447
+vt 0.155573 0.844850
+vt 0.155563 0.842909
+vt 0.151557 0.843102
+vt 0.162567 0.848025
+vt 0.161259 0.847279
+vt 0.136054 0.805785
+vt 0.134185 0.806534
+vt 0.134745 0.805952
+vt 0.162679 0.847213
+vt 0.139843 0.811488
+vt 0.137553 0.806131
+vt 0.140643 0.804980
+vt 0.138468 0.806840
+vt 0.137275 0.807970
+vt 0.138644 0.809390
+vt 0.162533 0.845294
+vt 0.162390 0.843626
+vt 0.163256 0.843220
+vt 0.140493 0.803977
+vt 0.138202 0.804768
+vt 0.139678 0.803759
+vt 0.170733 0.817743
+vt 0.172457 0.819707
+vt 0.172013 0.819995
+vt 0.163190 0.848663
+vt 0.135679 0.807074
+vt 0.133395 0.806399
+vt 0.163102 0.845009
+vt 0.171310 0.818715
+vt 0.168232 0.821355
+vt 0.168583 0.821076
+vt 0.168547 0.821814
+vt 0.136424 0.805175
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.155386 0.941577
+vt 0.152338 0.954674
+vt 0.154548 0.943051
+vt 0.174816 0.955651
+vt 0.170021 0.958643
+vt 0.172606 0.956169
+vt 0.158386 0.929689
+vt 0.170372 0.941888
+vt 0.152325 0.931821
+vt 0.173675 0.939907
+vt 0.155172 0.953464
+vt 0.171897 0.967808
+vt 0.153546 0.958997
+vt 0.169235 0.962106
+vt 0.182355 0.953604
+vt 0.180495 0.959195
+vt 0.177317 0.953280
+vt 0.169996 0.930841
+vt 0.176186 0.934785
+vt 0.164494 0.929341
+vt 0.150934 0.937215
+vt 0.170611 0.944344
+vt 0.180881 0.941429
+vt 0.148672 0.957883
+vt 0.141707 0.949416
+vt 0.182723 0.947784
+vt 0.172452 0.945196
+vt 0.160371 0.949542
+vt 0.158941 0.969971
+vt 0.151165 0.967184
+vt 0.146549 0.963209
+vt 0.174108 0.959058
+vt 0.159248 0.951462
+vt 0.149805 0.941971
+vt 0.143374 0.941681
+vt 0.147384 0.935648
+vt 0.174450 0.948600
+vt 0.177405 0.963500
+vt 0.169740 0.951467
+vt 0.143135 0.957468
+vt 0.168493 0.953494
+vt 0.166436 0.969927
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vt 0.000000 0.000000
+vn 0.5808 0.8129 -0.0428
+vn 0.5501 0.8349 -0.0190
+vn 0.1988 0.9800 0.0064
+vn 0.1990 0.9800 0.0064
+vn 0.1603 0.9870 -0.0065
+vn 0.1801 0.9836 0.0051
+vn 0.0486 0.9974 -0.0530
+vn 0.1227 0.9917 -0.0372
+vn 0.1612 0.9831 -0.0863
+vn 0.1659 0.9855 0.0360
+vn 0.3027 0.9466 -0.1110
+vn 0.0933 0.9879 -0.1240
+vn 0.1217 0.9924 0.0152
+vn 0.0973 0.9951 0.0173
+vn 0.1507 0.9857 0.0752
+vn 0.1338 0.9874 0.0845
+vn 0.0908 0.9953 0.0333
+vn 0.3321 0.9407 -0.0699
+vn 0.0836 0.9963 -0.0173
+vn 0.1499 0.9831 -0.1047
+vn 0.2767 0.9597 0.0499
+vn 0.1649 0.9747 -0.1507
+vn 0.3107 0.9504 0.0158
+vn 0.2912 0.9566 -0.0070
+vn 0.2222 0.9714 0.0840
+vn 0.1803 0.9827 -0.0423
+vn 0.2178 0.9708 0.1006
+vn 0.1381 0.9902 -0.0218
+vn 0.1597 0.9739 0.1610
+vn 0.1137 0.9844 -0.1342
+vn 0.2082 0.9765 0.0561
+vn 0.0407 0.9991 0.0094
+vn 0.0571 0.9944 -0.0891
+vn 0.1614 0.9847 -0.0651
+vn 0.1508 0.9881 0.0298
+vn 0.2849 0.9583 -0.0237
+vn 0.0588 0.9948 -0.0836
+vn 0.1189 0.9922 -0.0364
+vn 0.2299 0.9732 -0.0070
+vn 0.3897 0.9094 0.1451
+vn 0.0463 0.9987 0.0234
+vn 0.1987 0.9787 -0.0521
+vn 0.1675 0.9831 -0.0738
+vn 0.1979 0.9626 0.1852
+vn 0.2270 0.9735 -0.0282
+vn 0.2408 0.9704 -0.0176
+vn 0.1669 0.9713 0.1698
+vn 0.0424 0.9982 -0.0436
+vn 0.2136 0.9768 0.0109
+vn 0.0965 0.9953 -0.0116
+vn 0.2032 0.9705 0.1298
+vn 0.0611 0.9981 -0.0022
+vn -0.8362 -0.3909 0.3848
+vn -0.4778 0.6933 0.5395
+vn 0.6565 0.6886 0.3080
+vn 0.4441 0.8686 0.2199
+vn -0.9820 0.0410 0.1846
+vn 0.9455 -0.3011 0.1240
+vn 0.1317 0.9681 0.2133
+vn 0.2028 0.6516 0.7309
+vn 0.4954 -0.3992 0.7715
+vn -0.3957 0.8296 -0.3940
+vn 0.0806 0.9240 -0.3738
+vn 0.3170 0.9253 -0.2083
+vn 0.1576 0.9629 -0.2189
+vn -0.6122 -0.3975 -0.6835
+vn 0.4776 0.8731 -0.0975
+vn 0.1442 0.9870 -0.0704
+vn 0.8488 0.4419 0.2902
+vn 0.7622 0.5924 -0.2609
+vn 0.9578 -0.0243 -0.2866
+vn 0.6237 0.7805 -0.0437
+vn -0.0623 0.9880 0.1412
+vn -0.2248 0.9741 0.0246
+vn -0.2092 0.9777 0.0181
+vn -0.0112 0.9946 -0.1031
+vn -0.0299 0.9996 -0.0018
+vn -0.1717 0.9847 0.0310
+vn 0.3363 0.8936 0.2973
+vn -0.0498 0.9969 0.0608
+vn -0.0660 0.9874 0.1441
+vn 0.0486 0.9887 0.1416
+vn -0.0755 0.9970 0.0147
+vn 0.3951 0.7059 -0.5879
+vn 0.0248 0.9906 -0.1345
+vn -0.1482 0.9889 -0.0102
+vn -0.0063 0.9996 0.0282
+vn 0.0156 0.9990 0.0412
+vn -0.0219 0.9944 -0.1030
+vn 0.1055 0.9908 -0.0844
+vn -0.0420 0.9975 -0.0573
+vn -0.4077 0.8634 -0.2971
+vn 0.6554 0.1467 0.7409
+vn -0.4258 0.1508 0.8922
+vn 0.2028 0.8618 0.4649
+vn -0.6574 0.0893 0.7483
+vn -0.5326 0.8125 -0.2372
+vn -0.5555 0.7962 -0.2397
+vn -0.3664 0.9082 0.2021
+vn -0.2061 0.9765 0.0636
+vn -0.8018 0.5413 0.2533
+vn 0.3278 0.9435 -0.0483
+vn 0.7744 0.6318 -0.0331
+vn 0.6040 0.7970 -0.0056
+vn 0.7128 0.7013 0.0088
+vn 0.5546 0.8261 -0.1005
+vn 0.6591 0.6855 -0.3093
+vn 0.4380 0.8987 -0.0235
+vn 0.5324 0.8455 -0.0407
+vn 0.4678 0.8834 -0.0278
+vn 0.5968 0.8000 -0.0616
+vn -0.3104 0.4196 -0.8530
+vn 0.2439 0.5028 -0.8293
+vn 0.4766 0.8780 0.0435
+vn 0.7014 0.4760 0.5305
+vn 0.5042 0.8592 0.0870
+vn 0.4701 0.8759 0.1085
+vn 0.5054 0.8598 0.0725
+vn 0.5884 0.8073 0.0459
+vn 0.5794 0.8135 0.0492
+vn 0.7363 0.6736 0.0637
+vn 0.1660 0.9836 -0.0703
+vn 0.2161 0.9747 0.0566
+vn 0.1360 0.9877 0.0766
+vn 0.0301 0.9697 -0.2425
+vn 0.2926 0.9381 -0.1852
+vn 0.2512 0.9678 0.0175
+vn 0.3263 0.9292 -0.1733
+vn 0.2138 0.8993 -0.3815
+vn 0.2675 0.9581 -0.1023
+vn 0.0306 0.9703 -0.2399
+vn 0.2767 0.8791 -0.3882
+vn 0.0229 0.8857 -0.4637
+vn 0.4784 0.8253 -0.3001
+vn 0.1223 0.9812 -0.1494
+vn -0.6620 0.5239 0.5359
+vn 0.1885 0.9818 0.0234
+vn 0.3568 0.7134 0.6031
+vn -0.1499 -0.9051 0.3979
+vn 0.1777 0.9739 0.1413
+vn 0.2933 0.9541 0.0605
+vn 0.0718 0.8681 0.4912
+vn 0.1880 0.9698 0.1552
+vn 0.2025 0.8995 0.3871
+vn 0.3008 0.9129 0.2759
+vn 0.3170 0.9022 0.2924
+vn 0.1370 0.9869 0.0850
+vn 0.2222 0.9573 0.1850
+vn 0.1194 0.9158 0.3836
+vn 0.1263 0.9483 0.2911
+vn 0.2842 0.9331 0.2202
+vn 0.1257 0.9733 0.1921
+vn 0.1295 0.9624 0.2388
+vn 0.1685 0.9106 0.3773
+vn 0.2130 0.8954 0.3911
+vn 0.1759 0.9497 0.2591
+vn -0.1205 0.9903 0.0688
+vn 0.1085 0.9869 0.1192
+vn 0.1045 0.9933 0.0485
+vn 0.0579 0.9939 -0.0935
+vn 0.1443 0.9720 0.1854
+vn 0.1766 0.9679 0.1790
+vn -0.8487 0.1852 0.4954
+vn -0.3092 -0.3931 0.8660
+vn -0.9740 0.2116 -0.0815
+vn -0.0569 0.9927 0.1061
+vn 0.3180 0.7642 -0.5612
+vn 0.1791 0.6402 -0.7470
+vn 0.1315 0.9743 -0.1829
+vn 0.0516 0.9270 -0.3714
+vn 0.0655 0.9327 -0.3548
+vn -0.2698 0.8915 0.3640
+vn 0.7364 0.6414 0.2155
+vn -0.2938 0.5133 0.8063
+vn -0.1936 -0.9811 0.0073
+vn -0.3147 -0.5223 0.7925
+vn -0.9593 -0.2806 0.0322
+vn -0.9584 -0.2824 0.0415
+vn -0.6423 -0.3818 0.6645
+vn -0.1401 -0.4565 -0.8786
+vn -0.8042 -0.0154 0.5942
+vn -0.9898 -0.1412 0.0214
+vn -0.9865 0.1116 0.1202
+vn 0.5311 0.0120 0.8472
+vn -0.4794 0.4812 0.7339
+vn -0.6397 0.0258 0.7682
+vn 0.6311 0.4130 0.6566
+vn 0.0848 0.7719 0.6301
+vn -0.5441 0.2984 0.7842
+vn -0.7494 0.4529 0.4830
+vn -0.3627 0.7311 0.5778
+vn 0.2849 0.6217 0.7296
+vn 0.0704 0.7248 0.6854
+vn -0.7034 0.4531 0.5476
+vn 0.1413 0.8096 0.5698
+vn 0.6428 0.0942 0.7602
+vn 0.0898 0.6682 0.7385
+vn -0.6441 0.3174 0.6960
+vn -0.1438 0.8148 0.5617
+vn -0.2292 0.7404 0.6319
+vn 0.7600 0.0419 0.6486
+vn 0.3727 0.3260 0.8688
+vn 0.2720 0.6952 0.6653
+vn -0.5666 0.0946 0.8185
+vn -0.2855 0.5689 0.7713
+vn -0.7434 0.0830 0.6637
+vn -0.5266 0.6058 0.5964
+vn -0.5573 0.5212 0.6463
+vn -0.5488 0.3257 0.7699
+vn -0.2083 0.6700 0.7125
+vn -0.8544 0.2107 0.4749
+vn 0.0577 0.8327 0.5507
+vn -0.7234 0.0855 0.6851
+vn 0.2806 0.6143 0.7375
+vn 0.5874 0.0870 0.8046
+vn 0.0753 -0.7563 0.6499
+vn -0.5705 -0.5780 0.5835
+vn 0.2180 -0.7530 0.6208
+vn 0.1577 -0.7130 0.6832
+vn 0.2075 -0.5880 0.7818
+vn -0.5347 -0.1536 0.8310
+vn -0.5038 -0.5713 0.6479
+vn 0.3763 -0.6760 0.6336
+vn -0.6178 -0.0687 0.7833
+vn -0.7284 -0.3299 0.6005
+vn 0.4065 -0.5631 0.7195
+vn -0.5540 -0.3142 0.7709
+vn -0.7165 -0.4356 0.5449
+vn 0.6296 -0.3548 0.6912
+vn -0.6817 -0.2930 0.6704
+vn 0.3392 -0.5113 0.7896
+vn -0.4571 -0.4880 0.7436
+vn 0.6809 -0.0752 0.7285
+vn 0.4507 -0.2350 0.8612
+vn 0.7349 -0.1191 0.6676
+vn -0.4009 -0.4991 0.7682
+vn -0.2793 -0.7871 0.5500
+vn 0.6005 -0.0958 0.7938
+vn -0.1596 -0.7849 0.5988
+vn -0.8527 -0.0832 0.5157
+vn -0.1999 -0.8032 0.5611
+vn -0.1615 -0.6822 0.7131
+vn 0.0596 -0.8351 0.5469
+vn -0.0436 -0.6622 0.7480
+vn -0.8318 -0.2447 0.4982
+vn -0.0965 -0.6487 0.7549
+vn 0.6041 -0.2162 0.7670
+vn -0.6876 -0.0227 0.7257
+vn -0.0939 -0.4799 0.8723
+vn 0.3056 -0.2155 0.9274
+vn -0.3842 -0.1079 0.9169
+vn 0.2749 -0.4072 0.8710
+vn 0.2747 -0.4068 0.8713
+vn -0.0966 -0.4745 0.8750
+vn 0.1074 -0.4334 0.8948
+vn -0.3105 -0.3802 0.8712
+vn -0.4666 -0.6943 0.5479
+vn 0.0908 -0.7104 0.6979
+vn 0.1011 -0.7240 0.6823
+vn -0.0648 -0.5513 0.8318
+vn -0.0867 -0.6057 0.7910
+vn 0.2008 0.0226 0.9794
+vn -0.1077 0.5799 0.8076
+vn -0.5631 -0.0014 0.8264
+vn 0.5143 0.3112 0.7992
+vn 0.6491 0.3859 0.6556
+vn -0.3748 0.0730 0.9242
+vn -0.1249 0.6062 0.7854
+vn -0.0898 0.5307 0.8428
+vn 0.1832 0.3376 0.9233
+vn 0.1418 0.4217 0.8956
+vn -0.4084 0.3274 0.8520
+vn -0.1562 0.4173 0.8952
+vn -0.4735 0.4130 0.7780
+vn 0.2012 0.6487 0.7340
+vn 0.0586 0.5338 0.8436
+vn -0.0653 0.5863 0.8075
+vn -0.0701 0.6304 0.7731
+vn 0.8953 -0.1264 -0.4272
+vn 0.7880 -0.4425 0.4281
+vn 0.8417 -0.3913 0.3721
+vn 0.5091 -0.4738 -0.7185
+vn 0.2979 -0.8853 -0.3570
+vn -0.4267 -0.7835 -0.4517
+vn 0.0627 -0.8428 0.5346
+vn -0.3379 0.6987 -0.6306
+vn -0.6887 0.0849 -0.7201
+vn 0.7668 0.1062 -0.6330
+vn 0.6294 0.4121 0.6588
+vn 0.5609 0.7689 -0.3069
+vn 0.7191 -0.6203 0.3131
+vn 0.1121 0.9935 -0.0184
+vn 0.1995 0.9722 -0.1229
+vn 0.2026 0.9743 -0.0986
+vn 0.2006 0.9636 0.1767
+vn -0.0878 0.9934 -0.0738
+vn 0.9424 -0.0030 0.3345
+vn -0.0328 0.9981 -0.0523
+vn 0.2492 0.9677 -0.0385
+vn 0.3780 0.9220 -0.0833
+vn 0.1180 0.9890 0.0892
+vn 0.2400 0.9687 -0.0641
+vn 0.1359 0.9782 0.1568
+vn 0.1448 0.9781 -0.1498
+vn 0.0545 0.9945 0.0899
+vn 0.0141 0.9942 0.1069
+vn 0.2367 0.9655 0.1085
+vn 0.1448 0.9782 -0.1491
+vn 0.0487 0.9950 -0.0875
+vn 0.2588 0.9657 -0.0196
+vn 0.0690 0.9967 0.0423
+vn 0.1802 0.9772 -0.1120
+vn 0.1629 0.9792 0.1213
+vn 0.3312 0.9367 0.1134
+vn 0.2044 0.9699 0.1327
+vn -0.0048 0.9469 -0.3215
+vn -0.6084 -0.7933 -0.0228
+vn 0.5867 0.8063 -0.0747
+vn 0.1561 0.9784 -0.1356
+vn 0.1732 0.9849 0.0027
+vn 0.0183 -0.9496 0.3130
+vn -0.3153 -0.8678 -0.3841
+vn 0.5422 0.8079 0.2309
+vn 0.4849 0.8189 0.3071
+vn -0.1854 0.9248 0.3322
+vn -0.0312 0.9795 0.1991
+vn 0.6303 0.7301 0.2639
+vn 0.2692 0.9616 -0.0525
+vn 0.3359 0.9300 0.1493
+vn 0.6378 0.7666 0.0741
+vn 0.6868 0.7243 0.0606
+vn 0.0087 0.9319 0.3625
+vn 0.1078 0.9884 0.1074
+vn 0.0141 0.9048 0.4256
+vn 0.1235 0.9893 0.0778
+vn 0.3599 0.9194 0.1588
+vn 0.2329 0.9672 0.1012
+vn 0.2364 0.9586 0.1584
+vn 0.6890 0.7236 0.0417
+vn 0.6859 0.7265 0.0420
+vn 0.1137 0.9117 0.3948
+vn 0.1410 0.9900 -0.0020
+vn 0.1512 0.8616 0.4846
+vn -0.1652 0.9859 0.0277
+vn 0.7733 0.6234 0.1161
+vn -0.2037 0.9775 0.0544
+vn -0.1501 0.9841 0.0945
+vn -0.1794 0.9699 0.1645
+vn 0.2421 0.8804 0.4077
+vn 0.2972 0.8405 0.4531
+vn -0.1058 0.9789 0.1749
+vn 0.2105 0.9648 -0.1575
+vn -0.1310 0.9801 0.1490
+vn 0.3329 0.8599 0.3870
+vn 0.4184 0.8100 0.4110
+vn -0.1094 0.9692 0.2208
+vn 0.4567 0.8447 0.2792
+vn -0.0610 0.9663 0.2500
+vn -0.0963 0.9338 0.3445
+vn 0.1661 0.9847 -0.0533
+vn 0.6153 0.7697 0.1702
+vn -0.0089 0.9917 0.1286
+vn 0.4831 0.7884 0.3808
+vn 0.4638 0.7934 -0.3941
+vn 0.4773 0.8511 -0.2188
+vn 0.2163 0.8632 -0.4561
+vn 0.1798 0.8898 -0.4194
+vn 0.5490 0.7109 -0.4396
+vn 0.1452 0.8841 -0.4442
+vn 0.0657 0.9081 -0.4136
+vn 0.0702 0.8801 -0.4695
+vn -0.0085 0.9409 -0.3386
+vn -0.0191 0.9393 -0.3425
+vn 0.3881 0.9014 -0.1921
+vn -0.0960 0.9719 -0.2149
+vn -0.0923 0.9723 -0.2146
+vn 0.1841 0.9828 -0.0162
+vn 0.2224 0.9738 -0.0474
+vn 0.0833 0.9931 -0.0828
+vn -0.1544 0.9803 -0.1233
+vn -0.1761 0.9737 -0.1449
+vn 0.2664 0.9544 -0.1345
+vn 0.1412 0.9864 -0.0846
+vn -0.1612 0.9860 -0.0417
+vn 0.0709 0.9932 -0.0919
+vn -0.1449 0.9883 -0.0474
+vn 0.4645 0.7940 -0.3920
+vn 0.2036 0.8985 -0.3888
+vn 0.1596 0.9872 -0.0063
+vn 0.3715 0.9092 -0.1879
+vn 0.1524 0.9883 -0.0074
+vn 0.1548 0.9879 -0.0072
+vn 0.7504 0.6609 0.0065
+vn 0.7379 0.6741 -0.0328
+vn 0.2701 0.9572 -0.1041
+vn 0.6934 0.7193 -0.0424
+vn 0.2209 0.9703 0.0989
+vn 0.6912 0.7204 -0.0577
+vn 0.6539 0.7534 -0.0694
+vn -0.0842 0.9480 -0.3069
+vn 0.3308 0.8636 -0.3805
+vn 0.6282 0.7491 -0.2102
+vn 0.3852 0.8118 -0.4388
+vn -0.0590 0.9849 -0.1628
+vn 0.0360 -0.9927 0.1155
+vn -0.0860 0.9743 -0.2083
+vn 0.6436 0.7328 -0.2209
+vn 0.0632 0.9944 -0.0847
+vn 0.2791 0.8752 -0.3951
+vn 0.0911 0.9941 -0.0591
+vn -0.0575 0.9692 -0.2395
+vn 0.0360 0.9807 0.1921
+vn -0.7292 -0.5451 -0.4137
+vn -0.7757 -0.5340 -0.3363
+vn 0.5756 -0.0917 0.8126
+vn 0.0104 -0.0158 0.9998
+vn 0.0028 0.0396 0.9992
+vn 0.0104 0.0137 0.9999
+vn 0.0256 -0.0237 0.9994
+vn 0.0812 0.2044 0.9755
+vn 0.3577 -0.0891 0.9296
+vn 0.0185 0.0127 0.9997
+vn -0.0016 0.0016 1.0000
+vn -0.6953 0.7180 -0.0333
+vn -0.7189 0.6570 -0.2271
+vn -0.8156 0.5391 0.2101
+vn -0.8572 -0.5142 0.0286
+vn -0.7760 -0.6262 -0.0747
+vn -0.8155 0.3273 -0.4773
+vn -0.6857 -0.7276 0.0190
+vn -0.9440 0.3228 -0.0680
+vn -0.4886 -0.8717 -0.0367
+vn -0.4930 -0.8695 -0.0315
+vn -0.8907 -0.4529 -0.0380
+vn -0.2625 -0.9649 0.0112
+vn -0.6394 0.6330 -0.4364
+vn -0.1569 -0.9864 -0.0487
+vn -0.1923 -0.9789 -0.0694
+vn -0.1282 -0.9904 -0.0515
+vn -0.6020 -0.0597 0.7963
+vn 0.1117 -0.2222 0.9686
+vn -0.9940 0.0829 0.0719
+vn -0.9999 -0.0152 0.0029
+vn -0.9482 -0.2397 0.2085
+vn -0.9561 -0.2931 -0.0002
+vn -0.9472 -0.3203 -0.0170
+vn -0.8052 -0.5922 0.0320
+vn -0.9972 -0.0741 0.0021
+vn -0.8495 -0.5275 0.0094
+vn -0.8855 -0.4631 -0.0371
+vn -0.9571 -0.2886 0.0270
+vn -0.1677 -0.9846 0.0484
+vn -0.9922 -0.0218 0.1226
+vn -0.9613 -0.2756 -0.0001
+vn 0.9183 0.1993 0.3420
+vn 0.8686 0.0375 0.4941
+vn 0.7274 0.3251 0.6043
+vn 0.0325 0.0150 -0.9994
+vn 0.0508 0.0345 -0.9981
+vn 0.0230 0.0573 -0.9981
+vn -0.7111 -0.1210 -0.6926
+vn -0.0762 0.2489 -0.9655
+vn 0.1241 -0.0991 -0.9873
+vn 0.7425 0.1633 -0.6496
+vn 0.6221 0.3566 -0.6970
+vn 0.9554 0.2721 -0.1146
+vn 0.5505 0.2437 -0.7985
+vn -0.0779 0.1993 -0.9768
+vn -0.2897 0.2692 -0.9185
+vn -0.3173 0.2957 -0.9010
+vn 0.9586 0.2477 -0.1404
+vn 0.5797 0.0333 -0.8142
+vn 0.9802 0.1505 -0.1284
+vn -0.4756 0.2418 -0.8458
+vn 0.5458 -0.0987 -0.8321
+vn -0.3075 -0.0198 -0.9513
+vn 0.3137 0.3160 -0.8954
+vn -0.3301 -0.0954 -0.9391
+vn -0.5221 0.2599 -0.8123
+vn 0.2347 0.2254 -0.9456
+vn -0.6037 0.2288 -0.7637
+vn 0.8838 0.2440 -0.3993
+vn 0.8461 0.2910 -0.4466
+vn 0.9283 -0.2475 -0.2775
+vn 0.2362 0.1986 -0.9512
+vn 0.0120 0.3202 -0.9473
+vn 0.7556 0.2361 -0.6111
+vn 0.7994 0.5605 0.2166
+vn -0.1887 -0.1398 0.9720
+vn -0.2642 -0.0761 0.9615
+vn -0.1501 -0.2559 0.9550
+vn 0.1488 -0.2871 0.9463
+vn 0.5430 -0.3215 0.7758
+vn 0.4987 -0.2272 0.8364
+vn 0.7386 -0.3208 0.5929
+vn 0.1017 -0.2575 0.9609
+vn 0.3379 -0.2290 0.9129
+vn 0.7547 0.3457 0.5576
+vn 0.8088 0.3274 0.4884
+vn 0.9803 0.1919 0.0470
+vn 0.9684 0.2168 0.1235
+vn 0.7948 0.0763 0.6020
+vn 0.6632 0.5579 0.4990
+vn 0.9189 0.3691 0.1395
+vn 0.7986 0.0970 0.5940
+vn 0.8271 0.4027 0.3919
+vn 0.9533 0.0529 0.2972
+vn 0.6089 0.1910 0.7699
+vn 0.9978 0.0345 0.0572
+vn 0.8780 0.1610 0.4507
+vn 0.8086 0.5881 0.0166
+vn 0.9367 0.1222 0.3281
+vn -0.0054 0.0804 -0.9968
+vn -0.2361 0.5831 0.7773
+vn -0.3917 0.9144 0.1024
+vn -0.2372 0.3309 0.9134
+vn -0.6324 0.7613 0.1432
+vn -0.1480 0.5179 0.8425
+vn -0.3357 0.8203 0.4630
+vn -0.2858 0.8381 0.4646
+vn -0.3168 0.1888 0.9295
+vn -0.1130 0.2848 0.9519
+vn -0.0502 0.1454 0.9881
+vn -0.6445 0.6807 0.3481
+vn -0.4809 0.7773 0.4056
+vn -0.2425 0.9284 0.2814
+vn -0.6007 0.6871 0.4087
+vn -0.3162 0.1875 0.9300
+vn -0.3603 0.8556 0.3716
+vn -0.3417 0.6126 0.7127
+vn -0.1664 0.7967 0.5810
+vn -0.4043 0.6005 0.6899
+vn -0.0994 0.4504 0.8873
+vn -0.5090 0.4258 0.7480
+vn -0.1267 0.6825 0.7198
+vn -0.3355 0.9401 0.0607
+vn -0.0157 0.7306 0.6826
+vn 0.0214 0.5881 0.8085
+vn -0.0596 0.3169 0.9466
+vn -0.0405 0.2029 0.9784
+vn -0.2068 0.1430 0.9679
+vn -0.1691 0.1248 0.9777
+vn -0.0100 0.0720 0.9974
+vn 0.0170 0.1912 0.9814
+vn -0.1836 0.0523 0.9816
+vn -0.5244 0.8453 0.1028
+vn -0.4361 0.8175 0.3762
+vn -0.4226 0.9043 0.0597
+vn -0.5330 0.8376 0.1201
+vn -0.4706 0.7034 0.5327
+vn -0.2960 0.6039 0.7400
+vn -0.1884 0.0591 0.9803
+vn -0.5608 0.4289 0.7081
+vn -0.1958 0.6220 0.7581
+vn -0.3359 0.9399 0.0608
+vn -0.2222 0.9236 0.3124
+vn -0.7307 0.6827 0.0068
+vn -0.1723 0.8042 0.5688
+vn -0.6315 0.7187 0.2911
+vn 0.5807 0.1837 0.7931
+vn 0.0308 0.0524 0.9982
+vn 0.0542 0.0757 0.9957
+vn 0.2690 0.1608 0.9496
+vn 0.5043 0.2127 0.8369
+vn 0.3694 0.0747 0.9263
+vn 0.2331 0.9063 0.3526
+vn 0.2616 0.1138 0.9585
+vn 0.3544 0.5410 0.7627
+vn 0.6264 0.0433 0.7783
+vn 0.4576 0.5487 0.6997
+vn 0.5372 0.1027 0.8372
+vn 0.2063 0.1954 0.9588
+vn 0.4810 0.7408 0.4690
+vn 0.9910 -0.0403 0.1274
+vn 0.8707 -0.1003 0.4814
+vn 0.9708 0.0384 0.2370
+vn 0.7381 0.2597 0.6227
+vn 0.4641 -0.0097 0.8857
+vn 0.9977 0.0014 0.0685
+vn 0.1629 0.0347 0.9860
+vn 0.1487 0.0178 0.9887
+vn 0.6077 -0.1299 0.7835
+vn 0.9163 0.1167 0.3830
+vn 0.4998 0.3225 0.8038
+vn 0.7928 -0.0607 0.6064
+vn 0.5017 0.0673 0.8624
+vn 0.8052 -0.0826 0.5872
+vn 0.6234 -0.0802 0.7778
+vn 0.9620 -0.2668 -0.0573
+vn -0.0649 -0.9972 0.0359
+vn -0.0215 -0.9987 0.0469
+vn -0.1202 -0.9853 -0.1214
+vn 0.0210 -0.9952 0.0955
+vn 0.0112 -0.9977 -0.0663
+vn -0.0705 -0.9975 0.0070
+vn 0.0316 -0.9925 -0.1179
+vn -0.0410 -0.9977 -0.0542
+vn 0.0065 -0.9997 -0.0234
+vn 0.0036 -0.9999 0.0121
+vn 0.0864 -0.9959 0.0283
+vn 0.0510 -0.9983 -0.0286
+vn -0.0127 -0.9946 0.1032
+vn -0.0753 -0.9855 0.1518
+vn 0.0029 -0.9999 0.0120
+vn 0.0415 -0.9973 -0.0604
+vn 0.1274 -0.9864 0.1041
+vn -0.0898 -0.9945 -0.0533
+vn -0.0011 -0.9980 0.0626
+vn -0.0213 -0.9971 -0.0737
+vn 0.0874 -0.9912 -0.0994
+vn 0.0190 -0.9998 0.0100
+vn -0.0254 -0.9933 -0.1126
+vn -0.0667 -0.9925 0.1025
+vn 0.0775 -0.9951 -0.0621
+vn 0.3733 0.0268 0.9273
+vn 0.3437 0.0141 0.9390
+vn 0.6131 0.0069 0.7900
+vn 0.1232 0.0169 0.9922
+vn 0.5971 -0.0004 0.8021
+vn -0.3450 -0.0022 -0.9386
+vn 0.9426 -0.0433 -0.3310
+vn 0.4919 -0.0448 -0.8695
+vn 0.3280 0.0663 -0.9424
+vn 0.8147 0.0447 -0.5781
+vn 0.6884 -0.0128 -0.7252
+vn 0.2411 -0.0356 -0.9698
+vn -0.4271 0.0327 -0.9036
+vn 0.0183 0.0323 -0.9993
+vn -0.5813 -0.0838 -0.8094
+vn 0.9961 0.0398 -0.0790
+vn 0.6532 -0.1107 -0.7491
+vn 0.0128 0.0276 -0.9995
+vn 0.9932 0.0024 -0.1167
+vn -0.2039 0.0817 -0.9756
+vn 0.5695 0.1226 -0.8128
+vn 0.9088 0.0819 -0.4091
+vn 0.0548 -0.2629 -0.9633
+vn 0.0666 -0.2564 -0.9643
+vn 0.2286 -0.2812 -0.9320
+vn 0.2930 -0.2471 -0.9236
+vn 0.5097 -0.2795 -0.8137
+vn 0.5046 -0.2717 -0.8195
+vn 0.7612 -0.2694 -0.5900
+vn 0.8897 -0.2766 -0.3631
+vn 0.9045 -0.2575 -0.3401
+vn 0.9631 -0.2442 -0.1133
+vn 0.9611 -0.2667 -0.0723
+vn 0.7607 -0.2677 -0.5913
+vn 0.9584 -0.2611 -0.1148
+vn 0.9035 0.0304 -0.4275
+vn 0.9255 0.0116 -0.3787
+vn -0.9879 -0.1531 0.0234
+vn -0.9981 -0.0617 -0.0073
+vn -0.6483 -0.7612 0.0177
+vn -0.7693 -0.6367 -0.0527
+vn 0.0083 -0.9999 -0.0131
+vn -0.0147 -0.9977 -0.0660
+vn -0.0218 -0.9994 -0.0282
+vn 0.6046 0.2194 0.7657
+vn 0.1874 0.3254 0.9268
+vn 0.0651 0.1563 0.9856
+vn 0.3091 0.2430 0.9195
+vn 0.6998 -0.1108 0.7057
+vn 0.2116 -0.1224 0.9697
+vn 0.0641 0.2369 0.9694
+vn 0.6026 0.2306 0.7640
+vn 0.3100 0.1330 0.9414
+vn -0.9708 -0.2161 0.1043
+vn 0.3404 -0.9400 0.0207
+vn -0.4043 -0.9146 -0.0026
+vn 0.3677 -0.9292 0.0375
+vn -0.6821 -0.7255 0.0916
+vn -0.8614 0.5038 0.0644
+vn 0.2673 -0.9587 0.0975
+vn -0.7474 0.6606 -0.0708
+vn -0.8814 -0.4721 0.0182
+vn -0.6932 0.7206 0.0124
+vn -0.9056 -0.4236 -0.0232
+vn -0.4664 0.8815 0.0735
+vn -0.0753 -0.9969 -0.0233
+vn -0.0520 -0.9986 0.0058
+vn -0.9845 -0.1617 0.0682
+vn -0.9942 0.1000 -0.0403
+vn -0.3978 -0.9162 0.0472
+vn -0.9714 0.2309 0.0552
+vn -0.5123 -0.8570 -0.0560
+vn -0.6939 0.7168 0.0684
+vn -0.4634 0.8737 0.1478
+vn -0.7959 0.5699 0.2044
+vn -0.5286 0.8229 0.2083
+vn 0.5264 0.0397 0.8493
+vn 0.5467 0.0179 0.8371
+vn 0.4776 -0.0052 0.8786
+vn 0.5800 0.1375 0.8029
+vn 0.4948 -0.0144 0.8689
+vn 0.5305 0.0031 0.8477
+vn -0.0160 0.6717 0.7406
+vn 0.4801 0.3039 0.8229
+vn 0.0986 0.7126 0.6946
+vn 0.4461 0.3846 0.8081
+vn -0.0271 0.7497 0.6613
+vn 0.2951 0.5542 0.7783
+vn 0.1338 0.6849 0.7162
+vn 0.0816 0.7804 0.6200
+vn 0.1802 0.6123 0.7698
+vn -0.0431 0.6371 0.7695
+vn -0.6235 0.4486 0.6403
+vn -0.5642 0.1692 0.8081
+vn -0.5583 0.1698 0.8121
+vn -0.8192 0.1628 0.5500
+vn -0.4092 0.6334 0.6568
+vn -0.7942 0.1760 0.5817
+vn -0.6280 0.6123 0.4802
+vn -0.2384 0.6319 0.7375
+vn -0.6671 0.0633 0.7423
+vn -0.4037 0.5404 0.7382
+vn -0.4768 0.4789 0.7372
+vn -0.3560 0.5489 0.7563
+vn -0.6642 0.3408 0.6653
+vn 0.7840 -0.0269 -0.6201
+vn -0.0969 -0.0118 0.9952
+vn -0.1010 -0.0898 0.9908
+vn -0.0833 -0.0381 0.9958
+vn -0.0756 -0.0895 0.9931
+vn -0.1164 0.1058 0.9875
+vn -0.0639 0.0319 0.9974
+vn -0.1322 -0.0498 0.9900
+vn -0.1061 0.0477 0.9932
+vn -0.0723 0.0190 0.9972
+vn -0.0712 -0.0220 0.9972
+vn -0.1507 -0.0046 0.9886
+vn 0.0490 -0.0063 0.9988
+vn -0.0671 -0.0301 0.9973
+vn -0.1097 0.0760 0.9911
+vn 0.1808 0.0059 0.9835
+vn -0.0925 0.0874 0.9919
+vn -0.0688 0.0323 0.9971
+vn 0.0300 0.0041 0.9995
+vn -0.3433 0.0082 0.9392
+vn 0.1188 0.2743 0.9543
+vn -0.0680 -0.1025 0.9924
+vn 0.0195 0.1085 0.9939
+vn -0.0929 -0.0031 0.9957
+vn 0.0050 0.1766 0.9843
+vn -0.0761 -0.0501 0.9958
+vn 0.0199 0.1090 0.9938
+vn 0.2569 -0.0937 0.9619
+vn 0.0090 -0.0116 0.9999
+vn -0.1105 -0.0276 0.9935
+vn -0.1205 0.0271 0.9923
+vn -0.1212 0.0008 0.9926
+vn -0.1212 -0.0097 0.9926
+vn -0.1494 0.0130 0.9887
+vn 0.2103 -0.0141 0.9775
+vn -0.1600 -0.0295 0.9867
+vn -0.1100 -0.0154 0.9938
+vn -0.1233 -0.0154 0.9923
+vn -0.1147 -0.0105 0.9933
+vn -0.1112 0.0171 0.9936
+vn 0.0620 -0.0817 0.9947
+vn 0.0567 0.0080 0.9984
+vn -0.1100 -0.0332 0.9934
+vn -0.1281 0.0264 0.9914
+vn -0.0867 0.0644 0.9941
+vn 0.0003 0.4515 0.8923
+vn 0.0718 0.0118 0.9973
+vn -0.1125 0.0103 0.9936
+vn -0.1601 0.0323 0.9866
+vn -0.1160 -0.0123 0.9932
+vn -0.1355 -0.0064 0.9908
+vn -0.1289 0.0452 0.9906
+vn -0.1140 -0.0119 0.9934
+vn -0.1300 -0.0064 0.9915
+vn -0.1163 -0.0173 0.9931
+vn -0.1217 0.0102 0.9925
+vn -0.1658 0.7972 0.5805
+vn -0.1805 0.7845 0.5933
+vn 0.5444 -0.0519 0.8372
+vn 0.5962 -0.1431 0.7900
+vn 0.4662 -0.1348 0.8744
+vn 0.2232 0.7028 -0.6754
+vn -0.0804 0.0380 0.9960
+vn -0.2468 0.0123 0.9690
+vn -0.9033 -0.2188 -0.3689
+vn -0.9344 -0.1752 -0.3102
+vn -0.8037 0.1175 -0.5833
+vn 0.2632 -0.7373 0.6221
+vn 0.4452 -0.7400 0.5042
+vn 0.2968 -0.9085 0.2943
+vn -0.0304 -0.8845 0.4655
+vn -0.2105 -0.3156 0.9252
+vn -0.2105 -0.6932 0.6893
+vn -0.3687 -0.8873 0.2772
+vn -0.0678 -0.0743 -0.9949
+vn -0.2784 -0.0794 -0.9572
+vn -0.2538 0.1506 -0.9554
+vn -0.6933 0.1130 -0.7118
+vn 0.2491 -0.0142 0.9684
+vn -0.0232 -0.9866 0.1617
+vn -0.7484 -0.6124 0.2546
+vn -0.1294 -0.9841 0.1214
+vn 0.1926 -0.9693 0.1528
+vn 0.1092 -0.9935 0.0327
+vn -0.1283 -0.9845 0.1199
+vn 0.2129 -0.9724 0.0954
+vn 0.9899 0.0148 -0.1408
+vn 0.8639 -0.1204 0.4890
+vn 0.9157 0.2494 0.3152
+vn -0.3954 -0.9077 0.1406
+vn -0.6853 -0.7274 0.0363
+vn 0.2525 -0.9483 0.1923
+vn -0.8189 -0.5377 0.2006
+vn 0.0587 -0.9353 0.3489
+vn -0.0911 -0.9728 0.2132
+vn -0.2449 -0.9299 0.2745
+vn -0.5247 -0.8188 0.2329
+vn 0.8966 0.0531 -0.4396
+vn 0.2189 -0.5925 0.7753
+vn 0.3007 -0.5631 0.7697
+vn 0.5457 0.0115 0.8379
+vn 0.8313 -0.0619 0.5523
+vn -0.8559 -0.4835 0.1837
+vn 0.0002 -0.9997 0.0238
+vn -0.0030 -1.0000 0.0087
+vn 0.0036 -0.9999 0.0122
+vn 0.0030 -0.9999 0.0120
+vn -0.0030 -1.0000 0.0086
+vn -0.0034 -1.0000 0.0080
+vn 0.1497 0.7640 0.6276
+vn 0.2466 0.3060 -0.9195
+vn 0.0170 -0.6871 0.7263
+vn 0.1286 -0.7157 0.6864
+vn 0.0804 0.0018 -0.9968
+vn 0.1018 0.0127 -0.9947
+vn -0.1991 0.0121 -0.9799
+vn -0.6565 0.0166 -0.7541
+vn -0.4606 0.0181 -0.8874
+vn 0.2788 0.0121 -0.9603
+vn -0.7003 0.7067 -0.1008
+vn -0.6801 0.7295 -0.0733
+vn -0.0834 -0.9964 -0.0157
+vn -0.0798 -0.9964 -0.0296
+vn 0.8770 0.0820 0.4735
+vn 0.7129 0.0474 0.6996
+vn 0.6961 0.1007 0.7108
+vn 0.7639 -0.2504 0.5948
+vn 0.6839 -0.0904 0.7240
+vn 0.6317 0.0276 0.7747
+vn 0.7336 0.2907 0.6143
+vn 0.7397 0.2766 0.6135
+vn -0.2788 -0.7092 0.6475
+vn -0.0106 -0.6557 0.7550
+vn -0.2156 -0.7833 0.5830
+vn -0.3425 -0.4668 0.8154
+vn 0.0353 -0.7800 0.6248
+vn -0.2329 -0.6310 0.7400
+vn 0.1076 -0.8248 0.5551
+vn -0.4807 -0.5972 0.6421
+vn -0.6208 -0.2069 0.7562
+vn -0.6778 -0.3372 0.6534
+vn -0.5961 -0.2121 0.7744
+vn -0.7735 -0.1109 0.6240
+vn -0.5695 -0.5877 0.5747
+vn -0.4515 -0.4502 0.7704
+vn -0.6830 -0.1123 0.7218
+vn -0.8408 -0.2385 0.4859
+vn 0.6601 0.0972 -0.7448
+vn 0.7818 0.3199 -0.5352
+vn 0.6633 0.0997 -0.7417
+vn 0.7754 0.4268 -0.4655
+vn 0.6623 0.6407 -0.3884
+vn 0.8230 0.1351 -0.5518
+vn 0.8488 0.1981 -0.4902
+vn -0.2188 0.2201 -0.9506
+vn 0.4752 0.2495 -0.8438
+vn 0.0267 0.0792 -0.9965
+vn -0.4654 0.2116 -0.8594
+vn 0.0083 0.2095 -0.9778
+vn 0.2525 0.1256 -0.9594
+vn 0.3768 0.1474 -0.9145
+vn -0.7006 0.0621 -0.7109
+vn -0.4005 0.0824 -0.9126
+vn 0.5877 0.5765 -0.5677
+vn 0.5249 0.0817 -0.8472
+vn 0.2648 0.8723 -0.4111
+vn -0.0811 0.8281 -0.5547
+vn -0.1609 0.1805 -0.9703
+vn -0.1460 0.0798 -0.9861
+vn 0.2815 0.8495 -0.4462
+vn 0.1810 0.1330 -0.9744
+vn -0.3091 0.6727 -0.6722
+vn 0.5901 0.2930 -0.7523
+vn -0.4802 0.4173 -0.7716
+vn 0.4201 0.8294 -0.3682
+vn 0.5824 0.2832 -0.7620
+vn 0.1807 0.7447 -0.6425
+vn -0.5442 0.1344 -0.8281
+vn 0.1472 0.1666 -0.9750
+vn -0.6761 0.1150 -0.7278
+vn 0.3556 0.3323 -0.8736
+vn -0.2073 0.1043 -0.9727
+vn 0.1150 0.8890 0.4432
+vn -0.2825 0.9264 0.2489
+vn 0.2026 0.8282 0.5225
+vn 0.3407 0.6099 0.7155
+vn -0.1948 0.9622 0.1906
+vn -0.0935 0.9410 0.3251
+vn 0.7751 0.5022 0.3834
+vn 0.8160 0.5740 0.0680
+vn 0.6126 0.1183 0.7815
+vn -0.0242 0.9714 0.2362
+vn 0.8176 0.1160 0.5639
+vn -0.0452 0.7363 0.6752
+vn 0.1253 0.9630 0.2384
+vn 0.0304 0.5730 0.8190
+vn 0.3713 0.9270 -0.0528
+vn 0.1689 0.9507 0.2602
+vn -0.3163 0.9486 -0.0125
+vn 0.3774 0.0770 0.9229
+vn -0.3868 0.9220 0.0172
+vn -0.3817 0.9242 0.0104
+vn 0.9336 -0.0550 0.3541
+vn 0.7120 -0.0378 0.7012
+vn -0.7611 0.2856 -0.5824
+vn -0.7163 -0.0382 -0.6967
+vn -0.7070 -0.0174 -0.7070
+vn 0.9062 -0.2831 0.3141
+vn 0.7893 -0.2570 0.5576
+vn 0.7961 -0.0158 0.6049
+vn 0.9658 -0.2410 0.0952
+vn 0.9633 -0.2672 0.0234
+vn 0.9018 -0.2538 0.3498
+vn 0.4845 0.8599 0.1609
+vn 0.7330 0.3825 -0.5625
+vn 0.1389 0.9769 -0.1622
+vn 0.2127 0.9765 0.0357
+vn -0.8022 -0.1491 -0.5782
+vn -0.8440 0.0200 -0.5360
+vn -0.8529 0.0270 -0.5214
+vn -0.6822 -0.2812 -0.6749
+vn 0.6262 0.0284 0.7791
+vn -0.4385 -0.2894 -0.8509
+vn -0.1891 -0.2436 -0.9512
+vn -0.2066 -0.2562 -0.9443
+vn -0.6487 -0.2409 -0.7219
+vn -0.4720 -0.2528 -0.8446
+vn 0.0024 -0.9999 -0.0123
+vn -0.0021 -0.9997 -0.0246
+vn 0.0188 -0.9997 -0.0154
+vn -0.0028 -1.0000 -0.0079
+vn -0.0067 -1.0000 0.0016
+vn 0.0087 -0.9998 -0.0150
+vn -0.0034 -1.0000 -0.0071
+vn 0.9936 0.0448 0.1033
+vn 0.8459 0.0275 0.5326
+vn 0.9297 0.0299 0.3671
+vn -0.9800 -0.1694 -0.1043
+vn -0.9801 -0.1780 0.0874
+vn -0.7494 -0.6188 -0.2354
+vn 0.9531 0.2687 0.1395
+vn 0.8304 0.1748 0.5290
+vn 0.9513 0.2712 0.1465
+vn 0.7930 0.3346 0.5092
+vn 0.9880 0.1493 0.0390
+vn 0.9309 -0.0229 0.3645
+vn 0.9421 0.2344 0.2397
+vn 0.7932 -0.0128 -0.6088
+vn 0.7051 0.0181 -0.7089
+vn 0.8711 0.4049 -0.2781
+vn 0.9148 0.3709 -0.1597
+vn 0.9813 0.1922 0.0121
+vn 0.9053 0.0548 -0.4212
+vn 0.9120 0.3397 -0.2300
+vn 0.8284 0.5588 -0.0374
+vn 0.9970 0.0448 -0.0635
+vn 0.9503 0.1205 -0.2870
+vn 0.9803 0.1060 -0.1666
+vn 0.9205 0.1889 -0.3421
+vn 0.4707 0.0321 -0.8817
+vn 0.5463 -0.0048 -0.8376
+vn -0.2088 0.0083 -0.9779
+vn -0.6597 0.0178 -0.7513
+vn 0.3353 0.0319 -0.9416
+vn -0.4471 0.0226 -0.8942
+vn 0.0000 0.0000 -1.0000
+vn -0.5644 -0.8251 0.0241
+vn 0.9453 0.3152 -0.0847
+vn 0.2597 0.9617 -0.0881
+vn -0.0411 0.0898 -0.9951
+vn 0.0065 -0.0529 -0.9986
+vn 0.3838 -0.0759 0.9203
+vn 0.5742 -0.3966 0.7162
+vn 0.7589 -0.3491 0.5497
+vn 0.4482 -0.0471 0.8927
+vn -0.7646 0.0893 0.6383
+vn -0.3470 -0.4331 0.8319
+vn -0.2873 -0.0578 0.9561
+vn -0.7268 -0.6087 0.3180
+vn -0.2192 0.3090 0.9255
+vn -0.2953 0.1920 0.9359
+vn -0.7490 -0.2748 0.6029
+vn -0.1515 -0.4477 0.8812
+vn -0.2466 0.0019 0.9691
+vn -0.4373 -0.1430 0.8879
+vn 0.0253 -0.1447 0.9892
+vn -0.9157 -0.1475 0.3739
+vn -0.6629 0.0037 0.7487
+vn -0.1043 -0.1452 0.9839
+vn -0.9130 -0.1520 0.3786
+vn -0.7477 -0.2772 0.6034
+vn -0.1739 0.0187 0.9846
+vn -0.2770 -0.6535 0.7044
+vn -0.1828 0.0297 0.9827
+vn -0.5693 0.2447 0.7849
+vn -0.9992 0.0076 -0.0403
+vn -0.9131 0.4076 -0.0097
+vn -0.9495 0.3112 0.0392
+vn -0.5199 0.8446 -0.1277
+vn -0.2478 0.8067 -0.5365
+vn -0.4786 0.7126 -0.5130
+vn -0.7845 0.0168 -0.6200
+vn -0.2991 -0.0242 -0.9539
+vn -0.7875 -0.0648 -0.6129
+vn -0.1734 0.1066 -0.9791
+vn -0.0526 -0.0291 -0.9982
+vn -0.5215 0.8428 -0.1333
+vn -0.5336 0.7513 -0.3883
+vn -0.6615 0.6494 -0.3752
+vn -0.7014 0.6393 -0.3153
+vn -0.6783 0.5396 -0.4987
+vn -0.4156 0.2486 -0.8749
+vn -0.4618 0.5724 -0.6776
+vn -0.3165 0.9274 -0.1996
+vn -0.4187 0.8940 -0.1595
+vn -0.6204 0.1980 -0.7589
+vn -0.4446 0.7436 -0.4995
+vn -0.2107 0.3528 -0.9117
+vn -0.3895 0.3887 -0.8350
+vn -0.0235 0.3704 -0.9286
+vn -0.1298 0.7991 -0.5870
+vn -0.6299 0.0788 -0.7727
+vn -0.3626 0.0569 -0.9302
+vn -0.2039 0.4126 -0.8878
+vn 0.0096 0.0861 -0.9962
+vn -0.6954 0.4121 -0.5887
+vn -0.4183 0.8945 -0.1576
+vn -0.3973 -0.0727 -0.9148
+vn -0.7310 0.3190 -0.6031
+vn -0.4021 -0.0677 -0.9131
+vn -0.2951 0.6839 -0.6672
+vn -0.3419 0.9234 -0.1745
+vn 0.0031 0.0037 -1.0000
+vn -0.0004 -0.0001 -1.0000
+vn 0.0002 -0.0002 -1.0000
+vn 0.0000 -0.0001 -1.0000
+vn -0.0006 0.0000 -1.0000
+vn -0.4735 -0.8766 0.0856
+vn -0.8230 -0.5495 -0.1442
+vn -0.7945 -0.6067 -0.0247
+vn -0.7177 -0.6607 0.2200
+vn -0.8097 -0.5728 -0.1274
+vn -0.9106 -0.4042 0.0867
+vn -0.4520 -0.8791 -0.1514
+vn -0.1461 -0.9893 -0.0002
+vn -0.0758 -0.9965 0.0354
+vn -0.0716 -0.9969 0.0318
+vn -0.1357 -0.9907 -0.0078
+vn -0.9986 -0.0461 -0.0263
+vn 0.9295 0.3687 -0.0111
+vn -0.9454 -0.3235 0.0383
+vn 0.9283 0.3714 -0.0153
+vn -0.9155 -0.4006 -0.0364
+vn -0.7077 -0.7054 0.0386
+vn 0.6299 0.7748 -0.0537
+vn -0.6506 -0.7584 -0.0387
+vn 0.5436 0.8368 0.0658
+vn -0.2898 -0.9560 0.0452
+vn 0.2021 0.9781 -0.0486
+vn -0.2653 -0.9641 0.0131
+vn 0.1421 0.9897 0.0145
+vn 0.1104 -0.9919 -0.0629
+vn 0.3064 -0.9466 0.1008
+vn -0.2745 0.9615 0.0103
+vn -0.3607 0.9286 -0.0867
+vn 0.4424 -0.8965 -0.0219
+vn -0.6120 0.7864 0.0839
+vn -0.8469 0.5260 -0.0784
+vn -0.8867 0.4622 0.0069
+vn -0.9937 0.1107 0.0180
+vn -0.9950 0.0755 0.0647
+vn -0.9725 -0.0291 -0.2310
+vn -0.9654 -0.0506 0.2559
+vn -0.9331 -0.1890 0.3058
+vn -0.9649 -0.0865 -0.2478
+vn -0.9885 0.1514 0.0007
+vn 0.0000 -1.0000 -0.0000
+vn 0.0011 -1.0000 -0.0005
+vn 0.0001 -1.0000 0.0001
+vn -0.0001 -1.0000 0.0000
+vn -0.9966 0.0025 -0.0819
+vn -0.9960 0.0240 -0.0864
+vn -0.9938 0.0154 -0.1100
+vn 0.1372 -0.9903 -0.0197
+vn -0.1081 -0.0074 0.9941
+vn -0.0883 -0.0011 0.9961
+vn -0.0831 -0.0020 0.9965
+vn -0.0960 0.0023 0.9954
+vn 0.1939 0.9810 0.0033
+vn 0.2441 0.9635 0.1100
+vn 0.1782 0.9840 -0.0083
+vn 0.1894 0.9819 -0.0020
+vn 0.1853 0.9827 -0.0047
+vn 0.1904 0.9817 -0.0011
+vn 0.1880 0.9822 -0.0064
+vn 0.1690 0.9855 -0.0112
+vn 0.6323 0.7704 0.0816
+vn 0.2782 0.9565 0.0875
+vn 0.3483 0.9351 0.0657
+vn 0.9730 -0.1449 -0.1795
+vn -0.3085 0.9471 0.0882
+vn 0.2058 0.9784 -0.0203
+vn 0.1970 0.9803 -0.0157
+vn 0.1786 0.9839 -0.0002
+vn 0.1962 0.9804 -0.0151
+vn 0.2434 0.9693 -0.0346
+vn 0.1968 0.9804 -0.0097
+vn -0.0351 0.9944 -0.0995
+vn 0.1912 0.9815 -0.0134
+vn 0.1929 0.9811 -0.0120
+vn 0.4706 0.8824 0.0024
+vn 0.5477 0.8352 -0.0506
+vn 0.0608 0.9866 -0.1513
+vn -0.0047 0.9945 0.1046
+vn -0.0717 0.9895 0.1259
+vn 0.1266 0.9710 -0.2027
+vn -0.0188 0.9920 0.1250
+vn 0.1494 0.9822 -0.1140
+vn 0.1860 0.9741 -0.1287
+vn 0.3005 0.9537 0.0100
+vn 0.2922 0.9562 -0.0185
+vn -0.0918 0.9945 -0.0510
+vn -0.1000 0.9945 -0.0303
+vn -0.0761 0.9961 0.0446
+vn 0.5539 0.8322 -0.0264
+vn 0.5561 0.8310 0.0101
+vn 0.5610 0.8277 0.0083
+vn 0.5354 0.8444 -0.0164
+vn 0.5309 0.8474 0.0076
+vn 0.5252 0.8510 -0.0042
+vn 0.5303 0.8478 0.0091
+vn 0.5525 0.8335 -0.0093
+vn 0.5556 0.8311 0.0237
+vn 0.5773 0.8165 -0.0045
+vn 0.5402 0.8415 -0.0070
+vn 0.5464 0.8374 0.0149
+vn -0.0926 0.0380 0.9950
+vn -0.1069 0.0084 0.9942
+vn -0.0555 -0.0015 0.9985
+vn -0.0566 -0.0018 0.9984
+vn -0.0721 -0.0059 0.9974
+vn -0.1567 -0.0198 0.9874
+vn -0.0897 0.0031 0.9960
+vn -0.0376 -0.0028 0.9993
+vn -0.1218 -0.0197 0.9924
+vn -0.0869 0.0003 0.9962
+vn -0.0683 0.0011 0.9977
+vn -0.0929 0.0012 0.9957
+vn -0.0563 0.0020 0.9984
+vn -0.1422 -0.0089 0.9898
+vn -0.0591 -0.0007 0.9983
+vn -0.0923 0.0024 0.9957
+vn -0.3474 -0.0013 0.9377
+vn -0.0246 -0.0003 0.9997
+vn -0.0992 0.0011 0.9951
+vn -0.0168 0.0078 0.9998
+vn -0.1049 0.0232 0.9942
+vn -0.1076 -0.1289 0.9858
+vn -0.0345 0.0035 0.9994
+vn -0.1009 -0.0060 0.9949
+vn -0.0714 -0.0029 0.9974
+vn -0.0990 -0.0015 0.9951
+vn -0.1035 0.0036 0.9946
+vn -0.0936 -0.0005 0.9956
+vn -0.0853 0.0026 0.9964
+vn -0.1449 -0.0098 0.9894
+vn -0.0639 -0.0012 0.9980
+vn -0.1128 -0.0001 0.9936
+vn -0.2776 0.5088 0.8149
+vn 0.0291 0.0024 0.9996
+vn -0.0980 -0.0254 0.9949
+vn -0.1218 0.0035 0.9925
+vn -0.0678 -0.0036 0.9977
+vn -0.1425 0.0010 0.9898
+vn -0.0639 0.0008 0.9980
+vn -0.1052 0.0001 0.9945
+vn -0.1627 -0.0001 0.9867
+vn -0.1414 0.0009 0.9900
+vn -0.0980 0.0006 0.9952
+vn -0.1048 0.0004 0.9945
+vn -0.1967 -0.0035 0.9805
+vn -0.0812 -0.0014 0.9967
+vn -0.0940 -0.0013 0.9956
+vn -0.1060 0.0029 0.9944
+vn -0.1299 -0.0101 0.9915
+vn -0.1098 -0.0012 0.9940
+vn -0.1316 -0.0022 0.9913
+vn -0.0904 -0.0081 0.9959
+vn -0.1732 -0.0076 0.9849
+vn 0.1539 0.9869 -0.0480
+vn 0.1554 0.9876 0.0227
+vn 0.2130 0.9770 -0.0052
+vn 0.1720 0.9841 0.0436
+vn 0.1440 0.9893 0.0222
+vn 0.2936 0.9535 -0.0679
+vn 0.1715 0.9843 0.0426
+vn 0.1669 0.9858 -0.0168
+vn 0.1856 0.9797 -0.0763
+vn 0.1008 0.9913 0.0846
+vn 0.1698 0.9854 0.0063
+vn 0.1489 0.9881 -0.0387
+vn 0.0439 0.9986 -0.0307
+vn 0.2031 0.9790 -0.0191
+vn -0.0055 0.9938 -0.1111
+vn 0.1249 0.9919 -0.0221
+vn 0.2045 0.9773 0.0554
+vn 0.0756 0.9946 0.0717
+vn 0.2512 0.9678 -0.0149
+vn 0.2004 0.9796 -0.0170
+vn 0.1475 0.9885 -0.0328
+vn 0.1854 0.9799 0.0737
+vn 0.1517 0.9883 0.0127
+vn 0.1811 0.9803 -0.0782
+vn 0.0794 0.9939 -0.0766
+vn 0.1225 0.9921 0.0253
+vn 0.2084 0.9778 0.0223
+vn 0.1335 0.9904 -0.0366
+vn 0.1793 0.9835 0.0245
+vn 0.2053 0.9776 -0.0463
+vn 0.1242 0.9921 -0.0197
+vn 0.1693 0.9854 0.0148
+vn 0.1658 0.9858 0.0252
+vn 0.1841 0.9540 -0.2368
+vn 0.1805 0.9566 -0.2288
+vn 0.1849 0.9658 -0.1818
+vn 0.1837 0.9660 -0.1818
+vn 0.1675 0.9579 0.2331
+vn 0.1722 0.9679 0.1830
+vn 0.1856 0.9544 0.2339
+vn 0.1765 0.9583 0.2248
+vn 0.1822 0.9496 0.2551
+vn 0.1771 0.9614 0.2108
+vn 0.1839 0.9615 0.2043
+vn 0.1826 0.9654 0.1863
+vn 0.1693 0.9645 0.2029
+vn 0.1690 0.9525 0.2534
+usemtl Shell_003_001_002_001.001
+s off
+f 4/1/1 1/2/1 2/3/1
+f 4/1/2 3/4/2 1/2/2
+f 10/5/3 9/6/3 12/7/3
+f 12/7/4 9/6/4 11/8/4
+f 19/9/5 18/10/5 17/11/5
+f 21/12/6 20/13/6 22/14/6
+f 40/15/7 26/16/7 51/17/7
+f 23/18/8 25/19/8 38/20/8
+f 38/20/9 41/21/9 26/16/9
+f 36/22/10 32/23/10 33/24/10
+f 35/25/11 37/26/11 42/27/11
+f 41/21/12 43/28/12 26/16/12
+f 31/29/13 24/30/13 68/31/13
+f 34/32/14 24/30/14 40/15/14
+f 33/24/15 31/29/15 68/31/15
+f 33/24/16 30/33/16 31/29/16
+f 24/30/17 26/16/17 40/15/17
+f 39/34/18 27/35/18 35/25/18
+f 25/19/19 27/35/19 38/20/19
+f 43/28/20 63/36/20 26/16/20
+f 44/37/21 27/35/21 39/34/21
+f 45/38/22 63/36/22 43/28/22
+f 46/39/23 67/40/23 44/37/23
+f 44/37/24 67/40/24 27/35/24
+f 33/24/25 32/23/25 30/33/25
+f 42/27/26 37/26/26 46/39/26
+f 70/41/27 37/26/27 36/22/27
+f 45/38/28 61/42/28 63/36/28
+f 47/43/29 61/42/29 45/38/29
+f 38/20/30 61/42/30 47/43/30
+f 37/26/31 32/23/31 36/22/31
+f 37/26/32 54/44/32 46/39/32
+f 46/39/33 54/44/33 67/40/33
+f 27/35/34 61/42/34 38/20/34
+f 59/45/35 33/24/35 68/31/35
+f 27/35/36 67/40/36 61/42/36
+f 66/46/37 26/16/37 63/36/37
+f 68/31/38 50/47/38 66/46/38
+f 59/45/39 49/48/39 48/49/39
+f 48/49/40 33/24/40 59/45/40
+f 50/47/41 51/17/41 66/46/41
+f 59/45/42 70/41/42 49/48/42
+f 32/23/43 35/25/43 29/50/43
+f 70/41/44 52/51/44 49/48/44
+f 23/18/45 38/20/45 28/52/45
+f 28/52/46 38/20/46 26/16/46
+f 29/50/47 35/25/47 27/35/47
+f 50/47/48 68/31/48 34/32/48
+f 32/23/49 37/26/49 35/25/49
+f 68/31/50 24/30/50 34/32/50
+f 70/41/51 36/22/51 52/51/51
+f 51/17/52 26/16/52 66/46/52
+f 60/53/53 67/54/53 53/55/53
+f 61/56/54 67/54/54 60/53/54
+f 66/57/55 64/58/55 65/59/55
+f 66/57/56 63/60/56 64/58/56
+f 67/61/57 54/62/57 53/63/57
+f 66/64/58 65/65/58 56/66/58
+f 63/36/59 61/42/59 55/67/59
+f 55/68/60 62/69/60 63/60/60
+f 63/60/61 62/69/61 64/58/61
+f 37/70/62 70/71/62 71/72/62
+f 70/71/63 58/73/63 57/74/63
+f 59/45/64 68/31/64 69/75/64
+f 59/45/65 58/76/65 70/41/65
+f 70/71/66 57/74/66 71/72/66
+f 66/46/67 56/77/67 68/31/67
+f 83/78/68 81/79/68 82/80/68
+f 83/78/69 84/81/69 81/79/69
+f 86/82/70 85/83/70 88/84/70
+f 83/78/71 88/84/71 85/83/71
+f 83/78/72 85/83/72 84/81/72
+f 79/85/73 87/86/73 80/87/73
+f 75/88/74 91/89/74 93/90/74
+f 91/89/75 75/88/75 87/86/75
+f 89/91/76 95/92/76 72/93/76
+f 89/91/77 72/93/77 90/94/77
+f 87/86/78 92/95/78 91/89/78
+f 89/91/79 92/95/79 87/86/79
+f 88/96/80 83/97/80 87/86/80
+f 88/96/81 87/86/81 79/85/81
+f 83/97/82 89/91/82 87/86/82
+f 76/98/83 87/99/83 75/88/83
+f 77/100/84 82/101/84 78/102/84
+f 94/103/85 83/97/85 75/88/85
+f 94/103/86 75/88/86 93/90/86
+f 95/92/87 83/97/87 94/103/87
+f 95/92/88 73/104/88 72/93/88
+f 89/91/89 83/97/89 95/92/89
+f 77/105/90 83/97/90 82/106/90
+f 83/97/91 77/105/91 75/88/91
+f 75/88/92 77/105/92 74/107/92
+f 86/108/93 88/109/93 79/110/93
+f 115/111/94 109/112/94 106/113/94
+f 115/111/95 111/114/95 109/112/95
+f 110/115/96 109/112/96 111/114/96
+f 111/116/97 104/117/97 110/115/97
+f 111/118/98 112/119/98 104/120/98
+f 103/121/99 105/122/99 116/123/99
+f 112/124/100 105/122/100 104/117/100
+f 105/125/101 112/119/101 116/126/101
+f 116/126/102 112/119/102 113/127/102
+f 118/128/103 120/129/103 119/130/103
+f 117/131/104 120/132/104 118/133/104
+f 118/133/105 97/134/105 117/131/105
+f 101/135/106 97/134/106 118/133/106
+f 113/127/107 118/133/107 114/136/107
+f 113/127/108 96/137/108 100/138/108
+f 113/127/109 100/138/109 101/135/109
+f 113/127/110 112/119/110 96/137/110
+f 113/127/111 101/135/111 118/133/111
+f 102/139/112 116/140/112 113/141/112
+f 113/141/113 114/142/113 102/139/113
+f 112/119/114 99/143/114 96/137/114
+f 117/131/115 115/111/115 107/144/115
+f 117/131/116 111/118/116 115/111/116
+f 112/119/117 117/131/117 99/143/117
+f 112/119/118 111/118/118 117/131/118
+f 98/145/119 99/143/119 117/131/119
+f 97/134/120 98/145/120 117/131/120
+f 117/146/121 108/147/121 120/129/121
+f 129/148/122 133/149/122 126/150/122
+f 129/148/123 137/151/123 125/152/123
+f 137/151/124 131/153/124 128/154/124
+f 123/155/125 126/150/125 124/156/125
+f 131/153/126 121/157/126 122/158/126
+f 137/151/127 128/154/127 125/152/127
+f 128/154/128 131/153/128 122/158/128
+f 130/159/129 128/154/129 127/160/129
+f 133/149/130 132/161/130 126/150/130
+f 129/148/131 126/150/131 123/155/131
+f 128/154/132 122/158/132 127/160/132
+f 126/150/133 127/160/133 124/156/133
+f 127/160/134 126/150/134 130/159/134
+f 129/148/135 125/152/135 133/149/135
+f 129/162/136 123/163/136 134/164/136
+f 135/165/137 124/156/137 127/160/137
+f 136/166/138 129/167/138 134/168/138
+f 136/166/139 137/169/139 129/167/139
+f 148/170/140 154/171/140 155/172/140
+f 156/173/141 148/170/141 167/174/141
+f 149/175/142 169/176/142 168/177/142
+f 148/170/143 155/172/143 142/178/143
+f 145/179/144 168/177/144 146/180/144
+f 170/181/145 167/174/145 146/180/145
+f 167/174/146 170/181/146 153/182/146
+f 151/183/147 150/184/147 149/175/147
+f 148/170/148 142/178/148 146/180/148
+f 139/185/149 149/175/149 168/177/149
+f 139/185/150 138/186/150 149/175/150
+f 148/170/151 146/180/151 167/174/151
+f 140/187/152 149/175/152 138/186/152
+f 143/188/153 149/175/153 140/187/153
+f 145/179/154 139/185/154 168/177/154
+f 146/180/155 168/177/155 170/181/155
+f 145/179/156 147/189/156 139/185/156
+f 149/175/157 150/184/157 152/190/157
+f 154/171/158 149/175/158 143/188/158
+f 151/183/159 149/175/159 148/170/159
+f 148/170/160 149/175/160 154/171/160
+f 142/178/161 144/191/161 146/180/161
+f 155/172/162 154/171/162 141/192/162
+f 152/193/163 158/194/163 165/195/163
+f 152/193/164 160/196/164 159/197/164
+f 152/193/165 161/198/165 160/196/165
+f 152/190/166 150/184/166 161/199/166
+f 150/184/167 151/183/167 162/200/167
+f 148/170/168 164/201/168 151/183/168
+f 157/202/169 163/203/169 156/173/169
+f 164/201/170 148/170/170 163/203/170
+f 163/203/171 148/170/171 156/173/171
+f 149/204/172 152/193/172 165/195/172
+f 153/205/173 166/206/173 167/207/173
+f 169/208/174 149/204/174 165/195/174
+usemtl Part__Feature002_006_001_002_001.001
+f 177/209/175 181/210/175 196/211/175
+f 181/212/176 190/213/176 197/214/176
+f 180/215/177 199/216/177 200/217/177
+f 188/218/178 180/215/178 200/217/178
+f 190/219/179 188/220/179 201/221/179
+f 190/213/180 201/222/180 197/214/180
+f 173/223/181 195/224/181 202/225/181
+f 180/226/182 173/227/182 198/228/182
+f 195/229/183 189/230/183 203/231/183
+f 215/232/184 220/233/184 221/234/184
+f 206/235/185 207/236/185 217/237/185
+f 208/238/186 226/239/186 214/240/186
+f 213/241/187 210/242/187 205/243/187
+f 216/244/188 182/245/188 218/246/188
+f 206/235/189 208/247/189 259/248/189
+f 191/249/190 172/250/190 204/251/190
+f 187/252/191 209/253/191 207/236/191
+f 212/254/192 213/241/192 216/244/192
+f 211/255/193 216/244/193 218/246/193
+f 217/256/194 191/249/194 204/251/194
+f 176/257/195 182/245/195 216/244/195
+f 220/233/196 210/258/196 213/241/196
+f 212/254/197 216/244/197 211/255/197
+f 208/238/198 217/256/198 204/251/198
+f 218/246/199 178/259/199 187/252/199
+f 218/246/200 187/252/200 207/236/200
+f 220/260/201 174/261/201 210/262/201
+f 221/234/202 213/241/202 212/254/202
+f 205/243/203 176/257/203 216/244/203
+f 259/248/204 208/238/204 214/240/204
+f 211/255/205 207/236/205 206/235/205
+f 204/251/206 219/263/206 226/239/206
+f 207/236/207 191/264/207 217/237/207
+f 207/236/208 209/253/208 191/264/208
+f 206/235/209 217/237/209 208/247/209
+f 218/246/210 207/236/210 211/255/210
+f 204/251/211 172/250/211 219/263/211
+f 218/246/212 182/245/212 178/259/212
+f 208/238/213 204/251/213 226/239/213
+f 213/241/214 205/243/214 216/244/214
+f 221/234/215 220/233/215 213/241/215
+f 222/265/216 224/266/216 236/267/216
+f 223/268/217 227/269/217 171/270/217
+f 228/271/218 222/265/218 186/272/218
+f 228/271/219 224/266/219 222/265/219
+f 228/271/220 233/273/220 224/266/220
+f 231/274/221 214/275/221 225/276/221
+f 229/277/222 227/269/222 223/268/222
+f 228/271/223 186/272/223 230/278/223
+f 214/240/224 226/239/224 225/279/224
+f 227/280/225 226/239/225 179/281/225
+f 232/282/226 228/271/226 230/278/226
+f 231/274/227 225/276/227 227/269/227
+f 171/270/228 227/269/228 179/283/228
+f 232/282/229 230/278/229 234/284/229
+f 227/269/230 225/276/230 226/285/230
+f 232/282/231 233/273/231 228/271/231
+f 229/277/232 231/274/232 227/269/232
+f 232/286/233 234/287/233 194/288/233
+f 232/282/234 215/289/234 233/273/234
+f 220/233/235 232/286/235 194/288/235
+f 231/274/236 229/277/236 235/290/236
+f 229/277/237 223/268/237 175/291/237
+f 220/292/238 215/289/238 232/282/238
+f 236/267/239 229/277/239 184/293/239
+f 226/239/240 219/263/240 192/294/240
+f 229/277/241 175/291/241 184/293/241
+f 236/267/242 235/290/242 229/277/242
+f 236/267/243 184/293/243 222/265/243
+f 236/267/244 224/266/244 235/290/244
+f 226/239/245 192/294/245 179/281/245
+f 212/295/246 211/296/246 248/297/246
+f 245/298/247 259/299/247 214/275/247
+f 221/300/248 238/301/248 215/289/248
+f 212/295/249 248/297/249 247/302/249
+f 244/303/250 259/299/250 245/298/250
+f 221/300/251 249/304/251 238/301/251
+f 243/305/252 259/299/252 244/303/252
+f 243/305/253 206/306/253 259/299/253
+f 212/295/254 247/302/254 246/307/254
+f 206/306/255 243/305/255 252/308/255
+f 221/300/256 246/307/256 249/304/256
+f 221/300/257 212/295/257 246/307/257
+f 211/296/258 252/308/258 251/309/258
+f 211/296/259 206/306/259 252/308/259
+f 211/296/260 251/309/260 250/310/260
+f 211/296/261 250/310/261 248/297/261
+f 256/311/262 245/312/262 214/313/262
+f 224/314/263 240/315/263 253/316/263
+f 239/317/264 215/289/264 238/301/264
+f 257/318/265 256/311/265 214/313/265
+f 257/318/266 214/313/266 231/319/266
+f 215/289/267 239/317/267 237/320/267
+f 224/314/268 241/321/268 240/315/268
+f 233/322/269 241/321/269 224/314/269
+f 258/323/270 257/318/270 231/319/270
+f 254/324/271 258/323/271 231/319/271
+f 215/325/272 237/326/272 242/327/272
+f 233/322/273 242/327/273 241/321/273
+f 233/322/274 215/325/274 242/327/274
+f 235/328/275 254/324/275 231/319/275
+f 235/328/276 255/329/276 254/324/276
+f 235/328/277 253/316/277 255/329/277
+f 224/314/278 253/316/278 235/328/278
+f 185/330/279 194/288/279 234/287/279
+f 230/331/280 185/330/280 260/332/280
+f 260/332/281 185/330/281 234/287/281
+f 186/333/282 185/330/282 230/331/282
+f 222/265/283 193/334/283 186/272/283
+f 171/270/284 175/291/284 223/268/284
+f 193/334/285 222/265/285 184/293/285
+f 187/252/286 191/335/286 209/253/286
+f 172/250/287 192/294/287 219/263/287
+f 174/261/288 183/336/288 210/262/288
+f 210/262/289 183/336/289 205/337/289
+f 205/243/290 183/338/290 176/257/290
+usemtl Part__Feature001_009_001_002_001.001
+f 329/339/291 322/340/291 275/341/291
+f 266/342/292 296/343/292 324/344/292
+f 261/345/293 321/346/293 292/347/293
+f 262/348/294 321/346/294 261/345/294
+f 329/339/295 273/349/295 272/350/295
+f 268/351/296 269/352/296 306/353/296
+f 275/341/297 322/340/297 276/354/297
+f 306/353/298 269/352/298 324/344/298
+f 322/340/299 321/346/299 264/355/299
+f 264/355/300 321/346/300 263/356/300
+f 323/357/301 277/358/301 271/359/301
+f 263/356/302 321/346/302 262/348/302
+f 325/360/303 277/358/303 323/357/303
+f 267/361/304 296/343/304 266/342/304
+f 323/357/305 270/362/305 306/353/305
+f 271/359/306 270/362/306 323/357/306
+f 329/339/307 274/363/307 273/349/307
+f 267/361/308 292/347/308 296/343/308
+f 269/352/309 265/364/309 324/344/309
+f 276/354/310 322/340/310 264/355/310
+f 270/362/311 268/351/311 306/353/311
+f 261/345/312 292/347/312 267/361/312
+f 325/360/313 272/350/313 277/358/313
+f 329/339/314 275/341/314 274/363/314
+f 329/339/315 272/350/315 325/360/315
+f 266/342/316 324/344/316 265/364/316
+f 312/365/317 287/366/317 311/367/317
+f 324/368/318 290/369/318 279/370/318
+f 295/371/319 293/372/319 292/347/319
+f 305/373/320 323/357/320 306/353/320
+f 332/374/321 330/375/321 331/376/321
+f 337/377/322 336/378/322 332/374/322
+f 289/379/323 341/380/323 350/381/323
+f 341/380/324 298/382/324 350/381/324
+f 304/383/325 283/384/325 301/385/325
+f 304/383/326 291/386/326 283/384/326
+f 288/387/327 289/379/327 361/388/327
+f 321/346/328 322/340/328 281/389/328
+f 324/344/329 297/390/329 298/382/329
+f 288/387/330 361/388/330 287/391/330
+f 287/392/331 361/393/331 362/394/331
+f 302/395/332 301/385/332 346/396/332
+f 282/397/333 321/346/333 281/389/333
+f 302/395/334 346/396/334 348/398/334
+f 282/397/335 291/386/335 321/346/335
+f 298/382/336 341/380/336 290/399/336
+f 324/344/337 296/343/337 297/390/337
+f 290/399/338 324/344/338 298/382/338
+f 311/400/339 287/391/339 362/401/339
+f 311/402/340 362/394/340 347/403/340
+f 300/404/341 302/395/341 348/398/341
+f 278/405/342 306/353/342 279/406/342
+f 300/404/343 348/398/343 367/407/343
+f 285/408/344 284/409/344 349/410/344
+f 279/406/345 306/353/345 324/344/345
+f 285/408/346 349/410/346 363/411/346
+f 286/412/347 285/408/347 363/411/347
+f 286/412/348 363/411/348 351/413/348
+f 303/414/349 300/404/349 367/407/349
+f 303/414/350 367/407/350 352/415/350
+f 340/416/351 286/412/351 351/413/351
+f 294/417/352 292/347/352 321/346/352
+f 283/384/353 340/416/353 351/413/353
+f 299/418/354 303/414/354 352/415/354
+f 299/418/355 352/415/355 353/419/355
+f 283/384/356 351/413/356 365/420/356
+f 299/418/357 353/419/357 350/381/357
+f 301/385/358 283/384/358 365/420/358
+f 301/385/359 365/420/359 346/396/359
+f 293/372/360 296/343/360 292/347/360
+f 361/393/361 289/421/361 350/381/361
+f 291/386/362 282/397/362 283/384/362
+f 298/382/363 299/418/363 350/381/363
+f 345/422/364 354/423/364 357/424/364
+f 345/422/365 309/425/365 354/423/365
+f 372/426/366 335/427/366 360/428/366
+f 372/426/367 334/429/367 335/427/367
+f 308/430/368 309/425/368 345/422/368
+f 334/429/369 372/426/369 374/431/369
+f 334/429/370 374/431/370 368/432/370
+f 368/432/371 336/378/371 334/429/371
+f 368/432/372 332/374/372 336/378/372
+f 358/433/373 332/374/373 368/432/373
+f 342/434/374 308/430/374 345/422/374
+f 343/435/375 330/375/375 355/436/375
+f 343/435/376 355/436/376 369/437/376
+f 325/360/377 323/357/377 326/438/377
+f 323/357/378 305/373/378 307/439/378
+f 319/440/379 330/375/379 317/441/379
+f 356/442/380 343/435/380 369/437/380
+f 356/442/381 314/443/381 343/435/381
+f 323/357/382 307/439/382 342/434/382
+f 329/339/383 325/360/383 327/444/383
+f 356/442/384 284/409/384 314/443/384
+f 329/339/385 319/440/385 318/445/385
+f 284/409/386 356/442/386 349/410/386
+f 345/422/387 357/424/387 373/446/387
+f 345/422/388 373/446/388 333/447/388
+f 322/340/389 329/339/389 318/445/389
+f 345/422/390 338/448/390 342/434/390
+f 320/449/391 322/340/391 318/445/391
+f 322/340/392 320/449/392 280/450/392
+f 364/451/393 311/400/393 347/452/393
+f 311/400/394 364/451/394 370/453/394
+f 342/434/395 338/448/395 339/454/395
+f 370/453/396 313/455/396 311/400/396
+f 342/434/397 339/454/397 323/357/397
+f 313/455/398 370/453/398 359/456/398
+f 310/457/399 313/455/399 359/456/399
+f 355/436/400 330/375/400 332/374/400
+f 333/447/401 373/446/401 360/428/401
+f 354/423/402 310/457/402 359/456/402
+f 360/428/403 344/458/403 333/447/403
+f 330/375/404 316/459/404 315/460/404
+f 330/375/405 343/435/405 316/459/405
+f 330/375/406 315/460/406 317/441/406
+f 354/423/407 309/425/407 310/457/407
+f 328/461/408 330/375/408 319/440/408
+f 360/428/409 335/427/409 344/458/409
+f 319/440/410 329/339/410 328/461/410
+f 355/436/411 332/374/411 358/433/411
+f 346/462/412 365/463/412 366/464/412
+usemtl Shell012_002_002_001.001
+f 381/465/413 380/466/413 379/467/413
+f 378/468/414 381/465/414 379/467/414
+f 384/469/415 383/470/415 382/471/415
+f 386/472/416 382/471/416 388/473/416
+f 387/474/417 380/475/417 386/472/417
+f 382/471/418 398/476/418 388/473/418
+f 386/472/419 388/473/419 387/474/419
+f 380/475/420 384/469/420 386/472/420
+f 385/477/421 384/469/421 381/478/421
+f 381/478/422 384/469/422 380/475/422
+f 384/469/423 382/471/423 386/472/423
+f 387/479/424 416/480/424 415/481/424
+f 387/479/425 388/482/425 416/480/425
+f 388/482/426 395/483/426 416/480/426
+f 392/484/427 394/485/427 393/486/427
+f 394/485/428 396/487/428 393/486/428
+f 388/482/429 398/488/429 395/483/429
+f 393/486/430 396/487/430 390/489/430
+f 398/488/431 397/490/431 395/483/431
+f 390/489/432 396/487/432 391/491/432
+f 396/487/433 399/492/433 391/491/433
+f 399/492/434 400/493/434 391/491/434
+f 391/491/435 400/493/435 401/494/435
+f 398/488/436 402/495/436 397/490/436
+f 400/493/437 376/496/437 401/494/437
+f 401/494/438 376/496/438 659/497/438
+f 659/497/439 376/496/439 377/498/439
+f 402/495/440 414/499/440 397/490/440
+f 414/499/441 403/500/441 397/490/441
+f 397/490/442 403/500/442 389/501/442
+f 403/500/443 404/502/443 389/501/443
+f 404/502/444 392/503/444 389/501/444
+f 404/502/445 405/504/445 392/503/445
+f 405/504/446 394/505/446 392/503/446
+f 408/506/447 411/507/447 412/508/447
+f 409/509/448 410/510/448 413/511/448
+f 412/508/449 411/507/449 406/512/449
+f 410/510/450 411/513/450 408/514/450
+f 413/511/451 410/510/451 408/514/451
+f 406/512/452 411/507/452 403/515/452
+f 403/516/453 411/517/453 404/518/453
+f 411/517/454 405/519/454 404/518/454
+f 402/520/455 407/521/455 414/522/455
+f 414/522/456 407/521/456 412/523/456
+f 412/523/457 407/521/457 408/524/457
+f 379/525/458 416/526/458 642/527/458
+f 415/528/459 416/526/459 379/525/459
+f 642/527/460 416/526/460 395/529/460
+f 522/530/461 633/531/461 432/532/461
+f 422/533/462 420/534/462 434/535/462
+f 434/535/463 430/536/463 426/537/463
+f 419/538/464 418/539/464 423/540/464
+f 419/541/465 424/542/465 433/543/465
+f 427/544/466 421/545/466 497/546/466
+f 428/547/467 424/542/467 419/541/467
+f 422/533/468 434/535/468 426/537/468
+f 417/548/469 530/549/469 420/534/469
+f 417/548/470 420/534/470 422/533/470
+f 429/550/471 421/545/471 427/544/471
+f 428/547/472 419/541/472 423/551/472
+f 507/552/473 429/550/473 427/544/473
+f 432/532/474 530/549/474 417/548/474
+f 428/547/475 423/551/475 430/536/475
+f 426/537/476 417/548/476 422/533/476
+f 428/547/477 425/553/477 424/542/477
+f 417/548/478 426/537/478 432/532/478
+f 432/532/479 431/554/479 530/549/479
+f 434/535/480 425/553/480 428/547/480
+f 633/531/481 431/554/481 432/532/481
+f 418/539/482 433/555/482 421/545/482
+f 418/539/483 421/545/483 429/550/483
+f 429/550/484 507/552/484 418/539/484
+f 434/535/485 428/547/485 430/536/485
+f 434/535/486 420/534/486 425/553/486
+f 419/538/487 433/555/487 418/539/487
+f 439/556/488 436/557/488 435/558/488
+f 441/559/489 631/560/489 440/561/489
+f 440/561/490 631/560/490 632/562/490
+f 440/561/491 504/563/491 441/559/491
+f 493/564/492 443/565/492 504/563/492
+f 444/566/493 442/567/493 493/564/493
+f 444/566/494 493/564/494 502/568/494
+f 502/569/495 445/570/495 444/571/495
+f 443/565/496 441/559/496 504/563/496
+f 442/567/497 443/565/497 493/564/497
+f 448/572/498 451/573/498 455/574/498
+f 448/572/499 455/574/499 449/575/499
+f 450/576/500 437/577/500 436/578/500
+f 436/578/501 449/575/501 450/576/501
+f 454/579/502 452/580/502 453/581/502
+f 447/582/503 451/573/503 448/572/503
+f 446/583/504 449/575/504 436/578/504
+f 454/579/505 455/574/505 452/580/505
+f 446/583/506 448/572/506 449/575/506
+f 450/576/507 454/579/507 693/584/507
+f 455/585/508 451/586/508 452/587/508
+f 450/576/509 693/584/509 437/577/509
+f 449/575/510 455/574/510 454/579/510
+f 446/583/511 436/578/511 439/588/511
+f 450/576/512 449/575/512 454/579/512
+f 457/589/513 459/590/513 458/591/513
+f 487/592/514 463/593/514 469/594/514
+f 474/595/515 478/596/515 461/597/515
+f 480/598/516 467/599/516 481/600/516
+f 458/601/517 477/602/517 464/603/517
+f 482/604/518 467/599/518 480/598/518
+f 470/605/519 487/606/519 479/607/519
+f 465/608/520 468/609/520 478/596/520
+f 469/594/521 481/600/521 472/610/521
+f 467/599/522 482/604/522 473/611/522
+f 475/612/523 469/594/523 476/613/523
+f 477/602/524 466/614/524 464/603/524
+f 470/605/525 479/607/525 464/615/525
+f 689/616/526 474/595/526 569/617/526
+f 466/614/527 470/618/527 464/603/527
+f 463/593/528 481/600/528 469/594/528
+f 474/595/529 465/608/529 478/596/529
+f 480/619/530 481/620/530 466/621/530
+f 465/608/531 462/622/531 480/619/531
+f 470/605/532 463/623/532 487/606/532
+f 482/604/533 480/598/533 462/624/533
+f 481/600/534 463/593/534 470/625/534
+f 469/626/535 483/627/535 487/606/535
+f 560/628/536 474/595/536 484/629/536
+f 469/626/537 471/630/537 483/627/537
+f 469/594/538 485/631/538 471/632/538
+f 467/599/539 472/610/539 481/600/539
+f 486/633/540 467/599/540 473/611/540
+f 486/633/541 472/610/541 467/599/541
+f 472/610/542 476/613/542 469/594/542
+f 690/634/543 472/610/543 486/633/543
+f 485/631/544 469/594/544 475/612/544
+f 631/560/545 476/613/545 690/634/545
+f 477/602/546 459/635/546 461/636/546
+f 478/596/547 466/621/547 477/637/547
+f 474/595/548 461/597/548 460/638/548
+f 478/596/549 477/637/549 461/597/549
+f 466/621/550 478/596/550 468/609/550
+f 480/619/551 466/621/551 468/609/551
+f 690/634/552 476/613/552 472/610/552
+f 470/618/553 466/614/553 481/639/553
+f 465/608/554 480/619/554 468/609/554
+f 484/629/555 474/595/555 460/638/555
+f 689/616/556 465/608/556 474/595/556
+f 477/602/557 458/601/557 459/635/557
+f 462/622/558 465/608/558 689/616/558
+f 459/640/559 457/641/559 456/642/559
+f 451/586/560 490/643/560 452/587/560
+f 489/644/561 476/613/561 441/559/561
+f 475/612/562 476/613/562 489/644/562
+f 488/645/563 475/612/563 490/643/563
+f 451/586/564 488/645/564 490/643/564
+f 490/643/565 489/644/565 491/646/565
+f 492/647/566 471/630/566 485/648/566
+f 490/643/567 475/612/567 489/644/567
+f 492/647/568 485/648/568 488/649/568
+f 491/646/569 453/650/569 452/587/569
+f 492/647/570 488/649/570 451/573/570
+f 490/643/571 491/646/571 452/587/571
+f 488/645/572 485/631/572 475/612/572
+f 447/582/573 492/647/573 451/573/573
+f 497/651/574 500/652/574 495/653/574
+f 495/653/575 445/570/575 501/654/575
+f 495/653/576 500/652/576 445/570/576
+f 499/655/577 501/654/577 498/656/577
+f 494/657/578 502/568/578 493/564/578
+f 503/658/579 500/652/579 497/651/579
+f 505/659/580 504/563/580 496/660/580
+f 505/659/581 493/564/581 504/563/581
+f 498/661/582 502/568/582 494/657/582
+f 495/653/583 501/654/583 499/655/583
+f 498/661/584 505/659/584 506/662/584
+f 498/656/585 445/570/585 502/569/585
+f 505/659/586 494/657/586 493/564/586
+f 501/654/587 445/570/587 498/656/587
+f 498/661/588 494/657/588 505/659/588
+f 438/663/589 503/664/589 508/665/589
+f 509/666/590 507/667/590 528/668/590
+f 430/669/591 526/670/591 514/671/591
+f 516/672/592 518/673/592 517/674/592
+f 432/675/593 426/676/593 515/677/593
+f 519/678/594 512/679/594 513/680/594
+f 521/681/595 507/667/595 509/666/595
+f 519/678/596 513/680/596 525/682/596
+f 523/683/597 516/672/597 517/674/597
+f 521/681/598 418/684/598 507/667/598
+f 432/675/599 515/677/599 524/685/599
+f 522/686/600 647/687/600 520/688/600
+f 526/670/601 418/684/601 521/681/601
+f 426/676/602 430/669/602 514/671/602
+f 526/670/603 423/689/603 418/684/603
+f 432/675/604 524/685/604 647/687/604
+f 527/690/605 519/678/605 525/682/605
+f 432/675/606 647/687/606 522/686/606
+f 516/672/607 528/668/607 518/673/607
+f 426/676/608 514/671/608 515/677/608
+f 512/679/609 523/683/609 517/674/609
+f 510/691/610 527/690/610 525/682/610
+f 509/666/611 528/668/611 516/672/611
+f 512/679/612 517/674/612 513/680/612
+f 430/669/613 423/689/613 526/670/613
+f 511/692/614 527/690/614 510/691/614
+f 489/644/615 442/567/615 491/646/615
+f 442/567/616 489/644/616 443/565/616
+f 453/650/617 491/646/617 444/566/617
+f 489/644/618 441/559/618 443/565/618
+f 444/566/619 491/646/619 442/567/619
+f 530/549/620 533/693/620 420/534/620
+f 433/555/621 535/694/621 539/695/621
+f 537/696/622 531/697/622 534/698/622
+f 425/553/623 536/699/623 424/542/623
+f 433/555/624 534/700/624 535/694/624
+f 424/701/625 537/702/625 433/555/625
+f 424/542/626 536/699/626 531/697/626
+f 530/549/627 538/703/627 533/693/627
+f 425/553/628 532/704/628 536/699/628
+f 530/549/629 431/554/629 538/703/629
+f 421/545/630 539/695/630 497/546/630
+f 433/555/631 537/702/631 534/700/631
+f 420/534/632 532/704/632 425/553/632
+f 539/695/633 503/705/633 497/546/633
+f 533/693/634 532/704/634 420/534/634
+f 537/696/635 424/542/635 531/697/635
+f 421/545/636 433/555/636 539/695/636
+f 541/706/637 536/699/637 532/704/637
+f 542/707/638 536/699/638 541/706/638
+f 542/707/639 531/697/639 536/699/639
+f 544/708/640 531/697/640 542/707/640
+f 545/709/641 531/697/641 544/708/641
+f 545/709/642 534/698/642 531/697/642
+f 540/710/643 535/694/643 534/700/643
+f 540/710/644 539/695/644 535/694/644
+f 543/711/645 539/695/645 540/710/645
+f 539/695/646 543/711/646 508/712/646
+f 503/705/647 539/695/647 508/712/647
+f 540/710/648 534/700/648 545/713/648
+f 438/714/649 508/712/649 543/711/649
+f 707/715/650 540/710/650 664/716/650
+f 707/715/651 543/711/651 540/710/651
+f 529/717/652 546/718/652 511/719/652
+f 548/720/653 546/718/653 529/717/653
+f 547/721/654 548/722/654 550/723/654
+f 550/723/655 548/722/655 529/724/655
+f 551/725/656 547/721/656 549/726/656
+f 552/727/657 547/721/657 551/725/657
+f 550/723/658 549/726/658 547/721/658
+f 517/728/659 499/729/659 506/662/659
+f 553/730/660 505/659/660 496/660/660
+f 553/730/661 713/731/661 513/732/661
+f 506/662/662 505/659/662 553/730/662
+f 499/729/663 517/728/663 518/733/663
+f 553/730/664 513/732/664 517/728/664
+f 553/730/665 496/660/665 713/731/665
+f 499/729/666 498/661/666 506/662/666
+f 506/662/667 553/730/667 517/728/667
+f 435/734/668 555/735/668 554/736/668
+f 645/737/669 646/738/669 551/739/669
+f 549/740/670 645/737/670 551/739/670
+f 558/741/671 551/739/671 646/738/671
+f 556/742/672 648/743/672 559/744/672
+f 557/745/673 567/746/673 566/747/673
+f 558/741/674 646/738/674 649/748/674
+f 560/749/675 557/745/675 566/747/675
+f 556/742/676 559/744/676 626/750/676
+f 560/749/677 566/747/677 565/751/677
+f 561/752/678 556/753/678 626/754/678
+f 560/628/679 565/755/679 569/617/679
+f 558/756/680 649/748/680 562/757/680
+f 563/758/681 558/756/681 562/757/681
+f 561/752/682 626/754/682 570/759/682
+f 557/745/683 561/752/683 570/759/683
+f 563/758/684 562/757/684 648/743/684
+f 557/745/685 570/759/685 567/746/685
+f 556/742/686 563/758/686 648/743/686
+f 565/751/687 566/747/687 568/760/687
+f 569/617/688 565/755/688 564/761/688
+f 566/747/689 567/746/689 568/760/689
+f 564/761/690 565/755/690 568/762/690
+f 577/763/691 574/764/691 573/765/691
+f 574/764/692 576/766/692 575/767/692
+f 575/767/693 595/768/693 573/765/693
+f 623/769/694 576/766/694 577/763/694
+f 575/767/695 576/766/695 595/768/695
+f 577/763/696 576/766/696 574/764/696
+f 578/770/697 581/771/697 579/772/697
+f 623/769/698 580/773/698 576/766/698
+f 582/774/699 578/770/699 579/772/699
+f 610/775/700 580/773/700 623/769/700
+f 581/771/701 578/770/701 583/776/701
+f 610/777/702 627/778/702 580/779/702
+f 582/774/703 579/772/703 627/778/703
+f 582/774/704 583/776/704 578/770/704
+f 580/780/705 627/778/705 579/772/705
+f 584/781/706 579/772/706 581/771/706
+f 594/782/707 586/783/707 593/784/707
+f 586/785/708 587/786/708 589/787/708
+f 586/785/709 589/787/709 585/788/709
+f 592/789/710 588/790/710 594/782/710
+f 591/791/711 593/792/711 590/793/711
+f 594/782/712 588/790/712 587/794/712
+f 594/782/713 593/784/713 591/795/713
+f 590/793/714 584/781/714 581/771/714
+f 588/796/715 589/787/715 587/786/715
+f 593/792/716 585/797/716 590/793/716
+f 593/798/717 586/785/717 585/788/717
+f 590/793/718 585/797/718 584/781/718
+f 587/794/719 586/783/719 594/782/719
+f 597/799/720 585/788/720 599/800/720
+f 579/801/721 601/802/721 604/803/721
+f 584/804/722 600/805/722 608/806/722
+f 603/807/723 585/788/723 597/799/723
+f 584/804/724 603/807/724 600/805/724
+f 606/808/725 605/809/725 598/810/725
+f 596/811/726 606/808/726 598/810/726
+f 584/804/727 585/788/727 603/807/727
+f 602/812/728 607/813/728 599/800/728
+f 596/811/729 604/803/729 606/808/729
+f 601/802/730 579/801/730 608/806/730
+f 579/801/731 604/803/731 596/811/731
+f 580/773/732 596/811/732 595/768/732
+f 579/801/733 584/804/733 608/806/733
+f 598/810/734 602/812/734 599/800/734
+f 576/766/735 580/773/735 595/768/735
+f 605/809/736 602/812/736 598/810/736
+f 607/813/737 597/799/737 599/800/737
+f 580/773/738 579/801/738 596/811/738
+f 585/788/739 589/787/739 599/800/739
+f 609/814/740 627/815/740 610/775/740
+f 651/816/741 645/817/741 612/818/741
+f 628/819/742 610/775/742 623/820/742
+f 651/816/743 635/821/743 634/822/743
+f 613/823/744 609/814/744 610/775/744
+f 650/824/745 651/816/745 634/822/745
+f 613/823/746 610/775/746 628/819/746
+f 571/825/747 572/826/747 650/824/747
+f 571/825/748 650/824/748 622/827/748
+f 614/828/749 611/829/749 616/830/749
+f 620/831/750 564/832/750 591/833/750
+f 594/834/751 570/835/751 592/836/751
+f 624/837/752 615/838/752 617/839/752
+f 594/834/753 567/840/753 570/835/753
+f 618/841/754 572/826/754 571/825/754
+f 615/838/755 626/842/755 617/839/755
+f 651/816/756 614/828/756 616/830/756
+f 624/837/757 617/839/757 619/843/757
+f 625/844/758 630/845/758 583/846/758
+f 625/844/759 583/846/759 621/847/759
+f 622/827/760 650/824/760 634/822/760
+f 618/841/761 623/820/761 572/826/761
+f 651/816/762 612/818/762 635/821/762
+f 564/832/763 568/848/763 591/833/763
+f 609/814/764 625/844/764 621/847/764
+f 609/814/765 621/847/765 627/815/765
+f 628/819/766 623/820/766 618/841/766
+f 620/831/767 591/833/767 583/846/767
+f 568/848/768 567/840/768 594/834/768
+f 630/845/769 620/831/769 583/846/769
+f 592/836/770 626/842/770 615/838/770
+f 651/816/771 616/830/771 645/817/771
+f 624/837/772 619/843/772 611/829/772
+f 592/836/773 570/835/773 626/842/773
+f 614/828/774 624/837/774 611/829/774
+f 591/833/775 568/848/775 594/834/775
+f 591/791/776 581/771/776 583/776/776
+f 581/771/777 591/791/777 590/793/777
+f 577/763/778 573/765/778 595/768/778
+f 650/824/779 577/763/779 595/768/779
+f 650/824/780 572/826/780 577/763/780
+f 582/774/781 621/849/781 583/776/781
+f 631/560/782 441/559/782 476/613/782
+f 632/562/783 631/560/783 690/634/783
+f 520/850/784 381/851/784 378/852/784
+f 522/853/785 520/850/785 378/852/785
+f 522/853/786 378/852/786 633/854/786
+f 636/855/787 637/856/787 634/857/787
+f 635/858/788 636/855/788 634/857/788
+f 612/859/789 638/860/789 635/858/789
+f 635/858/790 638/860/790 636/855/790
+f 641/861/791 638/860/791 640/862/791
+f 641/861/792 636/855/792 638/860/792
+f 640/862/793 638/860/793 639/863/793
+f 642/527/794 397/864/794 643/865/794
+f 642/527/795 395/529/795 397/864/795
+f 379/525/796 642/527/796 378/866/796
+f 378/866/797 642/527/797 431/554/797
+f 571/867/798 632/562/798 618/868/798
+f 549/740/799 550/869/799 644/870/799
+f 550/869/800 639/863/800 638/860/800
+f 612/859/801 644/870/801 638/860/801
+f 616/871/802 646/738/802 645/737/802
+f 645/737/803 549/740/803 644/870/803
+f 644/870/804 550/869/804 638/860/804
+f 645/737/805 644/870/805 612/859/805
+f 438/714/806 543/711/806 707/715/806
+f 414/522/807 412/523/807 403/516/807
+f 403/516/808 412/523/808 406/872/808
+f 619/873/809 648/743/809 562/757/809
+f 559/744/810 648/743/810 617/874/810
+f 649/748/811 646/738/811 616/871/811
+f 559/744/812 617/874/812 626/750/812
+f 649/748/813 616/871/813 611/875/813
+f 611/875/814 562/757/814 649/748/814
+f 562/757/815 611/875/815 619/873/815
+f 648/743/816 619/873/816 617/874/816
+f 577/876/817 572/877/817 623/878/817
+f 596/811/818 651/816/818 595/768/818
+f 650/824/819 595/768/819 651/816/819
+f 573/879/820 574/880/820 575/881/820
+f 520/882/821 647/883/821 385/884/821
+f 521/885/822 509/886/822 652/887/822
+f 652/888/823 653/889/823 521/890/823
+f 653/889/824 515/891/824 514/892/824
+f 653/889/825 524/893/825 515/891/825
+f 653/889/826 647/894/826 524/893/826
+f 526/895/827 653/889/827 514/892/827
+f 521/890/828 653/889/828 526/895/828
+f 627/778/829 621/849/829 629/896/829
+f 582/774/830 627/778/830 629/896/830
+f 661/897/831 654/898/831 596/899/831
+f 596/899/832 654/898/832 651/900/832
+f 681/901/833 542/707/833 541/706/833
+f 542/707/834 681/901/834 686/902/834
+f 680/903/835 541/706/835 655/904/835
+f 682/905/836 703/906/836 702/907/836
+f 655/904/837 703/906/837 682/905/837
+f 686/902/838 544/708/838 542/707/838
+f 657/908/839 459/909/839 656/910/839
+f 656/910/840 459/909/840 456/911/840
+f 415/912/841 380/466/841 387/913/841
+f 415/912/842 379/467/842 380/466/842
+f 658/914/843 398/476/843 382/471/843
+f 382/471/844 409/915/844 413/916/844
+f 382/471/845 413/916/845 658/914/845
+f 409/917/846 385/884/846 647/883/846
+f 382/471/847 383/470/847 409/915/847
+f 383/918/848 385/884/848 409/917/848
+f 658/919/849 413/920/849 408/921/849
+f 407/922/850 658/919/850 408/921/850
+f 660/923/851 624/924/851 661/897/851
+f 598/810/852 661/925/852 596/811/852
+f 624/924/853 614/926/853 661/897/853
+f 599/800/854 660/927/854 598/810/854
+f 661/897/855 614/926/855 654/898/855
+f 660/923/856 661/897/856 598/928/856
+f 651/900/857 654/898/857 614/926/857
+f 624/924/858 660/923/858 662/929/858
+f 589/787/859 663/930/859 662/931/859
+f 663/930/860 615/838/860 662/931/860
+f 589/787/861 662/931/861 599/800/861
+f 588/790/862 592/789/862 663/932/862
+f 615/933/863 624/924/863 662/929/863
+f 662/931/864 660/927/864 599/800/864
+f 588/796/865 663/930/865 589/787/865
+f 615/934/866 663/932/866 592/789/866
+f 683/935/867 679/936/867 664/937/867
+f 667/938/868 705/939/868 666/940/868
+f 679/941/869 666/940/869 664/716/869
+f 667/938/870 696/942/870 705/939/870
+f 668/943/871 696/942/871 667/938/871
+f 665/944/872 664/716/872 666/940/872
+f 666/940/873 705/939/873 665/944/873
+f 673/945/874 672/946/874 671/947/874
+f 670/948/875 677/949/875 679/936/875
+f 678/950/876 686/902/876 681/901/876
+f 675/951/877 673/945/877 671/947/877
+f 672/946/878 676/952/878 678/950/878
+f 670/948/879 685/953/879 686/902/879
+f 670/948/880 679/936/880 685/953/880
+f 720/954/881 682/905/881 674/955/881
+f 671/947/882 680/903/882 682/905/882
+f 677/956/883 668/943/883 667/938/883
+f 685/953/884 679/936/884 683/935/884
+f 676/957/885 669/958/885 677/959/885
+f 684/960/886 672/946/886 673/945/886
+f 672/946/887 678/950/887 671/947/887
+f 680/903/888 678/950/888 681/901/888
+f 676/957/889 688/961/889 669/958/889
+f 678/950/890 670/948/890 686/902/890
+f 687/962/891 684/960/891 673/945/891
+f 677/949/892 666/963/892 679/936/892
+f 675/951/893 687/962/893 673/945/893
+f 677/959/894 669/958/894 668/964/894
+f 677/949/895 667/965/895 666/963/895
+f 672/966/896 688/961/896 676/957/896
+f 675/951/897 671/947/897 682/905/897
+f 676/952/898 670/948/898 678/950/898
+f 675/951/899 682/905/899 720/954/899
+f 676/952/900 677/949/900 670/948/900
+f 671/947/901 678/950/901 680/903/901
+f 625/967/902 691/968/902 630/969/902
+f 564/761/903 620/970/903 569/617/903
+f 609/971/904 473/972/904 625/967/904
+f 609/971/905 613/973/905 486/974/905
+f 620/970/906 689/616/906 569/617/906
+f 689/616/907 630/969/907 462/622/907
+f 486/633/908 613/975/908 690/634/908
+f 628/976/909 690/977/909 613/978/909
+f 690/634/910 618/868/910 632/562/910
+f 620/970/911 630/969/911 689/616/911
+f 628/976/912 618/979/912 690/977/912
+f 462/622/913 691/968/913 482/980/913
+f 462/622/914 630/969/914 691/968/914
+f 482/604/915 691/981/915 473/611/915
+f 473/611/916 609/982/916 486/633/916
+f 625/967/917 473/972/917 691/968/917
+f 474/595/918 560/628/918 569/617/918
+f 520/983/919 385/984/919 381/985/919
+f 484/986/920 377/987/920 376/988/920
+f 484/986/921 460/989/921 377/987/921
+f 402/990/922 658/919/922 407/922/922
+f 402/990/923 398/991/923 658/919/923
+f 633/854/924 378/852/924 431/992/924
+f 431/554/925 643/865/925 538/703/925
+f 642/527/926 643/865/926 431/554/926
+f 500/652/927 693/584/927 445/570/927
+f 445/570/928 692/993/928 444/571/928
+f 444/571/929 692/993/929 453/581/929
+f 500/652/930 438/994/930 693/584/930
+f 503/658/931 438/994/931 500/652/931
+f 445/570/932 693/584/932 692/993/932
+f 687/995/933 695/996/933 694/997/933
+f 696/998/934 668/999/934 697/1000/934
+f 672/1001/935 684/1002/935 688/1003/935
+f 687/1004/936 694/1005/936 684/1002/936
+f 643/865/937 397/864/937 702/907/937
+f 702/1006/938 397/490/938 674/1007/938
+f 397/490/939 389/501/939 674/1007/939
+f 643/865/940 702/907/940 538/703/940
+f 383/470/941 384/469/941 385/477/941
+f 538/703/942 703/906/942 655/904/942
+f 532/704/943 655/904/943 541/706/943
+f 533/693/944 655/904/944 532/704/944
+f 538/703/945 702/907/945 703/906/945
+f 538/703/946 655/904/946 533/693/946
+f 653/1008/947 512/1009/947 519/1010/947
+f 653/1008/948 511/1011/948 546/1012/948
+f 653/1008/949 527/1013/949 511/1011/949
+f 653/1008/950 523/1014/950 512/1009/950
+f 509/1015/951 516/1016/951 653/1008/951
+f 653/1008/952 519/1010/952 527/1013/952
+f 653/1008/953 516/1016/953 523/1014/953
+f 693/584/954 438/994/954 437/577/954
+f 692/993/955 454/579/955 453/581/955
+f 693/584/956 454/579/956 692/993/956
+f 552/1017/957 400/1018/957 399/1019/957
+f 551/1020/958 400/1018/958 552/1017/958
+f 550/1021/959 529/1022/959 639/1023/959
+f 497/651/960 495/653/960 528/1024/960
+f 518/1025/961 704/1026/961 499/655/961
+f 427/1027/962 497/651/962 528/1024/962
+f 704/1026/963 495/653/963 499/655/963
+f 507/552/964 427/1027/964 528/1024/964
+f 704/1026/965 518/1025/965 528/1024/965
+f 528/1024/966 495/653/966 704/1026/966
+f 664/716/967 540/710/967 545/713/967
+f 683/1028/968 664/716/968 545/713/968
+f 696/942/969 555/1029/969 705/939/969
+f 555/1029/970 436/1030/970 706/1031/970
+f 706/1031/971 436/1030/971 437/1032/971
+f 665/944/972 707/715/972 664/716/972
+f 705/939/973 555/1029/973 706/1031/973
+f 555/1029/974 435/1033/974 436/1030/974
+f 707/715/975 437/1032/975 438/714/975
+f 665/944/976 706/1031/976 707/715/976
+f 706/1031/977 437/1032/977 707/715/977
+f 705/939/978 706/1031/978 665/944/978
+f 683/935/979 544/708/979 685/953/979
+f 683/935/980 545/709/980 544/708/980
+f 681/901/981 541/706/981 680/903/981
+f 682/905/982 702/907/982 674/955/982
+f 685/953/983 544/708/983 686/902/983
+f 680/903/984 655/904/984 682/905/984
+f 548/1034/985 653/1035/985 546/1036/985
+f 548/1034/985 708/1037/985 653/1035/985
+f 547/1038/985 708/1037/985 548/1034/985
+f 547/1038/985 410/1039/985 708/1037/985
+f 547/1038/985 411/1040/985 410/1039/985
+f 552/1041/985 411/1040/985 547/1038/985
+f 552/1041/985 405/1042/985 411/1040/985
+f 552/1041/985 399/1043/985 405/1042/985
+f 399/1043/985 394/1044/985 405/1042/985
+f 396/1045/985 394/1044/985 399/1043/985
+f 709/1046/986 446/1047/986 439/1048/986
+f 458/1049/987 464/1050/987 457/1051/987
+f 479/1052/988 487/1053/988 483/1054/988
+f 560/1055/985 551/739/985 558/741/985
+f 560/1055/985 558/741/985 557/1056/985
+f 484/1057/989 376/1058/989 560/1055/989
+f 400/1059/990 560/1055/990 376/1058/990
+f 557/1056/985 563/1060/985 556/1061/985
+f 557/1056/985 556/1061/985 561/1062/985
+f 557/1056/985 558/741/985 563/1060/985
+f 400/1059/985 551/739/985 560/1055/985
+f 622/1063/991 440/561/991 571/867/991
+f 634/1064/992 637/1065/992 622/1063/992
+f 637/1065/993 440/561/993 622/1063/993
+f 440/561/994 632/562/994 571/867/994
+f 510/1066/995 711/1067/995 714/1068/995
+f 641/1069/996 640/1070/996 710/1071/996
+f 636/1072/997 710/1071/997 712/1073/997
+f 529/1074/998 714/1075/998 639/863/998
+f 710/1071/999 713/731/999 496/660/999
+f 525/1076/1000 713/731/1000 710/1071/1000
+f 639/863/1001 714/1075/1001 640/862/1001
+f 636/1072/1002 712/1073/1002 637/1065/1002
+f 525/1076/1003 513/732/1003 713/731/1003
+f 711/1077/1004 710/1071/1004 640/1070/1004
+f 637/1065/1005 712/1073/1005 440/561/1005
+f 529/1078/1006 511/1079/1006 714/1068/1006
+f 510/1066/1007 525/1080/1007 711/1067/1007
+f 712/1073/1008 504/563/1008 440/561/1008
+f 511/1079/1009 510/1066/1009 714/1068/1009
+f 714/1081/1010 711/1077/1010 640/1070/1010
+f 712/1073/1011 710/1071/1011 504/563/1011
+f 641/1069/1012 710/1071/1012 636/1072/1012
+f 710/1071/1013 496/660/1013 504/563/1013
+f 711/1077/1014 525/1076/1014 710/1071/1014
+f 708/1082/1015 410/510/1015 409/509/1015
+f 653/1083/1016 708/1082/1016 647/1084/1016
+f 647/1084/1017 708/1082/1017 409/509/1017
+f 657/908/1018 719/1085/1018 461/1086/1018
+f 721/1087/1019 401/1088/1019 715/1089/1019
+f 657/908/1020 716/1090/1020 719/1085/1020
+f 674/955/1021 392/1091/1021 720/954/1021
+f 717/1092/1022 722/1093/1022 723/1094/1022
+f 674/1007/1023 389/501/1023 392/503/1023
+f 717/1092/1024 723/1094/1024 390/1095/1024
+f 390/1095/1025 723/1094/1025 393/1096/1025
+f 459/909/1026 657/908/1026 461/1086/1026
+f 716/1090/1027 657/908/1027 724/1097/1027
+f 656/910/1028 724/1097/1028 657/908/1028
+f 656/910/1029 695/1098/1029 724/1097/1029
+f 695/1098/1030 687/1099/1030 724/1097/1030
+f 718/1100/1031 722/1093/1031 716/1101/1031
+f 716/1101/1032 724/1102/1032 718/1100/1032
+f 377/987/1033 460/989/1033 659/1103/1033
+f 461/1104/1034 719/1105/1034 460/989/1034
+f 722/1093/1035 718/1100/1035 687/962/1035
+f 721/1106/1036 719/1085/1036 716/1090/1036
+f 721/1087/1037 716/1101/1037 717/1092/1037
+f 716/1101/1038 722/1093/1038 717/1092/1038
+f 401/1088/1039 721/1087/1039 391/1107/1039
+f 659/1108/1040 715/1089/1040 401/1088/1040
+f 675/951/1041 720/954/1041 722/1093/1041
+f 722/1093/1042 720/954/1042 723/1094/1042
+f 721/1087/1043 717/1092/1043 391/1107/1043
+f 717/1092/1044 390/1095/1044 391/1107/1044
+f 718/1109/1045 724/1097/1045 687/1099/1045
+f 719/1105/1046 715/1110/1046 460/989/1046
+f 393/1096/1047 723/1094/1047 720/954/1047
+f 675/1111/1048 722/1112/1048 687/1113/1048
+f 720/954/1049 392/1091/1049 393/1096/1049
+f 719/1114/1050 721/1087/1050 715/1089/1050
+f 659/1103/1051 460/989/1051 715/1110/1051
+usemtl Shell006_003_002_001.001
+f 725/1115/985 726/1116/985 727/1117/985
+f 727/1117/985 726/1116/985 728/1118/985
+f 728/1118/985 726/1116/985 731/1119/985
+f 729/1120/1052 732/1121/1052 730/1122/1052
+f 731/1119/985 726/1116/985 740/1123/985
+f 733/1124/985 726/1116/985 734/1125/985
+f 735/1126/985 726/1116/985 736/1127/985
+f 736/1127/985 726/1116/985 733/1124/985
+f 735/1126/985 738/1128/985 726/1116/985
+f 726/1116/1053 739/1129/1053 737/1130/1053
+f 738/1128/985 739/1129/985 726/1116/985
+f 740/1123/1054 741/1131/1054 732/1121/1054
+f 741/1131/1055 742/1132/1055 732/1121/1055
+f 732/1121/1056 742/1132/1056 730/1122/1056
+f 740/1123/985 726/1116/985 741/1131/985
+f 734/1125/985 726/1116/985 725/1115/985
+f 747/1133/1057 744/1134/1057 743/1135/1057
+f 743/1135/1058 732/1121/1058 729/1120/1058
+f 743/1135/1059 745/1136/1059 748/1137/1059
+f 746/1138/1060 747/1133/1060 748/1137/1060
+f 745/1136/1061 743/1135/1061 729/1120/1061
+f 747/1133/1062 743/1135/1062 748/1137/1062
+f 744/1134/1063 732/1121/1063 743/1135/1063
+f 744/1134/1064 747/1133/1064 797/1139/1064
+f 740/1123/1065 744/1134/1065 797/1139/1065
+f 732/1121/1066 744/1134/1066 740/1123/1066
+f 796/1140/1067 797/1139/1067 747/1133/1067
+f 750/1141/1068 749/1142/1068 734/1125/1068
+f 752/1143/1069 751/1144/1069 737/1130/1069
+f 753/1145/1070 750/1141/1070 734/1125/1070
+f 752/1143/1071 737/1130/1071 739/1129/1071
+f 753/1145/1072 734/1125/1072 725/1115/1072
+f 754/1146/1073 753/1145/1073 725/1115/1073
+f 752/1143/1074 739/1129/1074 738/1128/1074
+f 754/1146/1075 725/1115/1075 727/1117/1075
+f 755/1147/1076 752/1143/1076 738/1128/1076
+f 756/1148/1077 754/1146/1077 727/1117/1077
+f 755/1147/1078 738/1128/1078 735/1126/1078
+f 756/1148/1079 727/1117/1079 728/1118/1079
+f 757/1149/1080 755/1147/1080 735/1126/1080
+f 756/1148/1081 728/1118/1081 731/1119/1081
+f 758/1150/1082 756/1148/1082 731/1119/1082
+f 759/1151/1083 757/1149/1083 735/1126/1083
+f 759/1151/1084 735/1126/1084 736/1127/1084
+f 758/1150/1085 731/1119/1085 740/1123/1085
+f 760/1152/1086 759/1151/1086 736/1127/1086
+f 760/1152/1087 736/1127/1087 733/1124/1087
+f 761/1153/1088 760/1152/1088 733/1124/1088
+f 749/1142/1089 761/1153/1089 733/1124/1089
+f 750/1141/1090 761/1153/1090 749/1142/1090
+f 729/1120/1091 762/1154/1091 763/1155/1091
+f 746/1138/1092 748/1137/1092 763/1155/1092
+f 746/1138/1093 763/1155/1093 764/1156/1093
+f 745/1136/1094 729/1120/1094 763/1155/1094
+f 748/1137/1095 745/1136/1095 763/1155/1095
+f 768/1157/1096 765/1158/1096 769/1159/1096
+f 768/1157/1096 779/1160/1096 793/1161/1096
+f 768/1157/1096 793/1161/1096 765/1158/1096
+f 768/1157/1096 770/1162/1096 779/1160/1096
+f 771/1163/1096 767/1164/1096 766/1165/1096
+f 773/1166/1096 768/1157/1096 769/1159/1096
+f 774/1167/1096 773/1166/1096 769/1159/1096
+f 774/1167/1096 769/1159/1096 772/1168/1096
+f 779/1160/1096 767/1164/1096 771/1163/1096
+f 775/1169/1096 774/1167/1096 772/1168/1096
+f 778/1170/1096 774/1167/1096 775/1169/1096
+f 778/1170/1096 775/1169/1096 777/1171/1096
+f 763/1155/1097 779/1160/1097 764/1156/1097
+f 776/1172/1096 767/1164/1096 779/1160/1096
+f 782/1173/1096 778/1170/1096 777/1171/1096
+f 782/1173/1096 780/1174/1096 778/1170/1096
+f 783/1175/1096 777/1171/1096 781/1176/1096
+f 787/1177/1096 785/1178/1096 782/1173/1096
+f 787/1177/1096 782/1173/1096 777/1171/1096
+f 788/1179/1096 783/1175/1096 786/1180/1096
+f 789/1181/1096 777/1171/1096 783/1175/1096
+f 789/1181/1096 783/1175/1096 788/1179/1096
+f 789/1181/1096 787/1177/1096 777/1171/1096
+f 791/1182/1096 763/1155/1096 762/1154/1096
+f 793/1161/1098 763/1155/1098 791/1182/1098
+f 793/1161/1099 779/1160/1099 763/1155/1099
+f 770/1162/1096 776/1172/1096 779/1160/1096
+f 770/1162/1096 784/1183/1096 776/1172/1096
+f 770/1162/1096 790/1184/1096 784/1183/1096
+f 770/1162/1096 792/1185/1096 790/1184/1096
+f 765/1158/1096 793/1161/1096 794/1186/1096
+f 749/1142/1100 795/1187/1100 734/1125/1100
+f 749/1142/1101 733/1124/1101 795/1187/1101
+f 795/1187/1102 733/1124/1102 734/1125/1102
+f 797/1139/1103 758/1150/1103 740/1123/1103
+usemtl Shell011_002_002_001.001
+f 799/1188/1104 800/1189/1104 798/1190/1104
+f 805/1191/1105 807/1192/1105 806/1193/1105
+f 810/1194/1106 811/1195/1106 812/1196/1106
+f 811/1195/1107 813/1197/1107 812/1196/1107
+usemtl Shell007_002_002_001.001
+f 818/1198/1108 823/1199/1108 817/1200/1108
+f 819/1201/1109 823/1199/1109 826/1202/1109
+f 823/1199/1110 821/1203/1110 820/1204/1110
+f 823/1199/1111 816/1205/1111 822/1206/1111
+f 822/1206/1112 821/1203/1112 823/1199/1112
+f 816/1205/1113 823/1199/1113 818/1198/1113
+f 817/1200/1114 823/1199/1114 819/1201/1114
+f 824/1207/1115 823/1199/1115 820/1204/1115
+f 823/1199/1116 824/1207/1116 825/1208/1116
+f 826/1202/1117 827/1209/1117 819/1201/1117
+f 826/1202/1118 828/1210/1118 827/1209/1118
+f 826/1202/1119 829/1211/1119 828/1210/1119
+f 833/1212/1120 830/1213/1120 834/1214/1120
+f 835/1215/1121 830/1213/1121 831/1216/1121
+f 830/1213/1122 832/1217/1122 837/1218/1122
+f 830/1213/1123 837/1218/1123 836/1219/1123
+f 832/1217/1124 830/1213/1124 835/1215/1124
+f 830/1213/1125 833/1212/1125 831/1216/1125
+f 840/1220/1126 839/1221/1126 843/1222/1126
+f 838/1223/1127 843/1222/1127 839/1221/1127
+f 836/1219/1128 843/1222/1128 830/1213/1128
+f 840/1220/1129 843/1222/1129 836/1219/1129
+f 843/1222/1130 838/1223/1130 842/1224/1130
+f 842/1224/1131 841/1225/1131 843/1222/1131
+f 844/1226/1132 841/1225/1132 842/1224/1132
+usemtl Shell005_001_001_002_001.001
+f 845/1227/1133 847/1228/1133 848/1229/1133
+f 845/1227/1134 846/1230/1134 847/1228/1134
+usemtl Shell004_001_001_002_001.001
+f 852/1231/1135 849/1232/1135 851/1233/1135
+f 849/1232/1136 850/1234/1136 851/1233/1136
+usemtl Shell003_002_001_002_001.001
+f 856/1235/1137 853/1236/1137 854/1237/1137
+f 853/1236/1138 856/1235/1138 855/1238/1138
+usemtl Shell002_002_001_002_001.001
+f 857/1239/1139 860/1240/1139 858/1241/1139
+f 859/1242/1140 860/1240/1140 857/1239/1140
+usemtl Union001_001_001_002_001.001
+f 864/1243/1141 863/1244/1141 861/1245/1141
+f 864/1243/1142 861/1245/1142 862/1246/1142
+f 866/1247/1143 864/1243/1143 862/1246/1143
+usemtl Union_001_001_002_001.001
+f 872/1248/1144 870/1249/1144 871/1250/1144
+f 873/1251/1145 872/1248/1145 871/1250/1145
+f 873/1251/1146 869/1252/1146 872/1248/1146
+f 868/1253/1147 869/1252/1147 873/1251/1147
+f 874/1254/1148 875/1255/1148 869/1252/1148
+f 868/1253/1149 874/1254/1149 869/1252/1149
+f 874/1254/1150 876/1256/1150 875/1255/1150
+f 877/1257/1151 878/1258/1151 879/1259/1151
+f 870/1249/1152 877/1257/1152 879/1259/1152
+f 870/1249/1153 879/1259/1153 871/1250/1153
+f 877/1257/1154 876/1256/1154 878/1258/1154
+f 875/1255/1155 876/1256/1155 877/1257/1155
+usemtl Face539_002_001_002_001.001
+f 884/1260/1156 885/1261/1156 883/1262/1156
+f 886/1263/1157 887/1264/1157 891/1265/1157
+f 895/1266/1158 899/1267/1158 896/1268/1158
+f 904/1269/1159 899/1267/1159 895/1266/1159
+f 913/1270/1160 893/1271/1160 920/1272/1160
+f 921/1273/1161 893/1271/1161 913/1270/1161
+f 882/1274/1162 901/1275/1162 880/1276/1162
+f 902/1277/1163 916/1278/1163 897/1279/1163
+f 887/1264/1164 921/1273/1164 913/1270/1164
+f 903/1280/1165 914/1281/1165 884/1260/1165
+f 916/1278/1166 898/1282/1166 897/1279/1166
+f 880/1276/1167 901/1275/1167 886/1263/1167
+f 898/1282/1168 895/1266/1168 897/1279/1168
+f 885/1261/1169 906/1283/1169 888/1284/1169
+f 904/1269/1170 907/1285/1170 892/1286/1170
+f 914/1281/1171 905/1287/1171 884/1260/1171
+f 881/1288/1172 908/1289/1172 890/1290/1172
+f 898/1282/1173 904/1269/1173 895/1266/1173
+f 886/1263/1174 901/1275/1174 894/1291/1174
+f 882/1274/1175 914/1281/1175 892/1286/1175
+f 905/1287/1176 914/1281/1176 912/1292/1176
+f 912/1292/1177 913/1270/1177 905/1287/1177
+f 898/1282/1178 907/1285/1178 904/1269/1178
+f 917/1293/1179 910/1294/1179 900/1295/1179
+f 896/1268/1180 914/1281/1180 900/1295/1180
+f 882/1274/1181 909/1296/1181 914/1281/1181
+f 901/1275/1182 915/1297/1182 894/1291/1182
+f 903/1280/1183 917/1293/1183 900/1295/1183
+f 909/1296/1184 918/1298/1184 914/1281/1184
+f 888/1284/1185 906/1283/1185 911/1299/1185
+f 899/1267/1186 892/1286/1186 896/1268/1186
+f 894/1291/1187 915/1297/1187 921/1273/1187
+f 906/1283/1188 885/1261/1188 913/1270/1188
+f 892/1286/1189 914/1281/1189 896/1268/1189
+f 914/1281/1190 918/1298/1190 919/1300/1190
+f 915/1297/1191 893/1271/1191 921/1273/1191
+f 914/1281/1192 903/1280/1192 900/1295/1192
+f 893/1271/1193 906/1283/1193 920/1272/1193
+f 907/1285/1194 882/1274/1194 892/1286/1194
+f 919/1300/1195 887/1264/1195 912/1292/1195
+f 889/1301/1196 911/1299/1196 906/1283/1196
+f 893/1271/1197 889/1301/1197 906/1283/1197
+f 891/1265/1198 919/1300/1198 918/1298/1198
+f 891/1265/1199 887/1264/1199 919/1300/1199
+f 887/1264/1200 913/1270/1200 912/1292/1200
+f 882/1274/1201 880/1276/1201 909/1296/1201
+f 884/1260/1202 883/1262/1202 903/1280/1202
+f 883/1262/1203 885/1261/1203 917/1293/1203
+f 885/1261/1204 888/1284/1204 910/1294/1204
+f 917/1293/1205 885/1261/1205 910/1294/1205
+f 889/1301/1206 881/1288/1206 911/1299/1206
+f 886/1263/1207 891/1265/1207 880/1276/1207
+f 911/1299/1208 881/1288/1208 890/1290/1208
+usemtl Face374_002_001_002_001.001
+f 948/1302/1209 930/1303/1209 926/1304/1209
+f 941/1305/1210 929/1306/1210 925/1307/1210
+f 928/1308/1211 931/1309/1211 944/1310/1211
+f 923/1311/1212 932/1312/1212 941/1305/1212
+f 944/1310/1213 930/1303/1213 936/1313/1213
+f 947/1314/1214 924/1315/1214 928/1308/1214
+f 932/1312/1215 929/1306/1215 941/1305/1215
+f 925/1307/1216 936/1313/1216 922/1316/1216
+f 930/1303/1217 934/1317/1217 926/1304/1217
+f 924/1315/1218 939/1318/1218 928/1308/1218
+f 929/1306/1219 937/1319/1219 925/1307/1219
+f 927/1320/1220 924/1315/1220 923/1311/1220
+f 928/1308/1221 939/1318/1221 933/1321/1221
+f 944/1310/1222 940/1322/1222 930/1303/1222
+f 931/1309/1223 940/1322/1223 944/1310/1223
+f 922/1316/1224 935/1323/1224 943/1324/1224
+f 923/1311/1225 924/1315/1225 932/1312/1225
+f 933/1321/1226 939/1318/1226 931/1309/1226
+f 938/1325/1227 937/1319/1227 929/1306/1227
+f 932/1312/1228 924/1315/1228 938/1325/1228
+f 922/1316/1229 936/1313/1229 935/1323/1229
+f 924/1315/1230 945/1326/1230 938/1325/1230
+f 938/1325/1231 945/1326/1231 944/1310/1231
+f 940/1322/1232 934/1317/1232 930/1303/1232
+f 939/1318/1233 940/1322/1233 931/1309/1233
+f 936/1313/1234 948/1302/1234 935/1323/1234
+f 924/1315/1235 947/1314/1235 945/1326/1235
+f 935/1323/1236 948/1302/1236 926/1304/1236
+f 941/1305/1237 946/1327/1237 942/1328/1237
+f 944/1310/1238 936/1313/1238 937/1319/1238
+f 942/1328/1239 922/1316/1239 943/1324/1239
+f 946/1327/1240 922/1316/1240 942/1328/1240
+f 941/1305/1241 925/1307/1241 946/1327/1241
+usemtl Face065_002_001_002_001.001
+f 949/1329/1242 951/1330/1242 950/1331/1242
+f 952/1332/1243 951/1330/1243 949/1329/1243
+f 953/1333/1244 951/1330/1244 952/1332/1244
+f 954/1334/1245 953/1333/1245 952/1332/1245
+usemtl Face064_002_001_002_001.001
+f 958/1335/1246 959/1336/1246 960/1337/1246
+f 961/1338/1247 962/1339/1247 963/1340/1247
+f 956/1341/1248 958/1335/1248 955/1342/1248
+f 956/1341/1249 959/1336/1249 958/1335/1249
+f 955/1342/1250 958/1335/1250 964/1343/1250
+f 956/1341/1251 961/1338/1251 959/1336/1251
+f 965/1344/1252 961/1338/1252 956/1341/1252
+f 966/1345/1253 961/1338/1253 965/1344/1253
+f 961/1338/1254 963/1340/1254 959/1336/1254
+f 958/1335/1255 960/1337/1255 957/1346/1255
+l 13 14
+l 7 8
+l 15 16
+l 5 6
+l 194 174
+l 357 375
+l 371 354
+l 375 371
+l 439 700
+l 457 699
+l 698 700
+l 699 701
+l 701 698
+l 801 802
+l 803 804
+l 814 815
+l 808 809
+l 866 867
+l 863 865
diff --git a/python/joltsim/assets/franka_panda/meshes/collision/link7.obj b/python/joltsim/assets/franka_panda/meshes/collision/link7.obj
new file mode 100644
index 0000000..434ad28
--- /dev/null
+++ b/python/joltsim/assets/franka_panda/meshes/collision/link7.obj
@@ -0,0 +1,1415 @@
+# File produced by Open Asset Import Library (http://www.assimp.sf.net)
+# (assimp v3.0.1262)
+
+mtllib link7.stl.obj.mtl
+
+# 600 vertex positions
+v  -0.000488742 0.0308253 0.1068
+v  0.0310869 -0.00149676 0.106799
+v  0.0220504 0.0223625 0.106818
+v  -0.00101813 -0.0440296 0.052071
+v  -0.00260754 -0.0438519 0.0966744
+v  -0.0353104 -0.0407374 0.0846138
+v  -0.0146433 0.0269626 0.106821
+v  -0.0225321 0.0207093 0.1068
+v  -0.000488742 0.0308253 0.1068
+v  0.0808787 0.0373057 0.0904427
+v  0.0790707 0.0350774 0.0944921
+v  0.0333841 -0.0286517 0.0966786
+v  0.0808787 0.0373057 0.0904427
+v  0.0333841 -0.0286517 0.0966786
+v  0.0807951 0.0366703 0.0823241
+v  0.0333841 -0.0286517 0.0966786
+v  0.0346353 -0.0272282 0.0521236
+v  0.0807951 0.0366703 0.0823241
+v  0.0277464 -0.034283 0.052052
+v  0.0346353 -0.0272282 0.0521236
+v  0.0333841 -0.0286517 0.0966786
+v  0.0437683 -0.00346766 0.0520004
+v  0.042535 0.0120748 0.0520025
+v  0.0793278 0.0370214 0.0766471
+v  0.0667821 0.0540207 0.0943867
+v  0.0550827 0.0674649 0.0927697
+v  0.0499377 0.0697116 0.0949036
+v  -0.000488742 0.0308253 0.1068
+v  -0.0225321 0.0207093 0.1068
+v  -0.0307552 -0.00373941 0.106804
+v  -0.0307552 -0.00373941 0.106804
+v  -0.0225321 0.0207093 0.1068
+v  -0.0285067 0.0114344 0.106802
+v  0.077637 0.0357091 0.0959911
+v  0.0244647 -0.0185901 0.106837
+v  0.0333841 -0.0286517 0.0966786
+v  0.0244647 -0.0185901 0.106837
+v  0.0159693 -0.0261119 0.1068
+v  0.0270708 -0.0345396 0.0967675
+v  0.077637 0.0357091 0.0959911
+v  0.0333841 -0.0286517 0.0966786
+v  0.0790707 0.0350774 0.0944921
+v  0.0789526 0.0383088 0.0947032
+v  0.077637 0.0357091 0.0959911
+v  0.0797988 0.0370609 0.0941078
+v  0.0220504 0.0223625 0.106818
+v  0.0623015 0.0558765 0.0958238
+v  0.0352562 0.0775292 0.096057
+v  -0.00294573 0.0438203 0.0520002
+v  0.0369474 0.0793806 0.0766673
+v  0.0137097 0.0420134 0.0520026
+v  -0.0353104 -0.0407374 0.0846138
+v  -0.0407117 -0.0355045 0.0847137
+v  -0.0299749 -0.0321946 0.052039
+v  -0.0353104 -0.0407374 0.0846138
+v  -0.0364267 -0.0395011 0.0890788
+v  -0.0378942 -0.0379897 0.0897263
+v  -0.0364267 -0.0395011 0.0890788
+v  -0.0353104 -0.0407374 0.0846138
+v  -0.0111965 -0.0422988 0.0969776
+v  -0.00260754 -0.0438519 0.0966744
+v  -0.0111965 -0.0422988 0.0969776
+v  -0.0353104 -0.0407374 0.0846138
+v  -0.0117819 -0.0424086 0.0520547
+v  -0.00101813 -0.0440296 0.052071
+v  -0.0353104 -0.0407374 0.0846138
+v  0.00201319 -0.0438276 0.0968043
+v  -0.00101813 -0.0440296 0.052071
+v  0.00851698 -0.0432627 0.0521053
+v  0.00851698 -0.0432627 0.0521053
+v  0.0182619 -0.0401269 0.0521011
+v  0.0149762 -0.0412285 0.0968407
+v  0.00201319 -0.0438276 0.0968043
+v  -0.00260754 -0.0438519 0.0966744
+v  -0.00101813 -0.0440296 0.052071
+v  -0.0111965 -0.0422988 0.0969776
+v  -0.00260754 -0.0438519 0.0966744
+v  -0.00527338 -0.0303378 0.106803
+v  0.00688889 -0.0299083 0.1068
+v  0.0149762 -0.0412285 0.0968407
+v  0.0159693 -0.0261119 0.1068
+v  0.0149762 -0.0412285 0.0968407
+v  0.0215296 -0.0382743 0.096689
+v  0.0159693 -0.0261119 0.1068
+v  0.0182619 -0.0401269 0.0521011
+v  0.0215296 -0.0382743 0.096689
+v  0.0149762 -0.0412285 0.0968407
+v  0.0803598 0.0390829 0.0925137
+v  0.0730595 0.0503521 0.0885561
+v  0.0726204 0.048678 0.0931462
+v  0.0808787 0.0373057 0.0904427
+v  0.0807951 0.0366703 0.0823241
+v  0.0813061 0.0397235 0.0858213
+v  -0.000488742 0.0308253 0.1068
+v  0.0220504 0.0223625 0.106818
+v  0.0352562 0.0775292 0.096057
+v  0.0310869 -0.00149676 0.106799
+v  0.077637 0.0357091 0.0959911
+v  0.0220504 0.0223625 0.106818
+v  0.0159693 -0.0261119 0.1068
+v  0.0215296 -0.0382743 0.096689
+v  0.0270708 -0.0345396 0.0967675
+v  0.0310869 -0.00149676 0.106799
+v  0.0244647 -0.0185901 0.106837
+v  0.077637 0.0357091 0.0959911
+v  0.0405875 -0.0172367 0.0520401
+v  0.0437683 -0.00346766 0.0520004
+v  0.0793278 0.0370214 0.0766471
+v  0.0369474 0.0793806 0.0766673
+v  -0.00294573 0.0438203 0.0520002
+v  -0.0132719 0.0418746 0.0520049
+v  0.0369474 0.0793806 0.0766673
+v  -0.0132719 0.0418746 0.0520049
+v  -0.0232013 0.0374665 0.052086
+v  -0.0274945 0.0342045 0.0967548
+v  -0.0232013 0.0374665 0.052086
+v  -0.0287566 0.0333259 0.0521097
+v  0.0351786 0.0794493 0.0938294
+v  0.0381797 0.0804771 0.0928219
+v  0.0375441 0.0809632 0.089269
+v  0.0793278 0.0370214 0.0766471
+v  0.042535 0.0120748 0.0520025
+v  0.0311507 0.0312147 0.0519905
+v  0.0311507 0.0312147 0.0519905
+v  0.0729745 0.047059 0.0773064
+v  0.0793278 0.0370214 0.0766471
+v  -0.0285067 0.0114344 0.106802
+v  -0.04296 0.00904092 0.0968202
+v  -0.0307552 -0.00373941 0.106804
+v  -0.0378942 -0.0379897 0.0897263
+v  -0.0396664 -0.036274 0.0888324
+v  -0.0353104 -0.0407374 0.0846138
+v  -0.0370132 -0.023885 0.052071
+v  -0.0407117 -0.0355045 0.0847137
+v  -0.042725 -0.0104429 0.0520636
+v  -0.0117819 -0.0424086 0.0520547
+v  -0.0353104 -0.0407374 0.0846138
+v  -0.021465 -0.0383734 0.0520041
+v  -0.0307552 -0.00373941 0.106804
+v  -0.0238942 -0.0193545 0.106802
+v  -0.0157064 -0.0262497 0.106801
+v  -0.0238942 -0.0193545 0.106802
+v  -0.0390051 -0.018734 0.0975686
+v  -0.0378942 -0.0379897 0.0897263
+v  -0.0238942 -0.0193545 0.106802
+v  -0.0307552 -0.00373941 0.106804
+v  -0.0390051 -0.018734 0.0975686
+v  -0.0111965 -0.0422988 0.0969776
+v  -0.0199612 -0.0387507 0.0971672
+v  -0.0364267 -0.0395011 0.0890788
+v  0.0808787 0.0373057 0.0904427
+v  0.0803598 0.0390829 0.0925137
+v  0.0797988 0.0370609 0.0941078
+v  0.0352562 0.0775292 0.096057
+v  -0.0146433 0.0269626 0.106821
+v  -0.000488742 0.0308253 0.1068
+v  0.077096 0.0452156 0.0821725
+v  0.0808736 0.0391079 0.0799789
+v  0.0742008 0.0478683 0.0796638
+v  0.0643523 0.0579626 0.0783043
+v  0.0742008 0.0478683 0.0796638
+v  0.0729745 0.047059 0.0773064
+v  0.0550827 0.0674649 0.0927697
+v  0.0466949 0.0754551 0.0906014
+v  0.0389722 0.0796419 0.0936916
+v  0.0389722 0.0796419 0.0936916
+v  0.0499377 0.0697116 0.0949036
+v  0.0550827 0.0674649 0.0927697
+v  0.0797988 0.0370609 0.0941078
+v  0.077637 0.0357091 0.0959911
+v  0.0790707 0.0350774 0.0944921
+v  0.077637 0.0357091 0.0959911
+v  0.0623015 0.0558765 0.0958238
+v  0.0220504 0.0223625 0.106818
+v  0.0381517 0.0804929 0.0783622
+v  0.039656 0.081087 0.0816278
+v  0.0457585 0.0751361 0.0784036
+v  0.0137097 0.0420134 0.0520026
+v  0.0369474 0.0793806 0.0766673
+v  0.0311507 0.0312147 0.0519905
+v  0.0369474 0.0793806 0.0766673
+v  0.0496748 0.0697965 0.0766427
+v  0.0311507 0.0312147 0.0519905
+v  0.0638133 0.0558121 0.0764422
+v  0.0729745 0.047059 0.0773064
+v  0.0311507 0.0312147 0.0519905
+v  0.0369353 0.0789816 0.0950286
+v  0.0381797 0.0804771 0.0928219
+v  0.0351786 0.0794493 0.0938294
+v  0.0499377 0.0697116 0.0949036
+v  0.0389722 0.0796419 0.0936916
+v  0.0369353 0.0789816 0.0950286
+v  0.0499377 0.0697116 0.0949036
+v  0.0369353 0.0789816 0.0950286
+v  0.0352562 0.0775292 0.096057
+v  0.0352562 0.0775292 0.096057
+v  0.0369353 0.0789816 0.0950286
+v  0.0351786 0.0794493 0.0938294
+v  -0.0274945 0.0342045 0.0967548
+v  0.0352562 0.0775292 0.096057
+v  0.0351786 0.0794493 0.0938294
+v  -0.0287566 0.0333259 0.0521097
+v  -0.0318756 0.0301787 0.0967075
+v  -0.0274945 0.0342045 0.0967548
+v  -0.04296 0.00904092 0.0968202
+v  -0.0432664 0.00852551 0.0520973
+v  -0.0439038 0.00241423 0.0966491
+v  -0.04296 0.00904092 0.0968202
+v  -0.0439038 0.00241423 0.0966491
+v  -0.0307552 -0.00373941 0.106804
+v  -0.0396664 -0.036274 0.0888324
+v  -0.0407117 -0.0355045 0.0847137
+v  -0.0353104 -0.0407374 0.0846138
+v  -0.0440346 -0.00161988 0.0520737
+v  -0.0439038 0.00241423 0.0966491
+v  -0.0432664 0.00852551 0.0520973
+v  -0.0407117 -0.0355045 0.0847137
+v  -0.0370132 -0.023885 0.052071
+v  -0.0299749 -0.0321946 0.052039
+v  -0.0440346 -0.00161988 0.0520737
+v  -0.042725 -0.0104429 0.0520636
+v  -0.0407117 -0.0355045 0.0847137
+v  -0.0299749 -0.0321946 0.052039
+v  -0.021465 -0.0383734 0.0520041
+v  -0.0353104 -0.0407374 0.0846138
+v  -0.00527338 -0.0303378 0.106803
+v  -0.0199612 -0.0387507 0.0971672
+v  -0.0111965 -0.0422988 0.0969776
+v  -0.0157064 -0.0262497 0.106801
+v  -0.0199612 -0.0387507 0.0971672
+v  -0.00527338 -0.0303378 0.106803
+v  -0.0390051 -0.018734 0.0975686
+v  -0.0396664 -0.036274 0.0888324
+v  -0.0378942 -0.0379897 0.0897263
+v  0.00851698 -0.0432627 0.0521053
+v  0.0149762 -0.0412285 0.0968407
+v  0.00836649 -0.0431501 0.0966078
+v  0.00851698 -0.0432627 0.0521053
+v  0.00836649 -0.0431501 0.0966078
+v  0.00201319 -0.0438276 0.0968043
+v  0.00201319 -0.0438276 0.0968043
+v  -0.00527338 -0.0303378 0.106803
+v  -0.00260754 -0.0438519 0.0966744
+v  0.0803598 0.0390829 0.0925137
+v  0.0813061 0.0397235 0.0858213
+v  0.0730595 0.0503521 0.0885561
+v  0.0726204 0.048678 0.0931462
+v  0.0667821 0.0540207 0.0943867
+v  0.0789526 0.0383088 0.0947032
+v  0.0813061 0.0397235 0.0858213
+v  0.0808736 0.0391079 0.0799789
+v  0.077096 0.0452156 0.0821725
+v  0.077637 0.0357091 0.0959911
+v  0.0789526 0.0383088 0.0947032
+v  0.0623015 0.0558765 0.0958238
+v  0.0405875 -0.0172367 0.0520401
+v  0.0800194 0.0363091 0.0781461
+v  0.0346353 -0.0272282 0.0521236
+v  0.0808736 0.0391079 0.0799789
+v  0.0807951 0.0366703 0.0823241
+v  0.0800194 0.0363091 0.0781461
+v  0.0813061 0.0397235 0.0858213
+v  0.0807951 0.0366703 0.0823241
+v  0.0808736 0.0391079 0.0799789
+v  0.0793278 0.0370214 0.0766471
+v  0.0800194 0.0363091 0.0781461
+v  0.0405875 -0.0172367 0.0520401
+v  0.0547645 0.0679226 0.079098
+v  0.0651406 0.0591061 0.0815885
+v  0.0643523 0.0579626 0.0783043
+v  0.0547645 0.0679226 0.079098
+v  0.0547974 0.0692776 0.082413
+v  0.0651406 0.0591061 0.0815885
+v  0.0550827 0.0674649 0.0927697
+v  0.0670451 0.0562408 0.0915286
+v  0.0586818 0.0656704 0.0883482
+v  0.0333841 -0.0286517 0.0966786
+v  0.0244647 -0.0185901 0.106837
+v  0.0270708 -0.0345396 0.0967675
+v  0.0726204 0.048678 0.0931462
+v  0.0789526 0.0383088 0.0947032
+v  0.0803598 0.0390829 0.0925137
+v  0.0381797 0.0804771 0.0928219
+v  0.0393553 0.0810966 0.0893722
+v  0.0375441 0.0809632 0.089269
+v  -0.0274945 0.0342045 0.0967548
+v  0.0353473 0.0798511 0.0793869
+v  -0.0232013 0.0374665 0.052086
+v  0.0351786 0.0794493 0.0938294
+v  0.0353473 0.0798511 0.0793869
+v  -0.0274945 0.0342045 0.0967548
+v  0.0351786 0.0794493 0.0938294
+v  0.0375441 0.0809632 0.089269
+v  0.0353473 0.0798511 0.0793869
+v  0.0352562 0.0775292 0.096057
+v  -0.0274945 0.0342045 0.0967548
+v  -0.0146433 0.0269626 0.106821
+v  -0.0344728 0.0275318 0.0521082
+v  -0.0318756 0.0301787 0.0967075
+v  -0.0287566 0.0333259 0.0521097
+v  -0.0344728 0.0275318 0.0521082
+v  -0.03657 0.0244655 0.0965583
+v  -0.0318756 0.0301787 0.0967075
+v  -0.0400378 0.0184774 0.0520948
+v  -0.03657 0.0244655 0.0965583
+v  -0.0344728 0.0275318 0.0521082
+v  -0.0433575 -0.00663927 0.0968222
+v  -0.0396664 -0.036274 0.0888324
+v  -0.0390051 -0.018734 0.0975686
+v  -0.0238942 -0.0193545 0.106802
+v  -0.0378942 -0.0379897 0.0897263
+v  -0.0157064 -0.0262497 0.106801
+v  -0.0199612 -0.0387507 0.0971672
+v  -0.0378942 -0.0379897 0.0897263
+v  -0.0364267 -0.0395011 0.0890788
+v  -0.0378942 -0.0379897 0.0897263
+v  -0.0199612 -0.0387507 0.0971672
+v  -0.0157064 -0.0262497 0.106801
+v  0.00688889 -0.0299083 0.1068
+v  0.00201319 -0.0438276 0.0968043
+v  0.00836649 -0.0431501 0.0966078
+v  0.0244647 -0.0185901 0.106837
+v  0.00688889 -0.0299083 0.1068
+v  0.0159693 -0.0261119 0.1068
+v  -0.00527338 -0.0303378 0.106803
+v  0.00688889 -0.0299083 0.1068
+v  -0.0157064 -0.0262497 0.106801
+v  0.0310869 -0.00149676 0.106799
+v  0.00688889 -0.0299083 0.1068
+v  0.0244647 -0.0185901 0.106837
+v  -0.0157064 -0.0262497 0.106801
+v  0.00688889 -0.0299083 0.1068
+v  -0.0307552 -0.00373941 0.106804
+v  0.00688889 -0.0299083 0.1068
+v  -0.00527338 -0.0303378 0.106803
+v  0.00201319 -0.0438276 0.0968043
+v  0.0277464 -0.034283 0.052052
+v  0.0215296 -0.0382743 0.096689
+v  0.0182619 -0.0401269 0.0521011
+v  0.0270708 -0.0345396 0.0967675
+v  0.0215296 -0.0382743 0.096689
+v  0.0277464 -0.034283 0.052052
+v  0.0808787 0.0373057 0.0904427
+v  0.0813061 0.0397235 0.0858213
+v  0.0803598 0.0390829 0.0925137
+v  0.0808787 0.0373057 0.0904427
+v  0.0797988 0.0370609 0.0941078
+v  0.0790707 0.0350774 0.0944921
+v  0.0623015 0.0558765 0.0958238
+v  0.0667821 0.0540207 0.0943867
+v  0.0499377 0.0697116 0.0949036
+v  0.0800194 0.0363091 0.0781461
+v  0.0807951 0.0366703 0.0823241
+v  0.0346353 -0.0272282 0.0521236
+v  0.0651406 0.0591061 0.0815885
+v  0.0742008 0.0478683 0.0796638
+v  0.0643523 0.0579626 0.0783043
+v  0.0742008 0.0478683 0.0796638
+v  0.0651406 0.0591061 0.0815885
+v  0.077096 0.0452156 0.0821725
+v  0.0670451 0.0562408 0.0915286
+v  0.0726204 0.048678 0.0931462
+v  0.0730595 0.0503521 0.0885561
+v  0.0499377 0.0697116 0.0949036
+v  0.0352562 0.0775292 0.096057
+v  0.0623015 0.0558765 0.0958238
+v  0.0638133 0.0558121 0.0764422
+v  0.0496748 0.0697965 0.0766427
+v  0.0643523 0.0579626 0.0783043
+v  0.0643523 0.0579626 0.0783043
+v  0.0496748 0.0697965 0.0766427
+v  0.0547645 0.0679226 0.079098
+v  0.0547645 0.0679226 0.079098
+v  0.0496748 0.0697965 0.0766427
+v  0.0457585 0.0751361 0.0784036
+v  0.0547645 0.0679226 0.079098
+v  0.0457585 0.0751361 0.0784036
+v  0.0547974 0.0692776 0.082413
+v  0.039656 0.081087 0.0816278
+v  0.0547974 0.0692776 0.082413
+v  0.0457585 0.0751361 0.0784036
+v  0.0550827 0.0674649 0.0927697
+v  0.0586818 0.0656704 0.0883482
+v  0.0466949 0.0754551 0.0906014
+v  0.0399858 0.0811873 0.0857673
+v  0.0466949 0.0754551 0.0906014
+v  0.0586818 0.0656704 0.0883482
+v  0.0399858 0.0811873 0.0857673
+v  0.0586818 0.0656704 0.0883482
+v  0.0547974 0.0692776 0.082413
+v  0.0547974 0.0692776 0.082413
+v  0.039656 0.081087 0.0816278
+v  0.0399858 0.0811873 0.0857673
+v  -0.04296 0.00904092 0.0968202
+v  -0.0285067 0.0114344 0.106802
+v  -0.0400852 0.0177375 0.0969035
+v  0.0789526 0.0383088 0.0947032
+v  0.0797988 0.0370609 0.0941078
+v  0.0803598 0.0390829 0.0925137
+v  -0.0232013 0.0374665 0.052086
+v  0.0353473 0.0798511 0.0793869
+v  0.0369474 0.0793806 0.0766673
+v  0.0353473 0.0798511 0.0793869
+v  0.0381517 0.0804929 0.0783622
+v  0.0369474 0.0793806 0.0766673
+v  0.0381517 0.0804929 0.0783622
+v  0.037848 0.0811307 0.0825676
+v  0.039656 0.081087 0.0816278
+v  0.037848 0.0811307 0.0825676
+v  0.0353473 0.0798511 0.0793869
+v  0.0375441 0.0809632 0.089269
+v  0.0311507 0.0312147 0.0519905
+v  0.0496748 0.0697965 0.0766427
+v  0.0638133 0.0558121 0.0764422
+v  -0.03657 0.0244655 0.0965583
+v  -0.0400378 0.0184774 0.0520948
+v  -0.0400852 0.0177375 0.0969035
+v  -0.0433575 -0.00663927 0.0968222
+v  -0.0407117 -0.0355045 0.0847137
+v  -0.0396664 -0.036274 0.0888324
+v  -0.0433575 -0.00663927 0.0968222
+v  -0.0390051 -0.018734 0.0975686
+v  -0.0307552 -0.00373941 0.106804
+v  -0.0439038 0.00241423 0.0966491
+v  -0.0433575 -0.00663927 0.0968222
+v  -0.0307552 -0.00373941 0.106804
+v  0.0726204 0.048678 0.0931462
+v  0.0670451 0.0562408 0.0915286
+v  0.0667821 0.0540207 0.0943867
+v  0.0550827 0.0674649 0.0927697
+v  0.0667821 0.0540207 0.0943867
+v  0.0670451 0.0562408 0.0915286
+v  0.0789526 0.0383088 0.0947032
+v  0.0667821 0.0540207 0.0943867
+v  0.0623015 0.0558765 0.0958238
+v  0.0547974 0.0692776 0.082413
+v  0.0586818 0.0656704 0.0883482
+v  0.0651406 0.0591061 0.0815885
+v  0.077096 0.0452156 0.0821725
+v  0.0730595 0.0503521 0.0885561
+v  0.0813061 0.0397235 0.0858213
+v  0.0730595 0.0503521 0.0885561
+v  0.0586818 0.0656704 0.0883482
+v  0.0670451 0.0562408 0.0915286
+v  0.0651406 0.0591061 0.0815885
+v  0.0730595 0.0503521 0.0885561
+v  0.077096 0.0452156 0.0821725
+v  0.0369474 0.0793806 0.0766673
+v  0.0381517 0.0804929 0.0783622
+v  0.0457585 0.0751361 0.0784036
+v  0.0466949 0.0754551 0.0906014
+v  0.0399858 0.0811873 0.0857673
+v  0.0393553 0.0810966 0.0893722
+v  -0.0318756 0.0301787 0.0967075
+v  -0.03657 0.0244655 0.0965583
+v  -0.0225321 0.0207093 0.1068
+v  -0.0400852 0.0177375 0.0969035
+v  -0.0285067 0.0114344 0.106802
+v  -0.03657 0.0244655 0.0965583
+v  -0.0225321 0.0207093 0.1068
+v  -0.03657 0.0244655 0.0965583
+v  -0.0285067 0.0114344 0.106802
+v  0.037848 0.0811307 0.0825676
+v  0.0375441 0.0809632 0.089269
+v  0.0393553 0.0810966 0.0893722
+v  0.0496748 0.0697965 0.0766427
+v  0.0369474 0.0793806 0.0766673
+v  0.0457585 0.0751361 0.0784036
+v  0.0800194 0.0363091 0.0781461
+v  0.0793278 0.0370214 0.0766471
+v  0.0808736 0.0391079 0.0799789
+v  0.0793278 0.0370214 0.0766471
+v  0.0798357 0.0386275 0.0777566
+v  0.0808736 0.0391079 0.0799789
+v  0.0729745 0.047059 0.0773064
+v  0.0798357 0.0386275 0.0777566
+v  0.0793278 0.0370214 0.0766471
+v  0.0369353 0.0789816 0.0950286
+v  0.0389722 0.0796419 0.0936916
+v  0.0381797 0.0804771 0.0928219
+v  0.0466949 0.0754551 0.0906014
+v  0.0381797 0.0804771 0.0928219
+v  0.0389722 0.0796419 0.0936916
+v  0.0393553 0.0810966 0.0893722
+v  0.0381797 0.0804771 0.0928219
+v  0.0466949 0.0754551 0.0906014
+v  -0.0274945 0.0342045 0.0967548
+v  -0.0225321 0.0207093 0.1068
+v  -0.0146433 0.0269626 0.106821
+v  0.0149762 -0.0412285 0.0968407
+v  0.00688889 -0.0299083 0.1068
+v  0.00836649 -0.0431501 0.0966078
+v  0.0393553 0.0810966 0.0893722
+v  0.0399858 0.0811873 0.0857673
+v  0.037848 0.0811307 0.0825676
+v  0.037848 0.0811307 0.0825676
+v  0.0399858 0.0811873 0.0857673
+v  0.039656 0.081087 0.0816278
+v  0.0381517 0.0804929 0.0783622
+v  0.0353473 0.0798511 0.0793869
+v  0.037848 0.0811307 0.0825676
+v  0.0729745 0.047059 0.0773064
+v  0.0638133 0.0558121 0.0764422
+v  0.0643523 0.0579626 0.0783043
+v  -0.0318756 0.0301787 0.0967075
+v  -0.0225321 0.0207093 0.1068
+v  -0.0274945 0.0342045 0.0967548
+v  -0.0400852 0.0177375 0.0969035
+v  -0.0400378 0.0184774 0.0520948
+v  -0.04296 0.00904092 0.0968202
+v  -0.0432664 0.00852551 0.0520973
+v  -0.04296 0.00904092 0.0968202
+v  -0.0400378 0.0184774 0.0520948
+v  0.0651406 0.0591061 0.0815885
+v  0.0586818 0.0656704 0.0883482
+v  0.0730595 0.0503521 0.0885561
+v  0.0333841 -0.0286517 0.0966786
+v  0.0270708 -0.0345396 0.0967675
+v  0.0277464 -0.034283 0.052052
+v  0.0729745 0.047059 0.0773064
+v  0.0742008 0.0478683 0.0796638
+v  0.0798357 0.0386275 0.0777566
+v  0.0808736 0.0391079 0.0799789
+v  0.0798357 0.0386275 0.0777566
+v  0.0742008 0.0478683 0.0796638
+v  -0.0433575 -0.00663927 0.0968222
+v  -0.0439038 0.00241423 0.0966491
+v  -0.0440346 -0.00161988 0.0520737
+v  -0.0407117 -0.0355045 0.0847137
+v  -0.0433575 -0.00663927 0.0968222
+v  -0.0440346 -0.00161988 0.0520737
+v  -0.00294573 0.0438203 0.0520002
+v  0.0137097 0.0420134 0.0520026
+v  -0.021465 -0.0383734 0.0520041
+v  0.0346353 -0.0272282 0.0521236
+v  0.0277464 -0.034283 0.052052
+v  -0.021465 -0.0383734 0.0520041
+v  0.0311507 0.0312147 0.0519905
+v  0.042535 0.0120748 0.0520025
+v  -0.021465 -0.0383734 0.0520041
+v  0.0437683 -0.00346766 0.0520004
+v  -0.021465 -0.0383734 0.0520041
+v  0.042535 0.0120748 0.0520025
+v  0.0182619 -0.0401269 0.0521011
+v  0.00851698 -0.0432627 0.0521053
+v  -0.021465 -0.0383734 0.0520041
+v  -0.0370132 -0.023885 0.052071
+v  -0.042725 -0.0104429 0.0520636
+v  -0.021465 -0.0383734 0.0520041
+v  -0.0287566 0.0333259 0.0521097
+v  -0.0232013 0.0374665 0.052086
+v  -0.021465 -0.0383734 0.0520041
+v  -0.0344728 0.0275318 0.0521082
+v  -0.0287566 0.0333259 0.0521097
+v  -0.021465 -0.0383734 0.0520041
+v  -0.0440346 -0.00161988 0.0520737
+v  -0.021465 -0.0383734 0.0520041
+v  -0.042725 -0.0104429 0.0520636
+v  -0.00101813 -0.0440296 0.052071
+v  -0.021465 -0.0383734 0.0520041
+v  0.00851698 -0.0432627 0.0521053
+v  0.0277464 -0.034283 0.052052
+v  0.0182619 -0.0401269 0.0521011
+v  -0.021465 -0.0383734 0.0520041
+v  -0.00294573 0.0438203 0.0520002
+v  -0.021465 -0.0383734 0.0520041
+v  -0.0132719 0.0418746 0.0520049
+v  0.0311507 0.0312147 0.0519905
+v  -0.021465 -0.0383734 0.0520041
+v  0.0137097 0.0420134 0.0520026
+v  -0.0432664 0.00852551 0.0520973
+v  -0.021465 -0.0383734 0.0520041
+v  -0.0440346 -0.00161988 0.0520737
+v  -0.0117819 -0.0424086 0.0520547
+v  -0.021465 -0.0383734 0.0520041
+v  -0.00101813 -0.0440296 0.052071
+v  0.0405875 -0.0172367 0.0520401
+v  -0.021465 -0.0383734 0.0520041
+v  0.0437683 -0.00346766 0.0520004
+v  -0.0132719 0.0418746 0.0520049
+v  -0.021465 -0.0383734 0.0520041
+v  -0.0232013 0.0374665 0.052086
+v  -0.0400378 0.0184774 0.0520948
+v  -0.0344728 0.0275318 0.0521082
+v  -0.021465 -0.0383734 0.0520041
+v  -0.0370132 -0.023885 0.052071
+v  -0.021465 -0.0383734 0.0520041
+v  -0.0299749 -0.0321946 0.052039
+v  0.0405875 -0.0172367 0.0520401
+v  0.0346353 -0.0272282 0.0521236
+v  -0.021465 -0.0383734 0.0520041
+v  -0.0432664 0.00852551 0.0520973
+v  -0.0400378 0.0184774 0.0520948
+v  -0.021465 -0.0383734 0.0520041
+v  -0.000488742 0.0308253 0.1068
+v  0.00688889 -0.0299083 0.1068
+v  0.0310869 -0.00149676 0.106799
+v  -0.0307552 -0.00373941 0.106804
+v  0.00688889 -0.0299083 0.1068
+v  -0.000488742 0.0308253 0.1068
+
+# 0 UV coordinates
+
+# 600 vertex normals
+vn -0.00129918 -0.0012899 0.999998
+vn -0.00129918 -0.0012899 0.999998
+vn -0.00129918 -0.0012899 0.999998
+vn -0.0950179 -0.995475 0.000580765
+vn -0.0950179 -0.995475 0.000580765
+vn -0.0950179 -0.995475 0.000580765
+vn 0.0036423 -0.00787278 0.999962
+vn 0.0036423 -0.00787278 0.999962
+vn 0.0036423 -0.00787278 0.999962
+vn 0.812675 -0.581123 0.0430777
+vn 0.812675 -0.581123 0.0430777
+vn 0.812675 -0.581123 0.0430777
+vn 0.812605 -0.581629 0.0371527
+vn 0.812605 -0.581629 0.0371527
+vn 0.812605 -0.581629 0.0371527
+vn 0.809711 -0.586816 0.00399009
+vn 0.809711 -0.586816 0.00399009
+vn 0.809711 -0.586816 0.00399009
+vn 0.715482 -0.698628 -0.00222834
+vn 0.715482 -0.698628 -0.00222834
+vn 0.715482 -0.698628 -0.00222834
+vn 0.535892 0.042635 -0.843209
+vn 0.535892 0.042635 -0.843209
+vn 0.535892 0.042635 -0.843209
+vn 0.511577 0.526825 0.678782
+vn 0.511577 0.526825 0.678782
+vn 0.511577 0.526825 0.678782
+vn -5.824e-05 0.0001897 1
+vn -5.824e-05 0.0001897 1
+vn -5.824e-05 0.0001897 1
+vn -6.67112e-06 0.00017001 1
+vn -6.67112e-06 0.00017001 1
+vn -6.67112e-06 0.00017001 1
+vn 0.510958 -0.342903 0.788251
+vn 0.510958 -0.342903 0.788251
+vn 0.510958 -0.342903 0.788251
+vn 0.390512 -0.444998 0.805902
+vn 0.390512 -0.444998 0.805902
+vn 0.390512 -0.444998 0.805902
+vn 0.577956 -0.389725 0.716995
+vn 0.577956 -0.389725 0.716995
+vn 0.577956 -0.389725 0.716995
+vn 0.633478 0.0615444 0.77131
+vn 0.633478 0.0615444 0.77131
+vn 0.633478 0.0615444 0.77131
+vn 0.135257 0.158408 0.978066
+vn 0.135257 0.158408 0.978066
+vn 0.135257 0.158408 0.978066
+vn 0.0570798 0.525013 -0.849178
+vn 0.0570798 0.525013 -0.849178
+vn 0.0570798 0.525013 -0.849178
+vn -0.668853 -0.684852 -0.289159
+vn -0.668853 -0.684852 -0.289159
+vn -0.668853 -0.684852 -0.289159
+vn -0.714078 -0.699899 0.0152797
+vn -0.714078 -0.699899 0.0152797
+vn -0.714078 -0.699899 0.0152797
+vn -0.175747 -0.95916 0.221642
+vn -0.175747 -0.95916 0.221642
+vn -0.175747 -0.95916 0.221642
+vn -0.167193 -0.96453 0.204277
+vn -0.167193 -0.96453 0.204277
+vn -0.167193 -0.96453 0.204277
+vn -0.1486 -0.98727 -0.0567125
+vn -0.1486 -0.98727 -0.0567125
+vn -0.1486 -0.98727 -0.0567125
+vn 0.0801745 -0.99678 -0.000930919
+vn 0.0801745 -0.99678 -0.000930919
+vn 0.0801745 -0.99678 -0.000930919
+vn 0.306319 -0.951929 -0.000941965
+vn 0.306319 -0.951929 -0.000941965
+vn 0.306319 -0.951929 -0.000941965
+vn 0.00514323 -0.999978 0.00416763
+vn 0.00514323 -0.999978 0.00416763
+vn 0.00514323 -0.999978 0.00416763
+vn -0.0820669 -0.608045 0.78965
+vn -0.0820669 -0.608045 0.78965
+vn -0.0820669 -0.608045 0.78965
+vn 0.228308 -0.546064 0.806033
+vn 0.228308 -0.546064 0.806033
+vn 0.228308 -0.546064 0.806033
+vn 0.263141 -0.542785 0.797584
+vn 0.263141 -0.542785 0.797584
+vn 0.263141 -0.542785 0.797584
+vn 0.411089 -0.911562 0.00774649
+vn 0.411089 -0.911562 0.00774649
+vn 0.411089 -0.911562 0.00774649
+vn 0.754711 0.589808 0.287295
+vn 0.754711 0.589808 0.287295
+vn 0.754711 0.589808 0.287295
+vn 0.985704 -0.168459 0.00303204
+vn 0.985704 -0.168459 0.00303204
+vn 0.985704 -0.168459 0.00303204
+vn 0.0652722 0.175973 0.982229
+vn 0.0652722 0.175973 0.982229
+vn 0.0652722 0.175973 0.982229
+vn 0.175549 0.0657039 0.982276
+vn 0.175549 0.0657039 0.982276
+vn 0.175549 0.0657039 0.982276
+vn 0.331682 -0.508816 0.794414
+vn 0.331682 -0.508816 0.794414
+vn 0.331682 -0.508816 0.794414
+vn 0.314293 -0.119657 0.941755
+vn 0.314293 -0.119657 0.941755
+vn 0.314293 -0.119657 0.941755
+vn 0.67811 -0.158719 -0.717617
+vn 0.67811 -0.158719 -0.717617
+vn 0.67811 -0.158719 -0.717617
+vn -0.123877 0.655644 -0.744839
+vn -0.123877 0.655644 -0.744839
+vn -0.123877 0.655644 -0.744839
+vn -0.358308 0.79819 -0.48426
+vn -0.358308 0.79819 -0.48426
+vn -0.358308 0.79819 -0.48426
+vn -0.597608 0.801788 0.00111499
+vn -0.597608 0.801788 0.00111499
+vn -0.597608 0.801788 0.00111499
+vn -0.265145 0.947804 0.177106
+vn -0.265145 0.947804 0.177106
+vn -0.265145 0.947804 0.177106
+vn 0.417545 0.247809 -0.874213
+vn 0.417545 0.247809 -0.874213
+vn 0.417545 0.247809 -0.874213
+vn 0.402894 0.311538 -0.860593
+vn 0.402894 0.311538 -0.860593
+vn 0.402894 0.311538 -0.860593
+vn -0.575732 0.0854523 0.813161
+vn -0.575732 0.0854523 0.813161
+vn -0.575732 0.0854523 0.813161
+vn -0.702392 -0.711266 0.027296
+vn -0.702392 -0.711266 0.027296
+vn -0.702392 -0.711266 0.027296
+vn -0.894178 -0.380083 -0.236607
+vn -0.894178 -0.380083 -0.236607
+vn -0.894178 -0.380083 -0.236607
+vn -0.373888 -0.90002 -0.223992
+vn -0.373888 -0.90002 -0.223992
+vn -0.373888 -0.90002 -0.223992
+vn 0.000148869 -7.18909e-05 1
+vn 0.000148869 -7.18909e-05 1
+vn 0.000148869 -7.18909e-05 1
+vn -0.498618 -0.351475 0.792367
+vn -0.498618 -0.351475 0.792367
+vn -0.498618 -0.351475 0.792367
+vn -0.514646 -0.226241 0.827015
+vn -0.514646 -0.226241 0.827015
+vn -0.514646 -0.226241 0.827015
+vn -0.278439 -0.721666 0.633774
+vn -0.278439 -0.721666 0.633774
+vn -0.278439 -0.721666 0.633774
+vn 0.959046 -0.0457331 0.279533
+vn 0.959046 -0.0457331 0.279533
+vn 0.959046 -0.0457331 0.279533
+vn -0.0741981 0.277135 0.957962
+vn -0.0741981 0.277135 0.957962
+vn -0.0741981 0.277135 0.957962
+vn 0.768814 0.575576 -0.278636
+vn 0.768814 0.575576 -0.278636
+vn 0.768814 0.575576 -0.278636
+vn 0.643183 0.556718 -0.525719
+vn 0.643183 0.556718 -0.525719
+vn 0.643183 0.556718 -0.525719
+vn 0.557613 0.704502 0.439027
+vn 0.557613 0.704502 0.439027
+vn 0.557613 0.704502 0.439027
+vn 0.515735 0.639134 0.570548
+vn 0.515735 0.639134 0.570548
+vn 0.515735 0.639134 0.570548
+vn 0.692805 -0.116427 0.711664
+vn 0.692805 -0.116427 0.711664
+vn 0.692805 -0.116427 0.711664
+vn 0.159543 0.129437 0.978668
+vn 0.159543 0.129437 0.978668
+vn 0.159543 0.129437 0.978668
+vn 0.533284 0.754323 -0.382891
+vn 0.533284 0.754323 -0.382891
+vn 0.533284 0.754323 -0.382891
+vn 0.256958 0.415985 -0.872312
+vn 0.256958 0.415985 -0.872312
+vn 0.256958 0.415985 -0.872312
+vn 0.30352 0.405272 -0.86234
+vn 0.30352 0.405272 -0.86234
+vn 0.30352 0.405272 -0.86234
+vn 0.394862 0.328562 -0.85798
+vn 0.394862 0.328562 -0.85798
+vn 0.394862 0.328562 -0.85798
+vn -0.120826 0.852067 0.509296
+vn -0.120826 0.852067 0.509296
+vn -0.120826 0.852067 0.509296
+vn 0.359641 0.493761 0.791744
+vn 0.359641 0.493761 0.791744
+vn 0.359641 0.493761 0.791744
+vn 0.254735 0.34512 0.903328
+vn 0.254735 0.34512 0.903328
+vn 0.254735 0.34512 0.903328
+vn -0.241209 0.730916 0.63842
+vn -0.241209 0.730916 0.63842
+vn -0.241209 0.730916 0.63842
+vn -0.453962 0.667027 0.590757
+vn -0.453962 0.667027 0.590757
+vn -0.453962 0.667027 0.590757
+vn -0.676639 0.736301 0.00463773
+vn -0.676639 0.736301 0.00463773
+vn -0.676639 0.736301 0.00463773
+vn -0.990016 0.140861 0.00515836
+vn -0.990016 0.140861 0.00515836
+vn -0.990016 0.140861 0.00515836
+vn -0.591262 0.063449 0.80398
+vn -0.591262 0.063449 0.80398
+vn -0.591262 0.063449 0.80398
+vn -0.694801 -0.717963 0.0422137
+vn -0.694801 -0.717963 0.0422137
+vn -0.694801 -0.717963 0.0422137
+vn -0.997137 0.0755122 -0.00390779
+vn -0.997137 0.0755122 -0.00390779
+vn -0.997137 0.0755122 -0.00390779
+vn -0.7281 -0.615551 -0.301607
+vn -0.7281 -0.615551 -0.301607
+vn -0.7281 -0.615551 -0.301607
+vn -0.987855 -0.146564 -0.0515866
+vn -0.987855 -0.146564 -0.0515866
+vn -0.987855 -0.146564 -0.0515866
+vn -0.56223 -0.77268 -0.294727
+vn -0.56223 -0.77268 -0.294727
+vn -0.56223 -0.77268 -0.294727
+vn -0.208194 -0.557235 0.803831
+vn -0.208194 -0.557235 0.803831
+vn -0.208194 -0.557235 0.803831
+vn -0.215358 -0.549028 0.807582
+vn -0.215358 -0.549028 0.807582
+vn -0.215358 -0.549028 0.807582
+vn -0.653792 -0.317459 0.686859
+vn -0.653792 -0.317459 0.686859
+vn -0.653792 -0.317459 0.686859
+vn 0.279056 -0.960269 0.00337404
+vn 0.279056 -0.960269 0.00337404
+vn 0.279056 -0.960269 0.00337404
+vn 0.106124 -0.994349 0.00287563
+vn 0.106124 -0.994349 0.00287563
+vn 0.106124 -0.994349 0.00287563
+vn -0.0192745 -0.602073 0.798208
+vn -0.0192745 -0.602073 0.798208
+vn -0.0192745 -0.602073 0.798208
+vn 0.799308 0.576888 0.168243
+vn 0.799308 0.576888 0.168243
+vn 0.799308 0.576888 0.168243
+vn 0.556414 0.445132 0.701613
+vn 0.556414 0.445132 0.701613
+vn 0.556414 0.445132 0.701613
+vn 0.824662 0.552898 -0.119316
+vn 0.824662 0.552898 -0.119316
+vn 0.824662 0.552898 -0.119316
+vn 0.34562 0.27027 0.898611
+vn 0.34562 0.27027 0.898611
+vn 0.34562 0.27027 0.898611
+vn 0.833852 -0.498726 -0.236563
+vn 0.833852 -0.498726 -0.236563
+vn 0.833852 -0.498726 -0.236563
+vn 0.968373 -0.188471 -0.163497
+vn 0.968373 -0.188471 -0.163497
+vn 0.968373 -0.188471 -0.163497
+vn 0.993596 -0.0933011 -0.0637325
+vn 0.993596 -0.0933011 -0.0637325
+vn 0.993596 -0.0933011 -0.0637325
+vn 0.789008 -0.327643 -0.519727
+vn 0.789008 -0.327643 -0.519727
+vn 0.789008 -0.327643 -0.519727
+vn 0.649617 0.65597 -0.384319
+vn 0.649617 0.65597 -0.384319
+vn 0.649617 0.65597 -0.384319
+vn 0.659148 0.693792 -0.290133
+vn 0.659148 0.693792 -0.290133
+vn 0.659148 0.693792 -0.290133
+vn 0.673709 0.688275 0.269062
+vn 0.673709 0.688275 0.269062
+vn 0.673709 0.688275 0.269062
+vn 0.417317 -0.435414 0.79766
+vn 0.417317 -0.435414 0.79766
+vn 0.417317 -0.435414 0.79766
+vn 0.64821 0.484096 0.587771
+vn 0.64821 0.484096 0.587771
+vn 0.64821 0.484096 0.587771
+vn -0.081115 0.985455 0.149329
+vn -0.081115 0.985455 0.149329
+vn -0.081115 0.985455 0.149329
+vn -0.58721 0.80943 0.00267231
+vn -0.58721 0.80943 0.00267231
+vn -0.58721 0.80943 0.00267231
+vn -0.584773 0.811045 0.0157332
+vn -0.584773 0.811045 0.0157332
+vn -0.584773 0.811045 0.0157332
+vn -0.514321 0.857412 0.0178456
+vn -0.514321 0.857412 0.0178456
+vn -0.514321 0.857412 0.0178456
+vn -0.338802 0.503513 0.794788
+vn -0.338802 0.503513 0.794788
+vn -0.338802 0.503513 0.794788
+vn -0.711877 0.702305 -0.000225697
+vn -0.711877 0.702305 -0.000225697
+vn -0.711877 0.702305 -0.000225697
+vn -0.772705 0.634723 0.00732734
+vn -0.772705 0.634723 0.00732734
+vn -0.772705 0.634723 0.00732734
+vn -0.851941 0.523621 -0.00407515
+vn -0.851941 0.523621 -0.00407515
+vn -0.851941 0.523621 -0.00407515
+vn -0.789519 -0.249512 0.560717
+vn -0.789519 -0.249512 0.560717
+vn -0.789519 -0.249512 0.560717
+vn -0.380959 -0.452586 0.806248
+vn -0.380959 -0.452586 0.806248
+vn -0.380959 -0.452586 0.806248
+vn -0.323009 -0.619949 0.715073
+vn -0.323009 -0.619949 0.715073
+vn -0.323009 -0.619949 0.715073
+vn -0.351086 -0.493638 0.795651
+vn -0.351086 -0.493638 0.795651
+vn -0.351086 -0.493638 0.795651
+vn 0.0886774 -0.601328 0.794066
+vn 0.0886774 -0.601328 0.794066
+vn 0.0886774 -0.601328 0.794066
+vn 0.00387509 -0.00926643 0.99995
+vn 0.00387509 -0.00926643 0.99995
+vn 0.00387509 -0.00926643 0.99995
+vn 0.0001976 0.00120894 0.999999
+vn 0.0001976 0.00120894 0.999999
+vn 0.0001976 0.00120894 0.999999
+vn -0.00470035 0.0040563 0.999981
+vn -0.00470035 0.0040563 0.999981
+vn -0.00470035 0.0040563 0.999981
+vn -2.772e-05 -0.000193131 1
+vn -2.772e-05 -0.000193131 1
+vn -2.772e-05 -0.000193131 1
+vn 0.020958 -0.588023 0.808573
+vn 0.020958 -0.588023 0.808573
+vn 0.020958 -0.588023 0.808573
+vn 0.524556 -0.85137 -0.0030702
+vn 0.524556 -0.85137 -0.0030702
+vn 0.524556 -0.85137 -0.0030702
+vn 0.558865 -0.82925 0.00368576
+vn 0.558865 -0.82925 0.00368576
+vn 0.558865 -0.82925 0.00368576
+vn 0.982328 0.112401 0.14966
+vn 0.982328 0.112401 0.14966
+vn 0.982328 0.112401 0.14966
+vn 0.923113 -0.289889 0.252639
+vn 0.923113 -0.289889 0.252639
+vn 0.923113 -0.289889 0.252639
+vn 0.434443 0.440494 0.785636
+vn 0.434443 0.440494 0.785636
+vn 0.434443 0.440494 0.785636
+vn 0.82922 -0.548678 -0.10652
+vn 0.82922 -0.548678 -0.10652
+vn 0.82922 -0.548678 -0.10652
+vn 0.687034 0.619065 -0.380451
+vn 0.687034 0.619065 -0.380451
+vn 0.687034 0.619065 -0.380451
+vn 0.747934 0.635713 -0.190953
+vn 0.747934 0.635713 -0.190953
+vn 0.747934 0.635713 -0.190953
+vn 0.738896 0.607202 0.292127
+vn 0.738896 0.607202 0.292127
+vn 0.738896 0.607202 0.292127
+vn 0.205914 0.246998 0.946885
+vn 0.205914 0.246998 0.946885
+vn 0.205914 0.246998 0.946885
+vn 0.484458 0.500092 -0.71778
+vn 0.484458 0.500092 -0.71778
+vn 0.484458 0.500092 -0.71778
+vn 0.51835 0.551086 -0.653925
+vn 0.51835 0.551086 -0.653925
+vn 0.51835 0.551086 -0.653925
+vn 0.516866 0.585152 -0.624858
+vn 0.516866 0.585152 -0.624858
+vn 0.516866 0.585152 -0.624858
+vn 0.609561 0.731665 -0.305124
+vn 0.609561 0.731665 -0.305124
+vn 0.609561 0.731665 -0.305124
+vn 0.602931 0.756138 -0.25442
+vn 0.602931 0.756138 -0.25442
+vn 0.602931 0.756138 -0.25442
+vn 0.641205 0.733924 0.22408
+vn 0.641205 0.733924 0.22408
+vn 0.641205 0.733924 0.22408
+vn 0.635666 0.771285 0.0323613
+vn 0.635666 0.771285 0.0323613
+vn 0.635666 0.771285 0.0323613
+vn 0.633198 0.772046 0.0548189
+vn 0.633198 0.772046 0.0548189
+vn 0.633198 0.772046 0.0548189
+vn 0.615768 0.78498 -0.0680862
+vn 0.615768 0.78498 -0.0680862
+vn 0.615768 0.78498 -0.0680862
+vn -0.579013 0.183797 0.794332
+vn -0.579013 0.183797 0.794332
+vn -0.579013 0.183797 0.794332
+vn 0.77355 0.245862 0.584099
+vn 0.77355 0.245862 0.584099
+vn 0.77355 0.245862 0.584099
+vn -0.415528 0.823198 -0.386888
+vn -0.415528 0.823198 -0.386888
+vn -0.415528 0.823198 -0.386888
+vn -0.327307 0.879775 -0.34477
+vn -0.327307 0.879775 -0.34477
+vn -0.327307 0.879775 -0.34477
+vn -0.0560276 0.986534 -0.153661
+vn -0.0560276 0.986534 -0.153661
+vn -0.0560276 0.986534 -0.153661
+vn -0.457032 0.889449 0.00150426
+vn -0.457032 0.889449 0.00150426
+vn -0.457032 0.889449 0.00150426
+vn 0.358247 0.37446 -0.855242
+vn 0.358247 0.37446 -0.855242
+vn 0.358247 0.37446 -0.855242
+vn -0.886157 0.463336 0.00671236
+vn -0.886157 0.463336 0.00671236
+vn -0.886157 0.463336 0.00671236
+vn -0.961392 -0.176636 0.211009
+vn -0.961392 -0.176636 0.211009
+vn -0.961392 -0.176636 0.211009
+vn -0.589235 -0.163209 0.791306
+vn -0.589235 -0.163209 0.791306
+vn -0.589235 -0.163209 0.791306
+vn -0.617607 -0.022232 0.786172
+vn -0.617607 -0.022232 0.786172
+vn -0.617607 -0.022232 0.786172
+vn 0.637666 0.578809 0.508293
+vn 0.637666 0.578809 0.508293
+vn 0.637666 0.578809 0.508293
+vn 0.612834 0.595741 0.51916
+vn 0.612834 0.595741 0.51916
+vn 0.612834 0.595741 0.51916
+vn 0.410812 0.3353 0.847825
+vn 0.410812 0.3353 0.847825
+vn 0.410812 0.3353 0.847825
+vn 0.699972 0.713757 -0.0243097
+vn 0.699972 0.713757 -0.0243097
+vn 0.699972 0.713757 -0.0243097
+vn 0.791041 0.61171 0.00799428
+vn 0.791041 0.61171 0.00799428
+vn 0.791041 0.61171 0.00799428
+vn 0.723478 0.680619 0.115489
+vn 0.723478 0.680619 0.115489
+vn 0.723478 0.680619 0.115489
+vn 0.758106 0.650634 -0.0441555
+vn 0.758106 0.650634 -0.0441555
+vn 0.758106 0.650634 -0.0441555
+vn 0.420663 0.592046 -0.687404
+vn 0.420663 0.592046 -0.687404
+vn 0.420663 0.592046 -0.687404
+vn 0.591666 0.796663 0.123529
+vn 0.591666 0.796663 0.123529
+vn 0.591666 0.796663 0.123529
+vn -0.479539 0.373285 0.794167
+vn -0.479539 0.373285 0.794167
+vn -0.479539 0.373285 0.794167
+vn -0.514688 0.309923 0.799402
+vn -0.514688 0.309923 0.799402
+vn -0.514688 0.309923 0.799402
+vn -0.500146 0.322314 0.803721
+vn -0.500146 0.322314 0.803721
+vn -0.500146 0.322314 0.803721
+vn -0.07468 0.996975 0.0215339
+vn -0.07468 0.996975 0.0215339
+vn -0.07468 0.996975 0.0215339
+vn 0.405647 0.540575 -0.737041
+vn 0.405647 0.540575 -0.737041
+vn 0.405647 0.540575 -0.737041
+vn 0.907629 -0.00211279 -0.419768
+vn 0.907629 -0.00211279 -0.419768
+vn 0.907629 -0.00211279 -0.419768
+vn 0.905484 0.00676976 -0.424327
+vn 0.905484 0.00676976 -0.424327
+vn 0.905484 0.00676976 -0.424327
+vn 0.510139 0.373775 -0.774629
+vn 0.510139 0.373775 -0.774629
+vn 0.510139 0.373775 -0.774629
+vn 0.148956 0.777549 0.610926
+vn 0.148956 0.777549 0.610926
+vn 0.148956 0.777549 0.610926
+vn 0.540488 0.796157 0.272042
+vn 0.540488 0.796157 0.272042
+vn 0.540488 0.796157 0.272042
+vn 0.541856 0.775536 0.323938
+vn 0.541856 0.775536 0.323938
+vn 0.541856 0.775536 0.323938
+vn -0.369556 0.463568 0.805315
+vn -0.369556 0.463568 0.805315
+vn -0.369556 0.463568 0.805315
+vn 0.144605 -0.59337 0.791835
+vn 0.144605 -0.59337 0.791835
+vn 0.144605 -0.59337 0.791835
+vn -0.0507768 0.998578 0.0162439
+vn -0.0507768 0.998578 0.0162439
+vn -0.0507768 0.998578 0.0162439
+vn 0.0111049 0.999623 -0.0251134
+vn 0.0111049 0.999623 -0.0251134
+vn 0.0111049 0.999623 -0.0251134
+vn -0.276493 0.946991 -0.163583
+vn -0.276493 0.946991 -0.163583
+vn -0.276493 0.946991 -0.163583
+vn 0.523878 0.478741 -0.704528
+vn 0.523878 0.478741 -0.704528
+vn 0.523878 0.478741 -0.704528
+vn -0.413677 0.440839 0.796575
+vn -0.413677 0.440839 0.796575
+vn -0.413677 0.440839 0.796575
+vn -0.94947 0.313828 0.0041768
+vn -0.94947 0.313828 0.0041768
+vn -0.94947 0.313828 0.0041768
+vn -0.95119 0.308591 0.00295941
+vn -0.95119 0.308591 0.00295941
+vn -0.95119 0.308591 0.00295941
+vn 0.72856 0.68425 0.0316587
+vn 0.72856 0.68425 0.0316587
+vn 0.72856 0.68425 0.0316587
+vn 0.682074 -0.731258 0.00610972
+vn 0.682074 -0.731258 0.00610972
+vn 0.682074 -0.731258 0.00610972
+vn 0.672328 0.51893 -0.527908
+vn 0.672328 0.51893 -0.527908
+vn 0.672328 0.51893 -0.527908
+vn 0.718112 0.530785 -0.450092
+vn 0.718112 0.530785 -0.450092
+vn 0.718112 0.530785 -0.450092
+vn -0.998159 -0.0600664 0.0083652
+vn -0.998159 -0.0600664 0.0083652
+vn -0.998159 -0.0600664 0.0083652
+vn -0.995637 -0.0931937 0.00461125
+vn -0.995637 -0.0931937 0.00461125
+vn -0.995637 -0.0931937 0.00461125
+vn 0.0001368 -7.93585e-05 -1
+vn 0.0001368 -7.93585e-05 -1
+vn 0.0001368 -7.93585e-05 -1
+vn 0.000138396 0.0100218 -0.99995
+vn 0.000138396 0.0100218 -0.99995
+vn 0.000138396 0.0100218 -0.99995
+vn 0.000317295 -0.000435576 -1
+vn 0.000317295 -0.000435576 -1
+vn 0.000317295 -0.000435576 -1
+vn -0.000123803 0.000124614 -1
+vn -0.000123803 0.000124614 -1
+vn -0.000123803 0.000124614 -1
+vn 0.002093 -0.00784996 -0.999967
+vn 0.002093 -0.00784996 -0.999967
+vn 0.002093 -0.00784996 -0.999967
+vn -0.00797426 -0.00394123 -0.99996
+vn -0.00797426 -0.00394123 -0.99996
+vn -0.00797426 -0.00394123 -0.99996
+vn -0.00497712 0.000965625 -0.999987
+vn -0.00497712 0.000965625 -0.999987
+vn -0.00497712 0.000965625 -0.999987
+vn -0.00111653 0.00135843 -0.999998
+vn -0.00111653 0.00135843 -0.999998
+vn -0.00111653 0.00135843 -0.999998
+vn -0.0016005 0.000909853 -0.999998
+vn -0.0016005 0.000909853 -0.999998
+vn -0.0016005 0.000909853 -0.999998
+vn 0.00352269 0.000911676 -0.999993
+vn 0.00352269 0.000911676 -0.999993
+vn 0.00352269 0.000911676 -0.999993
+vn 0.00193063 -0.0115374 -0.999932
+vn 0.00193063 -0.0115374 -0.999932
+vn 0.00193063 -0.0115374 -0.999932
+vn -0.000467545 5.69448e-05 -1
+vn -0.000467545 5.69448e-05 -1
+vn -0.000467545 5.69448e-05 -1
+vn -0.000552982 0.000222326 -1
+vn -0.000552982 0.000222326 -1
+vn -0.000552982 0.000222326 -1
+vn 0.000619163 0.0022744 -0.999997
+vn 0.000619163 0.0022744 -0.999997
+vn 0.000619163 0.0022744 -0.999997
+vn -0.000587546 -0.0139474 -0.999902
+vn -0.000587546 -0.0139474 -0.999902
+vn -0.000587546 -0.0139474 -0.999902
+vn 0.00169422 -0.00327421 -0.999993
+vn 0.00169422 -0.00327421 -0.999993
+vn 0.00169422 -0.00327421 -0.999993
+vn -0.00856365 0.000883512 -0.999963
+vn -0.00856365 0.000883512 -0.999963
+vn -0.00856365 0.000883512 -0.999963
+vn -0.000126857 0.00155382 -0.999999
+vn -0.000126857 0.00155382 -0.999999
+vn -0.000126857 0.00155382 -0.999999
+vn -0.00336523 0.00100469 -0.999994
+vn -0.00336523 0.00100469 -0.999994
+vn -0.00336523 0.00100469 -0.999994
+vn 0.00429861 -0.01092 -0.999931
+vn 0.00429861 -0.01092 -0.999931
+vn 0.00429861 -0.01092 -0.999931
+vn -0.00282897 0.000670607 -0.999996
+vn -0.00282897 0.000670607 -0.999996
+vn -0.00282897 0.000670607 -0.999996
+vn 3.96545e-05 1.79364e-05 1
+vn 3.96545e-05 1.79364e-05 1
+vn 3.96545e-05 1.79364e-05 1
+vn 0.00012458 2.83075e-05 1
+vn 0.00012458 2.83075e-05 1
+vn 0.00012458 2.83075e-05 1
+
+# Mesh '<STL_BINARY>' with 200 faces
+g <STL_BINARY>
+usemtl DefaultMaterial
+f  1//1 2//2 3//3
+f  4//4 5//5 6//6
+f  7//7 8//8 9//9
+f  10//10 11//11 12//12
+f  13//13 14//14 15//15
+f  16//16 17//17 18//18
+f  19//19 20//20 21//21
+f  22//22 23//23 24//24
+f  25//25 26//26 27//27
+f  28//28 29//29 30//30
+f  31//31 32//32 33//33
+f  34//34 35//35 36//36
+f  37//37 38//38 39//39
+f  40//40 41//41 42//42
+f  43//43 44//44 45//45
+f  46//46 47//47 48//48
+f  49//49 50//50 51//51
+f  52//52 53//53 54//54
+f  55//55 56//56 57//57
+f  58//58 59//59 60//60
+f  61//61 62//62 63//63
+f  64//64 65//65 66//66
+f  67//67 68//68 69//69
+f  70//70 71//71 72//72
+f  73//73 74//74 75//75
+f  76//76 77//77 78//78
+f  79//79 80//80 81//81
+f  82//82 83//83 84//84
+f  85//85 86//86 87//87
+f  88//88 89//89 90//90
+f  91//91 92//92 93//93
+f  94//94 95//95 96//96
+f  97//97 98//98 99//99
+f  100//100 101//101 102//102
+f  103//103 104//104 105//105
+f  106//106 107//107 108//108
+f  109//109 110//110 111//111
+f  112//112 113//113 114//114
+f  115//115 116//116 117//117
+f  118//118 119//119 120//120
+f  121//121 122//122 123//123
+f  124//124 125//125 126//126
+f  127//127 128//128 129//129
+f  130//130 131//131 132//132
+f  133//133 134//134 135//135
+f  136//136 137//137 138//138
+f  139//139 140//140 141//141
+f  142//142 143//143 144//144
+f  145//145 146//146 147//147
+f  148//148 149//149 150//150
+f  151//151 152//152 153//153
+f  154//154 155//155 156//156
+f  157//157 158//158 159//159
+f  160//160 161//161 162//162
+f  163//163 164//164 165//165
+f  166//166 167//167 168//168
+f  169//169 170//170 171//171
+f  172//172 173//173 174//174
+f  175//175 176//176 177//177
+f  178//178 179//179 180//180
+f  181//181 182//182 183//183
+f  184//184 185//185 186//186
+f  187//187 188//188 189//189
+f  190//190 191//191 192//192
+f  193//193 194//194 195//195
+f  196//196 197//197 198//198
+f  199//199 200//200 201//201
+f  202//202 203//203 204//204
+f  205//205 206//206 207//207
+f  208//208 209//209 210//210
+f  211//211 212//212 213//213
+f  214//214 215//215 216//216
+f  217//217 218//218 219//219
+f  220//220 221//221 222//222
+f  223//223 224//224 225//225
+f  226//226 227//227 228//228
+f  229//229 230//230 231//231
+f  232//232 233//233 234//234
+f  235//235 236//236 237//237
+f  238//238 239//239 240//240
+f  241//241 242//242 243//243
+f  244//244 245//245 246//246
+f  247//247 248//248 249//249
+f  250//250 251//251 252//252
+f  253//253 254//254 255//255
+f  256//256 257//257 258//258
+f  259//259 260//260 261//261
+f  262//262 263//263 264//264
+f  265//265 266//266 267//267
+f  268//268 269//269 270//270
+f  271//271 272//272 273//273
+f  274//274 275//275 276//276
+f  277//277 278//278 279//279
+f  280//280 281//281 282//282
+f  283//283 284//284 285//285
+f  286//286 287//287 288//288
+f  289//289 290//290 291//291
+f  292//292 293//293 294//294
+f  295//295 296//296 297//297
+f  298//298 299//299 300//300
+f  301//301 302//302 303//303
+f  304//304 305//305 306//306
+f  307//307 308//308 309//309
+f  310//310 311//311 312//312
+f  313//313 314//314 315//315
+f  316//316 317//317 318//318
+f  319//319 320//320 321//321
+f  322//322 323//323 324//324
+f  325//325 326//326 327//327
+f  328//328 329//329 330//330
+f  331//331 332//332 333//333
+f  334//334 335//335 336//336
+f  337//337 338//338 339//339
+f  340//340 341//341 342//342
+f  343//343 344//344 345//345
+f  346//346 347//347 348//348
+f  349//349 350//350 351//351
+f  352//352 353//353 354//354
+f  355//355 356//356 357//357
+f  358//358 359//359 360//360
+f  361//361 362//362 363//363
+f  364//364 365//365 366//366
+f  367//367 368//368 369//369
+f  370//370 371//371 372//372
+f  373//373 374//374 375//375
+f  376//376 377//377 378//378
+f  379//379 380//380 381//381
+f  382//382 383//383 384//384
+f  385//385 386//386 387//387
+f  388//388 389//389 390//390
+f  391//391 392//392 393//393
+f  394//394 395//395 396//396
+f  397//397 398//398 399//399
+f  400//400 401//401 402//402
+f  403//403 404//404 405//405
+f  406//406 407//407 408//408
+f  409//409 410//410 411//411
+f  412//412 413//413 414//414
+f  415//415 416//416 417//417
+f  418//418 419//419 420//420
+f  421//421 422//422 423//423
+f  424//424 425//425 426//426
+f  427//427 428//428 429//429
+f  430//430 431//431 432//432
+f  433//433 434//434 435//435
+f  436//436 437//437 438//438
+f  439//439 440//440 441//441
+f  442//442 443//443 444//444
+f  445//445 446//446 447//447
+f  448//448 449//449 450//450
+f  451//451 452//452 453//453
+f  454//454 455//455 456//456
+f  457//457 458//458 459//459
+f  460//460 461//461 462//462
+f  463//463 464//464 465//465
+f  466//466 467//467 468//468
+f  469//469 470//470 471//471
+f  472//472 473//473 474//474
+f  475//475 476//476 477//477
+f  478//478 479//479 480//480
+f  481//481 482//482 483//483
+f  484//484 485//485 486//486
+f  487//487 488//488 489//489
+f  490//490 491//491 492//492
+f  493//493 494//494 495//495
+f  496//496 497//497 498//498
+f  499//499 500//500 501//501
+f  502//502 503//503 504//504
+f  505//505 506//506 507//507
+f  508//508 509//509 510//510
+f  511//511 512//512 513//513
+f  514//514 515//515 516//516
+f  517//517 518//518 519//519
+f  520//520 521//521 522//522
+f  523//523 524//524 525//525
+f  526//526 527//527 528//528
+f  529//529 530//530 531//531
+f  532//532 533//533 534//534
+f  535//535 536//536 537//537
+f  538//538 539//539 540//540
+f  541//541 542//542 543//543
+f  544//544 545//545 546//546
+f  547//547 548//548 549//549
+f  550//550 551//551 552//552
+f  553//553 554//554 555//555
+f  556//556 557//557 558//558
+f  559//559 560//560 561//561
+f  562//562 563//563 564//564
+f  565//565 566//566 567//567
+f  568//568 569//569 570//570
+f  571//571 572//572 573//573
+f  574//574 575//575 576//576
+f  577//577 578//578 579//579
+f  580//580 581//581 582//582
+f  583//583 584//584 585//585
+f  586//586 587//587 588//588
+f  589//589 590//590 591//591
+f  592//592 593//593 594//594
+f  595//595 596//596 597//597
+f  598//598 599//599 600//600
+
diff --git a/python/joltsim/assets/franka_panda/panda.urdf b/python/joltsim/assets/franka_panda/panda.urdf
new file mode 100644
index 0000000..abb3b2e
--- /dev/null
+++ b/python/joltsim/assets/franka_panda/panda.urdf
@@ -0,0 +1,338 @@
+<?xml version="1.0" ?>
+<!-- =================================================================================== -->
+<!-- |    This document was autogenerated by xacro from panda_arm_hand.urdf.xacro      | -->
+<!-- |    EDITING THIS FILE BY HAND IS NOT RECOMMENDED                                 | -->
+<!-- =================================================================================== -->
+<robot name="panda" xmlns:xacro="http://www.ros.org/wiki/xacro">
+  <link name="panda_link0">
+  	<inertial>
+      <origin rpy="0 0 0" xyz="0 0 0.05"/>
+       <mass value="2.9"/>
+       <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
+    </inertial>
+    <visual>
+      <geometry>
+        <mesh filename="package://meshes/collision/link0.obj"/>
+      </geometry>
+      <material name="panda_white">
+    		<color rgba="1. 1. 1. 1."/>
+  		</material>
+    </visual>
+    <collision>
+      <geometry>
+        <mesh filename="package://meshes/collision/link0.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </collision>
+  </link>
+  <link name="panda_link1">
+  	<inertial>
+      <origin rpy="0 0 0" xyz="0 -0.04 -0.05"/>
+       <mass value="2.7"/>
+       <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
+    </inertial>
+    <visual>
+      <geometry>
+        <mesh filename="package://meshes/visual/link1.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </visual>
+    <collision>
+      <geometry>
+        <mesh filename="package://meshes/collision/link1.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </collision>
+  </link>
+  <joint name="panda_joint1" type="revolute">
+    <safety_controller k_position="100.0" k_velocity="40.0" soft_lower_limit="-2.8973" soft_upper_limit="2.8973"/>
+    <origin rpy="0 0 0" xyz="0 0 0.333"/>
+    <parent link="panda_link0"/>
+    <child link="panda_link1"/>
+    <axis xyz="0 0 1"/>
+    <limit effort="87" lower="-2.9671" upper="2.9671" velocity="2.1750"/>
+  </joint>
+  <link name="panda_link2">
+  	<inertial>
+      <origin rpy="0 0 0" xyz="0 -0.04 0.06"/>
+       <mass value="2.73"/>
+       <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
+    </inertial>
+    <visual>
+      <geometry>
+        <mesh filename="package://meshes/visual/link2.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </visual>
+    <collision>
+      <geometry>
+        <mesh filename="package://meshes/collision/link2.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </collision>
+  </link>
+  <joint name="panda_joint2" type="revolute">
+    <safety_controller k_position="100.0" k_velocity="40.0" soft_lower_limit="-1.7628" soft_upper_limit="1.7628"/>
+    <origin rpy="-1.57079632679 0 0" xyz="0 0 0"/>
+    <parent link="panda_link1"/>
+    <child link="panda_link2"/>
+    <axis xyz="0 0 1"/>
+    <limit effort="87" lower="-1.8326" upper="1.8326" velocity="2.1750"/>
+  </joint>
+  <link name="panda_link3">
+	  <inertial>
+      <origin rpy="0 0 0" xyz="0.01 0.01 -0.05"/>
+       <mass value="2.04"/>
+       <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
+    </inertial>
+    <visual>
+      <geometry>
+        <mesh filename="package://meshes/visual/link3.obj"/>
+      </geometry>
+      <material name="panda_red">
+    		<color rgba="1. 1. 1. 1."/>
+  		</material>
+    </visual>
+    <collision>
+      <geometry>
+        <mesh filename="package://meshes/collision/link3.obj"/>
+      </geometry>
+    </collision>
+  </link>
+  <joint name="panda_joint3" type="revolute">
+    <safety_controller k_position="100.0" k_velocity="40.0" soft_lower_limit="-2.8973" soft_upper_limit="2.8973"/>
+    <origin rpy="1.57079632679 0 0" xyz="0 -0.316 0"/>
+    <parent link="panda_link2"/>
+    <child link="panda_link3"/>
+    <axis xyz="0 0 1"/>
+    <limit effort="87" lower="-2.9671" upper="2.9671" velocity="2.1750"/>
+  </joint>
+  <link name="panda_link4">
+  	<inertial>
+      <origin rpy="0 0 0" xyz="-0.03 0.03 0.02"/>
+       <mass value="2.08"/>
+       <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
+    </inertial>
+    <visual>
+      <geometry>
+        <mesh filename="package://meshes/visual/link4.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </visual>
+    <collision>
+      <geometry>
+        <mesh filename="package://meshes/collision/link4.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </collision>
+  </link>
+  <joint name="panda_joint4" type="revolute">
+    <safety_controller k_position="100.0" k_velocity="40.0" soft_lower_limit="-3.0718" soft_upper_limit="-0.0698"/>
+    <origin rpy="1.57079632679 0 0" xyz="0.0825 0 0"/>
+    <parent link="panda_link3"/>
+    <child link="panda_link4"/>
+    <axis xyz="0 0 1"/>
+    <limit effort="87" lower="-3.1416" upper="0.0" velocity="2.1750"/>
+  </joint>
+  <link name="panda_link5">
+  	<inertial>
+      <origin rpy="0 0 0" xyz="0 0.04 -0.12"/>
+       <mass value="3"/>
+       <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
+    </inertial>
+    <visual>
+      <geometry>
+        <mesh filename="package://meshes/visual/link5.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </visual>
+    <collision>
+      <geometry>
+        <mesh filename="package://meshes/collision/link5.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </collision>
+  </link>
+  <joint name="panda_joint5" type="revolute">
+    <safety_controller k_position="100.0" k_velocity="40.0" soft_lower_limit="-2.8973" soft_upper_limit="2.8973"/>
+    <origin rpy="-1.57079632679 0 0" xyz="-0.0825 0.384 0"/>
+    <parent link="panda_link4"/>
+    <child link="panda_link5"/>
+    <axis xyz="0 0 1"/>
+    <limit effort="12" lower="-2.9671" upper="2.9671" velocity="2.6100"/>
+  </joint>
+  <link name="panda_link6">
+  	<inertial>
+      <origin rpy="0 0 0" xyz="0.04 0 0"/>
+       <mass value="1.3"/>
+       <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
+    </inertial>
+    <visual>
+      <geometry>
+        <mesh filename="package://meshes/visual/link6.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </visual>
+    <collision>
+      <geometry>
+        <mesh filename="package://meshes/collision/link6.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </collision>
+  </link>
+  <joint name="panda_joint6" type="revolute">
+    <safety_controller k_position="100.0" k_velocity="40.0" soft_lower_limit="-0.0175" soft_upper_limit="3.7525"/>
+    <origin rpy="1.57079632679 0 0" xyz="0 0 0"/>
+    <parent link="panda_link5"/>
+    <child link="panda_link6"/>
+    <axis xyz="0 0 1"/>
+    <limit effort="12" lower="-0.0873" upper="3.8223" velocity="2.6100"/>
+  </joint>
+  <link name="panda_link7">
+  	<inertial>
+      <origin rpy="0 0 0" xyz="0 0 0.08"/>
+       <mass value=".2"/>
+       <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
+    </inertial>
+    <visual>
+      <geometry>
+        <mesh filename="package://meshes/collision/link7.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </visual>
+    <collision>
+      <geometry>
+        <mesh filename="package://meshes/collision/link7.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </collision>
+  </link>
+  <joint name="panda_joint7" type="revolute">
+    <safety_controller k_position="100.0" k_velocity="40.0" soft_lower_limit="-2.8973" soft_upper_limit="2.8973"/>
+    <origin rpy="1.57079632679 0 0" xyz="0.088 0 0"/>
+    <parent link="panda_link6"/>
+    <child link="panda_link7"/>
+    <axis xyz="0 0 1"/>
+    <limit effort="12" lower="-2.9671" upper="2.9671" velocity="2.6100"/>
+  </joint>
+  <link name="panda_link8">
+  	 <inertial>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+       <mass value="0.0"/>
+       <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
+    </inertial>
+  </link>
+  <joint name="panda_joint8" type="fixed">
+    <origin rpy="0 0 0" xyz="0 0 0.107"/>
+    <parent link="panda_link7"/>
+    <child link="panda_link8"/>
+    <axis xyz="0 0 0"/>
+  </joint>
+  <joint name="panda_hand_joint" type="fixed">
+    <parent link="panda_link8"/>
+    <child link="panda_hand"/>
+    <origin rpy="0 0 -0.785398163397" xyz="0 0 0"/>
+  </joint>
+  <link name="panda_hand">
+  	<inertial>
+      <origin rpy="0 0 0" xyz="0 0 0.04"/>
+       <mass value=".81"/>
+       <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
+    </inertial>
+    <visual>
+      <geometry>
+        <mesh filename="package://meshes/visual/hand.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </visual>
+    <collision>
+      <geometry>
+        <mesh filename="package://meshes/collision/hand.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </collision>
+  </link>
+  <link name="panda_leftfinger">
+       <contact>
+      <friction_anchor/>
+      <stiffness value="30000.0"/>
+      <damping value="1000.0"/>
+      <spinning_friction value="0.1"/>
+      <lateral_friction value="1.0"/>
+    </contact>
+  	<inertial>
+      <origin rpy="0 0 0" xyz="0 0.01 0.02"/>
+       <mass value="0.1"/>
+       <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
+    </inertial>
+    <visual>
+      <geometry>
+        <mesh filename="package://meshes/visual/finger.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </visual>
+    <collision>
+      <geometry>
+        <mesh filename="package://meshes/collision/finger.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </collision>
+  </link>
+  <link name="panda_rightfinger">
+        <contact>
+      <friction_anchor/>
+      <stiffness value="30000.0"/>
+      <damping value="1000.0"/>
+      <spinning_friction value="0.1"/>
+      <lateral_friction value="1.0"/>
+    </contact>
+
+  	<inertial>
+      <origin rpy="0 0 0" xyz="0 -0.01 0.02"/>
+       <mass value="0.1"/>
+       <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
+    </inertial>
+    <visual>
+      <origin rpy="0 0 3.14159265359" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="package://meshes/visual/finger.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </visual>
+    <collision>
+      <origin rpy="0 0 3.14159265359" xyz="0 0 0"/>
+      <geometry>
+        <mesh filename="package://meshes/collision/finger.obj"/>
+      </geometry>
+      <material name="panda_white"/>
+    </collision>
+  </link>
+  <joint name="panda_finger_joint1" type="prismatic">
+    <parent link="panda_hand"/>
+    <child link="panda_leftfinger"/>
+    <origin rpy="0 0 0" xyz="0 0 0.0584"/>
+    <axis xyz="0 1 0"/>
+    <limit effort="20" lower="0.0" upper="0.04" velocity="0.2"/>
+  </joint>
+  <joint name="panda_finger_joint2" type="prismatic">
+    <parent link="panda_hand"/>
+    <child link="panda_rightfinger"/>
+    <origin rpy="0 0 0" xyz="0 0 0.0584"/>
+    <axis xyz="0 -1 0"/>
+    <limit effort="20" lower="0.0" upper="0.04" velocity="0.2"/>
+    <mimic joint="panda_finger_joint1"/>
+  </joint>
+   <link name="panda_grasptarget">
+ <inertial>
+      <origin rpy="0 0 0" xyz="0 0 0"/>
+       <mass value="0.0"/>
+       <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
+    </inertial>
+   </link>
+   <joint name="panda_grasptarget_hand" type="fixed">
+    <parent link="panda_hand"/>
+    <child link="panda_grasptarget"/>
+    <origin rpy="0 0 0" xyz="0 0 0.105"/>
+  </joint>
+  
+</robot>
diff --git a/python/joltsim/assets/mjcf/ant.xml b/python/joltsim/assets/mjcf/ant.xml
new file mode 100644
index 0000000..311d96f
--- /dev/null
+++ b/python/joltsim/assets/mjcf/ant.xml
@@ -0,0 +1,71 @@
+<mujoco model="ant">
+  <compiler angle="degree" coordinate="local" inertiafromgeom="true"/>
+  <option integrator="RK4" timestep="0.01"/>
+  <custom>
+    <numeric data="0.0 0.0 0.55 1.0 0.0 0.0 0.0 0.0 1.0 0.0 -1.0 0.0 -1.0 0.0 1.0" name="init_qpos"/>
+  </custom>
+  <default>
+    <joint armature="1" damping="1" limited="true"/>
+    <geom conaffinity="0" condim="3" density="5.0" friction="1.5 0.1 0.1" margin="0.01" rgba="0.8 0.6 0.4 1"/>
+  </default>
+  <worldbody>
+    <body name="torso" pos="0 0 0.75">
+      <geom name="torso_geom" pos="0 0 0" size="0.25" type="sphere"/>
+      <!--joint armature="0" damping="0" limited="false" margin="0.01" name="root" pos="0 0 0" type="free"/-->
+      <body name="front_left_leg" pos="0 0 0">
+        <geom fromto="0.0 0.0 0.0 0.2 0.2 0.0" name="aux_1_geom" size="0.08" type="capsule" rgba=".8 .5 .3 1"/>
+        <body name="aux_1" pos="0.2 0.2 0">
+          <joint axis="0 0 1" name="hip_1" pos="0.0 0.0 0.0" range="-40 40" type="hinge"/>
+          <geom fromto="0.0 0.0 0.0 0.2 0.2 0.0" name="left_leg_geom" size="0.08" type="capsule" rgba=".8 .5 .3 1"/>
+          <body pos="0.2 0.2 0" name="front_left_foot">
+            <joint axis="-1 1 0" name="ankle_1" pos="0.0 0.0 0.0" range="30 100" type="hinge"/>
+            <geom fromto="0.0 0.0 0.0 0.4 0.4 0.0" name="left_ankle_geom" size="0.08" type="capsule" rgba=".8 .5 .3 1"/>
+          </body>
+        </body>
+      </body>
+      <body name="front_right_leg" pos="0 0 0">
+        <geom fromto="0.0 0.0 0.0 -0.2 0.2 0.0" name="aux_2_geom" size="0.08" type="capsule"/>
+        <body name="aux_2" pos="-0.2 0.2 0">
+          <joint axis="0 0 1" name="hip_2" pos="0.0 0.0 0.0" range="-40 40" type="hinge"/>
+          <geom fromto="0.0 0.0 0.0 -0.2 0.2 0.0" name="right_leg_geom" size="0.08" type="capsule"/>
+          <body pos="-0.2 0.2 0" name="front_right_foot">
+            <joint axis="1 1 0" name="ankle_2" pos="0.0 0.0 0.0" range="-100 -30" type="hinge"/>
+            <geom fromto="0.0 0.0 0.0 -0.4 0.4 0.0" name="right_ankle_geom" size="0.08" type="capsule"/>
+          </body>
+        </body>
+      </body>
+      <body name="left_back_leg" pos="0 0 0">
+        <geom fromto="0.0 0.0 0.0 -0.2 -0.2 0.0" name="aux_3_geom" size="0.08" type="capsule"/>
+        <body name="aux_3" pos="-0.2 -0.2 0">
+          <joint axis="0 0 1" name="hip_3" pos="0.0 0.0 0.0" range="-40 40" type="hinge"/>
+          <geom fromto="0.0 0.0 0.0 -0.2 -0.2 0.0" name="back_leg_geom" size="0.08" type="capsule"/>
+          <body pos="-0.2 -0.2 0" name="left_back_foot">
+            <joint axis="-1 1 0" name="ankle_3" pos="0.0 0.0 0.0" range="-100 -30" type="hinge"/>
+            <geom fromto="0.0 0.0 0.0 -0.4 -0.4 0.0" name="third_ankle_geom" size="0.08" type="capsule"/>
+          </body>
+        </body>
+      </body>
+      <body name="right_back_leg" pos="0 0 0">
+        <geom fromto="0.0 0.0 0.0 0.2 -0.2 0.0" name="aux_4_geom" size="0.08" type="capsule" rgba=".8 .5 .3 1"/>
+        <body name="aux_4" pos="0.2 -0.2 0">
+          <joint axis="0 0 1" name="hip_4" pos="0.0 0.0 0.0" range="-40 40" type="hinge"/>
+          <geom fromto="0.0 0.0 0.0 0.2 -0.2 0.0" name="rightback_leg_geom" size="0.08" type="capsule" rgba=".8 .5 .3 1"/>
+          <body pos="0.2 -0.2 0" name="right_back_foot">
+            <joint axis="1 1 0" name="ankle_4" pos="0.0 0.0 0.0" range="30 100" type="hinge"/>
+            <geom fromto="0.0 0.0 0.0 0.4 -0.4 0.0" name="fourth_ankle_geom" size="0.08" type="capsule" rgba=".8 .5 .3 1"/>
+          </body>
+        </body>
+      </body>
+    </body>
+  </worldbody>
+  <actuator>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" joint="hip_4" gear="150"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" joint="ankle_4" gear="150"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" joint="hip_1" gear="150"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" joint="ankle_1" gear="150"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" joint="hip_2" gear="150"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" joint="ankle_2" gear="150"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" joint="hip_3" gear="150"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" joint="ankle_3" gear="150"/>
+  </actuator>
+</mujoco>
diff --git a/python/joltsim/assets/mjcf/half_cheetah.xml b/python/joltsim/assets/mjcf/half_cheetah.xml
new file mode 100644
index 0000000..418eef5
--- /dev/null
+++ b/python/joltsim/assets/mjcf/half_cheetah.xml
@@ -0,0 +1,88 @@
+<!-- Cheetah Model
+
+    The state space is populated with joints in the order that they are
+    defined in this file. The actuators also operate on joints.
+
+    State-Space (name/joint/parameter):
+        - rootx     slider      position (m)
+        - rootz     slider      position (m)
+        - rooty     hinge       angle (rad)
+        - bthigh    hinge       angle (rad)
+        - bshin     hinge       angle (rad)
+        - bfoot     hinge       angle (rad)
+        - fthigh    hinge       angle (rad)
+        - fshin     hinge       angle (rad)
+        - ffoot     hinge       angle (rad)
+        - rootx     slider      velocity (m/s)
+        - rootz     slider      velocity (m/s)
+        - rooty     hinge       angular velocity (rad/s)
+        - bthigh    hinge       angular velocity (rad/s)
+        - bshin     hinge       angular velocity (rad/s)
+        - bfoot     hinge       angular velocity (rad/s)
+        - fthigh    hinge       angular velocity (rad/s)
+        - fshin     hinge       angular velocity (rad/s)
+        - ffoot     hinge       angular velocity (rad/s)
+
+    Actuators (name/actuator/parameter):
+        - bthigh    hinge       torque (N m)
+        - bshin     hinge       torque (N m)
+        - bfoot     hinge       torque (N m)
+        - fthigh    hinge       torque (N m)
+        - fshin     hinge       torque (N m)
+        - ffoot     hinge       torque (N m)
+
+-->
+<mujoco model="cheetah">
+  <compiler angle="radian" coordinate="local" inertiafromgeom="true" settotalmass="14"/>
+  <default>
+    <joint armature=".1" damping=".01" limited="true" solimplimit="0 .8 .03" solreflimit=".02 1" stiffness="8"/>
+    <geom conaffinity="0" condim="3" contype="1" friction="0.8 .1 .1" rgba="0.8 0.6 .4 1" solimp="0.0 0.8 0.01" solref="0.02 1"/>
+    <motor ctrllimited="true" ctrlrange="-1 1"/>
+  </default>
+  <size nstack="300000" nuser_geom="1"/>
+  <option gravity="0 0 -9.81" timestep="0.01"/>
+  <worldbody>
+    <body name="torso" pos="0 0 .7">
+      <joint armature="0" axis="1 0 0" damping="0" limited="false" name="ignorex" pos="0 0 0" stiffness="0" type="slide"/>
+      <joint armature="0" axis="0 0 1" damping="0" limited="false" name="ignorez" pos="0 0 0" stiffness="0" type="slide"/>
+      <joint armature="0" axis="0 1 0" damping="0" limited="false" name="ignorey" pos="0 0 0" stiffness="0" type="hinge"/>
+      <geom fromto="-.5 0 0 .5 0 0" name="torso" size="0.046" type="capsule"/>
+      <geom axisangle="0 1 0 .87" name="head" pos=".6 0 .1" size="0.046 .15" type="capsule"/>
+      <!-- <site name='tip'  pos='.15 0 .11'/>-->
+      <body name="bthigh" pos="-.5 0 0">
+        <joint axis="0 1 0" damping="6" name="bthigh" pos="0 0 0" range="-.52 1.05" stiffness="240" type="hinge"/>
+        <geom axisangle="0 1 0 -3.8" name="bthigh" pos=".1 0 -.13" size="0.046 .145" type="capsule"/>
+        <body name="bshin" pos=".16 0 -.25">
+          <joint axis="0 1 0" damping="4.5" name="bshin" pos="0 0 0" range="-.785 .785" stiffness="180" type="hinge"/>
+          <geom axisangle="0 1 0 -2.03" name="bshin" pos="-.14 0 -.07" rgba="0.9 0.6 0.6 1" size="0.046 .15" type="capsule"/>
+          <body name="bfoot" pos="-.28 0 -.14">
+            <joint axis="0 1 0" damping="3" name="bfoot" pos="0 0 0" range="-.4 .785" stiffness="120" type="hinge"/>
+            <geom axisangle="0 1 0 -.27" name="bfoot" pos=".03 0 -.097" rgba="0.9 0.6 0.6 1" size="0.046 .094" type="capsule"/>
+            <inertial mass="10"/>
+          </body>
+        </body>
+      </body>
+      <body name="fthigh" pos=".5 0 0">
+        <joint axis="0 1 0" damping="4.5" name="fthigh" pos="0 0 0" range="-1.5 0.8" stiffness="180" type="hinge"/>
+        <geom axisangle="0 1 0 .52" name="fthigh" pos="-.07 0 -.12" size="0.046 .133" type="capsule"/>
+        <body name="fshin" pos="-.14 0 -.24">
+          <joint axis="0 1 0" damping="3" name="fshin" pos="0 0 0" range="-1.2 1.1" stiffness="120" type="hinge"/>
+          <geom axisangle="0 1 0 -.6" name="fshin" pos=".065 0 -.09" rgba="0.9 0.6 0.6 1" size="0.046 .106" type="capsule"/>
+          <body name="ffoot" pos=".13 0 -.18">
+            <joint axis="0 1 0" damping="1.5" name="ffoot" pos="0 0 0" range="-3.1 -0.3" stiffness="60" type="hinge"/>
+            <geom axisangle="0 1 0 -.6" name="ffoot" pos=".045 0 -.07" rgba="0.9 0.6 0.6 1" size="0.046 .07" type="capsule"/>
+            <inertial mass="10"/>
+          </body>
+        </body>
+      </body>
+    </body>
+  </worldbody>
+  <actuator>
+    <motor gear="120" joint="bthigh" name="bthigh"/>
+    <motor gear="90" joint="bshin" name="bshin"/>
+    <motor gear="60" joint="bfoot" name="bfoot"/>
+    <motor gear="120" joint="fthigh" name="fthigh"/>
+    <motor gear="60" joint="fshin" name="fshin"/>
+    <motor gear="30" joint="ffoot" name="ffoot"/>
+  </actuator>
+</mujoco>
diff --git a/python/joltsim/assets/mjcf/hopper.xml b/python/joltsim/assets/mjcf/hopper.xml
new file mode 100644
index 0000000..0771603
--- /dev/null
+++ b/python/joltsim/assets/mjcf/hopper.xml
@@ -0,0 +1,39 @@
+<mujoco model="hopper">
+  <compiler angle="degree" coordinate="global" inertiafromgeom="true"/>
+  <default>
+    <joint armature="1" damping="1" limited="true"/>
+    <geom conaffinity="1" condim="1" contype="1" margin="0.001" friction="0.8 .1 .1" material="geom" rgba="0.8 0.6 .4 1" solimp=".8 .8 .01" solref=".02 1"/>
+    <motor ctrllimited="true" ctrlrange="-.4 .4"/>
+  </default>
+  <option integrator="RK4" timestep="0.002"/>
+  <worldbody>
+    <!-- CHANGE: body pos="" deleted for all bodies (you can also set pos="0 0 0", it works)
+    Interpretation of body pos="" depends on coordinate="global" above.
+    Bullet doesn't support global coordinates in bodies, little motivation to fix this, as long as it works without pos="" as well.
+    After this change, Hopper still loads and works in MuJoCo simulator.
+    -->
+    <body name="torso">
+      <joint armature="0" axis="1 0 0" damping="0" limited="false" name="ignore1" pos="0 0 0" stiffness="0" type="slide"/>
+      <joint armature="0" axis="0 0 1" damping="0" limited="false" name="ignore2" pos="0 0 0" ref="1.25" stiffness="0" type="slide"/>
+      <joint armature="0" axis="0 1 0" damping="0" limited="false" name="ignore3" pos="0 0 0" stiffness="0" type="hinge"/>
+      <geom fromto="0 0 1.45 0 0 1.05" name="torso_geom" size="0.05" type="capsule"/>
+      <body name="thigh">
+        <joint axis="0 -1 0" name="thigh_joint" pos="0 0 1.05" range="-150 0" type="hinge"/>
+        <geom fromto="0 0 1.05 0 0 0.6" name="thigh_geom" size="0.05" type="capsule"/>
+        <body name="leg">
+          <joint axis="0 -1 0" name="leg_joint" pos="0 0 0.6" range="-150 0" type="hinge"/>
+          <geom fromto="0 0 0.6 0 0 0.1" name="leg_geom" size="0.04" type="capsule"/>
+          <body name="foot">
+            <joint axis="0 -1 0" name="foot_joint" pos="0 0 0.1" range="-45 45" type="hinge"/>
+            <geom fromto="-0.13 0 0.1 0.26 0 0.1" name="foot_geom" size="0.06" type="capsule"/>
+          </body>
+        </body>
+      </body>
+    </body>
+  </worldbody>
+  <actuator>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" gear="200.0" joint="thigh_joint"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" gear="200.0" joint="leg_joint"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" gear="200.0" joint="foot_joint"/>
+  </actuator>
+</mujoco>
diff --git a/python/joltsim/assets/mjcf/humanoid.xml b/python/joltsim/assets/mjcf/humanoid.xml
new file mode 100644
index 0000000..2ed2f55
--- /dev/null
+++ b/python/joltsim/assets/mjcf/humanoid.xml
@@ -0,0 +1,130 @@
+<mujoco model='humanoid'>
+    <compiler inertiafromgeom='true' angle='degree'/>
+
+    <default>
+        <joint limited='true' damping='1' armature='0' />
+        <geom contype='1' conaffinity='1' condim='1' rgba='0.8 0.6 .4 1'
+        	margin="0.001" solref=".02 1" solimp=".8 .8 .01" material="geom"/>
+        <motor ctrlrange='-.4 .4' ctrllimited='true'/>
+    </default>
+
+    <option timestep='0.002' iterations="50" solver="PGS">
+        <flag energy="enable"/>
+    </option>
+
+    <visual>
+        <map fogstart="3" fogend="5" force="0.1"/>
+        <quality shadowsize="2048"/>
+    </visual>
+
+    <asset>
+        <texture type="skybox" builtin="gradient" width="100" height="100" rgb1=".4 .6 .8" 
+            rgb2="0 0 0"/>  
+        <texture name="texgeom" type="cube" builtin="flat" mark="cross" width="127" height="1278" 
+            rgb1="0.8 0.6 0.4" rgb2="0.8 0.6 0.4" markrgb="1 1 1" random="0.01"/>  
+        <texture name="texplane" type="2d" builtin="checker" rgb1=".2 .3 .4" rgb2=".1 0.15 0.2" 
+            width="100" height="100"/>  
+
+        <material name='MatPlane' reflectance='0.5' texture="texplane" texrepeat="1 1" texuniform="true"/>
+        <material name='geom' texture="texgeom" texuniform="true"/>
+    </asset>
+
+    <worldbody>
+        <geom name='floor' pos='0 0 0' size='10 10 0.125' type='plane' material="MatPlane" condim='3'/>
+
+        <body name='torso' pos='0 0 1.4'>
+            <light mode='trackcom' directional='false' diffuse='.8 .8 .8' specular='0.3 0.3 0.3' pos='0 0 4.0' dir='0 0 -1'/>
+
+            
+            <geom name='torso1' type='capsule' fromto='0 -.07 0 0 .07 0'  size='0.07' />
+            <geom name='head' type='sphere' pos='0 0 .19' size='.09'/>
+            <geom name='uwaist' type='capsule' fromto='-.01 -.06 -.12 -.01 .06 -.12' size='0.06'/>
+            <body name='lwaist' pos='-.01 0 -0.260' quat='1.000 0 -0.002 0' >
+                <geom name='lwaist' type='capsule' fromto='0 -.06 0 0 .06 0'  size='0.06' />
+                <joint name='abdomen_z' type='hinge' pos='0 0 0.065' axis='0 0 1' range='-45 45' damping='5' stiffness='20' armature='0.02' />
+                <joint name='abdomen_y' type='hinge' pos='0 0 0.065' axis='0 1 0' range='-75 30' damping='5' stiffness='10' armature='0.02' />
+                <body name='pelvis' pos='0 0 -0.165' quat='1.000 0 -0.002 0' >
+                    <joint name='abdomen_x' type='hinge' pos='0 0 0.1' axis='1 0 0' range='-35 35' damping='5' stiffness='10' armature='0.02' />
+                    <geom name='butt' type='capsule' fromto='-.02 -.07 0 -.02 .07 0'  size='0.09' />
+                    <body name='right_thigh' pos='0 -0.1 -0.04' >
+                        <joint name='right_hip_x' type='hinge' pos='0 0 0' axis='1 0 0' range='-25 5'   damping='5' stiffness='10' armature='0.01' />
+                        <joint name='right_hip_z' type='hinge' pos='0 0 0' axis='0 0 1' range='-60 35'  damping='5' stiffness='10' armature='0.01' />
+                        <joint name='right_hip_y' type='hinge' pos='0 0 0' axis='0 1 0' range='-110 20' damping='5' stiffness='20' armature='0.0080' />
+                        <geom name='right_thigh1' type='capsule' fromto='0 0 0 0 0.01 -.34'  size='0.06' />
+                        <body name='right_shin' pos='0 0.01 -0.403' >
+                            <joint name='right_knee' type='hinge' pos='0 0 .02' axis='0 -1 0' range='-160 -2' armature='0.0060' />
+                            <geom name='right_shin1' type='capsule' fromto='0 0 0 0 0 -.3'   size='0.049' />
+                            <body name='right_foot' pos='0 0 -.39' >
+                                <joint name='right_ankle_y' type='hinge' pos='0 0 0.08' axis='0 1 0'   range='-50 50' stiffness='4' armature='0.0008' />
+                                <joint name='right_ankle_x' type='hinge' pos='0 0 0.04' axis='1 0 0.5' range='-50 50' stiffness='1'  armature='0.0006' />
+                                <geom name='right_foot_cap1' type='capsule' fromto='-.07 -0.02 0 0.14 -0.04 0'  size='0.027' />
+                                <geom name='right_foot_cap2' type='capsule' fromto='-.07 0 0 0.14  0.02 0'  size='0.027' />
+                            </body>
+                        </body>
+                    </body>
+                    <body name='left_thigh' pos='0 0.1 -0.04' >
+                        <joint name='left_hip_x' type='hinge' pos='0 0 0' axis='-1 0 0' range='-25 5'  damping='5' stiffness='10' armature='0.01' />
+                        <joint name='left_hip_z' type='hinge' pos='0 0 0' axis='0 0 -1' range='-60 35' damping='5' stiffness='10' armature='0.01' />
+                        <joint name='left_hip_y' type='hinge' pos='0 0 0' axis='0 1 0' range='-120 20' damping='5' stiffness='20' armature='0.01' />
+                        <geom name='left_thigh1' type='capsule' fromto='0 0 0 0 -0.01 -.34'  size='0.06' />
+                        <body name='left_shin' pos='0 -0.01 -0.403' >
+                            <joint name='left_knee' type='hinge' pos='0 0 .02' axis='0 -1 0' range='-160 -2' stiffness='1' armature='0.0060' />
+                            <geom name='left_shin1' type='capsule' fromto='0 0 0 0 0 -.3'   size='0.049' />
+                            <body name='left_foot' pos='0 0 -.39' >
+                                <joint name='left_ankle_y' type='hinge' pos='0 0 0.08' axis='0 1 0'   range='-50 50'  stiffness='4' armature='0.0008' />
+                                <joint name='left_ankle_x' type='hinge' pos='0 0 0.04' axis='1 0 0.5' range='-50 50'  stiffness='1'  armature='0.0006' />
+                                <geom name='left_foot_cap1' type='capsule' fromto='-.07 0.02 0 0.14 0.04 0'  size='0.027' />
+                                <geom name='left_foot_cap2' type='capsule' fromto='-.07 0 0 0.14  -0.02 0'  size='0.027' />
+                            </body>
+                        </body>
+                    </body>
+                </body>
+            </body>
+            <body name='right_upper_arm' pos='0 -0.17 0.06' >
+                <joint name='right_shoulder1' type='hinge' pos='0 0 0' axis='2 1 1'  range='-85 60' stiffness='1' armature='0.0068' />
+                <joint name='right_shoulder2' type='hinge' pos='0 0 0' axis='0 -1 1' range='-85 60' stiffness='1'  armature='0.0051' />
+                <geom name='right_uarm1' type='capsule' fromto='0 0 0 .16 -.16 -.16'  size='0.04 0.16' />
+                <body name='right_lower_arm' pos='.18 -.18 -.18' >
+                    <joint name='right_elbow' type='hinge' pos='0 0 0' axis='0 -1 1' range='-90 50'  stiffness='0' armature='0.0028' />
+                    <geom name='right_larm' type='capsule' fromto='0.01 0.01 0.01 .17 .17 .17'  size='0.031' />
+                    <geom name='right_hand' type='sphere' pos='.18 .18 .18'  size='0.04'/>
+                </body>
+            </body>
+            <body name='left_upper_arm' pos='0 0.17 0.06' >
+                <joint name='left_shoulder1' type='hinge' pos='0 0 0' axis='2 -1 1' range='-60 85' stiffness='1' armature='0.0068' />
+                <joint name='left_shoulder2' type='hinge' pos='0 0 0' axis='0 1 1' range='-60 85'  stiffness='1' armature='0.0051' />
+                <geom name='left_uarm1' type='capsule' fromto='0 0 0 .16 .16 -.16'  size='0.04 0.16' />
+                <body name='left_lower_arm' pos='.18 .18 -.18' >
+                    <joint name='left_elbow' type='hinge' pos='0 0 0' axis='0 -1 -1' range='-90 50' stiffness='0' armature='0.0028' />
+                    <geom name='left_larm' type='capsule' fromto='0.01 -0.01 0.01 .17 -.17 .17'  size='0.031' />
+                    <geom name='left_hand' type='sphere' pos='.18 -.18 .18'  size='0.04'/>
+                </body>
+            </body>
+        </body>
+    </worldbody>
+
+    <actuator>
+        <motor name='abdomen_y'       gear='200' joint='abdomen_y' />
+        <motor name='abdomen_z'       gear='200' joint='abdomen_z' />
+        <motor name='abdomen_x'       gear='200' joint='abdomen_x' />
+        <motor name='right_hip_x'     gear='200' joint='right_hip_x' />
+        <motor name='right_hip_z'     gear='200' joint='right_hip_z' />
+        <motor name='right_hip_y'     gear='600' joint='right_hip_y' />
+        <motor name='right_knee'      gear='400' joint='right_knee' />
+        <motor name='right_ankle_x'   gear='100' joint='right_ankle_x' />
+        <motor name='right_ankle_y'   gear='100' joint='right_ankle_y' />
+        <motor name='left_hip_x'      gear='200' joint='left_hip_x' />
+        <motor name='left_hip_z'      gear='200' joint='left_hip_z' />
+        <motor name='left_hip_y'      gear='600' joint='left_hip_y' />
+        <motor name='left_knee'       gear='400' joint='left_knee' />
+        <motor name='left_ankle_x'    gear='100' joint='left_ankle_x' />
+        <motor name='left_ankle_y'    gear='100' joint='left_ankle_y' />
+        <motor name='right_shoulder1' gear='100' joint='right_shoulder1' />
+        <motor name='right_shoulder2' gear='100' joint='right_shoulder2' />
+        <motor name='right_elbow'     gear='200' joint='right_elbow' />
+        <motor name='left_shoulder1'  gear='100' joint='left_shoulder1' />
+        <motor name='left_shoulder2'  gear='100' joint='left_shoulder2' />
+        <motor name='left_elbow'      gear='200' joint='left_elbow' />
+    </actuator>
+
+</mujoco>
diff --git a/python/joltsim/assets/mjcf/license.txt b/python/joltsim/assets/mjcf/license.txt
new file mode 100644
index 0000000..7ee0704
--- /dev/null
+++ b/python/joltsim/assets/mjcf/license.txt
@@ -0,0 +1,11 @@
+Mujoco models
+This work is derived from MuJuCo models used under the following license:
+
+This file is part of MuJoCo.     
+Copyright 2009-2015 Roboti LLC.	
+Mujoco		:: Advanced physics simulation engine
+Source		: www.roboti.us
+Version		: 1.31
+Released 	: 23Apr16
+Author		:: Vikash Kumar
+Contacts 	: kumar@roboti.us
diff --git a/python/joltsim/assets/mjcf/walker2d.xml b/python/joltsim/assets/mjcf/walker2d.xml
new file mode 100644
index 0000000..f1905c0
--- /dev/null
+++ b/python/joltsim/assets/mjcf/walker2d.xml
@@ -0,0 +1,52 @@
+<mujoco model="walker2d">
+  <compiler angle="degree" coordinate="global" inertiafromgeom="true"/>
+  <default>
+    <joint armature="0.01" damping=".1" limited="true"/>
+    <geom conaffinity="0" condim="3" contype="1" density="1000" friction="0.8 .1 .1" rgba="0.8 0.6 .4 1"/>
+  </default>
+  <option integrator="RK4" timestep="0.002"/>
+  <worldbody>
+    <!-- CHANGES: see hopper.xml -->
+    <body name="torso">
+      <joint armature="0" axis="1 0 0" damping="0" limited="false" name="ignorex" pos="0 0 0" stiffness="0" type="slide"/>
+      <joint armature="0" axis="0 0 1" damping="0" limited="false" name="ignorez" pos="0 0 0" ref="1.25" stiffness="0" type="slide"/>
+      <joint armature="0" axis="0 1 0" damping="0" limited="false" name="ignorey" pos="0 0 0" stiffness="0" type="hinge"/>
+      <geom fromto="0 0 1.45 0 0 1.05" name="torso_geom" size="0.05" type="capsule"/>
+      <body name="thigh">
+        <joint axis="0 -1 0" name="thigh_joint" pos="0 0 1.05" range="-150 0" type="hinge"/>
+        <geom fromto="0 0 1.05 0 0 0.6" name="thigh_geom" size="0.05" type="capsule"/>
+        <body name="leg">
+          <joint axis="0 -1 0" name="leg_joint" pos="0 0 0.6" range="-150 0" type="hinge"/>
+          <geom fromto="0 0 0.6 0 0 0.1" name="leg_geom" size="0.04" type="capsule"/>
+          <body name="foot">
+            <joint axis="0 -1 0" name="foot_joint" pos="0 0 0.1" range="-45 45" type="hinge"/>
+            <geom fromto="-0.0 0 0.1 0.2 0 0.1" name="foot_geom" size="0.06" type="capsule"/>
+          </body>
+        </body>
+      </body>
+      <!-- copied and then replace thigh->thigh_left, leg->leg_left, foot->foot_right -->
+      <body name="thigh_left">
+        <joint axis="0 -1 0" name="thigh_left_joint" pos="0 0 1.05" range="-150 0" type="hinge"/>
+        <geom fromto="0 0 1.05 0 0 0.6" name="thigh_left_geom" rgba=".7 .3 .6 1" size="0.05" type="capsule"/>
+        <body name="leg_left">
+          <joint axis="0 -1 0" name="leg_left_joint" pos="0 0 0.6" range="-150 0" type="hinge"/>
+          <geom fromto="0 0 0.6 0 0 0.1" name="leg_left_geom" rgba=".7 .3 .6 1" size="0.04" type="capsule"/>
+          <body name="foot_left">
+            <joint axis="0 -1 0" name="foot_left_joint" pos="0 0 0.1" range="-45 45" type="hinge"/>
+            <geom fromto="-0.0 0 0.1 0.2 0 0.1" name="foot_left_geom" rgba=".7 .3 .6 1" size="0.06" type="capsule"/>
+          </body>
+        </body>
+      </body>
+    </body>
+  </worldbody>
+  <actuator>
+    <!-- <motor joint="torso_joint" ctrlrange="-100.0 100.0" isctrllimited="true"/>-->
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" gear="100" joint="thigh_joint"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" gear="100" joint="leg_joint"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" gear="100" joint="foot_joint"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" gear="100" joint="thigh_left_joint"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" gear="100" joint="leg_left_joint"/>
+    <motor ctrllimited="true" ctrlrange="-1.0 1.0" gear="100" joint="foot_left_joint"/>
+    <!-- <motor joint="finger2_rot" ctrlrange="-20.0 20.0" isctrllimited="true"/>-->
+  </actuator>
+</mujoco>
diff --git a/python/joltsim/envs/a1_walk.py b/python/joltsim/envs/a1_walk.py
index 161e88b..91f7554 100644
--- a/python/joltsim/envs/a1_walk.py
+++ b/python/joltsim/envs/a1_walk.py
@@ -7,13 +7,9 @@ import gymnasium as gym
 import numpy as np
 
 import joltsim
+from joltsim.assets import get_asset_path
 from joltsim.gym import JoltVectorEnv
 
-_DEFAULT_A1_URDF = (
-    Path(__file__).resolve().parents[4]
-    / "bullet3/examples/pybullet/gym/pybullet_data/a1/a1.urdf"
-)
-
 
 class A1WalkEnv(JoltVectorEnv):
     """Floating-base 12-DoF Unitree A1 quadruped locomotion environment."""
@@ -22,9 +18,11 @@ class A1WalkEnv(JoltVectorEnv):
         self,
         num_envs: int = 16,
         num_threads: int = 0,
-        urdf_path: str | Path = _DEFAULT_A1_URDF,
+        urdf_path: str | Path | None = None,
         max_episode_steps: int = 300,
     ) -> None:
+        if urdf_path is None:
+            urdf_path = get_asset_path("a1/a1.urdf")
         cfg = joltsim.SolverConfig()
         cfg.num_velocity_steps = 16
         cfg.num_position_steps = 4
diff --git a/python/joltsim/envs/cluttered_grasp.py b/python/joltsim/envs/cluttered_grasp.py
index 04ccf24..fda99ac 100644
--- a/python/joltsim/envs/cluttered_grasp.py
+++ b/python/joltsim/envs/cluttered_grasp.py
@@ -7,13 +7,9 @@ import gymnasium as gym
 import numpy as np
 
 import joltsim
+from joltsim.assets import get_asset_path
 from joltsim.gym import JoltVectorEnv
 
-_DEFAULT_PANDA_URDF = (
-    Path(__file__).resolve().parents[4]
-    / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
-)
-
 
 class ClutteredGraspEnv(JoltVectorEnv):
     """Franka Panda + 30 dynamic tabletop clutter objects + target cube."""
@@ -23,9 +19,11 @@ class ClutteredGraspEnv(JoltVectorEnv):
         num_envs: int = 16,
         num_threads: int = 0,
         num_clutter: int = 30,
-        urdf_path: str | Path = _DEFAULT_PANDA_URDF,
+        urdf_path: str | Path | None = None,
         max_episode_steps: int = 150,
     ) -> None:
+        if urdf_path is None:
+            urdf_path = get_asset_path("franka_panda/panda.urdf")
         cfg = joltsim.SolverConfig()
         cfg.num_velocity_steps = 16
         cfg.num_position_steps = 4
diff --git a/python/joltsim/envs/panda_reach.py b/python/joltsim/envs/panda_reach.py
index f63a853..2cdbec2 100644
--- a/python/joltsim/envs/panda_reach.py
+++ b/python/joltsim/envs/panda_reach.py
@@ -7,13 +7,9 @@ import gymnasium as gym
 import numpy as np
 
 import joltsim
+from joltsim.assets import get_asset_path
 from joltsim.gym import JoltVectorEnv
 
-_DEFAULT_PANDA_URDF = (
-    Path(__file__).resolve().parents[4]
-    / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
-)
-
 
 class PandaReachEnv(JoltVectorEnv):
     """Fixed-base 7-DoF Franka Panda reaching randomized 3D end-effector goals."""
@@ -22,9 +18,11 @@ class PandaReachEnv(JoltVectorEnv):
         self,
         num_envs: int = 16,
         num_threads: int = 0,
-        urdf_path: str | Path = _DEFAULT_PANDA_URDF,
+        urdf_path: str | Path | None = None,
         max_episode_steps: int = 150,
     ) -> None:
+        if urdf_path is None:
+            urdf_path = get_asset_path("franka_panda/panda.urdf")
         cfg = joltsim.SolverConfig()
         cfg.num_velocity_steps = 16
         cfg.num_position_steps = 4
diff --git a/python/joltsim/mjcf.py b/python/joltsim/mjcf.py
new file mode 100644
index 0000000..dd1cfa7
--- /dev/null
+++ b/python/joltsim/mjcf.py
@@ -0,0 +1,512 @@
+from __future__ import annotations
+
+import math
+import xml.etree.ElementTree as ET
+from dataclasses import dataclass
+from pathlib import Path
+from typing import Dict, List, Optional, Tuple
+
+import numpy as np
+
+from joltsim._core import (
+    ArticulationDesc,
+    BodyDesc,
+    JointDesc,
+    JointType,
+    MotorConfig,
+    MotorMode,
+    ShapeDesc,
+    ShapeType,
+)
+
+
+def _floats(text: Optional[str], default: Tuple[float, ...]) -> Tuple[float, ...]:
+    if not text:
+        return default
+    return tuple(float(x) for x in text.strip().split())
+
+
+def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
+    x1, y1, z1, w1 = q1
+    x2, y2, z2, w2 = q2
+    return np.array([
+        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
+        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
+        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
+        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
+    ], dtype=np.float64)
+
+
+def _quat_to_mat3(q: np.ndarray) -> np.ndarray:
+    x, y, z, w = q
+    xx, yy, zz = x * x, y * y, z * z
+    xy, xz, yz = x * y, x * z, y * z
+    wx, wy, wz = w * x, w * y, w * z
+    return np.array([
+        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
+        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
+        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
+    ], dtype=np.float64)
+
+
+def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
+    return _quat_to_mat3(q) @ v
+
+
+def _quat_inv(q: np.ndarray) -> np.ndarray:
+    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)
+
+
+def _axisangle_to_quat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
+    n = np.linalg.norm(axis)
+    if n < 1e-12:
+        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
+    a = axis / n
+    s = math.sin(0.5 * angle_rad)
+    c = math.cos(0.5 * angle_rad)
+    return np.array([a[0] * s, a[1] * s, a[2] * s, c], dtype=np.float64)
+
+
+def _euler_xyz_to_quat(rx: float, ry: float, rz: float) -> np.ndarray:
+    qx = _axisangle_to_quat(np.array([1.0, 0.0, 0.0]), rx)
+    qy = _axisangle_to_quat(np.array([0.0, 1.0, 0.0]), ry)
+    qz = _axisangle_to_quat(np.array([0.0, 0.0, 1.0]), rz)
+    return _quat_mul(_quat_mul(qx, qy), qz)
+
+
+def _quat_from_z_to_dir(direction: np.ndarray) -> np.ndarray:
+    n = np.linalg.norm(direction)
+    if n < 1e-12:
+        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
+    d = direction / n
+    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
+    dot = float(np.dot(z, d))
+    if dot > 0.999999:
+        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
+    if dot < -0.999999:
+        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
+    axis = np.cross(z, d)
+    w = 1.0 + dot
+    q = np.array([axis[0], axis[1], axis[2], w], dtype=np.float64)
+    return q / np.linalg.norm(q)
+
+
+def _parse_mjcf_quat(elem: ET.Element, angle_scale: float) -> np.ndarray:
+    if "quat" in elem.attrib:
+        w, x, y, z = _floats(elem.attrib["quat"], (1.0, 0.0, 0.0, 0.0))
+        q = np.array([x, y, z, w], dtype=np.float64)
+        n = np.linalg.norm(q)
+        return q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
+    if "axisangle" in elem.attrib:
+        ax, ay, az, ang = _floats(elem.attrib["axisangle"], (0.0, 0.0, 1.0, 0.0))
+        return _axisangle_to_quat(np.array([ax, ay, az], dtype=np.float64), ang * angle_scale)
+    if "euler" in elem.attrib:
+        ex, ey, ez = _floats(elem.attrib["euler"], (0.0, 0.0, 0.0))
+        return _euler_xyz_to_quat(ex * angle_scale, ey * angle_scale, ez * angle_scale)
+    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
+
+
+def _geom_mass_inertia(sd: ShapeDesc, density: float) -> Tuple[float, np.ndarray]:
+    if sd.type == ShapeType.Sphere:
+        r = sd.radius
+        m = (4.0 / 3.0) * math.pi * (r ** 3) * density
+        i = 0.4 * m * (r ** 2) * np.eye(3, dtype=np.float64)
+        return m, i
+    if sd.type == ShapeType.Box:
+        hx, hy, hz = sd.half_extents
+        m = 8.0 * hx * hy * hz * density
+        ixx = (1.0 / 3.0) * m * (hy ** 2 + hz ** 2)
+        iyy = (1.0 / 3.0) * m * (hx ** 2 + hz ** 2)
+        izz = (1.0 / 3.0) * m * (hx ** 2 + hy ** 2)
+        return m, np.diag([ixx, iyy, izz])
+    if sd.type in (ShapeType.Cylinder, ShapeType.Capsule):
+        r = sd.radius
+        h = 2.0 * sd.half_height
+        m_cyl = math.pi * (r ** 2) * h * density
+        m_cap = (4.0 / 3.0) * math.pi * (r ** 3) * density if sd.type == ShapeType.Capsule else 0.0
+        m = max(1e-5, m_cyl + m_cap)
+        izz = 0.5 * m_cyl * (r ** 2) + 0.4 * m_cap * (r ** 2)
+        ixx = (1.0 / 12.0) * m_cyl * (3.0 * r ** 2 + h ** 2) + m_cap * (0.4 * r ** 2 + 0.25 * h ** 2)
+        return m, np.diag([ixx, ixx, izz])
+    return 1.0, 0.01 * np.eye(3, dtype=np.float64)
+
+
+def _parallel_axis_combine(
+    m1: float, c1: np.ndarray, i1: np.ndarray,
+    m2: float, c2: np.ndarray, i2: np.ndarray,
+) -> Tuple[float, np.ndarray, np.ndarray]:
+    m_tot = m1 + m2
+    if m_tot <= 1e-12:
+        return 0.0, np.zeros(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)
+    c_new = (m1 * c1 + m2 * c2) / m_tot
+    d1 = c1 - c_new
+    d2 = c2 - c_new
+    eye = np.eye(3, dtype=np.float64)
+    i_new = (
+        i1 + m1 * (float(np.dot(d1, d1)) * eye - np.outer(d1, d1))
+        + i2 + m2 * (float(np.dot(d2, d2)) * eye - np.outer(d2, d2))
+    )
+    return m_tot, c_new, i_new
+
+
+@dataclass
+class MjcfModel:
+    desc: ArticulationDesc
+    link_names: List[str]
+    joint_names: List[str]
+    actuated_joint_names: List[str]
+    motor_joint_names: List[str]
+    has_ground_plane: bool
+    ground_z: float
+
+
+def load_mjcf(
+    mjcf_path: str | Path,
+    base_pos: Optional[Tuple[float, float, float]] = None,
+    fixed_base: Optional[bool] = None,
+    default_kp: float = 120.0,
+    default_kd: float = 12.0,
+    default_effort: float = 150.0,
+    inertia_scale: float = 1.0,
+    min_inertia_diag: float = 1e-3,
+    motor_mode: MotorMode = MotorMode.Position,
+) -> MjcfModel:
+    """Parse a MuJoCo MJCF XML into a JoltSim ArticulationDesc."""
+    path = Path(mjcf_path)
+    tree = ET.parse(path)
+    root = tree.getroot()
+
+    compiler = root.find("compiler")
+    angle_unit = compiler.attrib.get("angle", "degree").lower() if compiler is not None else "degree"
+    angle_scale = (math.pi / 180.0) if angle_unit == "degree" else 1.0
+    coord_mode = compiler.attrib.get("coordinate", "local").lower() if compiler is not None else "local"
+    set_total_mass = float(compiler.attrib["settotalmass"]) if (compiler is not None and "settotalmass" in compiler.attrib) else None
+
+    # Parse <default>
+    def_geom_attrib: Dict[str, str] = {}
+    def_joint_attrib: Dict[str, str] = {}
+    def_motor_attrib: Dict[str, str] = {}
+    default_el = root.find("default")
+    if default_el is not None:
+        g_def = default_el.find("geom")
+        if g_def is not None:
+            def_geom_attrib.update(g_def.attrib)
+        j_def = default_el.find("joint")
+        if j_def is not None:
+            def_joint_attrib.update(j_def.attrib)
+        m_def = default_el.find("motor")
+        if m_def is not None:
+            def_motor_attrib.update(m_def.attrib)
+
+    # Parse <actuator>/<motor>
+    motor_specs: Dict[str, Dict[str, float]] = {}
+    actuator_el = root.find("actuator")
+    if actuator_el is not None:
+        for m_el in actuator_el.findall("motor"):
+            attrib = {**def_motor_attrib, **m_el.attrib}
+            jname = attrib.get("joint")
+            if not jname:
+                continue
+            gear = float(attrib.get("gear", "1.0"))
+            cr = _floats(attrib.get("ctrlrange"), (-1.0, 1.0))
+            max_eff = abs(gear) * max(abs(cr[0]), abs(cr[1]))
+            motor_specs[jname] = {"gear": gear, "max_effort": max(1.0, max_eff)}
+
+    worldbody = root.find("worldbody")
+    if worldbody is None:
+        raise ValueError(f"No <worldbody> found in MJCF: {path}")
+
+    has_ground_plane = False
+    ground_z = 0.0
+    for wg in worldbody.findall("geom"):
+        if wg.attrib.get("type", "sphere").lower() == "plane":
+            has_ground_plane = True
+            p = _floats(wg.attrib.get("pos"), (0.0, 0.0, 0.0))
+            ground_z = float(p[2])
+
+    top_bodies = worldbody.findall("body")
+    if not top_bodies:
+        raise ValueError(f"No <body> found inside <worldbody> in MJCF: {path}")
+    root_body_el = top_bodies[0]
+
+    # Determine if root has non-free joints (planar/fixed-to-world like hopper/cheetah/walker2d)
+    root_joints = [j for j in root_body_el.findall("joint") if j.attrib.get("type", "hinge").lower() != "free"]
+    if fixed_base is None:
+        inferred_fixed_base = len(root_joints) > 0
+    else:
+        inferred_fixed_base = fixed_base
+
+    links: List[BodyDesc] = []
+    joints: List[JointDesc] = []
+    link_names: List[str] = []
+    joint_names: List[str] = []
+    actuated_joint_names: List[str] = []
+    motor_joint_names: List[str] = []
+
+    if inferred_fixed_base and len(root_joints) > 0:
+        wb = BodyDesc()
+        wb.name = "world_base"
+        wb.is_static = True
+        wb.pos = [0.0, 0.0, 0.0]
+        wb.quat = [0.0, 0.0, 0.0, 1.0]
+        links.append(wb)
+        link_names.append("world_base")
+
+    def _add_virtual_link(name: str, w_pos: np.ndarray, w_quat: np.ndarray) -> int:
+        vb = BodyDesc()
+        vb.name = name
+        vb.pos = [float(w_pos[0]), float(w_pos[1]), float(w_pos[2])]
+        vb.quat = [float(w_quat[0]), float(w_quat[1]), float(w_quat[2]), float(w_quat[3])]
+        vb.mass = 0.5
+        vb.has_explicit_inertia = True
+        vb.inertia_3x3 = [1e-2, 0, 0, 0, 1e-2, 0, 0, 0, 1e-2]
+        vb.min_inertia_diag = float(min_inertia_diag)
+        links.append(vb)
+        link_names.append(name)
+        return len(links) - 1
+
+    def _build_body(
+        b_el: ET.Element,
+        parent_link_idx: Optional[int],
+        parent_w_pos: np.ndarray,
+        parent_w_quat: np.ndarray,
+        is_root: bool,
+    ) -> None:
+        bname = b_el.attrib.get("name", f"body_{len(links)}")
+        raw_pos = np.array(_floats(b_el.attrib.get("pos"), (0.0, 0.0, 0.0)), dtype=np.float64)
+        raw_quat = _parse_mjcf_quat(b_el, angle_scale)
+
+        if coord_mode == "global":
+            w_pos = raw_pos if "pos" in b_el.attrib else parent_w_pos.copy()
+            w_quat = raw_quat
+        else:
+            w_pos = parent_w_pos + _quat_rotate(parent_w_quat, raw_pos)
+            w_quat = _quat_mul(parent_w_quat, raw_quat)
+
+        if is_root and base_pos is not None:
+            w_pos = np.asarray(base_pos, dtype=np.float64)
+
+        w_quat_inv = _quat_inv(w_quat)
+
+        # Parse geoms & compute mass/inertia
+        shapes: List[ShapeDesc] = []
+        tot_m = 0.0
+        tot_com = np.zeros(3, dtype=np.float64)
+        tot_i = np.zeros((3, 3), dtype=np.float64)
+        body_friction = 0.8
+
+        for g_el in b_el.findall("geom"):
+            ga = {**def_geom_attrib, **g_el.attrib}
+            gtype = ga.get("type", "sphere").lower()
+            density = float(ga.get("density", "1000.0"))
+            fric_vals = _floats(ga.get("friction"), (0.8, 0.1, 0.1))
+            body_friction = float(fric_vals[0])
+
+            sd = ShapeDesc()
+            if "fromto" in ga:
+                ft = _floats(ga["fromto"], (0.0, 0.0, 0.0, 0.0, 0.0, 0.1))
+                p1 = np.array(ft[0:3], dtype=np.float64)
+                p2 = np.array(ft[3:6], dtype=np.float64)
+                if coord_mode == "global":
+                    p1 = _quat_rotate(w_quat_inv, p1 - w_pos)
+                    p2 = _quat_rotate(w_quat_inv, p2 - w_pos)
+                mid = 0.5 * (p1 + p2)
+                vec = p2 - p1
+                length = float(np.linalg.norm(vec))
+                q_local = _quat_from_z_to_dir(vec)
+                r = _floats(ga.get("size"), (0.05,))[0]
+                sd.type = ShapeType.Cylinder if gtype == "cylinder" else ShapeType.Capsule
+                sd.radius = float(r)
+                sd.half_height = float(max(1e-4, 0.5 * length))
+                sd.local_pos = [float(mid[0]), float(mid[1]), float(mid[2])]
+                sd.local_quat = [float(q_local[0]), float(q_local[1]), float(q_local[2]), float(q_local[3])]
+            else:
+                gp = np.array(_floats(ga.get("pos"), (0.0, 0.0, 0.0)), dtype=np.float64)
+                gq = _parse_mjcf_quat(g_el, angle_scale)
+                if coord_mode == "global":
+                    gp = _quat_rotate(w_quat_inv, gp - w_pos)
+                sizes = _floats(ga.get("size"), (0.05,))
+                if gtype == "sphere":
+                    sd.type = ShapeType.Sphere
+                    sd.radius = float(sizes[0])
+                elif gtype == "box":
+                    sd.type = ShapeType.Box
+                    hx = sizes[0]
+                    hy = sizes[1] if len(sizes) > 1 else sizes[0]
+                    hz = sizes[2] if len(sizes) > 2 else sizes[0]
+                    sd.half_extents = [float(hx), float(hy), float(hz)]
+                elif gtype in ("capsule", "cylinder"):
+                    sd.type = ShapeType.Cylinder if gtype == "cylinder" else ShapeType.Capsule
+                    sd.radius = float(sizes[0])
+                    sd.half_height = float(sizes[1] if len(sizes) > 1 else 0.1)
+                else:
+                    sd.type = ShapeType.Sphere
+                    sd.radius = float(sizes[0])
+                sd.local_pos = [float(gp[0]), float(gp[1]), float(gp[2])]
+                sd.local_quat = [float(gq[0]), float(gq[1]), float(gq[2]), float(gq[3])]
+
+            shapes.append(sd)
+            gm, gi_local = _geom_mass_inertia(sd, density)
+            rm = _quat_to_mat3(np.asarray(sd.local_quat, dtype=np.float64))
+            gi_body = rm @ gi_local @ rm.T
+            tot_m, tot_com, tot_i = _parallel_axis_combine(
+                tot_m, tot_com, tot_i,
+                gm, np.asarray(sd.local_pos, dtype=np.float64), gi_body,
+            )
+
+        in_el = b_el.find("inertial")
+        if in_el is not None and "mass" in in_el.attrib:
+            override_m = float(in_el.attrib["mass"])
+            if tot_m > 1e-12:
+                tot_i *= (override_m / tot_m)
+            else:
+                tot_i = 0.01 * override_m * np.eye(3, dtype=np.float64)
+            tot_m = override_m
+
+        bd = BodyDesc()
+        bd.name = bname
+        bd.pos = [float(w_pos[0]), float(w_pos[1]), float(w_pos[2])]
+        bd.quat = [float(w_quat[0]), float(w_quat[1]), float(w_quat[2]), float(w_quat[3])]
+        bd.mass = float(max(0.05, tot_m))
+        bd.has_explicit_inertia = True
+        bd.com_offset = [float(tot_com[0]), float(tot_com[1]), float(tot_com[2])]
+        bd.inertia_3x3 = [float(x) for x in tot_i.ravel()]
+        bd.inertia_scale = float(inertia_scale)
+        bd.min_inertia_diag = float(min_inertia_diag)
+        bd.friction = body_friction
+        bd.collision_shapes = shapes
+
+        # Collect non-free joints on this body
+        b_joints = [j for j in b_el.findall("joint") if j.attrib.get("type", "hinge").lower() != "free"]
+
+        if parent_link_idx is None:
+            # Floating root body
+            links.append(bd)
+            link_names.append(bname)
+            cur_link_idx = len(links) - 1
+        elif not b_joints:
+            # Rigidly attached child body (0 joints in MJCF)
+            links.append(bd)
+            link_names.append(bname)
+            cur_link_idx = len(links) - 1
+            jd = JointDesc()
+            jd.name = f"{bname}_fixed"
+            jd.type = JointType.Fixed
+            jd.parent_link_idx = parent_link_idx
+            jd.child_link_idx = cur_link_idx
+            jd.anchor_world = [float(w_pos[0]), float(w_pos[1]), float(w_pos[2])]
+            jd.axis_world = [0.0, 0.0, 1.0]
+            joints.append(jd)
+            joint_names.append(jd.name)
+        else:
+            # 1 or more joints attaching parent_link_idx -> ... -> cur_link_idx
+            prev_idx = parent_link_idx
+            for ji, j_el in enumerate(b_joints):
+                ja = {**def_joint_attrib, **j_el.attrib}
+                jname = ja.get("name", f"{bname}_j{ji}")
+                jtype_str = ja.get("type", "hinge").lower()
+
+                jp = np.array(_floats(ja.get("pos"), (0.0, 0.0, 0.0)), dtype=np.float64)
+                jaxis = np.array(_floats(ja.get("axis"), (0.0, 0.0, 1.0)), dtype=np.float64)
+                if coord_mode == "global":
+                    anchor_w = jp if "pos" in ja else w_pos
+                    axis_w = jaxis
+                else:
+                    anchor_w = w_pos + _quat_rotate(w_quat, jp)
+                    axis_w = _quat_rotate(w_quat, jaxis)
+                an = np.linalg.norm(axis_w)
+                axis_w = axis_w / an if an > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
+
+                is_last = (ji == len(b_joints) - 1)
+                if is_last:
+                    links.append(bd)
+                    link_names.append(bname)
+                    child_idx = len(links) - 1
+                else:
+                    child_idx = _add_virtual_link(f"{bname}_v{ji}", anchor_w, w_quat)
+
+                jd = JointDesc()
+                jd.name = jname
+                jd.parent_link_idx = prev_idx
+                jd.child_link_idx = child_idx
+                jd.anchor_world = [float(anchor_w[0]), float(anchor_w[1]), float(anchor_w[2])]
+                jd.axis_world = [float(axis_w[0]), float(axis_w[1]), float(axis_w[2])]
+
+                limited = ja.get("limited", "true").lower() == "true"
+                if jtype_str == "slide":
+                    jd.type = JointType.Prismatic
+                    if limited and "range" in ja:
+                        lo, hi = _floats(ja["range"], (-10.0, 10.0))
+                        jd.lower_limit, jd.upper_limit = float(lo), float(hi)
+                    else:
+                        jd.lower_limit, jd.upper_limit = -1000.0, 1000.0
+                else:
+                    if limited and "range" in ja:
+                        jd.type = JointType.Revolute
+                        lo, hi = _floats(ja["range"], (-180.0, 180.0))
+                        jd.lower_limit = float(lo * angle_scale)
+                        jd.upper_limit = float(hi * angle_scale)
+                    else:
+                        jd.type = JointType.Continuous
+
+                mc = MotorConfig()
+                if jname in motor_specs:
+                    mc.mode = motor_mode
+                    mc.kp = float(default_kp)
+                    mc.kd = float(default_kd)
+                    mc.max_effort = float(motor_specs[jname]["max_effort"])
+                    motor_joint_names.append(jname)
+                else:
+                    mc.mode = MotorMode.Off
+                    mc.kp = 0.0
+                    mc.kd = 0.0
+                    mc.max_effort = float(default_effort)
+                mc.max_friction = float(ja.get("damping", "0.0")) * 0.1
+                jd.motor = mc
+
+                joints.append(jd)
+                joint_names.append(jname)
+                actuated_joint_names.append(jname)
+                prev_idx = child_idx
+
+            cur_link_idx = prev_idx
+
+        for child_el in b_el.findall("body"):
+            _build_body(child_el, cur_link_idx, w_pos, w_quat, False)
+
+    init_parent = 0 if (inferred_fixed_base and len(root_joints) > 0) else None
+    _build_body(
+        root_body_el,
+        init_parent,
+        np.zeros(3, dtype=np.float64),
+        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
+        True,
+    )
+
+    if set_total_mass is not None and set_total_mass > 0.0:
+        cur_mass = sum(l.mass for l in links if not l.is_static)
+        if cur_mass > 1e-6:
+            scale = set_total_mass / cur_mass
+            for l in links:
+                if not l.is_static:
+                    l.mass *= scale
+                    l.inertia_3x3 = [v * scale for v in l.inertia_3x3]
+
+    desc = ArticulationDesc()
+    desc.fixed_base = inferred_fixed_base
+    desc.disable_adjacent_collisions = True
+    desc.links = links
+    desc.joints = joints
+    # Disable self-collision across the robot to avoid capsule overlap jitter at joints
+    n_l = len(links)
+    desc.disabled_collision_pairs = [(i, j) for i in range(n_l) for j in range(i + 1, n_l)]
+
+    return MjcfModel(
+        desc=desc,
+        link_names=link_names,
+        joint_names=joint_names,
+        actuated_joint_names=actuated_joint_names,
+        motor_joint_names=motor_joint_names,
+        has_ground_plane=has_ground_plane,
+        ground_z=ground_z,
+    )
diff --git a/src/python/module.cpp b/src/python/module.cpp
index 58164f0..e37594b 100644
--- a/src/python/module.cpp
+++ b/src/python/module.cpp
@@ -135,6 +135,11 @@ NB_MODULE(_core, m) {
         .value("Position", joltsim::MotorMode::Position)
         .value("Velocity", joltsim::MotorMode::Velocity);
 
+    nb::enum_<joltsim::SoftBendType>(m, "SoftBendType")
+        .value("None", joltsim::SoftBendType::None)
+        .value("Distance", joltsim::SoftBendType::Distance)
+        .value("Dihedral", joltsim::SoftBendType::Dihedral);
+
     nb::class_<joltsim::SolverConfig>(m, "SolverConfig")
         .def(nb::init<>())
         .def_rw("num_velocity_steps", &joltsim::SolverConfig::num_velocity_steps)
@@ -228,6 +233,30 @@ NB_MODULE(_core, m) {
         .def_rw("disable_adjacent_collisions", &joltsim::ArticulationDesc::disable_adjacent_collisions)
         .def_rw("fixed_base", &joltsim::ArticulationDesc::fixed_base);
 
+    nb::class_<joltsim::SoftBodyDesc>(m, "SoftBodyDesc")
+        .def(nb::init<>())
+        .def_rw("name", &joltsim::SoftBodyDesc::name)
+        .def_prop_rw("pos",
+            [](const joltsim::SoftBodyDesc& s) { return vec3_to_arr(s.pos); },
+            [](joltsim::SoftBodyDesc& s, const std::array<float, 3>& a) { arr_to_vec3(a, s.pos); })
+        .def_prop_rw("quat",
+            [](const joltsim::SoftBodyDesc& s) { return quat_to_arr(s.quat); },
+            [](joltsim::SoftBodyDesc& s, const std::array<float, 4>& a) { arr_to_quat(a, s.quat); })
+        .def_rw("vertices", &joltsim::SoftBodyDesc::vertices)
+        .def_rw("inv_masses", &joltsim::SoftBodyDesc::inv_masses)
+        .def_rw("faces", &joltsim::SoftBodyDesc::faces)
+        .def_rw("compliance", &joltsim::SoftBodyDesc::compliance)
+        .def_rw("shear_compliance", &joltsim::SoftBodyDesc::shear_compliance)
+        .def_rw("bend_compliance", &joltsim::SoftBodyDesc::bend_compliance)
+        .def_rw("bend_type", &joltsim::SoftBodyDesc::bend_type)
+        .def_rw("num_iterations", &joltsim::SoftBodyDesc::num_iterations)
+        .def_rw("linear_damping", &joltsim::SoftBodyDesc::linear_damping)
+        .def_rw("friction", &joltsim::SoftBodyDesc::friction)
+        .def_rw("restitution", &joltsim::SoftBodyDesc::restitution)
+        .def_rw("pressure", &joltsim::SoftBodyDesc::pressure)
+        .def_rw("vertex_radius", &joltsim::SoftBodyDesc::vertex_radius)
+        .def_rw("faces_double_sided", &joltsim::SoftBodyDesc::faces_double_sided);
+
     nb::class_<joltsim::World>(m, "World")
         .def(nb::init<const joltsim::SolverConfig&, uint32_t>(),
              nb::arg("config") = joltsim::SolverConfig{}, nb::arg("num_threads") = 1)
@@ -235,6 +264,19 @@ NB_MODULE(_core, m) {
              nb::arg("z") = 0.0f, nb::arg("friction") = 0.8f, nb::arg("restitution") = 0.0f)
         .def("add_body", &joltsim::World::add_body, nb::arg("desc"))
         .def("add_articulation", &joltsim::World::add_articulation, nb::arg("desc"))
+        .def("add_soft_body", &joltsim::World::add_soft_body, nb::arg("desc"))
+        .def("soft_body_vertices", [](joltsim::World& w, uint32_t sb_idx) {
+            return FloatArray2D(w.soft_body_vertices_data(sb_idx), {w.soft_body_vertex_count(sb_idx), 3});
+        }, nb::arg("sb_idx"), nb::rv_policy::reference_internal)
+        .def("soft_body_faces", [](const joltsim::World& w, uint32_t sb_idx) {
+            return nb::ndarray<nb::numpy, const uint32_t, nb::ndim<2>, nb::c_contig>(
+                w.soft_body_faces_data(sb_idx), {w.soft_body_face_count(sb_idx), 3});
+        }, nb::arg("sb_idx"), nb::rv_policy::reference_internal)
+        .def("set_soft_body_vertex_inv_mass", &joltsim::World::set_soft_body_vertex_inv_mass,
+             nb::arg("sb_idx"), nb::arg("vert_idx"), nb::arg("inv_mass"))
+        .def("set_soft_body_pressure", &joltsim::World::set_soft_body_pressure,
+             nb::arg("sb_idx"), nb::arg("pressure"))
+        .def_prop_ro("num_soft_bodies", &joltsim::World::num_soft_bodies)
         .def("set_gravity", &joltsim::World::set_gravity, nb::arg("x"), nb::arg("y"), nb::arg("z"))
         .def("set_solver_config", &joltsim::World::set_solver_config, nb::arg("config"))
         .def("get_solver_config", &joltsim::World::get_solver_config)
diff --git a/src/world.cpp b/src/world.cpp
index 5379366..37a604d 100644
--- a/src/world.cpp
+++ b/src/world.cpp
@@ -18,6 +18,9 @@
 #include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
 #include <Jolt/Physics/Collision/Shape/SphereShape.h>
 #include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
+#include <Jolt/Physics/SoftBody/SoftBodyCreationSettings.h>
+#include <Jolt/Physics/SoftBody/SoftBodyMotionProperties.h>
+#include <Jolt/Physics/SoftBody/SoftBodySharedSettings.h>
 
 #include <algorithm>
 #include <cmath>
@@ -675,6 +678,24 @@ void World::sync_buffers(float substep_dt) {
         body_angvel_[i * 3 + 1] = av.GetY();
         body_angvel_[i * 3 + 2] = av.GetZ();
     }
+
+    for (auto& sb : soft_bodies_) {
+        JPH::BodyLockRead lock(lock_iface, sb.id);
+        if (!lock.Succeeded()) {
+            continue;
+        }
+        const JPH::Body& b = lock.GetBody();
+        const JPH::RMat44 com_tf = b.GetCenterOfMassTransform();
+        const auto* mp = static_cast<const JPH::SoftBodyMotionProperties*>(b.GetMotionPropertiesUnchecked());
+        const auto& verts = mp->GetVertices();
+        const uint32_t nv = std::min(sb.num_vertices, static_cast<uint32_t>(verts.size()));
+        for (uint32_t vi = 0; vi < nv; ++vi) {
+            const JPH::RVec3 wp = com_tf * verts[vi].mPosition;
+            sb.vertices_world[vi * 3 + 0] = static_cast<float>(wp.GetX());
+            sb.vertices_world[vi * 3 + 1] = static_cast<float>(wp.GetY());
+            sb.vertices_world[vi * 3 + 2] = static_cast<float>(wp.GetZ());
+        }
+    }
 }
 
 void World::reset() {
@@ -925,4 +946,138 @@ void World::load_state(const std::string& data) {
     sync_buffers(last_substep_dt_);
 }
 
+uint32_t World::add_soft_body(const SoftBodyDesc& desc) {
+    if (desc.vertices.empty() || (desc.vertices.size() % 3) != 0) {
+        throw std::invalid_argument("SoftBodyDesc.vertices must be non-empty flat xyz");
+    }
+    if ((desc.faces.size() % 3) != 0) {
+        throw std::invalid_argument("SoftBodyDesc.faces must be a multiple of 3");
+    }
+    const uint32_t nv = static_cast<uint32_t>(desc.vertices.size() / 3);
+    const uint32_t nf = static_cast<uint32_t>(desc.faces.size() / 3);
+
+    JPH::Ref<JPH::SoftBodySharedSettings> shared = new JPH::SoftBodySharedSettings();
+    shared->mVertices.reserve(nv);
+    for (uint32_t i = 0; i < nv; ++i) {
+        const float inv_m = (i < desc.inv_masses.size()) ? desc.inv_masses[i] : 1.0f;
+        shared->mVertices.emplace_back(
+            JPH::Float3(desc.vertices[i * 3 + 0], desc.vertices[i * 3 + 1], desc.vertices[i * 3 + 2]),
+            JPH::Float3(0.0f, 0.0f, 0.0f),
+            inv_m);
+    }
+    shared->mFaces.reserve(nf);
+    for (uint32_t i = 0; i < nf; ++i) {
+        JPH::SoftBodySharedSettings::Face f(desc.faces[i * 3 + 0], desc.faces[i * 3 + 1], desc.faces[i * 3 + 2]);
+        if (!f.IsDegenerate()) {
+            shared->AddFace(f);
+        }
+    }
+
+    JPH::SoftBodySharedSettings::VertexAttributes va(
+        desc.compliance, desc.shear_compliance, desc.bend_compliance);
+    JPH::SoftBodySharedSettings::EBendType bt = JPH::SoftBodySharedSettings::EBendType::Distance;
+    if (desc.bend_type == SoftBendType::None) {
+        bt = JPH::SoftBodySharedSettings::EBendType::None;
+    } else if (desc.bend_type == SoftBendType::Dihedral) {
+        bt = JPH::SoftBodySharedSettings::EBendType::Dihedral;
+    }
+    shared->CreateConstraints(&va, 1, bt);
+    shared->Optimize();
+
+    JPH::SoftBodyCreationSettings sbcs(
+        shared.GetPtr(),
+        JPH::RVec3(desc.pos[0], desc.pos[1], desc.pos[2]),
+        to_jph_quat(desc.quat),
+        Layers::MOVING);
+    sbcs.mNumIterations = desc.num_iterations;
+    sbcs.mLinearDamping = desc.linear_damping;
+    sbcs.mFriction = desc.friction;
+    sbcs.mRestitution = desc.restitution;
+    sbcs.mPressure = desc.pressure;
+    sbcs.mVertexRadius = desc.vertex_radius;
+    sbcs.mFacesDoubleSided = desc.faces_double_sided;
+    sbcs.mAllowSleeping = config_.allow_sleeping;
+
+    JPH::BodyInterface& bi = physics_system_->GetBodyInterface();
+    JPH::BodyID bid = bi.CreateAndAddSoftBody(sbcs, JPH::EActivation::Activate);
+    if (bid.IsInvalid()) {
+        throw std::runtime_error("CreateAndAddSoftBody failed for '" + desc.name + "'");
+    }
+
+    SoftBodyRuntime rt;
+    rt.id = bid;
+    rt.num_vertices = nv;
+    rt.num_faces = static_cast<uint32_t>(shared->mFaces.size());
+    if (!rt.vertices_world.allocate(static_cast<size_t>(nv) * 3) ||
+        !rt.faces.allocate(static_cast<size_t>(rt.num_faces) * 3)) {
+        throw std::bad_alloc();
+    }
+    for (uint32_t i = 0; i < rt.num_faces; ++i) {
+        rt.faces[i * 3 + 0] = shared->mFaces[i].mVertex[0];
+        rt.faces[i * 3 + 1] = shared->mFaces[i].mVertex[1];
+        rt.faces[i * 3 + 2] = shared->mFaces[i].mVertex[2];
+    }
+
+    const uint32_t sb_idx = static_cast<uint32_t>(soft_bodies_.size());
+    soft_bodies_.push_back(std::move(rt));
+    broadphase_dirty_ = true;
+    has_initial_snapshot_ = false;
+    sync_buffers(last_substep_dt_);
+    return sb_idx;
+}
+
+uint32_t World::soft_body_vertex_count(uint32_t sb_idx) const {
+    if (sb_idx >= soft_bodies_.size()) {
+        throw std::out_of_range("sb_idx out of range");
+    }
+    return soft_bodies_[sb_idx].num_vertices;
+}
+
+uint32_t World::soft_body_face_count(uint32_t sb_idx) const {
+    if (sb_idx >= soft_bodies_.size()) {
+        throw std::out_of_range("sb_idx out of range");
+    }
+    return soft_bodies_[sb_idx].num_faces;
+}
+
+float* World::soft_body_vertices_data(uint32_t sb_idx) {
+    if (sb_idx >= soft_bodies_.size()) {
+        throw std::out_of_range("sb_idx out of range");
+    }
+    return soft_bodies_[sb_idx].vertices_world.data();
+}
+
+const uint32_t* World::soft_body_faces_data(uint32_t sb_idx) const {
+    if (sb_idx >= soft_bodies_.size()) {
+        throw std::out_of_range("sb_idx out of range");
+    }
+    return soft_bodies_[sb_idx].faces.data();
+}
+
+void World::set_soft_body_vertex_inv_mass(uint32_t sb_idx, uint32_t vert_idx, float inv_mass) {
+    if (sb_idx >= soft_bodies_.size()) {
+        throw std::out_of_range("sb_idx out of range");
+    }
+    const auto& sb = soft_bodies_[sb_idx];
+    if (vert_idx >= sb.num_vertices) {
+        throw std::out_of_range("vert_idx out of range");
+    }
+    JPH::BodyLockWrite lock(physics_system_->GetBodyLockInterface(), sb.id);
+    if (lock.Succeeded()) {
+        auto* mp = static_cast<JPH::SoftBodyMotionProperties*>(lock.GetBody().GetMotionProperties());
+        mp->GetVertex(vert_idx).mInvMass = inv_mass;
+    }
+}
+
+void World::set_soft_body_pressure(uint32_t sb_idx, float pressure) {
+    if (sb_idx >= soft_bodies_.size()) {
+        throw std::out_of_range("sb_idx out of range");
+    }
+    JPH::BodyLockWrite lock(physics_system_->GetBodyLockInterface(), soft_bodies_[sb_idx].id);
+    if (lock.Succeeded()) {
+        auto* mp = static_cast<JPH::SoftBodyMotionProperties*>(lock.GetBody().GetMotionProperties());
+        mp->SetPressure(pressure);
+    }
+}
+
 } // namespace joltsim
diff --git a/tests/test_phase3_mjcf_soft.py b/tests/test_phase3_mjcf_soft.py
new file mode 100644
index 0000000..cab2305
--- /dev/null
+++ b/tests/test_phase3_mjcf_soft.py
@@ -0,0 +1,112 @@
+import math
+import numpy as np
+import pytest
+
+import joltsim
+import joltsim.envs as jenvs
+
+
+@pytest.mark.parametrize(
+    "xml_name,expected_motors",
+    [
+        ("ant.xml", 8),
+        ("half_cheetah.xml", 6),
+        ("hopper.xml", 3),
+        ("walker2d.xml", 6),
+        ("humanoid.xml", 21),
+    ],
+)
+def test_load_and_step_mjcf(xml_name, expected_motors):
+    path = joltsim.get_asset_path(f"mjcf/{xml_name}")
+    model = joltsim.load_mjcf(path, default_kp=120.0, default_kd=12.0)
+    assert len(model.motor_joint_names) == expected_motors
+
+    vw = joltsim.VecWorld(num_envs=4, num_threads=2)
+    vw.add_ground_plane(z=model.ground_z if model.has_ground_plane else 0.0)
+    vw.add_articulation(model.desc)
+    vw.optimize_broadphase()
+
+    dt = 1.0 / 60.0
+    for step in range(120):
+        t = step * dt
+        vw.ctrl[:] = 0.25 * math.sin(2.0 * math.pi * 1.0 * t)
+        vw.step(dt, substeps=4)
+
+    assert np.all(np.isfinite(vw.qpos))
+    assert np.all(np.isfinite(vw.qvel))
+    steady_sep_mm = float(np.max(vw.joint_error)) * 1000.0
+    assert steady_sep_mm < 5.0, f"{xml_name} joint separation too high: {steady_sep_mm:.3f} mm"
+
+
+def test_soft_body_cloth_and_rigid_interaction():
+    w = joltsim.World()
+    w.add_ground_plane(z=0.0)
+
+    # Create an 8x8 horizontal cloth mesh at z=1.0 with 4 corners pinned
+    nx, ny = 8, 8
+    spacing = 0.15
+    verts = []
+    inv_masses = []
+    for iy in range(ny):
+        for ix in range(nx):
+            x = (ix - 0.5 * (nx - 1)) * spacing
+            y = (iy - 0.5 * (ny - 1)) * spacing
+            verts.extend([x, y, 0.0])
+            is_corner = (ix in (0, nx - 1)) and (iy in (0, ny - 1))
+            inv_masses.append(0.0 if is_corner else 1.0)
+
+    faces = []
+    for iy in range(ny - 1):
+        for ix in range(nx - 1):
+            v0 = iy * nx + ix
+            v1 = v0 + 1
+            v2 = v0 + nx
+            v3 = v2 + 1
+            faces.extend([v0, v2, v1, v1, v2, v3])
+
+    sb = joltsim.SoftBodyDesc()
+    sb.name = "cloth"
+    sb.pos = [0.0, 0.0, 1.0]
+    sb.vertices = verts
+    sb.inv_masses = inv_masses
+    sb.faces = faces
+    sb.compliance = 1e-4
+    sb.bend_compliance = 1e-3
+    sb.bend_type = joltsim.SoftBendType.Distance
+    sb_idx = w.add_soft_body(sb)
+    assert sb_idx == 0
+    assert w.num_soft_bodies == 1
+
+    # Drop a rigid sphere onto the center of the cloth
+    ball = joltsim.BodyDesc()
+    ball.name = "ball"
+    ball.pos = [0.0, 0.0, 1.5]
+    ball.mass = 1.0
+    s = joltsim.ShapeDesc()
+    s.type = joltsim.ShapeType.Sphere
+    s.radius = 0.15
+    ball.collision_shapes = [s]
+    w.add_body(ball)
+    w.optimize_broadphase()
+
+    v_view = w.soft_body_vertices(0)
+    f_view = w.soft_body_faces(0)
+    assert v_view.shape == (nx * ny, 3)
+    assert f_view.shape == (len(faces) // 3, 3)
+
+    for _ in range(90):
+        w.step(1.0 / 60.0, substeps=2)
+
+    # Corners remain pinned near z=1.0 while center sags below 1.0 under gravity + ball weight
+    center_idx = (ny // 2) * nx + (nx // 2)
+    assert abs(float(v_view[0, 2]) - 1.0) < 1e-3
+    assert float(v_view[center_idx, 2]) < 0.95
+    # Ball is supported by the cloth above ground
+    assert float(w.body_pos[1, 2]) > 0.2
+
+
+def test_bundled_assets_standalone():
+    for env_id in ("PandaReach-v0", "A1Walk-v0", "ClutteredGrasp-v0"):
+        env = jenvs.make(env_id, num_envs=2, num_threads=1)
+        obs, _ = env.reset(seed=0)
+        assert obs.shape[0] == 2
