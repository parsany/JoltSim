diff --git a/CMakeLists.txt b/CMakeLists.txt
index 85974d9..08d235d 100644
--- a/CMakeLists.txt
+++ b/CMakeLists.txt
@@ -49,6 +49,8 @@ find_package(nanobind CONFIG REQUIRED)
 nanobind_add_module(_core
   src/jolt_context.cpp
   src/articulation.cpp
+  src/sensors.cpp
+  src/ik.cpp
   src/world.cpp
   src/vec_world.cpp
   src/python/module.cpp
diff --git a/examples/train_ppo.py b/examples/train_ppo.py
new file mode 100644
index 0000000..6bc4d70
--- /dev/null
+++ b/examples/train_ppo.py
@@ -0,0 +1,144 @@
+#!/usr/bin/env python3
+"""Minimal PyTorch PPO smoke test running CPU JoltSim rollouts with CUDA policy updates."""
+
+from __future__ import annotations
+
+import argparse
+import time
+
+import numpy as np
+import torch
+import torch.nn as nn
+from torch.distributions import Normal
+
+import joltsim
+import joltsim.envs as jenvs
+
+
+class ActorCritic(nn.Module):
+    def __init__(self, obs_dim: int, act_dim: int) -> None:
+        super().__init__()
+        self.net = nn.Sequential(
+            nn.Linear(obs_dim, 128),
+            nn.Tanh(),
+            nn.Linear(128, 128),
+            nn.Tanh(),
+        )
+        self.mu = nn.Linear(128, act_dim)
+        self.log_std = nn.Parameter(torch.zeros(act_dim))
+        self.v = nn.Linear(128, 1)
+
+    def forward(self, x: torch.Tensor):
+        h = self.net(x)
+        return self.mu(h), self.v(h).squeeze(-1)
+
+    def act(self, x: torch.Tensor):
+        mu, val = self(x)
+        std = torch.exp(self.log_std.clamp(-4.0, 1.0))
+        dist = Normal(mu, std)
+        a = dist.sample()
+        logp = dist.log_prob(a).sum(dim=-1)
+        return a, logp, val
+
+
+def main() -> None:
+    parser = argparse.ArgumentParser()
+    parser.add_argument("--env", type=str, default="PandaReach-v0")
+    parser.add_argument("--num-envs", type=int, default=32)
+    parser.add_argument("--rollout-steps", type=int, default=64)
+    parser.add_argument("--total-steps", type=int, default=32768)
+    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
+    parser.add_argument("--lr", type=float, default=3e-4)
+    args = parser.parse_args()
+
+    device = args.device
+    if device.startswith("cuda") and not torch.cuda.is_available():
+        print("CUDA not available, falling back to CPU")
+        device = "cpu"
+
+    env = jenvs.make(args.env, num_envs=args.num_envs)
+    obs_dim = env.single_observation_space.shape[0]
+    act_dim = env.single_action_space.shape[0]
+
+    model = ActorCritic(obs_dim, act_dim).to(device)
+    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
+
+    obs_np, _ = env.reset(seed=0)
+    obs = joltsim.to_torch(obs_np, device=device)
+
+    n_envs = args.num_envs
+    T = args.rollout_steps
+    num_updates = max(1, args.total_steps // (n_envs * T))
+
+    t_start = time.perf_counter()
+    completed_returns = []
+
+    for upd in range(1, num_updates + 1):
+        buf_obs = torch.zeros((T, n_envs, obs_dim), device=device)
+        buf_act = torch.zeros((T, n_envs, act_dim), device=device)
+        buf_logp = torch.zeros((T, n_envs), device=device)
+        buf_rew = torch.zeros((T, n_envs), device=device)
+        buf_done = torch.zeros((T, n_envs), device=device)
+        buf_val = torch.zeros((T, n_envs), device=device)
+
+        for t in range(T):
+            with torch.no_grad():
+                act, logp, val = model.act(obs)
+            act_np = act.cpu().numpy()
+            next_obs_np, rew_np, term_np, trunc_np, infos = env.step(act_np)
+            if "episode_returns" in infos:
+                completed_returns.extend(infos["episode_returns"].tolist())
+
+            buf_obs[t] = obs
+            buf_act[t] = act
+            buf_logp[t] = logp
+            buf_val[t] = val
+            buf_rew[t] = joltsim.to_torch(rew_np, device=device)
+            buf_done[t] = joltsim.to_torch(np.logical_or(term_np, trunc_np).astype(np.float32), device=device)
+            obs = joltsim.to_torch(next_obs_np, device=device)
+
+        with torch.no_grad():
+            _, next_val = model(obs)
+
+        # GAE
+        adv = torch.zeros_like(buf_rew)
+        last_gae = torch.zeros(n_envs, device=device)
+        gamma, lam = 0.99, 0.95
+        for t in reversed(range(T)):
+            next_nonterminal = 1.0 - buf_done[t]
+            next_v = next_val if t == T - 1 else buf_val[t + 1]
+            delta = buf_rew[t] + gamma * next_v * next_nonterminal - buf_val[t]
+            last_gae = delta + gamma * lam * next_nonterminal * last_gae
+            adv[t] = last_gae
+        ret = adv + buf_val
+        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
+
+        b_obs = buf_obs.reshape(-1, obs_dim)
+        b_act = buf_act.reshape(-1, act_dim)
+        b_logp = buf_logp.reshape(-1)
+        b_adv = adv.reshape(-1)
+        b_ret = ret.reshape(-1)
+
+        for _ in range(4):
+            mu, v_pred = model(b_obs)
+            std = torch.exp(model.log_std.clamp(-4.0, 1.0))
+            dist = Normal(mu, std)
+            new_logp = dist.log_prob(b_act).sum(dim=-1)
+            ratio = torch.exp(new_logp - b_logp)
+            pg_loss = -torch.min(ratio * b_adv, torch.clamp(ratio, 0.8, 1.2) * b_adv).mean()
+            v_loss = 0.5 * ((v_pred - b_ret) ** 2).mean()
+            loss = pg_loss + 0.5 * v_loss
+            opt.zero_grad()
+            loss.backward()
+            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
+            opt.step()
+
+        if upd % 4 == 0 or upd == num_updates:
+            elapsed = time.perf_counter() - t_start
+            sps = (upd * n_envs * T) / elapsed
+            mean_ret = float(np.mean(completed_returns[-32:])) if completed_returns else float("nan")
+            print(f"[upd {upd:3d}/{num_updates}] steps={upd*n_envs*T:6d} | SPS={sps:8.1f} | mean_ret={mean_ret:7.2f} | device={device}")
+
+
+if __name__ == "__main__":
+    main()
diff --git a/include/joltsim/ik.hpp b/include/joltsim/ik.hpp
new file mode 100644
index 0000000..4bfe64c
--- /dev/null
+++ b/include/joltsim/ik.hpp
@@ -0,0 +1,25 @@
+#pragma once
+
+#include "joltsim/articulation.hpp"
+
+#include <Jolt/Jolt.h>
+#include <Jolt/Physics/PhysicsSystem.h>
+
+#include <cstdint>
+#include <vector>
+
+namespace joltsim {
+
+/// Damped Least-Squares Inverse Kinematics on an articulation kinematic chain.
+std::vector<float> solve_dls_ik(const JPH::PhysicsSystem& sys,
+                                const ArticulationRuntime& art,
+                                uint32_t target_link_idx,
+                                const float target_pos[3],
+                                const float* target_quat_xyzw,
+                                const float* q_init,
+                                const float* qpos_world,
+                                int max_iters,
+                                float tol,
+                                float damping);
+
+} // namespace joltsim
diff --git a/include/joltsim/sensors.hpp b/include/joltsim/sensors.hpp
new file mode 100644
index 0000000..1882978
--- /dev/null
+++ b/include/joltsim/sensors.hpp
@@ -0,0 +1,73 @@
+#pragma once
+
+#include "joltsim/aligned_buffer.hpp"
+#include "joltsim/types.hpp"
+
+#include <Jolt/Jolt.h>
+#include <Jolt/Physics/Collision/ContactListener.h>
+#include <Jolt/Physics/PhysicsStepListener.h>
+
+#include <atomic>
+#include <cstdint>
+
+namespace JPH {
+class PhysicsSystem;
+}
+
+namespace joltsim {
+
+class WorldStepListener final : public JPH::PhysicsStepListener {
+public:
+    explicit WorldStepListener(std::atomic<uint32_t>* contact_count)
+        : contact_count_(contact_count) {}
+
+    void OnStep(const JPH::PhysicsStepListenerContext& inContext) override;
+
+private:
+    std::atomic<uint32_t>* contact_count_;
+};
+
+class WorldContactListener final : public JPH::ContactListener {
+public:
+    WorldContactListener(uint32_t env_id,
+                         AlignedBuffer<ContactEvent, 64>* buffer,
+                         std::atomic<uint32_t>* contact_count,
+                         uint32_t max_contacts)
+        : env_id_(env_id),
+          buffer_(buffer),
+          contact_count_(contact_count),
+          max_contacts_(max_contacts) {}
+
+    void set_env_id(uint32_t env_id) { env_id_ = env_id; }
+
+    void OnContactAdded(const JPH::Body& inBody1,
+                        const JPH::Body& inBody2,
+                        const JPH::ContactManifold& inManifold,
+                        JPH::ContactSettings& ioSettings) override;
+
+    void OnContactPersisted(const JPH::Body& inBody1,
+                            const JPH::Body& inBody2,
+                            const JPH::ContactManifold& inManifold,
+                            JPH::ContactSettings& ioSettings) override;
+
+private:
+    void record_contact(const JPH::Body& inBody1,
+                        const JPH::Body& inBody2,
+                        const JPH::ContactManifold& inManifold,
+                        const JPH::ContactSettings& ioSettings,
+                        bool persisted);
+
+    uint32_t env_id_ = 0;
+    AlignedBuffer<ContactEvent, 64>* buffer_ = nullptr;
+    std::atomic<uint32_t>* contact_count_ = nullptr;
+    uint32_t max_contacts_ = 0;
+};
+
+void cast_ray_batch(const JPH::PhysicsSystem& sys,
+                    const float* starts,
+                    const float* directions,
+                    uint32_t num_rays,
+                    float max_dist,
+                    RayHit* out_hits);
+
+} // namespace joltsim
diff --git a/include/joltsim/types.hpp b/include/joltsim/types.hpp
index f9edbfd..4a873e1 100644
--- a/include/joltsim/types.hpp
+++ b/include/joltsim/types.hpp
@@ -19,8 +19,32 @@ struct SolverConfig {
     uint32_t max_bodies = 1024;
     uint32_t max_body_pairs = 8192;
     uint32_t max_contact_constraints = 4096;
+    uint32_t max_contacts = 1024;
 };
 
+struct alignas(64) ContactEvent {
+    uint32_t env_id = 0;
+    uint32_t body1 = 0;
+    uint32_t body2 = 0;
+    uint32_t flags = 0;       // bit 0: persisted, bit 1: sensor
+    float px = 0.0f, py = 0.0f, pz = 0.0f;
+    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
+    float impulse = 0.0f;
+    float penetration = 0.0f;
+    uint32_t _pad[4] = {0, 0, 0, 0};
+};
+static_assert(sizeof(ContactEvent) == 64, "ContactEvent must be 64 bytes");
+static_assert(alignof(ContactEvent) == 64, "ContactEvent must be 64-byte aligned");
+
+struct alignas(32) RayHit {
+    int32_t body_idx = -1;
+    float fraction = 1.0f;
+    float px = 0.0f, py = 0.0f, pz = 0.0f;
+    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
+};
+static_assert(sizeof(RayHit) == 32, "RayHit must be 32 bytes");
+static_assert(alignof(RayHit) == 32, "RayHit must be 32-byte aligned");
+
 enum class ShapeType : uint8_t {
     Box = 0,
     Sphere = 1,
diff --git a/include/joltsim/vec_world.hpp b/include/joltsim/vec_world.hpp
index 84e0326..e737311 100644
--- a/include/joltsim/vec_world.hpp
+++ b/include/joltsim/vec_world.hpp
@@ -8,6 +8,7 @@
 #include <cstdint>
 #include <memory>
 #include <mutex>
+#include <string>
 #include <thread>
 #include <vector>
 
@@ -22,7 +23,7 @@ public:
     VecWorld(const VecWorld&) = delete;
     VecWorld& operator=(const VecWorld&) = delete;
 
-    void add_ground_plane(float y = 0.0f, float friction = 0.8f, float restitution = 0.0f);
+    void add_ground_plane(float z = 0.0f, float friction = 0.8f, float restitution = 0.0f);
     uint32_t add_body(const BodyDesc& desc);
     uint32_t add_articulation(const ArticulationDesc& desc);
 
@@ -37,6 +38,35 @@ public:
     void reset_envs(const uint32_t* env_ids, uint32_t count);
 
     void set_articulation_motor_config(uint32_t art_idx, uint32_t joint_idx, const MotorConfig& motor);
+    void set_body_poses(const uint32_t* env_ids,
+                        uint32_t count,
+                        uint32_t body_idx,
+                        const float* pos_2d,
+                        const float* quat_2d);
+
+    // Phase 2: Batched contacts, multi-threaded raycasts, IK, and state snapshots
+    uint32_t total_contact_count() const { return total_contacts_; }
+    const ContactEvent* contacts_data() const { return contacts_.data(); }
+    const uint32_t* contact_counts_data() const { return contact_counts_.data(); }
+
+    RayHit* raycast_batch(const float* starts,
+                          const float* directions,
+                          uint32_t num_rays,
+                          float max_dist,
+                          bool per_env_rays);
+
+    std::vector<float> calculate_ik(uint32_t env_idx,
+                                    uint32_t art_idx,
+                                    uint32_t link_idx,
+                                    const float target_pos[3],
+                                    const float* target_quat_xyzw = nullptr,
+                                    const float* q_init = nullptr,
+                                    int max_iters = 64,
+                                    float tol = 1e-4f,
+                                    float damping = 0.05f) const;
+
+    std::vector<std::string> save_state() const;
+    void load_state(const std::vector<std::string>& states);
 
     uint32_t num_envs() const { return num_envs_; }
     uint32_t num_threads() const { return num_threads_; }
@@ -58,8 +88,11 @@ public:
     float* body_angvel_data() { return body_angvel_.data(); }
 
 private:
+    enum class WorkMode : uint8_t { Step, Raycast };
+
     void sync_dimensions_and_buffers();
     void gather_world_state(uint32_t env_idx);
+    void gather_contacts();
     void worker_loop(uint32_t worker_idx);
 
     uint32_t num_envs_ = 1;
@@ -69,6 +102,8 @@ private:
     uint32_t nu_ = 0;
     uint32_t nj_ = 0;
     uint32_t nb_ = 0;
+    uint32_t max_contacts_per_env_ = 1024;
+    uint32_t total_contacts_ = 0;
 
     std::vector<std::unique_ptr<World>> worlds_;
 
@@ -81,12 +116,20 @@ private:
     std::condition_variable cv_work_;
     std::condition_variable cv_done_;
     bool stop_workers_ = false;
+    WorkMode work_mode_ = WorkMode::Step;
     uint64_t step_generation_ = 0;
     uint32_t active_workers_ = 0;
     float step_dt_ = 1.0f / 60.0f;
     int step_substeps_ = 1;
     uint32_t step_error_mask_ = 0;
 
+    // Raycast task parameters
+    const float* ray_starts_ = nullptr;
+    const float* ray_dirs_ = nullptr;
+    uint32_t ray_count_ = 0;
+    float ray_max_dist_ = 10.0f;
+    bool ray_per_env_ = false;
+
     AlignedBuffer<float, 64> qpos_;
     AlignedBuffer<float, 64> qvel_;
     AlignedBuffer<float, 64> ctrl_;
@@ -96,6 +139,10 @@ private:
     AlignedBuffer<float, 64> body_quat_;
     AlignedBuffer<float, 64> body_linvel_;
     AlignedBuffer<float, 64> body_angvel_;
+
+    AlignedBuffer<ContactEvent, 64> contacts_;
+    AlignedBuffer<uint32_t, 64> contact_counts_;
+    AlignedBuffer<RayHit, 32> ray_hits_;
 };
 
 } // namespace joltsim
diff --git a/include/joltsim/world.hpp b/include/joltsim/world.hpp
index 5c94d19..222da7e 100644
--- a/include/joltsim/world.hpp
+++ b/include/joltsim/world.hpp
@@ -3,6 +3,7 @@
 #include "joltsim/aligned_buffer.hpp"
 #include "joltsim/articulation.hpp"
 #include "joltsim/jolt_context.hpp"
+#include "joltsim/sensors.hpp"
 #include "joltsim/types.hpp"
 
 #include <Jolt/Jolt.h>
@@ -12,8 +13,10 @@
 #include <Jolt/Physics/PhysicsSystem.h>
 #include <Jolt/Physics/StateRecorderImpl.h>
 
+#include <atomic>
 #include <cstdint>
 #include <memory>
+#include <string>
 #include <vector>
 
 namespace joltsim {
@@ -50,6 +53,33 @@ public:
 
     void set_articulation_motor_config(uint32_t art_idx, uint32_t joint_idx, const MotorConfig& motor);
     void set_articulation_state(uint32_t art_idx, const float* qpos_in, const float* qvel_in);
+    void set_body_pose(uint32_t body_idx, const float pos[3], const float quat[4]);
+
+    void set_env_id(uint32_t env_id);
+
+    // Phase 2: Sensors, IK, and State Serialization
+    uint32_t contact_count() const;
+    const ContactEvent* contacts_data() const { return contacts_.data(); }
+
+    void raycast_batch_into(const float* starts,
+                            const float* directions,
+                            uint32_t num_rays,
+                            float max_dist,
+                            RayHit* out_hits) const;
+    RayHit* raycast_batch(const float* starts, const float* directions, uint32_t num_rays, float max_dist);
+    uint32_t ray_hit_count() const { return last_ray_count_; }
+
+    std::vector<float> calculate_ik(uint32_t art_idx,
+                                    uint32_t link_idx,
+                                    const float target_pos[3],
+                                    const float* target_quat_xyzw = nullptr,
+                                    const float* q_init = nullptr,
+                                    int max_iters = 64,
+                                    float tol = 1e-4f,
+                                    float damping = 0.05f) const;
+
+    std::string save_state() const;
+    void load_state(const std::string& data);
 
     uint32_t num_bodies() const { return static_cast<uint32_t>(body_ids_.size()); }
     uint32_t num_articulations() const { return static_cast<uint32_t>(articulations_.size()); }
@@ -120,6 +150,14 @@ private:
     AlignedBuffer<float, 64> body_quat_;
     AlignedBuffer<float, 64> body_linvel_;
     AlignedBuffer<float, 64> body_angvel_;
+
+    AlignedBuffer<ContactEvent, 64> contacts_;
+    std::atomic<uint32_t> contact_count_{0};
+    std::unique_ptr<WorldStepListener> step_listener_;
+    std::unique_ptr<WorldContactListener> contact_listener_;
+
+    AlignedBuffer<RayHit, 32> ray_hits_;
+    uint32_t last_ray_count_ = 0;
 };
 
 } // namespace joltsim
diff --git a/pyproject.toml b/pyproject.toml
index 2fb5792..810b7ff 100644
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -11,6 +11,9 @@ requires-python = ">=3.10"
 license = { text = "MIT" }
 dependencies = ["numpy>=1.26"]
 
+[project.optional-dependencies]
+rl = ["gymnasium>=1.0", "torch>=2.2"]
+
 [tool.scikit-build]
 cmake.build-type = "Release"
 cmake.args = [
diff --git a/python/joltsim/__init__.py b/python/joltsim/__init__.py
index 0e4f99d..3275aa7 100644
--- a/python/joltsim/__init__.py
+++ b/python/joltsim/__init__.py
@@ -1,4 +1,6 @@
 from joltsim._core import (
+    CONTACT_DTYPE,
+    RAY_HIT_DTYPE,
     ArticulationDesc,
     BodyDesc,
     JointDesc,
@@ -11,9 +13,12 @@ from joltsim._core import (
     VecWorld,
     World,
 )
+from joltsim.torch_bridge import to_torch
 from joltsim.urdf import UrdfModel, load_urdf
 
 __all__ = [
+    "CONTACT_DTYPE",
+    "RAY_HIT_DTYPE",
     "ArticulationDesc",
     "BodyDesc",
     "JointDesc",
@@ -27,4 +32,5 @@ __all__ = [
     "VecWorld",
     "World",
     "load_urdf",
+    "to_torch",
 ]
diff --git a/python/joltsim/envs/__init__.py b/python/joltsim/envs/__init__.py
new file mode 100644
index 0000000..711f11c
--- /dev/null
+++ b/python/joltsim/envs/__init__.py
@@ -0,0 +1,20 @@
+from __future__ import annotations
+
+from joltsim.envs.a1_walk import A1WalkEnv
+from joltsim.envs.cluttered_grasp import ClutteredGraspEnv
+from joltsim.envs.panda_reach import PandaReachEnv
+
+_REGISTRY = {
+    "PandaReach-v0": PandaReachEnv,
+    "A1Walk-v0": A1WalkEnv,
+    "ClutteredGrasp-v0": ClutteredGraspEnv,
+}
+
+
+def make(env_id: str, **kwargs):
+    if env_id not in _REGISTRY:
+        raise KeyError(f"Unknown JoltSim env '{env_id}'. Available: {list(_REGISTRY.keys())}")
+    return _REGISTRY[env_id](**kwargs)
+
+
+__all__ = ["A1WalkEnv", "ClutteredGraspEnv", "PandaReachEnv", "make"]
diff --git a/python/joltsim/envs/a1_walk.py b/python/joltsim/envs/a1_walk.py
new file mode 100644
index 0000000..161e88b
--- /dev/null
+++ b/python/joltsim/envs/a1_walk.py
@@ -0,0 +1,81 @@
+from __future__ import annotations
+
+from pathlib import Path
+from typing import Tuple
+
+import gymnasium as gym
+import numpy as np
+
+import joltsim
+from joltsim.gym import JoltVectorEnv
+
+_DEFAULT_A1_URDF = (
+    Path(__file__).resolve().parents[4]
+    / "bullet3/examples/pybullet/gym/pybullet_data/a1/a1.urdf"
+)
+
+
+class A1WalkEnv(JoltVectorEnv):
+    """Floating-base 12-DoF Unitree A1 quadruped locomotion environment."""
+
+    def __init__(
+        self,
+        num_envs: int = 16,
+        num_threads: int = 0,
+        urdf_path: str | Path = _DEFAULT_A1_URDF,
+        max_episode_steps: int = 300,
+    ) -> None:
+        cfg = joltsim.SolverConfig()
+        cfg.num_velocity_steps = 16
+        cfg.num_position_steps = 4
+        cfg.max_bodies = 64
+        cfg.max_body_pairs = 512
+        cfg.max_contact_constraints = 256
+
+        vw = joltsim.VecWorld(num_envs=num_envs, num_threads=num_threads, config=cfg)
+        vw.add_ground_plane(z=0.0, friction=1.0)
+        model = joltsim.load_urdf(
+            urdf_path, base_pos=(0.0, 0.0, 0.35), fixed_base=False, default_kp=80.0, default_kd=3.0
+        )
+        vw.add_articulation(model.desc)
+        vw.optimize_broadphase()
+
+        self._nominal = np.tile(np.array([0.0, 0.9, -1.8], dtype=np.float32), 4)
+        self._last_actions = np.zeros((num_envs, 12), dtype=np.float32)
+
+        obs_dim = 1 + 4 + 3 + 3 + 12 + 12  # trunk_z, quat, linvel, angvel, q_j, dq_j
+        single_obs = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
+        single_act = gym.spaces.Box(-1.0, 1.0, shape=(12,), dtype=np.float32)
+        super().__init__(vw, single_obs, single_act, dt=1.0 / 60.0, substeps=4, max_episode_steps=max_episode_steps)
+
+    def _reset_task_envs(self, env_ids: np.ndarray) -> None:
+        self._last_actions[env_ids] = 0.0
+        self.vec_world.ctrl[env_ids] = self._nominal
+
+    def _apply_actions(self, actions: np.ndarray) -> None:
+        self._last_actions[:] = actions
+        self.vec_world.ctrl[:] = self._nominal + 0.4 * actions
+
+    def _compute_observations(self) -> np.ndarray:
+        qpos = self.vec_world.qpos
+        qvel = self.vec_world.qvel
+        trunk_z = qpos[:, 2:3]
+        trunk_quat = qpos[:, 3:7]
+        linvel = np.clip(qvel[:, 0:3], -10.0, 10.0)
+        angvel = np.clip(qvel[:, 3:6], -10.0, 10.0)
+        jpos = qpos[:, 7:19]
+        jvel = np.clip(qvel[:, 6:18], -20.0, 20.0)
+        return np.concatenate([trunk_z, trunk_quat, linvel, angvel, jpos, jvel], axis=1).astype(np.float32)
+
+    def _compute_rewards_and_dones(self) -> Tuple[np.ndarray, np.ndarray]:
+        qpos = self.vec_world.qpos
+        qvel = self.vec_world.qvel
+        vx = qvel[:, 0]
+        trunk_z = qpos[:, 2]
+        # Uprightness from quaternion z-axis dot world z: 1 - 2*(qx^2 + qy^2)
+        up_z = 1.0 - 2.0 * (qpos[:, 3] ** 2 + qpos[:, 4] ** 2)
+        act_pen = 0.01 * np.sum(self._last_actions ** 2, axis=1)
+
+        fallen = (trunk_z < 0.16) | (up_z < 0.35)
+        rewards = (vx + 0.25 * up_z - act_pen - 2.0 * fallen.astype(np.float32)).astype(np.float32)
+        return rewards, fallen
diff --git a/python/joltsim/envs/cluttered_grasp.py b/python/joltsim/envs/cluttered_grasp.py
new file mode 100644
index 0000000..04ccf24
--- /dev/null
+++ b/python/joltsim/envs/cluttered_grasp.py
@@ -0,0 +1,111 @@
+from __future__ import annotations
+
+from pathlib import Path
+from typing import Tuple
+
+import gymnasium as gym
+import numpy as np
+
+import joltsim
+from joltsim.gym import JoltVectorEnv
+
+_DEFAULT_PANDA_URDF = (
+    Path(__file__).resolve().parents[4]
+    / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
+)
+
+
+class ClutteredGraspEnv(JoltVectorEnv):
+    """Franka Panda + 30 dynamic tabletop clutter objects + target cube."""
+
+    def __init__(
+        self,
+        num_envs: int = 16,
+        num_threads: int = 0,
+        num_clutter: int = 30,
+        urdf_path: str | Path = _DEFAULT_PANDA_URDF,
+        max_episode_steps: int = 150,
+    ) -> None:
+        cfg = joltsim.SolverConfig()
+        cfg.num_velocity_steps = 16
+        cfg.num_position_steps = 4
+        cfg.max_bodies = 256
+        cfg.max_body_pairs = 4096
+        cfg.max_contact_constraints = 2048
+
+        vw = joltsim.VecWorld(num_envs=num_envs, num_threads=num_threads, config=cfg)
+        vw.add_ground_plane(z=0.0, friction=0.8)
+
+        model = joltsim.load_urdf(urdf_path, fixed_base=True, default_kp=250.0, default_kd=25.0)
+        vw.add_articulation(model.desc)
+        self._ee_body_idx = 1 + len(model.link_names) - 3
+
+        # Target cube
+        target_bd = joltsim.BodyDesc()
+        target_bd.name = "target_cube"
+        target_bd.pos = [0.5, 0.0, 0.04]
+        target_bd.mass = 0.2
+        ts = joltsim.ShapeDesc()
+        ts.type = joltsim.ShapeType.Box
+        ts.half_extents = [0.025, 0.025, 0.025]
+        target_bd.collision_shapes = [ts]
+        self._target_body_idx = vw.add_body(target_bd)
+
+        # Clutter objects around the workspace
+        for i in range(num_clutter):
+            bd = joltsim.BodyDesc()
+            bd.name = f"clutter_{i}"
+            gx = 0.42 + (i % 5) * 0.07
+            gy = -0.22 + ((i // 5) % 6) * 0.08
+            gz = 0.04 + (i // 30) * 0.08
+            bd.pos = [float(gx), float(gy), float(gz)]
+            bd.mass = 0.15
+            sd = joltsim.ShapeDesc()
+            if i % 2 == 0:
+                sd.type = joltsim.ShapeType.Box
+                sd.half_extents = [0.02, 0.02, 0.02]
+            else:
+                sd.type = joltsim.ShapeType.Sphere
+                sd.radius = 0.02
+            bd.collision_shapes = [sd]
+            vw.add_body(bd)
+
+        vw.optimize_broadphase()
+
+        self._nominal = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)
+        obs_dim = 9 + 9 + 3 + 3  # qpos, qvel, ee_pos, target_pos
+        single_obs = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
+        single_act = gym.spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)  # 7 arm + 1 gripper open/close
+        super().__init__(vw, single_obs, single_act, dt=1.0 / 60.0, substeps=4, max_episode_steps=max_episode_steps)
+
+    def _reset_task_envs(self, env_ids: np.ndarray) -> None:
+        n = len(env_ids)
+        pos = np.zeros((n, 3), dtype=np.float32)
+        pos[:, 0] = self.np_random.uniform(0.40, 0.62, size=n).astype(np.float32)
+        pos[:, 1] = self.np_random.uniform(-0.18, 0.18, size=n).astype(np.float32)
+        pos[:, 2] = 0.03
+        quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 1))
+        self.vec_world.set_body_poses(env_ids, self._target_body_idx, pos, quat)
+        self.vec_world.ctrl[env_ids] = self._nominal
+
+    def _apply_actions(self, actions: np.ndarray) -> None:
+        self.vec_world.ctrl[:, :7] = self._nominal[:7] + 0.8 * actions[:, :7]
+        grip = 0.02 * (actions[:, 7] + 1.0)  # [0.0, 0.04]
+        self.vec_world.ctrl[:, 7] = grip
+        self.vec_world.ctrl[:, 8] = grip
+
+    def _compute_observations(self) -> np.ndarray:
+        q = self.vec_world.qpos[:, :9]
+        dq = np.clip(self.vec_world.qvel[:, :9], -10.0, 10.0)
+        ee = self.vec_world.body_pos[:, self._ee_body_idx, :]
+        tgt = self.vec_world.body_pos[:, self._target_body_idx, :]
+        return np.concatenate([q, dq, ee, tgt], axis=1).astype(np.float32)
+
+    def _compute_rewards_and_dones(self) -> Tuple[np.ndarray, np.ndarray]:
+        ee = self.vec_world.body_pos[:, self._ee_body_idx, :]
+        tgt = self.vec_world.body_pos[:, self._target_body_idx, :]
+        dist = np.linalg.norm(ee - tgt, axis=1)
+        lift = np.maximum(0.0, tgt[:, 2] - 0.03)
+        rewards = (-dist + 5.0 * lift).astype(np.float32)
+        terminated = np.zeros(self.num_envs, dtype=bool)
+        return rewards, terminated
diff --git a/python/joltsim/envs/panda_reach.py b/python/joltsim/envs/panda_reach.py
new file mode 100644
index 0000000..f63a853
--- /dev/null
+++ b/python/joltsim/envs/panda_reach.py
@@ -0,0 +1,76 @@
+from __future__ import annotations
+
+from pathlib import Path
+from typing import Tuple
+
+import gymnasium as gym
+import numpy as np
+
+import joltsim
+from joltsim.gym import JoltVectorEnv
+
+_DEFAULT_PANDA_URDF = (
+    Path(__file__).resolve().parents[4]
+    / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
+)
+
+
+class PandaReachEnv(JoltVectorEnv):
+    """Fixed-base 7-DoF Franka Panda reaching randomized 3D end-effector goals."""
+
+    def __init__(
+        self,
+        num_envs: int = 16,
+        num_threads: int = 0,
+        urdf_path: str | Path = _DEFAULT_PANDA_URDF,
+        max_episode_steps: int = 150,
+    ) -> None:
+        cfg = joltsim.SolverConfig()
+        cfg.num_velocity_steps = 16
+        cfg.num_position_steps = 4
+        cfg.max_bodies = 64
+        cfg.max_body_pairs = 512
+        cfg.max_contact_constraints = 256
+
+        vw = joltsim.VecWorld(num_envs=num_envs, num_threads=num_threads, config=cfg)
+        vw.add_ground_plane(z=-0.01)
+        model = joltsim.load_urdf(urdf_path, fixed_base=True, default_kp=250.0, default_kd=25.0)
+        vw.add_articulation(model.desc)
+        vw.optimize_broadphase()
+
+        # Ground is body 0; links start at body 1. Last merged link is panda_hand (before 2 fingers).
+        self._ee_body_idx = 1 + len(model.link_names) - 3
+        self._nominal = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7], dtype=np.float32)
+        self._goals = np.zeros((num_envs, 3), dtype=np.float32)
+
+        obs_dim = 7 + 7 + 3 + 3  # qpos[:7], qvel[:7], ee_pos(3), goal(3)
+        single_obs = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
+        single_act = gym.spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
+        super().__init__(vw, single_obs, single_act, dt=1.0 / 60.0, substeps=4, max_episode_steps=max_episode_steps)
+
+    def _reset_task_envs(self, env_ids: np.ndarray) -> None:
+        n = len(env_ids)
+        self._goals[env_ids, 0] = self.np_random.uniform(0.30, 0.65, size=n).astype(np.float32)
+        self._goals[env_ids, 1] = self.np_random.uniform(-0.30, 0.30, size=n).astype(np.float32)
+        self._goals[env_ids, 2] = self.np_random.uniform(0.25, 0.65, size=n).astype(np.float32)
+        self.vec_world.ctrl[env_ids, :7] = self._nominal
+        self.vec_world.ctrl[env_ids, 7:9] = 0.03
+
+    def _apply_actions(self, actions: np.ndarray) -> None:
+        # Residual target around nominal pose
+        self.vec_world.ctrl[:, :7] = self._nominal + 0.8 * actions
+        self.vec_world.ctrl[:, 7:9] = 0.03
+
+    def _compute_observations(self) -> np.ndarray:
+        q = self.vec_world.qpos[:, :7]
+        dq = np.clip(self.vec_world.qvel[:, :7], -10.0, 10.0)
+        ee = self.vec_world.body_pos[:, self._ee_body_idx, :]
+        return np.concatenate([q, dq, ee, self._goals], axis=1).astype(np.float32)
+
+    def _compute_rewards_and_dones(self) -> Tuple[np.ndarray, np.ndarray]:
+        ee = self.vec_world.body_pos[:, self._ee_body_idx, :]
+        dist = np.linalg.norm(ee - self._goals, axis=1)
+        success = dist < 0.03
+        rewards = (-dist + 1.0 * success.astype(np.float32)).astype(np.float32)
+        terminated = np.zeros(self.num_envs, dtype=bool)
+        return rewards, terminated
diff --git a/python/joltsim/gym.py b/python/joltsim/gym.py
new file mode 100644
index 0000000..bbc6225
--- /dev/null
+++ b/python/joltsim/gym.py
@@ -0,0 +1,105 @@
+from __future__ import annotations
+
+from typing import Any, Dict, Optional, Tuple
+import numpy as np
+
+try:
+    import gymnasium as gym
+    from gymnasium.vector.utils import batch_space
+except ImportError as exc:
+    raise ImportError(
+        "gymnasium is required for joltsim.gym. Install with `pip install joltsim[rl]`."
+    ) from exc
+
+from joltsim._core import VecWorld
+
+
+class JoltVectorEnv(gym.vector.VectorEnv):
+    """Base Gymnasium VectorEnv wrapping a JoltSim VecWorld with zero-copy stepping and auto-reset."""
+
+    metadata = {"render_modes": []}
+
+    def __init__(
+        self,
+        vec_world: VecWorld,
+        single_observation_space: gym.Space,
+        single_action_space: gym.Space,
+        dt: float = 1.0 / 60.0,
+        substeps: int = 4,
+        max_episode_steps: int = 200,
+    ) -> None:
+        self.vec_world = vec_world
+        self.dt = float(dt)
+        self.substeps = int(substeps)
+        self.max_episode_steps = int(max_episode_steps)
+
+        self.num_envs = int(vec_world.num_envs)
+        self.single_observation_space = single_observation_space
+        self.single_action_space = single_action_space
+        self.observation_space = batch_space(single_observation_space, self.num_envs)
+        self.action_space = batch_space(single_action_space, self.num_envs)
+
+        self._step_counts = np.zeros(self.num_envs, dtype=np.int32)
+        self._ep_returns = np.zeros(self.num_envs, dtype=np.float32)
+        super().__init__()
+
+    # Subclass hooks
+    def _reset_task_envs(self, env_ids: np.ndarray) -> None:
+        pass
+
+    def _apply_actions(self, actions: np.ndarray) -> None:
+        self.vec_world.ctrl[:] = actions
+
+    def _compute_observations(self) -> np.ndarray:
+        raise NotImplementedError
+
+    def _compute_rewards_and_dones(self) -> Tuple[np.ndarray, np.ndarray]:
+        raise NotImplementedError
+
+    def reset(
+        self,
+        *,
+        seed: Optional[int] = None,
+        options: Optional[Dict[str, Any]] = None,
+    ) -> Tuple[np.ndarray, Dict[str, Any]]:
+        super().reset(seed=seed, options=options)
+        self.vec_world.reset_all()
+        all_ids = np.arange(self.num_envs, dtype=np.uint32)
+        self._reset_task_envs(all_ids)
+        self._step_counts.fill(0)
+        self._ep_returns.fill(0.0)
+        obs = self._compute_observations()
+        return obs, {}
+
+    def step(
+        self, actions: np.ndarray
+    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
+        act = np.asarray(actions, dtype=np.float32)
+        if act.ndim == 1:
+            act = act.reshape(self.num_envs, -1)
+        act = np.clip(act, self.action_space.low, self.action_space.high)
+
+        self._apply_actions(act)
+        self.vec_world.step(self.dt, self.substeps)
+        self._step_counts += 1
+
+        obs = self._compute_observations()
+        rewards, terminated = self._compute_rewards_and_dones()
+        self._ep_returns += rewards
+        truncated = self._step_counts >= self.max_episode_steps
+        dones = np.logical_or(terminated, truncated)
+
+        infos: Dict[str, Any] = {}
+        if np.any(dones):
+            done_ids = np.nonzero(dones)[0].astype(np.uint32)
+            infos["final_observation"] = obs.copy()
+            infos["_final_observation"] = dones.copy()
+            infos["episode_returns"] = self._ep_returns[done_ids].copy()
+
+            self.vec_world.reset_envs(done_ids)
+            self._reset_task_envs(done_ids)
+            self._step_counts[done_ids] = 0
+            self._ep_returns[done_ids] = 0.0
+            obs = self._compute_observations()
+
+        return obs, rewards, terminated, truncated, infos
diff --git a/python/joltsim/torch_bridge.py b/python/joltsim/torch_bridge.py
new file mode 100644
index 0000000..d8d3ded
--- /dev/null
+++ b/python/joltsim/torch_bridge.py
@@ -0,0 +1,31 @@
+from __future__ import annotations
+
+import numpy as np
+
+
+def to_torch(
+    array: np.ndarray,
+    device: str = "cuda",
+    non_blocking: bool = True,
+):
+    """Convert a NumPy array to a PyTorch tensor, using pinned host memory for async CUDA transfer.
+
+    PyTorch is imported lazily so `import joltsim` never fails when torch is not installed.
+    """
+    try:
+        import torch
+    except ImportError as exc:
+        raise ImportError(
+            "PyTorch is required for joltsim.to_torch(). Install with `pip install joltsim[rl]`."
+        ) from exc
+
+    arr = np.ascontiguousarray(array)
+    cpu_tensor = torch.from_numpy(arr)
+
+    if device == "cpu" or (device.startswith("cuda") and not torch.cuda.is_available()):
+        return cpu_tensor if device == "cpu" else cpu_tensor.to("cpu")
+
+    if device.startswith("cuda"):
+        return cpu_tensor.pin_memory().to(device=device, non_blocking=non_blocking)
+
+    return cpu_tensor.to(device=device, non_blocking=non_blocking)
diff --git a/src/ik.cpp b/src/ik.cpp
new file mode 100644
index 0000000..2bcb7fc
--- /dev/null
+++ b/src/ik.cpp
@@ -0,0 +1,283 @@
+#include "joltsim/ik.hpp"
+
+#include <Jolt/Physics/Body/Body.h>
+#include <Jolt/Physics/Body/BodyLock.h>
+
+#include <algorithm>
+#include <array>
+#include <cmath>
+#include <stdexcept>
+
+namespace joltsim {
+
+namespace {
+
+struct Transform {
+    JPH::Vec3 p = JPH::Vec3::sZero();
+    JPH::Quat q = JPH::Quat::sIdentity();
+};
+
+Transform compose(const Transform& a, const Transform& b) {
+    return {a.p + a.q * b.p, (a.q * b.q).Normalized()};
+}
+
+Transform inverse_tf(const Transform& a) {
+    JPH::Quat q_inv = a.q.Conjugated();
+    return {-(q_inv * a.p), q_inv};
+}
+
+/// Solve A * x = b for m <= 6 using partial-pivoted Gaussian elimination.
+bool solve_linear_small(int m, float A[6][6], float b[6], float x[6]) {
+    for (int col = 0; col < m; ++col) {
+        int pivot = col;
+        float max_val = std::abs(A[col][col]);
+        for (int row = col + 1; row < m; ++row) {
+            float v = std::abs(A[row][col]);
+            if (v > max_val) {
+                max_val = v;
+                pivot = row;
+            }
+        }
+        if (max_val < 1e-10f) {
+            return false;
+        }
+        if (pivot != col) {
+            for (int c = col; c < m; ++c) {
+                std::swap(A[col][c], A[pivot][c]);
+            }
+            std::swap(b[col], b[pivot]);
+        }
+        const float inv_diag = 1.0f / A[col][col];
+        for (int row = col + 1; row < m; ++row) {
+            const float factor = A[row][col] * inv_diag;
+            for (int c = col; c < m; ++c) {
+                A[row][c] -= factor * A[col][c];
+            }
+            b[row] -= factor * b[col];
+        }
+    }
+    for (int row = m - 1; row >= 0; --row) {
+        float sum = b[row];
+        for (int c = row + 1; c < m; ++c) {
+            sum -= A[row][c] * x[c];
+        }
+        x[row] = sum / A[row][row];
+    }
+    return true;
+}
+
+} // namespace
+
+std::vector<float> solve_dls_ik(const JPH::PhysicsSystem& sys,
+                                const ArticulationRuntime& art,
+                                uint32_t target_link_idx,
+                                const float target_pos[3],
+                                const float* target_quat_xyzw,
+                                const float* q_init,
+                                const float* qpos_world,
+                                int max_iters,
+                                float tol,
+                                float damping) {
+    const uint32_t n_links = static_cast<uint32_t>(art.link_body_ids.size());
+    if (target_link_idx >= n_links) {
+        throw std::out_of_range("target_link_idx out of range");
+    }
+
+    std::vector<float> q_out(art.nq, 0.0f);
+    if (q_init != nullptr) {
+        std::copy(q_init, q_init + art.nq, q_out.begin());
+    } else if (qpos_world != nullptr) {
+        std::copy(qpos_world + art.qpos_base, qpos_world + art.qpos_base + art.nq, q_out.begin());
+    }
+
+    // Build parent-joint lookup for each link
+    std::vector<int> parent_joint(n_links, -1);
+    for (uint32_t ji = 0; ji < static_cast<uint32_t>(art.joints.size()); ++ji) {
+        parent_joint[art.joints[ji].child_link_idx] = static_cast<int>(ji);
+    }
+
+    // Trace chain from root to target_link_idx
+    std::vector<uint32_t> chain_joints;
+    uint32_t cur = target_link_idx;
+    while (parent_joint[cur] >= 0) {
+        uint32_t ji = static_cast<uint32_t>(parent_joint[cur]);
+        chain_joints.push_back(ji);
+        cur = art.joints[ji].parent_link_idx;
+    }
+    std::reverse(chain_joints.begin(), chain_joints.end());
+
+    if (chain_joints.empty()) {
+        return q_out;
+    }
+
+    const JPH::BodyLockInterfaceNoLock& lock_iface = sys.GetBodyLockInterfaceNoLock();
+
+    // Base link world transform (link cur at top of chain)
+    Transform base_tf;
+    {
+        JPH::BodyLockRead lock(lock_iface, art.link_body_ids[cur]);
+        if (lock.Succeeded()) {
+            const JPH::Body& b = lock.GetBody();
+            const JPH::RVec3 bp = b.GetPosition();
+            base_tf.p = JPH::Vec3(static_cast<float>(bp.GetX()), static_cast<float>(bp.GetY()), static_cast<float>(bp.GetZ()));
+            base_tf.q = b.GetRotation();
+        }
+    }
+
+    // Precompute local joint transforms in link frames
+    struct ChainStep {
+        uint32_t joint_idx;
+        Transform t_parent_to_c1;
+        Transform t_c2_to_child;
+    };
+    std::vector<ChainStep> steps;
+    steps.reserve(chain_joints.size());
+    for (uint32_t ji : chain_joints) {
+        const auto& jr = art.joints[ji];
+        JPH::BodyLockRead l1(lock_iface, art.link_body_ids[jr.parent_link_idx]);
+        JPH::BodyLockRead l2(lock_iface, art.link_body_ids[jr.child_link_idx]);
+        if (!l1.Succeeded() || !l2.Succeeded()) {
+            throw std::runtime_error("Failed to lock body during IK");
+        }
+        const JPH::Vec3 com1 = l1.GetBody().GetShape()->GetCenterOfMass();
+        const JPH::Vec3 com2 = l2.GetBody().GetShape()->GetCenterOfMass();
+        const JPH::Mat44 c2b1 = jr.constraint->GetConstraintToBody1Matrix();
+        const JPH::Mat44 c2b2 = jr.constraint->GetConstraintToBody2Matrix();
+
+        Transform t1{com1 + c2b1.GetTranslation(), c2b1.GetQuaternion()};
+        Transform t2{com2 + c2b2.GetTranslation(), c2b2.GetQuaternion()};
+        steps.push_back(ChainStep{ji, t1, inverse_tf(t2)});
+    }
+
+    const JPH::Vec3 goal_p(target_pos[0], target_pos[1], target_pos[2]);
+    const bool use_rot = (target_quat_xyzw != nullptr);
+    JPH::Quat goal_q = JPH::Quat::sIdentity();
+    if (use_rot) {
+        goal_q = JPH::Quat(target_quat_xyzw[0], target_quat_xyzw[1], target_quat_xyzw[2], target_quat_xyzw[3]).Normalized();
+    }
+
+    const int m = use_rot ? 6 : 3;
+    const float lambda2 = damping * damping;
+
+    std::vector<JPH::Vec3> j_lin;
+    std::vector<JPH::Vec3> j_ang;
+    std::vector<uint32_t> active_q_idx;
+
+    for (int iter = 0; iter < max_iters; ++iter) {
+        Transform tf = base_tf;
+        j_lin.clear();
+        j_ang.clear();
+        active_q_idx.clear();
+
+        struct JointWorld {
+            JPH::Vec3 p;
+            JPH::Vec3 axis;
+            JointType type;
+            uint32_t q_idx;
+        };
+        std::vector<JointWorld> jw;
+        jw.reserve(steps.size());
+
+        for (const auto& st : steps) {
+            const auto& jr = art.joints[st.joint_idx];
+            Transform t_j1 = compose(tf, st.t_parent_to_c1);
+            const JPH::Vec3 axis_w = t_j1.q.RotateAxisX();
+
+            if (jr.is_actuated) {
+                jw.push_back(JointWorld{t_j1.p, axis_w, jr.type, jr.qpos_offset});
+                const float q_val = q_out[jr.qpos_offset];
+                Transform t_dof;
+                if (jr.type == JointType::Prismatic) {
+                    t_dof.p = JPH::Vec3(q_val, 0.0f, 0.0f);
+                } else {
+                    t_dof.q = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), q_val - jr.zero_offset);
+                }
+                tf = compose(compose(t_j1, t_dof), st.t_c2_to_child);
+            } else {
+                tf = compose(t_j1, st.t_c2_to_child);
+            }
+        }
+
+        const JPH::Vec3 err_p = goal_p - tf.p;
+        JPH::Vec3 err_r = JPH::Vec3::sZero();
+        if (use_rot) {
+            JPH::Quat dq = goal_q * tf.q.Conjugated();
+            if (dq.GetW() < 0.0f) {
+                dq = -dq;
+            }
+            err_r = 2.0f * JPH::Vec3(dq.GetX(), dq.GetY(), dq.GetZ());
+        }
+
+        const float err_norm = std::sqrt(err_p.LengthSq() + (use_rot ? err_r.LengthSq() : 0.0f));
+        if (err_norm < tol) {
+            break;
+        }
+
+        const size_t n_act = jw.size();
+        if (n_act == 0) {
+            break;
+        }
+
+        j_lin.resize(n_act);
+        j_ang.resize(n_act);
+        for (size_t k = 0; k < n_act; ++k) {
+            if (jw[k].type == JointType::Prismatic) {
+                j_lin[k] = jw[k].axis;
+                j_ang[k] = JPH::Vec3::sZero();
+            } else {
+                j_lin[k] = jw[k].axis.Cross(tf.p - jw[k].p);
+                j_ang[k] = jw[k].axis;
+            }
+        }
+
+        // Compute A = J * J^T + lambda^2 * I (m x m)
+        float A[6][6] = {};
+        float b[6] = {err_p.GetX(), err_p.GetY(), err_p.GetZ(), err_r.GetX(), err_r.GetY(), err_r.GetZ()};
+        for (int r = 0; r < m; ++r) {
+            A[r][r] = lambda2;
+        }
+        for (size_t k = 0; k < n_act; ++k) {
+            const float col[6] = {
+                j_lin[k].GetX(), j_lin[k].GetY(), j_lin[k].GetZ(),
+                j_ang[k].GetX(), j_ang[k].GetY(), j_ang[k].GetZ(),
+            };
+            for (int r = 0; r < m; ++r) {
+                for (int c = 0; c < m; ++c) {
+                    A[r][c] += col[r] * col[c];
+                }
+            }
+        }
+
+        float y[6] = {};
+        if (!solve_linear_small(m, A, b, y)) {
+            break;
+        }
+
+        for (size_t k = 0; k < n_act; ++k) {
+            const float col[6] = {
+                j_lin[k].GetX(), j_lin[k].GetY(), j_lin[k].GetZ(),
+                j_ang[k].GetX(), j_ang[k].GetY(), j_ang[k].GetZ(),
+            };
+            float dq_k = 0.0f;
+            for (int r = 0; r < m; ++r) {
+                dq_k += col[r] * y[r];
+            }
+            const uint32_t qi = jw[k].q_idx;
+            float next_q = q_out[qi] + dq_k;
+
+            // Clamp to joint limits if Revolute or Prismatic
+            for (const auto& jr : art.joints) {
+                if (jr.is_actuated && jr.qpos_offset == qi &&
+                    (jr.type == JointType::Revolute || jr.type == JointType::Prismatic)) {
+                    next_q = std::clamp(next_q, jr.lower_limit, jr.upper_limit);
+                    break;
+                }
+            }
+            q_out[qi] = next_q;
+        }
+    }
+
+    return q_out;
+}
+
+} // namespace joltsim
diff --git a/src/python/module.cpp b/src/python/module.cpp
index 9630a03..58164f0 100644
--- a/src/python/module.cpp
+++ b/src/python/module.cpp
@@ -5,11 +5,13 @@
 #include <nanobind/nanobind.h>
 #include <nanobind/ndarray.h>
 #include <nanobind/stl/array.h>
+#include <nanobind/stl/optional.h>
 #include <nanobind/stl/pair.h>
 #include <nanobind/stl/string.h>
 #include <nanobind/stl/vector.h>
 
 #include <array>
+#include <stdexcept>
 
 namespace nb = nanobind;
 
@@ -18,7 +20,12 @@ namespace {
 using FloatArray1D = nb::ndarray<nb::numpy, float, nb::ndim<1>, nb::c_contig>;
 using FloatArray2D = nb::ndarray<nb::numpy, float, nb::ndim<2>, nb::c_contig>;
 using FloatArray3D = nb::ndarray<nb::numpy, float, nb::ndim<3>, nb::c_contig>;
+using ConstFloatArray1D = nb::ndarray<nb::numpy, const float, nb::ndim<1>, nb::c_contig>;
+using ConstFloatArray2D = nb::ndarray<nb::numpy, const float, nb::ndim<2>, nb::c_contig>;
 using UIntArray1D = nb::ndarray<nb::numpy, const uint32_t, nb::ndim<1>, nb::c_contig>;
+using UIntOutArray1D = nb::ndarray<nb::numpy, uint32_t, nb::ndim<1>, nb::c_contig>;
+using ByteArray1D = nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>, nb::c_contig>;
+using ByteArray2D = nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>, nb::c_contig>;
 
 std::array<float, 3> vec3_to_arr(const float v[3]) { return {v[0], v[1], v[2]}; }
 void arr_to_vec3(const std::array<float, 3>& a, float v[3]) { v[0] = a[0]; v[1] = a[1]; v[2] = a[2]; }
@@ -33,11 +40,82 @@ void arr_to_mat3(const std::array<float, 9>& a, float m[9]) {
     for (int i = 0; i < 9; ++i) m[i] = a[i];
 }
 
+nb::object get_contact_dtype() {
+    nb::module_ np = nb::module_::import_("numpy");
+    nb::dict d;
+    d["names"] = nb::make_tuple(
+        "env_id", "body1", "body2", "flags",
+        "px", "py", "pz", "nx", "ny", "nz",
+        "impulse", "penetration");
+    d["formats"] = nb::make_tuple(
+        "u4", "u4", "u4", "u4",
+        "f4", "f4", "f4", "f4", "f4", "f4",
+        "f4", "f4");
+    d["offsets"] = nb::make_tuple(
+        offsetof(joltsim::ContactEvent, env_id),
+        offsetof(joltsim::ContactEvent, body1),
+        offsetof(joltsim::ContactEvent, body2),
+        offsetof(joltsim::ContactEvent, flags),
+        offsetof(joltsim::ContactEvent, px),
+        offsetof(joltsim::ContactEvent, py),
+        offsetof(joltsim::ContactEvent, pz),
+        offsetof(joltsim::ContactEvent, nx),
+        offsetof(joltsim::ContactEvent, ny),
+        offsetof(joltsim::ContactEvent, nz),
+        offsetof(joltsim::ContactEvent, impulse),
+        offsetof(joltsim::ContactEvent, penetration));
+    d["itemsize"] = sizeof(joltsim::ContactEvent);
+    return np.attr("dtype")(d);
+}
+
+nb::object get_rayhit_dtype() {
+    nb::module_ np = nb::module_::import_("numpy");
+    nb::dict d;
+    d["names"] = nb::make_tuple("body_idx", "fraction", "px", "py", "pz", "nx", "ny", "nz");
+    d["formats"] = nb::make_tuple("i4", "f4", "f4", "f4", "f4", "f4", "f4", "f4");
+    d["offsets"] = nb::make_tuple(
+        offsetof(joltsim::RayHit, body_idx),
+        offsetof(joltsim::RayHit, fraction),
+        offsetof(joltsim::RayHit, px),
+        offsetof(joltsim::RayHit, py),
+        offsetof(joltsim::RayHit, pz),
+        offsetof(joltsim::RayHit, nx),
+        offsetof(joltsim::RayHit, ny),
+        offsetof(joltsim::RayHit, nz));
+    d["itemsize"] = sizeof(joltsim::RayHit);
+    return np.attr("dtype")(d);
+}
+
+nb::object make_contact_view(nb::handle owner, nb::handle contact_dtype, const joltsim::ContactEvent* ptr, size_t count) {
+    auto u8 = ByteArray1D(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(ptr)), {count * sizeof(joltsim::ContactEvent)});
+    nb::object py_u8 = nb::cast(u8, nb::rv_policy::reference_internal, owner);
+    return py_u8.attr("view")(contact_dtype).attr("reshape")(nb::make_tuple(count));
+}
+
+nb::object make_rayhit_view_1d(nb::handle owner, nb::handle rayhit_dtype, const joltsim::RayHit* ptr, size_t count) {
+    auto u8 = ByteArray1D(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(ptr)), {count * sizeof(joltsim::RayHit)});
+    nb::object py_u8 = nb::cast(u8, nb::rv_policy::reference_internal, owner);
+    return py_u8.attr("view")(rayhit_dtype).attr("reshape")(nb::make_tuple(count));
+}
+
+nb::object make_rayhit_view_2d(nb::handle owner, nb::handle rayhit_dtype, const joltsim::RayHit* ptr, size_t n_envs, size_t n_rays) {
+    auto u8 = ByteArray1D(
+        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(ptr)),
+        {n_envs * n_rays * sizeof(joltsim::RayHit)});
+    nb::object py_u8 = nb::cast(u8, nb::rv_policy::reference_internal, owner);
+    return py_u8.attr("view")(rayhit_dtype).attr("reshape")(nb::make_tuple(n_envs, n_rays));
+}
+
 } // namespace
 
 NB_MODULE(_core, m) {
     m.doc() = "JoltSim C++17 core bindings";
 
+    nb::object contact_dtype = get_contact_dtype();
+    nb::object rayhit_dtype = get_rayhit_dtype();
+    m.attr("CONTACT_DTYPE") = contact_dtype;
+    m.attr("RAY_HIT_DTYPE") = rayhit_dtype;
+
     nb::enum_<joltsim::ShapeType>(m, "ShapeType")
         .value("Box", joltsim::ShapeType::Box)
         .value("Sphere", joltsim::ShapeType::Sphere)
@@ -69,7 +147,8 @@ NB_MODULE(_core, m) {
         .def_rw("constraint_warm_start", &joltsim::SolverConfig::constraint_warm_start)
         .def_rw("max_bodies", &joltsim::SolverConfig::max_bodies)
         .def_rw("max_body_pairs", &joltsim::SolverConfig::max_body_pairs)
-        .def_rw("max_contact_constraints", &joltsim::SolverConfig::max_contact_constraints);
+        .def_rw("max_contact_constraints", &joltsim::SolverConfig::max_contact_constraints)
+        .def_rw("max_contacts", &joltsim::SolverConfig::max_contacts);
 
     nb::class_<joltsim::MotorConfig>(m, "MotorConfig")
         .def(nb::init<>())
@@ -165,6 +244,51 @@ NB_MODULE(_core, m) {
         .def("reset", &joltsim::World::reset)
         .def("set_articulation_motor_config", &joltsim::World::set_articulation_motor_config,
              nb::arg("art_idx"), nb::arg("joint_idx"), nb::arg("motor"))
+        .def("set_body_pose", [](joltsim::World& w, uint32_t body_idx, std::array<float, 3> pos, std::array<float, 4> quat) {
+            w.set_body_pose(body_idx, pos.data(), quat.data());
+        }, nb::arg("body_idx"), nb::arg("pos"), nb::arg("quat") = std::array<float, 4>{0, 0, 0, 1})
+        .def("save_state", [](const joltsim::World& w) {
+            std::string s = w.save_state();
+            return nb::bytes(s.data(), s.size());
+        })
+        .def("load_state", [](joltsim::World& w, nb::bytes data) {
+            w.load_state(std::string(data.c_str(), data.size()));
+        }, nb::arg("data"))
+        .def("raycast_batch", [rayhit_dtype](nb::handle self, ConstFloatArray2D starts, ConstFloatArray2D directions, float max_dist) {
+            auto& w = nb::cast<joltsim::World&>(self);
+            if (starts.shape(1) != 3 || directions.shape(1) != 3 || starts.shape(0) != directions.shape(0)) {
+                throw std::invalid_argument("starts and directions must have shape (M, 3)");
+            }
+            const uint32_t m_rays = static_cast<uint32_t>(starts.shape(0));
+            const joltsim::RayHit* ptr = nullptr;
+            {
+                nb::gil_scoped_release release;
+                ptr = w.raycast_batch(starts.data(), directions.data(), m_rays, max_dist);
+            }
+            return make_rayhit_view_1d(self, rayhit_dtype, ptr, m_rays);
+        }, nb::arg("starts"), nb::arg("directions"), nb::arg("max_dist") = 10.0f)
+        .def("calculate_ik", [](const joltsim::World& w,
+                                uint32_t art_idx,
+                                uint32_t link_idx,
+                                std::array<float, 3> target_pos,
+                                std::optional<std::array<float, 4>> target_quat,
+                                std::optional<ConstFloatArray1D> q_init,
+                                int max_iters,
+                                float tol,
+                                float damping) {
+            const float* tq_ptr = target_quat ? target_quat->data() : nullptr;
+            const float* qi_ptr = q_init ? q_init->data() : nullptr;
+            std::vector<float> res = w.calculate_ik(
+                art_idx, link_idx, target_pos.data(), tq_ptr, qi_ptr, max_iters, tol, damping);
+            return res;
+        }, nb::arg("art_idx"), nb::arg("link_idx"), nb::arg("target_pos"),
+           nb::arg("target_quat") = nb::none(), nb::arg("q_init") = nb::none(),
+           nb::arg("max_iters") = 64, nb::arg("tol") = 1e-4f, nb::arg("damping") = 0.05f)
+        .def_prop_ro("contact_count", &joltsim::World::contact_count)
+        .def_prop_ro("contacts", [contact_dtype](nb::handle self) {
+            const auto& w = nb::cast<const joltsim::World&>(self);
+            return make_contact_view(self, contact_dtype, w.contacts_data(), w.contact_count());
+        })
         .def_prop_ro("num_bodies", &joltsim::World::num_bodies)
         .def_prop_ro("num_articulations", &joltsim::World::num_articulations)
         .def_prop_ro("nq", &joltsim::World::nq)
@@ -217,6 +341,91 @@ NB_MODULE(_core, m) {
         }, nb::arg("env_ids"))
         .def("set_articulation_motor_config", &joltsim::VecWorld::set_articulation_motor_config,
              nb::arg("art_idx"), nb::arg("joint_idx"), nb::arg("motor"))
+        .def("set_body_poses", [](joltsim::VecWorld& vw, UIntArray1D env_ids, uint32_t body_idx,
+                                  ConstFloatArray2D pos_2d, ConstFloatArray2D quat_2d) {
+            const uint32_t cnt = static_cast<uint32_t>(env_ids.shape(0));
+            if (pos_2d.shape(0) != cnt || pos_2d.shape(1) != 3 ||
+                quat_2d.shape(0) != cnt || quat_2d.shape(1) != 4) {
+                throw std::invalid_argument("pos_2d must be (K, 3) and quat_2d must be (K, 4)");
+            }
+            vw.set_body_poses(env_ids.data(), cnt, body_idx, pos_2d.data(), quat_2d.data());
+        }, nb::arg("env_ids"), nb::arg("body_idx"), nb::arg("pos"), nb::arg("quat"))
+        .def("save_state", [](const joltsim::VecWorld& vw) {
+            std::vector<std::string> raw = vw.save_state();
+            nb::list out;
+            for (const auto& s : raw) {
+                out.append(nb::bytes(s.data(), s.size()));
+            }
+            return out;
+        })
+        .def("load_state", [](joltsim::VecWorld& vw, nb::list states) {
+            std::vector<std::string> raw;
+            raw.reserve(states.size());
+            for (nb::handle item : states) {
+                nb::bytes b = nb::cast<nb::bytes>(item);
+                raw.emplace_back(b.c_str(), b.size());
+            }
+            vw.load_state(raw);
+        }, nb::arg("states"))
+        .def("raycast_batch", [rayhit_dtype](nb::handle self, nb::object starts_obj, nb::object dirs_obj, float max_dist) {
+            auto& vw = nb::cast<joltsim::VecWorld&>(self);
+            nb::module_ np = nb::module_::import_("numpy");
+            nb::object s_np = np.attr("ascontiguousarray")(starts_obj, np.attr("float32"));
+            nb::object d_np = np.attr("ascontiguousarray")(dirs_obj, np.attr("float32"));
+            int ndim = nb::cast<int>(s_np.attr("ndim"));
+            const joltsim::RayHit* ptr = nullptr;
+            uint32_t m_rays = 0;
+
+            if (ndim == 2) {
+                auto starts = nb::cast<ConstFloatArray2D>(s_np);
+                auto dirs = nb::cast<ConstFloatArray2D>(d_np);
+                if (starts.shape(1) != 3 || dirs.shape(1) != 3 || starts.shape(0) != dirs.shape(0)) {
+                    throw std::invalid_argument("starts and directions must have shape (M, 3)");
+                }
+                m_rays = static_cast<uint32_t>(starts.shape(0));
+                nb::gil_scoped_release release;
+                ptr = vw.raycast_batch(starts.data(), dirs.data(), m_rays, max_dist, false);
+            } else if (ndim == 3) {
+                auto starts = nb::cast<nb::ndarray<nb::numpy, const float, nb::ndim<3>, nb::c_contig>>(s_np);
+                auto dirs = nb::cast<nb::ndarray<nb::numpy, const float, nb::ndim<3>, nb::c_contig>>(d_np);
+                if (starts.shape(0) != vw.num_envs() || starts.shape(2) != 3 ||
+                    dirs.shape(0) != vw.num_envs() || dirs.shape(2) != 3 ||
+                    starts.shape(1) != dirs.shape(1)) {
+                    throw std::invalid_argument("3D starts/directions must have shape (N, M, 3)");
+                }
+                m_rays = static_cast<uint32_t>(starts.shape(1));
+                nb::gil_scoped_release release;
+                ptr = vw.raycast_batch(starts.data(), dirs.data(), m_rays, max_dist, true);
+            } else {
+                throw std::invalid_argument("starts and directions must be 2D (M, 3) or 3D (N, M, 3)");
+            }
+            return make_rayhit_view_2d(self, rayhit_dtype, ptr, vw.num_envs(), m_rays);
+        }, nb::arg("starts"), nb::arg("directions"), nb::arg("max_dist") = 10.0f)
+        .def("calculate_ik", [](const joltsim::VecWorld& vw,
+                                uint32_t env_idx,
+                                uint32_t art_idx,
+                                uint32_t link_idx,
+                                std::array<float, 3> target_pos,
+                                std::optional<std::array<float, 4>> target_quat,
+                                std::optional<ConstFloatArray1D> q_init,
+                                int max_iters,
+                                float tol,
+                                float damping) {
+            const float* tq_ptr = target_quat ? target_quat->data() : nullptr;
+            const float* qi_ptr = q_init ? q_init->data() : nullptr;
+            return vw.calculate_ik(
+                env_idx, art_idx, link_idx, target_pos.data(), tq_ptr, qi_ptr, max_iters, tol, damping);
+        }, nb::arg("env_idx"), nb::arg("art_idx"), nb::arg("link_idx"), nb::arg("target_pos"),
+           nb::arg("target_quat") = nb::none(), nb::arg("q_init") = nb::none(),
+           nb::arg("max_iters") = 64, nb::arg("tol") = 1e-4f, nb::arg("damping") = 0.05f)
+        .def_prop_ro("total_contact_count", &joltsim::VecWorld::total_contact_count)
+        .def_prop_ro("contact_counts", [](joltsim::VecWorld& vw) {
+            return UIntOutArray1D(const_cast<uint32_t*>(vw.contact_counts_data()), {vw.num_envs()});
+        }, nb::rv_policy::reference_internal)
+        .def_prop_ro("contacts", [contact_dtype](nb::handle self) {
+            const auto& vw = nb::cast<const joltsim::VecWorld&>(self);
+            return make_contact_view(self, contact_dtype, vw.contacts_data(), vw.total_contact_count());
+        })
         .def_prop_ro("num_envs", &joltsim::VecWorld::num_envs)
         .def_prop_ro("num_threads", &joltsim::VecWorld::num_threads)
         .def_prop_ro("num_bodies", &joltsim::VecWorld::num_bodies)
diff --git a/src/sensors.cpp b/src/sensors.cpp
new file mode 100644
index 0000000..28ee867
--- /dev/null
+++ b/src/sensors.cpp
@@ -0,0 +1,153 @@
+#include "joltsim/sensors.hpp"
+
+#include <Jolt/Physics/Body/Body.h>
+#include <Jolt/Physics/Body/BodyLock.h>
+#include <Jolt/Physics/Collision/CastResult.h>
+#include <Jolt/Physics/Collision/EstimateCollisionResponse.h>
+#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
+#include <Jolt/Physics/Collision/RayCast.h>
+#include <Jolt/Physics/PhysicsSystem.h>
+
+#include <cmath>
+#include <cstring>
+
+namespace joltsim {
+
+void WorldStepListener::OnStep(const JPH::PhysicsStepListenerContext&) {
+    if (contact_count_ != nullptr) {
+        contact_count_->store(0, std::memory_order_relaxed);
+    }
+}
+
+void WorldContactListener::OnContactAdded(const JPH::Body& inBody1,
+                                          const JPH::Body& inBody2,
+                                          const JPH::ContactManifold& inManifold,
+                                          JPH::ContactSettings& ioSettings) {
+    record_contact(inBody1, inBody2, inManifold, ioSettings, false);
+}
+
+void WorldContactListener::OnContactPersisted(const JPH::Body& inBody1,
+                                              const JPH::Body& inBody2,
+                                              const JPH::ContactManifold& inManifold,
+                                              JPH::ContactSettings& ioSettings) {
+    record_contact(inBody1, inBody2, inManifold, ioSettings, true);
+}
+
+void WorldContactListener::record_contact(const JPH::Body& inBody1,
+                                          const JPH::Body& inBody2,
+                                          const JPH::ContactManifold& inManifold,
+                                          const JPH::ContactSettings& ioSettings,
+                                          bool persisted) {
+    if (buffer_ == nullptr || contact_count_ == nullptr || max_contacts_ == 0) {
+        return;
+    }
+    const uint32_t slot = contact_count_->fetch_add(1, std::memory_order_relaxed);
+    if (slot >= max_contacts_) {
+        return;
+    }
+
+    const uint32_t raw_b1 = static_cast<uint32_t>(inBody1.GetUserData());
+    const uint32_t raw_b2 = static_cast<uint32_t>(inBody2.GetUserData());
+    const bool swapped = (raw_b1 > raw_b2);
+
+    ContactEvent& ev = (*buffer_)[slot];
+    ev.env_id = env_id_;
+    ev.body1 = swapped ? raw_b2 : raw_b1;
+    ev.body2 = swapped ? raw_b1 : raw_b2;
+    ev.flags = (persisted ? 1u : 0u) | ((inBody1.IsSensor() || inBody2.IsSensor()) ? 2u : 0u);
+
+    const JPH::RVec3 pos = !inManifold.mRelativeContactPointsOn1.empty()
+        ? (swapped ? inManifold.GetWorldSpaceContactPointOn2(0) : inManifold.GetWorldSpaceContactPointOn1(0))
+        : inManifold.mBaseOffset;
+
+    const JPH::Vec3 normal = swapped ? -inManifold.mWorldSpaceNormal : inManifold.mWorldSpaceNormal;
+
+    ev.px = static_cast<float>(pos.GetX());
+    ev.py = static_cast<float>(pos.GetY());
+    ev.pz = static_cast<float>(pos.GetZ());
+    ev.nx = normal.GetX();
+    ev.ny = normal.GetY();
+    ev.nz = normal.GetZ();
+    ev.penetration = inManifold.mPenetrationDepth;
+
+    if (inBody1.IsSensor() || inBody2.IsSensor()) {
+        ev.impulse = 0.0f;
+    } else {
+        JPH::CollisionEstimationResult est;
+        JPH::EstimateCollisionResponse(inBody1, inBody2, inManifold, est, ioSettings, 1.0f, 4);
+        float total_imp = 0.0f;
+        for (float imp : est.mContactImpulse) {
+            total_imp += imp;
+        }
+        ev.impulse = total_imp;
+    }
+    std::memset(ev._pad, 0, sizeof(ev._pad));
+}
+
+void cast_ray_batch(const JPH::PhysicsSystem& sys,
+                    const float* starts,
+                    const float* directions,
+                    uint32_t num_rays,
+                    float max_dist,
+                    RayHit* out_hits) {
+    const JPH::NarrowPhaseQuery& nq = sys.GetNarrowPhaseQueryNoLock();
+    const JPH::BodyLockInterfaceNoLock& lock_iface = sys.GetBodyLockInterfaceNoLock();
+
+    for (uint32_t i = 0; i < num_rays; ++i) {
+        const float sx = starts[i * 3 + 0];
+        const float sy = starts[i * 3 + 1];
+        const float sz = starts[i * 3 + 2];
+        const float dx = directions[i * 3 + 0];
+        const float dy = directions[i * 3 + 1];
+        const float dz = directions[i * 3 + 2];
+
+        RayHit& out = out_hits[i];
+        const float len_sq = dx * dx + dy * dy + dz * dz;
+        if (len_sq < 1e-12f || max_dist <= 0.0f) {
+            out.body_idx = -1;
+            out.fraction = 1.0f;
+            out.px = sx;
+            out.py = sy;
+            out.pz = sz;
+            out.nx = 0.0f;
+            out.ny = 0.0f;
+            out.nz = 0.0f;
+            continue;
+        }
+
+        const float inv_len = 1.0f / std::sqrt(len_sq);
+        const JPH::RVec3 origin(sx, sy, sz);
+        const JPH::Vec3 ray_vec(dx * inv_len * max_dist, dy * inv_len * max_dist, dz * inv_len * max_dist);
+        const JPH::RRayCast ray(origin, ray_vec);
+
+        JPH::RayCastResult hit;
+        if (nq.CastRay(ray, hit)) {
+            const JPH::RVec3 hit_pos = ray.GetPointOnRay(hit.mFraction);
+            JPH::BodyLockRead lock(lock_iface, hit.mBodyID);
+            if (lock.Succeeded()) {
+                const JPH::Body& b = lock.GetBody();
+                const JPH::Vec3 n = b.GetWorldSpaceSurfaceNormal(hit.mSubShapeID2, hit_pos);
+                out.body_idx = static_cast<int32_t>(b.GetUserData());
+                out.fraction = hit.mFraction;
+                out.px = static_cast<float>(hit_pos.GetX());
+                out.py = static_cast<float>(hit_pos.GetY());
+                out.pz = static_cast<float>(hit_pos.GetZ());
+                out.nx = n.GetX();
+                out.ny = n.GetY();
+                out.nz = n.GetZ();
+                continue;
+            }
+        }
+
+        out.body_idx = -1;
+        out.fraction = 1.0f;
+        out.px = sx + ray_vec.GetX();
+        out.py = sy + ray_vec.GetY();
+        out.pz = sz + ray_vec.GetZ();
+        out.nx = 0.0f;
+        out.ny = 0.0f;
+        out.nz = 0.0f;
+    }
+}
+
+} // namespace joltsim
diff --git a/src/vec_world.cpp b/src/vec_world.cpp
index 3116944..aa28d54 100644
--- a/src/vec_world.cpp
+++ b/src/vec_world.cpp
@@ -7,7 +7,8 @@
 namespace joltsim {
 
 VecWorld::VecWorld(uint32_t num_envs, uint32_t num_threads, const SolverConfig& cfg)
-    : num_envs_(std::max(1u, num_envs)) {
+    : num_envs_(std::max(1u, num_envs)),
+      max_contacts_per_env_(cfg.max_contacts) {
     uint32_t hw = std::thread::hardware_concurrency();
     if (hw == 0) {
         hw = 4;
@@ -17,7 +18,14 @@ VecWorld::VecWorld(uint32_t num_envs, uint32_t num_threads, const SolverConfig&
 
     worlds_.reserve(num_envs_);
     for (uint32_t i = 0; i < num_envs_; ++i) {
-        worlds_.push_back(std::make_unique<World>(cfg, 1));
+        auto w = std::make_unique<World>(cfg, 1);
+        w->set_env_id(i);
+        worlds_.push_back(std::move(w));
+    }
+
+    if (!contacts_.allocate(static_cast<size_t>(num_envs_) * max_contacts_per_env_) ||
+        !contact_counts_.allocate(num_envs_)) {
+        throw std::bad_alloc();
     }
 
     worker_allocators_.reserve(num_threads_);
@@ -100,6 +108,21 @@ void VecWorld::set_articulation_motor_config(uint32_t art_idx, uint32_t joint_id
     }
 }
 
+void VecWorld::set_body_poses(const uint32_t* env_ids,
+                              uint32_t count,
+                              uint32_t body_idx,
+                              const float* pos_2d,
+                              const float* quat_2d) {
+    for (uint32_t k = 0; k < count; ++k) {
+        const uint32_t env = env_ids[k];
+        if (env >= num_envs_) {
+            continue;
+        }
+        worlds_[env]->set_body_pose(body_idx, pos_2d + k * 3, quat_2d + k * 4);
+        gather_world_state(env);
+    }
+}
+
 void VecWorld::sync_dimensions_and_buffers() {
     const auto& w0 = *worlds_[0];
     nq_ = w0.nq();
@@ -147,11 +170,31 @@ void VecWorld::gather_world_state(uint32_t env_idx) {
     }
 }
 
+void VecWorld::gather_contacts() {
+    uint32_t total = 0;
+    for (uint32_t i = 0; i < num_envs_; ++i) {
+        const uint32_t c = worlds_[i]->contact_count();
+        contact_counts_[i] = c;
+        if (c > 0) {
+            std::memcpy(contacts_.data() + total, worlds_[i]->contacts_data(), c * sizeof(ContactEvent));
+            total += c;
+        }
+    }
+    total_contacts_ = total;
+}
+
 void VecWorld::worker_loop(uint32_t worker_idx) {
     uint64_t seen_gen = 0;
     while (true) {
+        WorkMode mode = WorkMode::Step;
         float dt = 0.0f;
         int substeps = 1;
+        const float* r_starts = nullptr;
+        const float* r_dirs = nullptr;
+        uint32_t r_count = 0;
+        float r_max_dist = 10.0f;
+        bool r_per_env = false;
+
         {
             std::unique_lock<std::mutex> lock(mutex_);
             cv_work_.wait(lock, [&]() { return stop_workers_ || step_generation_ != seen_gen; });
@@ -159,23 +202,39 @@ void VecWorld::worker_loop(uint32_t worker_idx) {
                 return;
             }
             seen_gen = step_generation_;
+            mode = work_mode_;
             dt = step_dt_;
             substeps = step_substeps_;
+            r_starts = ray_starts_;
+            r_dirs = ray_dirs_;
+            r_count = ray_count_;
+            r_max_dist = ray_max_dist_;
+            r_per_env = ray_per_env_;
         }
 
         uint32_t local_err = 0;
         const uint32_t start = (num_envs_ * worker_idx) / num_threads_;
         const uint32_t end = (num_envs_ * (worker_idx + 1)) / num_threads_;
-        for (uint32_t env = start; env < end; ++env) {
-            if (nu_ > 0) {
-                std::memcpy(
-                    worlds_[env]->ctrl_data(),
-                    ctrl_.data() + static_cast<size_t>(env) * nu_,
-                    nu_ * sizeof(float));
+
+        if (mode == WorkMode::Step) {
+            for (uint32_t env = start; env < end; ++env) {
+                if (nu_ > 0) {
+                    std::memcpy(
+                        worlds_[env]->ctrl_data(),
+                        ctrl_.data() + static_cast<size_t>(env) * nu_,
+                        nu_ * sizeof(float));
+                }
+                local_err |= worlds_[env]->step_with(
+                    dt, substeps, worker_allocators_[worker_idx].get(), worker_job_systems_[worker_idx].get());
+                gather_world_state(env);
+            }
+        } else {
+            for (uint32_t env = start; env < end; ++env) {
+                const float* s_ptr = r_per_env ? (r_starts + static_cast<size_t>(env) * r_count * 3) : r_starts;
+                const float* d_ptr = r_per_env ? (r_dirs + static_cast<size_t>(env) * r_count * 3) : r_dirs;
+                RayHit* out_ptr = ray_hits_.data() + static_cast<size_t>(env) * r_count;
+                worlds_[env]->raycast_batch_into(s_ptr, d_ptr, r_count, r_max_dist, out_ptr);
             }
-            local_err |= worlds_[env]->step_with(
-                dt, substeps, worker_allocators_[worker_idx].get(), worker_job_systems_[worker_idx].get());
-            gather_world_state(env);
         }
 
         {
@@ -189,8 +248,8 @@ void VecWorld::worker_loop(uint32_t worker_idx) {
 }
 
 uint32_t VecWorld::step(float dt, int substeps) {
+    uint32_t err = 0;
     if (num_threads_ <= 1) {
-        uint32_t err = 0;
         for (uint32_t env = 0; env < num_envs_; ++env) {
             if (nu_ > 0) {
                 std::memcpy(
@@ -202,22 +261,107 @@ uint32_t VecWorld::step(float dt, int substeps) {
                 dt, substeps, worker_allocators_[0].get(), worker_job_systems_[0].get());
             gather_world_state(env);
         }
-        return err;
+    } else {
+        {
+            std::lock_guard<std::mutex> lock(mutex_);
+            work_mode_ = WorkMode::Step;
+            step_dt_ = dt;
+            step_substeps_ = substeps;
+            step_error_mask_ = 0;
+            active_workers_ = num_threads_;
+            ++step_generation_;
+        }
+        cv_work_.notify_all();
+
+        std::unique_lock<std::mutex> lock(mutex_);
+        cv_done_.wait(lock, [&]() { return active_workers_ == 0; });
+        err = step_error_mask_;
+    }
+
+    gather_contacts();
+    return err;
+}
+
+RayHit* VecWorld::raycast_batch(const float* starts,
+                                const float* directions,
+                                uint32_t num_rays,
+                                float max_dist,
+                                bool per_env_rays) {
+    const size_t total_hits = static_cast<size_t>(num_envs_) * num_rays;
+    if (total_hits > ray_hits_.size()) {
+        if (!ray_hits_.allocate(total_hits)) {
+            throw std::bad_alloc();
+        }
+    }
+    if (num_rays == 0) {
+        return ray_hits_.data();
+    }
+
+    if (num_threads_ <= 1) {
+        for (uint32_t env = 0; env < num_envs_; ++env) {
+            const float* s_ptr = per_env_rays ? (starts + static_cast<size_t>(env) * num_rays * 3) : starts;
+            const float* d_ptr = per_env_rays ? (directions + static_cast<size_t>(env) * num_rays * 3) : directions;
+            worlds_[env]->raycast_batch_into(
+                s_ptr, d_ptr, num_rays, max_dist, ray_hits_.data() + static_cast<size_t>(env) * num_rays);
+        }
+    } else {
+        {
+            std::lock_guard<std::mutex> lock(mutex_);
+            work_mode_ = WorkMode::Raycast;
+            ray_starts_ = starts;
+            ray_dirs_ = directions;
+            ray_count_ = num_rays;
+            ray_max_dist_ = max_dist;
+            ray_per_env_ = per_env_rays;
+            step_error_mask_ = 0;
+            active_workers_ = num_threads_;
+            ++step_generation_;
+        }
+        cv_work_.notify_all();
+
+        std::unique_lock<std::mutex> lock(mutex_);
+        cv_done_.wait(lock, [&]() { return active_workers_ == 0; });
     }
+    return ray_hits_.data();
+}
 
-    {
-        std::lock_guard<std::mutex> lock(mutex_);
-        step_dt_ = dt;
-        step_substeps_ = substeps;
-        step_error_mask_ = 0;
-        active_workers_ = num_threads_;
-        ++step_generation_;
+std::vector<float> VecWorld::calculate_ik(uint32_t env_idx,
+                                          uint32_t art_idx,
+                                          uint32_t link_idx,
+                                          const float target_pos[3],
+                                          const float* target_quat_xyzw,
+                                          const float* q_init,
+                                          int max_iters,
+                                          float tol,
+                                          float damping) const {
+    if (env_idx >= num_envs_) {
+        throw std::out_of_range("env_idx out of range");
     }
-    cv_work_.notify_all();
+    return worlds_[env_idx]->calculate_ik(
+        art_idx, link_idx, target_pos, target_quat_xyzw, q_init, max_iters, tol, damping);
+}
 
-    std::unique_lock<std::mutex> lock(mutex_);
-    cv_done_.wait(lock, [&]() { return active_workers_ == 0; });
-    return step_error_mask_;
+std::vector<std::string> VecWorld::save_state() const {
+    std::vector<std::string> out;
+    out.reserve(num_envs_);
+    for (uint32_t i = 0; i < num_envs_; ++i) {
+        out.push_back(worlds_[i]->save_state());
+    }
+    return out;
+}
+
+void VecWorld::load_state(const std::vector<std::string>& states) {
+    if (states.size() != num_envs_) {
+        throw std::invalid_argument("states length must match num_envs");
+    }
+    for (uint32_t i = 0; i < num_envs_; ++i) {
+        worlds_[i]->load_state(states[i]);
+        if (nu_ > 0) {
+            std::memcpy(ctrl_.data() + static_cast<size_t>(i) * nu_, worlds_[i]->ctrl_data(), nu_ * sizeof(float));
+        }
+        gather_world_state(i);
+    }
+    gather_contacts();
 }
 
 void VecWorld::reset_all() {
@@ -227,6 +371,7 @@ void VecWorld::reset_all() {
         worlds_[i]->reset();
         gather_world_state(i);
     }
+    gather_contacts();
 }
 
 void VecWorld::reset_envs(const uint32_t* env_ids, uint32_t count) {
@@ -242,6 +387,7 @@ void VecWorld::reset_envs(const uint32_t* env_ids, uint32_t count) {
         worlds_[env]->reset();
         gather_world_state(env);
     }
+    gather_contacts();
 }
 
 } // namespace joltsim
diff --git a/src/world.cpp b/src/world.cpp
index ec56d6a..5379366 100644
--- a/src/world.cpp
+++ b/src/world.cpp
@@ -1,4 +1,5 @@
 #include "joltsim/world.hpp"
+#include "joltsim/ik.hpp"
 
 #include <Jolt/Physics/Body/Body.h>
 #include <Jolt/Physics/Body/BodyCreationSettings.h>
@@ -223,9 +224,26 @@ World::World(const SolverConfig& cfg, uint32_t num_threads) : config_(cfg) {
 
     apply_solver_settings();
     physics_system_->SetGravity(JPH::Vec3(0.0f, 0.0f, -9.81f)); // Robotics Z-up default
+
+    if (!contacts_.allocate(cfg.max_contacts)) {
+        throw std::bad_alloc();
+    }
+    step_listener_ = std::make_unique<WorldStepListener>(&contact_count_);
+    contact_listener_ = std::make_unique<WorldContactListener>(0, &contacts_, &contact_count_, cfg.max_contacts);
+    physics_system_->AddStepListener(step_listener_.get());
+    physics_system_->SetContactListener(contact_listener_.get());
 }
 
-World::~World() = default;
+World::~World() {
+    if (physics_system_) {
+        if (contact_listener_) {
+            physics_system_->SetContactListener(nullptr);
+        }
+        if (step_listener_) {
+            physics_system_->RemoveStepListener(step_listener_.get());
+        }
+    }
+}
 
 void World::apply_solver_settings() {
     JPH::PhysicsSettings ps = physics_system_->GetPhysicsSettings();
@@ -297,6 +315,7 @@ uint32_t World::add_body(const BodyDesc& desc) {
     bcs.mLinearDamping = desc.linear_damping;
     bcs.mAngularDamping = desc.angular_damping;
     bcs.mAllowSleeping = config_.allow_sleeping;
+    bcs.mUserData = static_cast<uint64_t>(body_ids_.size());
 
     if (!desc.is_static) {
         if (desc.has_explicit_inertia) {
@@ -393,6 +412,7 @@ uint32_t World::add_articulation(const ArticulationDesc& desc) {
         bcs.mLinearDamping = link_desc.linear_damping;
         bcs.mAngularDamping = link_desc.angular_damping;
         bcs.mAllowSleeping = config_.allow_sleeping;
+        bcs.mUserData = static_cast<uint64_t>(body_ids_.size());
 
         if (!link_desc.is_static) {
             if (link_desc.has_explicit_inertia) {
@@ -684,6 +704,7 @@ void World::reset() {
     }
     ctrl_.zero();
     qfrc_.zero();
+    contact_count_.store(0, std::memory_order_relaxed);
     sync_buffers(last_substep_dt_);
 }
 
@@ -744,4 +765,164 @@ void World::set_articulation_state(uint32_t art_idx, const float* qpos_in, const
     sync_buffers(last_substep_dt_);
 }
 
+void World::set_body_pose(uint32_t body_idx, const float pos[3], const float quat[4]) {
+    if (body_idx >= body_ids_.size()) {
+        throw std::out_of_range("body_idx out of range");
+    }
+    JPH::BodyInterface& bi = physics_system_->GetBodyInterfaceNoLock();
+    const JPH::BodyID bid = body_ids_[body_idx];
+    const bool is_static = (bi.GetMotionType(bid) == JPH::EMotionType::Static);
+    bi.SetPositionAndRotation(
+        bid,
+        JPH::RVec3(pos[0], pos[1], pos[2]),
+        to_jph_quat(quat),
+        is_static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);
+    if (!is_static) {
+        bi.SetLinearAndAngularVelocity(bid, JPH::Vec3::sZero(), JPH::Vec3::sZero());
+    }
+    sync_buffers(last_substep_dt_);
+}
+
+void World::set_env_id(uint32_t env_id) {
+    if (contact_listener_) {
+        contact_listener_->set_env_id(env_id);
+    }
+}
+
+uint32_t World::contact_count() const {
+    const uint32_t c = contact_count_.load(std::memory_order_relaxed);
+    return std::min(c, config_.max_contacts);
+}
+
+void World::raycast_batch_into(const float* starts,
+                               const float* directions,
+                               uint32_t num_rays,
+                               float max_dist,
+                               RayHit* out_hits) const {
+    cast_ray_batch(*physics_system_, starts, directions, num_rays, max_dist, out_hits);
+}
+
+RayHit* World::raycast_batch(const float* starts,
+                             const float* directions,
+                             uint32_t num_rays,
+                             float max_dist) {
+    if (num_rays > ray_hits_.size()) {
+        if (!ray_hits_.allocate(num_rays)) {
+            throw std::bad_alloc();
+        }
+    }
+    last_ray_count_ = num_rays;
+    if (num_rays > 0) {
+        cast_ray_batch(*physics_system_, starts, directions, num_rays, max_dist, ray_hits_.data());
+    }
+    return ray_hits_.data();
+}
+
+std::vector<float> World::calculate_ik(uint32_t art_idx,
+                                       uint32_t link_idx,
+                                       const float target_pos[3],
+                                       const float* target_quat_xyzw,
+                                       const float* q_init,
+                                       int max_iters,
+                                       float tol,
+                                       float damping) const {
+    if (art_idx >= articulations_.size()) {
+        throw std::out_of_range("art_idx out of range");
+    }
+    return solve_dls_ik(
+        *physics_system_,
+        articulations_[art_idx],
+        link_idx,
+        target_pos,
+        target_quat_xyzw,
+        q_init,
+        qpos_.data(),
+        max_iters,
+        tol,
+        damping);
+}
+
+std::string World::save_state() const {
+    JPH::StateRecorderImpl rec;
+    physics_system_->SaveState(rec);
+    const std::string jolt_bytes = rec.GetData();
+
+    std::string out;
+    const uint32_t magic = 0x4A534D31; // 'JSM1'
+    const uint32_t jolt_len = static_cast<uint32_t>(jolt_bytes.size());
+    const uint32_t ctrl_len = total_nu_;
+    const uint32_t art_count = static_cast<uint32_t>(articulations_.size());
+
+    auto append_raw = [&out](const void* ptr, size_t n) {
+        out.append(reinterpret_cast<const char*>(ptr), n);
+    };
+    append_raw(&magic, sizeof(magic));
+    append_raw(&jolt_len, sizeof(jolt_len));
+    append_raw(&ctrl_len, sizeof(ctrl_len));
+    append_raw(&art_count, sizeof(art_count));
+    out.append(jolt_bytes);
+    if (ctrl_len > 0) {
+        append_raw(ctrl_.data(), ctrl_len * sizeof(float));
+    }
+    for (const auto& art : articulations_) {
+        const uint32_t nj = static_cast<uint32_t>(art.joints.size());
+        append_raw(&nj, sizeof(nj));
+        for (const auto& j : art.joints) {
+            append_raw(&j.last_raw_angle, sizeof(float));
+            append_raw(&j.unwrapped_angle, sizeof(float));
+        }
+    }
+    return out;
+}
+
+void World::load_state(const std::string& data) {
+    size_t offset = 0;
+    auto read_raw = [&data, &offset](void* dst, size_t n) {
+        if (offset + n > data.size()) {
+            throw std::runtime_error("Corrupt state snapshot (truncated)");
+        }
+        std::memcpy(dst, data.data() + offset, n);
+        offset += n;
+    };
+
+    uint32_t magic = 0, jolt_len = 0, ctrl_len = 0, art_count = 0;
+    read_raw(&magic, sizeof(magic));
+    if (magic != 0x4A534D31) {
+        throw std::runtime_error("Invalid state snapshot magic");
+    }
+    read_raw(&jolt_len, sizeof(jolt_len));
+    read_raw(&ctrl_len, sizeof(ctrl_len));
+    read_raw(&art_count, sizeof(art_count));
+
+    if (offset + jolt_len > data.size() || ctrl_len != total_nu_ || art_count != articulations_.size()) {
+        throw std::runtime_error("State snapshot dimensions do not match World");
+    }
+
+    JPH::StateRecorderImpl rec;
+    rec.WriteBytes(data.data() + offset, jolt_len);
+    offset += jolt_len;
+    rec.Rewind();
+    if (!physics_system_->RestoreState(rec)) {
+        throw std::runtime_error("Jolt RestoreState failed");
+    }
+
+    if (ctrl_len > 0) {
+        read_raw(ctrl_.data(), ctrl_len * sizeof(float));
+    }
+    for (auto& art : articulations_) {
+        uint32_t nj = 0;
+        read_raw(&nj, sizeof(nj));
+        if (nj != art.joints.size()) {
+            throw std::runtime_error("Articulation joint count mismatch in snapshot");
+        }
+        for (auto& j : art.joints) {
+            read_raw(&j.last_raw_angle, sizeof(float));
+            read_raw(&j.unwrapped_angle, sizeof(float));
+        }
+    }
+
+    contact_count_.store(0, std::memory_order_relaxed);
+    sync_buffers(last_substep_dt_);
+}
+
 } // namespace joltsim
diff --git a/tests/test_phase2_gym_torch.py b/tests/test_phase2_gym_torch.py
new file mode 100644
index 0000000..fd12638
--- /dev/null
+++ b/tests/test_phase2_gym_torch.py
@@ -0,0 +1,39 @@
+import numpy as np
+import pytest
+
+import joltsim
+import joltsim.envs as jenvs
+
+
+@pytest.mark.parametrize("env_id", ["PandaReach-v0", "A1Walk-v0", "ClutteredGrasp-v0"])
+def test_gym_vector_envs_step_and_autoreset(env_id):
+    env = jenvs.make(env_id, num_envs=4, num_threads=2, max_episode_steps=20)
+    obs, info = env.reset(seed=123)
+    assert obs.shape == (4, *env.single_observation_space.shape)
+    assert obs.dtype == np.float32
+    assert np.all(np.isfinite(obs))
+
+    saw_reset = False
+    for _ in range(25):
+        actions = env.action_space.sample()
+        obs, rewards, terminated, truncated, infos = env.step(actions)
+        assert obs.shape == (4, *env.single_observation_space.shape)
+        assert rewards.shape == (4,)
+        assert np.all(np.isfinite(obs))
+        assert np.all(np.isfinite(rewards))
+        if "final_observation" in infos:
+            saw_reset = True
+    assert saw_reset
+
+
+def test_to_torch_cuda_bridge():
+    torch = pytest.importorskip("torch")
+    arr1 = np.arange(24, dtype=np.float32).reshape(4, 6)
+    arr2 = (np.arange(24, dtype=np.float32).reshape(4, 6) + 100.0)
+    dev = "cuda" if torch.cuda.is_available() else "cpu"
+    t1 = joltsim.to_torch(arr1, device=dev, non_blocking=True)
+    t2 = joltsim.to_torch(arr2, device=dev, non_blocking=True)
+    assert t1.shape == (4, 6) and t2.shape == (4, 6)
+    assert t1.dtype == torch.float32
+    assert np.allclose(t1.cpu().numpy(), arr1)
+    assert np.allclose(t2.cpu().numpy(), arr2)
diff --git a/tests/test_phase2_sensors_ik.py b/tests/test_phase2_sensors_ik.py
new file mode 100644
index 0000000..96a6179
--- /dev/null
+++ b/tests/test_phase2_sensors_ik.py
@@ -0,0 +1,143 @@
+from pathlib import Path
+import numpy as np
+import joltsim
+
+PANDA_URDF = (
+    Path(__file__).resolve().parents[2]
+    / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
+)
+
+
+def test_world_and_vec_contacts():
+    w = joltsim.World()
+    w.add_ground_plane(z=0.0, friction=0.8)
+    box = joltsim.BodyDesc()
+    box.name = "crate"
+    box.pos = [0.0, 0.0, 0.35]
+    box.mass = 2.0
+    s = joltsim.ShapeDesc()
+    s.type = joltsim.ShapeType.Box
+    s.half_extents = [0.1, 0.1, 0.1]
+    box.collision_shapes = [s]
+    w.add_body(box)
+
+    for _ in range(60):
+        w.step(1.0 / 60.0, 2)
+
+    contacts = w.contacts
+    assert len(contacts) >= 1
+    assert contacts.dtype == joltsim.CONTACT_DTYPE
+    assert np.any((contacts["body1"] == 0) & (contacts["body2"] == 1))
+    assert np.any(contacts["nz"] > 0.9)
+
+    w.reset()
+    assert w.contact_count == 0
+    assert len(w.contacts) == 0
+
+    vw = joltsim.VecWorld(num_envs=4, num_threads=2)
+    vw.add_ground_plane(z=0.0)
+    vw.add_body(box)
+    for _ in range(60):
+        vw.step(1.0 / 60.0, 2)
+    assert vw.total_contact_count >= 4
+    assert np.all(vw.contact_counts >= 1)
+    assert len(vw.contacts) == vw.total_contact_count
+
+
+def test_raycast_batch_world_and_vec():
+    w = joltsim.World()
+    w.add_ground_plane(z=0.0)
+    box = joltsim.BodyDesc()
+    box.name = "target"
+    box.is_static = True
+    box.pos = [1.0, 0.0, 0.5]
+    s = joltsim.ShapeDesc()
+    s.type = joltsim.ShapeType.Box
+    s.half_extents = [0.25, 0.25, 0.25]
+    box.collision_shapes = [s]
+    w.add_body(box)
+    w.optimize_broadphase()
+
+    starts = np.array([
+        [0.0, 0.0, 2.0],
+        [1.0, 0.0, 2.0],
+        [5.0, 5.0, 2.0],
+    ], dtype=np.float32)
+    dirs = np.array([
+        [0.0, 0.0, -1.0],
+        [0.0, 0.0, -1.0],
+        [0.0, 0.0, 1.0],  # upward miss
+    ], dtype=np.float32)
+
+    hits = w.raycast_batch(starts, dirs, max_dist=5.0)
+    assert hits.dtype == joltsim.RAY_HIT_DTYPE
+    assert hits.shape == (3,)
+    assert hits["body_idx"][0] == 0 and abs(hits["pz"][0] - 0.0) < 1e-3
+    assert hits["body_idx"][1] == 1 and abs(hits["pz"][1] - 0.75) < 1e-3
+    assert hits["nz"][1] > 0.99
+    assert hits["body_idx"][2] == -1
+
+    vw = joltsim.VecWorld(num_envs=4, num_threads=2)
+    vw.add_ground_plane(z=0.0)
+    vw.add_body(box)
+    vw.optimize_broadphase()
+
+    vhits = vw.raycast_batch(starts, dirs, max_dist=5.0)
+    assert vhits.shape == (4, 3)
+    assert np.all(vhits["body_idx"][:, 0] == 0)
+    assert np.all(vhits["body_idx"][:, 1] == 1)
+    assert np.all(vhits["body_idx"][:, 2] == -1)
+
+
+def test_save_and_load_state():
+    model = joltsim.load_urdf(PANDA_URDF, fixed_base=True, default_kp=250.0, default_kd=25.0)
+    w = joltsim.World()
+    w.add_ground_plane(z=-0.01)
+    w.add_articulation(model.desc)
+    w.optimize_broadphase()
+
+    w.ctrl[:] = np.array([0.3, -0.5, 0.2, -1.5, 0.1, 1.2, 0.5, 0.02, 0.02], dtype=np.float32)
+    for _ in range(30):
+        w.step(1.0 / 60.0, 2)
+
+    snap = w.save_state()
+
+    w.ctrl[:] = np.array([-0.4, -0.2, 0.5, -1.0, -0.3, 1.8, -0.2, 0.01, 0.01], dtype=np.float32)
+    for _ in range(40):
+        w.step(1.0 / 60.0, 2)
+    q_after = w.qpos.copy()
+    v_after = w.qvel.copy()
+
+    w.load_state(snap)
+    w.ctrl[:] = np.array([-0.4, -0.2, 0.5, -1.0, -0.3, 1.8, -0.2, 0.01, 0.01], dtype=np.float32)
+    for _ in range(40):
+        w.step(1.0 / 60.0, 2)
+
+    assert np.array_equal(w.qpos, q_after)
+    assert np.array_equal(w.qvel, v_after)
+
+
+def test_dls_ik_panda():
+    model = joltsim.load_urdf(PANDA_URDF, fixed_base=True, default_kp=300.0, default_kd=30.0)
+    w = joltsim.World()
+    w.set_gravity(0.0, 0.0, 0.0)
+    w.add_ground_plane(z=-0.01)
+    w.add_articulation(model.desc)
+    w.optimize_broadphase()
+
+    ee_link_idx = len(model.link_names) - 3  # panda_hand
+    ee_body_idx = 1 + ee_link_idx
+    goal = [0.45, 0.20, 0.45]
+
+    q_init = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)
+    q_sol = np.array(
+        w.calculate_ik(0, ee_link_idx, goal, q_init=q_init, max_iters=100, tol=1e-4, damping=0.05),
+        dtype=np.float32,
+    )
+    w.ctrl[:] = q_sol
+    for _ in range(180):
+        w.step(1.0 / 60.0, 4)
+
+    ee_actual = w.body_pos[ee_body_idx]
+    err_mm = float(np.linalg.norm(ee_actual - np.array(goal, dtype=np.float32))) * 1000.0
+    assert err_mm < 1.0, f"IK reach error too high: {err_mm:.2f} mm"
