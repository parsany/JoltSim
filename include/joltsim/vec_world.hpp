#pragma once

#include "joltsim/aligned_buffer.hpp"
#include "joltsim/types.hpp"
#include "joltsim/world.hpp"

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace joltsim {

/// Batched parallel simulation environments stepped across a C++ worker pool with GIL released.
class VecWorld {
public:
    VecWorld(uint32_t num_envs, uint32_t num_threads = 0, const SolverConfig& cfg = SolverConfig{});
    ~VecWorld();

    VecWorld(const VecWorld&) = delete;
    VecWorld& operator=(const VecWorld&) = delete;

    void add_ground_plane(float z = 0.0f, float friction = 0.8f, float restitution = 0.0f);
    uint32_t add_body(const BodyDesc& desc);
    uint32_t add_articulation(const ArticulationDesc& desc);

    void set_gravity(float x, float y, float z);
    void set_solver_config(const SolverConfig& cfg);
    void optimize_broadphase();

    /// Step all N environments in parallel. Must be called with Python GIL released.
    uint32_t step(float dt, int substeps = 1);

    void reset_all();
    void reset_envs(const uint32_t* env_ids, uint32_t count);

    void set_articulation_motor_config(uint32_t art_idx, uint32_t joint_idx, const MotorConfig& motor);
    void set_body_poses(const uint32_t* env_ids,
                        uint32_t count,
                        uint32_t body_idx,
                        const float* pos_2d,
                        const float* quat_2d);

    // Phase 2: Batched contacts, multi-threaded raycasts, IK, and state snapshots
    uint32_t total_contact_count() const { return total_contacts_; }
    const ContactEvent* contacts_data() const { return contacts_.data(); }
    const uint32_t* contact_counts_data() const { return contact_counts_.data(); }

    RayHit* raycast_batch(const float* starts,
                          const float* directions,
                          uint32_t num_rays,
                          float max_dist,
                          bool per_env_rays);

    std::vector<float> calculate_ik(uint32_t env_idx,
                                    uint32_t art_idx,
                                    uint32_t link_idx,
                                    const float target_pos[3],
                                    const float* target_quat_xyzw = nullptr,
                                    const float* q_init = nullptr,
                                    int max_iters = 64,
                                    float tol = 1e-4f,
                                    float damping = 0.05f) const;

    std::vector<std::string> save_state() const;
    void load_state(const std::vector<std::string>& states);

    // Phase 5: Domain randomization & external forces/torques on VecWorld
    void change_dynamics(uint32_t env_idx,
                         uint32_t body_idx,
                         float mass = -1.0f,
                         float friction = -1.0f,
                         float restitution = -1.0f,
                         float linear_damping = -1.0f,
                         float angular_damping = -1.0f);
    void apply_external_force(uint32_t env_idx,
                              uint32_t body_idx,
                              const float force[3],
                              const float* pos = nullptr,
                              bool is_local = false);
    void apply_external_torque(uint32_t env_idx,
                               uint32_t body_idx,
                               const float torque[3],
                               bool is_local = false);
    void set_collision_filter_pair(uint32_t body1, uint32_t body2, bool enable);
    void set_collision_filter_group_mask(uint32_t body_idx, uint32_t group, uint32_t mask);

    uint32_t num_envs() const { return num_envs_; }
    uint32_t num_threads() const { return num_threads_; }
    uint32_t num_bodies() const { return nb_; }
    uint32_t articulation_nq(uint32_t art_idx) const { return worlds_[0]->articulation_nq(art_idx); }
    uint32_t articulation_nv(uint32_t art_idx) const { return worlds_[0]->articulation_nv(art_idx); }
    uint32_t nq() const { return nq_; }
    uint32_t nv() const { return nv_; }
    uint32_t nu() const { return nu_; }
    uint32_t num_joints() const { return nj_; }

    const std::vector<SceneBodyMeta>& scene_bodies() const { return worlds_[0]->scene_bodies(); }
    const std::vector<SceneJointMeta>& scene_joints() const { return worlds_[0]->scene_joints(); }
    const std::vector<SceneSoftBodyMeta>& scene_soft_bodies() const { return worlds_[0]->scene_soft_bodies(); }
    const std::vector<SiteDesc>& sites() const { return worlds_[0]->sites(); }

    int32_t body_id(const std::string& name) const { return worlds_[0]->body_id(name); }
    int32_t joint_id(const std::string& name) const { return worlds_[0]->joint_id(name); }
    int32_t site_id(const std::string& name) const { return worlds_[0]->site_id(name); }
    uint32_t add_site(const SiteDesc& desc);
    uint32_t add_articulation_site(uint32_t art_idx, SiteDesc desc);
    uint32_t site_body_idx(uint32_t site_idx) const { return worlds_[0]->site_body_idx(site_idx); }
    std::pair<std::array<float, 3>, std::array<float, 4>> get_site_pose(uint32_t env_idx, uint32_t site_idx) const;
    std::pair<std::array<float, 3>, std::array<float, 3>> get_aabb(uint32_t env_idx, uint32_t body_idx) const;

    // Phase 7: Keyframes, Mocap, Per-Pair Contact Overrides
    void save_keyframe(const std::string& name);
    void load_keyframe(const std::string& name);
    std::vector<std::string> list_keyframes() const { return worlds_[0]->list_keyframes(); }
    void set_mocap_pose(uint32_t env_idx, uint32_t body_idx, const float pos[3], const float quat[4], float dt = 0.0f);
    void set_contact_pair_properties(uint32_t body1, uint32_t body2, float friction = -1.0f, float restitution = -1.0f);
    void clear_contact_pair_properties(uint32_t body1, uint32_t body2);

    // Contiguous (N, D) 64-byte aligned buffers
    float* qpos_data() { return qpos_.data(); }
    float* qvel_data() { return qvel_.data(); }
    float* ctrl_data() { return ctrl_.data(); }
    float* qfrc_data() { return qfrc_.data(); }
    float* joint_error_data() { return joint_error_.data(); }
    float* body_pos_data() { return body_pos_.data(); }
    float* body_quat_data() { return body_quat_.data(); }
    float* body_linvel_data() { return body_linvel_.data(); }
    float* body_angvel_data() { return body_angvel_.data(); }

    const std::shared_ptr<AlignedBuffer<float, 64>>& qpos_shared() const { return qpos_.shared(); }
    const std::shared_ptr<AlignedBuffer<float, 64>>& qvel_shared() const { return qvel_.shared(); }
    const std::shared_ptr<AlignedBuffer<float, 64>>& ctrl_shared() const { return ctrl_.shared(); }
    const std::shared_ptr<AlignedBuffer<float, 64>>& qfrc_shared() const { return qfrc_.shared(); }
    const std::shared_ptr<AlignedBuffer<float, 64>>& joint_error_shared() const { return joint_error_.shared(); }
    const std::shared_ptr<AlignedBuffer<float, 64>>& body_pos_shared() const { return body_pos_.shared(); }
    const std::shared_ptr<AlignedBuffer<float, 64>>& body_quat_shared() const { return body_quat_.shared(); }
    const std::shared_ptr<AlignedBuffer<float, 64>>& body_linvel_shared() const { return body_linvel_.shared(); }
    const std::shared_ptr<AlignedBuffer<float, 64>>& body_angvel_shared() const { return body_angvel_.shared(); }
    const std::shared_ptr<AlignedBuffer<ContactEvent, 64>>& contacts_shared() const { return contacts_.shared(); }
    const std::shared_ptr<AlignedBuffer<uint32_t, 64>>& contact_counts_shared() const { return contact_counts_.shared(); }

private:
    enum class WorkMode : uint8_t { Step, Raycast };

    void sync_dimensions_and_buffers();
    void gather_world_state(uint32_t env_idx);
    void gather_contacts();
    void worker_loop(uint32_t worker_idx);

    uint32_t num_envs_ = 1;
    uint32_t num_threads_ = 1;
    uint32_t nq_ = 0;
    uint32_t nv_ = 0;
    uint32_t nu_ = 0;
    uint32_t nj_ = 0;
    uint32_t nb_ = 0;
    uint32_t max_contacts_per_env_ = 1024;
    uint32_t total_contacts_ = 0;

    std::vector<std::unique_ptr<World>> worlds_;

    // Persistent worker pool + per-worker TempAllocator & JobSystemSingleThreaded
    std::vector<std::unique_ptr<JPH::TempAllocatorImplWithMallocFallback>> worker_allocators_;
    std::vector<std::unique_ptr<JPH::JobSystemSingleThreaded>> worker_job_systems_;
    std::vector<std::thread> workers_;

    std::mutex mutex_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_workers_ = false;
    WorkMode work_mode_ = WorkMode::Step;
    uint64_t step_generation_ = 0;
    uint32_t active_workers_ = 0;
    float step_dt_ = 1.0f / 60.0f;
    int step_substeps_ = 1;
    uint32_t step_error_mask_ = 0;
    std::exception_ptr worker_exception_ = nullptr;

    // Raycast task parameters
    const float* ray_starts_ = nullptr;
    const float* ray_dirs_ = nullptr;
    uint32_t ray_count_ = 0;
    float ray_max_dist_ = 10.0f;
    bool ray_per_env_ = false;

    SharedBuffer<float, 64> qpos_;
    SharedBuffer<float, 64> qvel_;
    SharedBuffer<float, 64> ctrl_;
    SharedBuffer<float, 64> qfrc_;
    SharedBuffer<float, 64> joint_error_;
    SharedBuffer<float, 64> body_pos_;
    SharedBuffer<float, 64> body_quat_;
    SharedBuffer<float, 64> body_linvel_;
    SharedBuffer<float, 64> body_angvel_;

    SharedBuffer<ContactEvent, 64> contacts_;
    SharedBuffer<uint32_t, 64> contact_counts_;
    AlignedBuffer<RayHit, 32> ray_hits_;
};

} // namespace joltsim
