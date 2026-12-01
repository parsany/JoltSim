#pragma once

#include "joltsim/aligned_buffer.hpp"
#include "joltsim/types.hpp"
#include "joltsim/world.hpp"

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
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

    void add_ground_plane(float y = 0.0f, float friction = 0.8f, float restitution = 0.0f);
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

    uint32_t num_envs() const { return num_envs_; }
    uint32_t num_threads() const { return num_threads_; }
    uint32_t num_bodies() const { return nb_; }
    uint32_t nq() const { return nq_; }
    uint32_t nv() const { return nv_; }
    uint32_t nu() const { return nu_; }
    uint32_t num_joints() const { return nj_; }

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

private:
    void sync_dimensions_and_buffers();
    void gather_world_state(uint32_t env_idx);
    void worker_loop(uint32_t worker_idx);

    uint32_t num_envs_ = 1;
    uint32_t num_threads_ = 1;
    uint32_t nq_ = 0;
    uint32_t nv_ = 0;
    uint32_t nu_ = 0;
    uint32_t nj_ = 0;
    uint32_t nb_ = 0;

    std::vector<std::unique_ptr<World>> worlds_;

    // Persistent worker pool + per-worker TempAllocator & JobSystemSingleThreaded
    std::vector<std::unique_ptr<JPH::TempAllocatorImplWithMallocFallback>> worker_allocators_;
    std::vector<std::unique_ptr<JPH::JobSystemSingleThreaded>> worker_job_systems_;
    std::vector<std::thread> workers_;

    std::mutex mutex_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_workers_ = false;
    uint64_t step_generation_ = 0;
    uint32_t active_workers_ = 0;
    float step_dt_ = 1.0f / 60.0f;
    int step_substeps_ = 1;
    uint32_t step_error_mask_ = 0;

    AlignedBuffer<float, 64> qpos_;
    AlignedBuffer<float, 64> qvel_;
    AlignedBuffer<float, 64> ctrl_;
    AlignedBuffer<float, 64> qfrc_;
    AlignedBuffer<float, 64> joint_error_;
    AlignedBuffer<float, 64> body_pos_;
    AlignedBuffer<float, 64> body_quat_;
    AlignedBuffer<float, 64> body_linvel_;
    AlignedBuffer<float, 64> body_angvel_;
};

} // namespace joltsim
