#include "joltsim/vec_world.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace joltsim {

VecWorld::VecWorld(uint32_t num_envs, uint32_t num_threads, const SolverConfig& cfg)
    : num_envs_(std::max(1u, num_envs)) {
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0) {
        hw = 4;
    }
    num_threads_ = (num_threads == 0) ? std::min(num_envs_, hw) : std::min(num_envs_, num_threads);
    num_threads_ = std::max(1u, num_threads_);

    worlds_.reserve(num_envs_);
    for (uint32_t i = 0; i < num_envs_; ++i) {
        worlds_.push_back(std::make_unique<World>(cfg, 1));
    }

    worker_allocators_.reserve(num_threads_);
    worker_job_systems_.reserve(num_threads_);
    for (uint32_t w = 0; w < num_threads_; ++w) {
        worker_allocators_.push_back(std::make_unique<JPH::TempAllocatorImplWithMallocFallback>(16 * 1024 * 1024));
        worker_job_systems_.push_back(std::make_unique<JPH::JobSystemSingleThreaded>(JPH::cMaxPhysicsJobs));
    }

    if (num_threads_ > 1) {
        workers_.reserve(num_threads_);
        for (uint32_t w = 0; w < num_threads_; ++w) {
            workers_.emplace_back(&VecWorld::worker_loop, this, w);
        }
    }
}

VecWorld::~VecWorld() {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_workers_ = true;
            ++step_generation_;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }
}

void VecWorld::add_ground_plane(float z, float friction, float restitution) {
    for (auto& w : worlds_) {
        w->add_ground_plane(z, friction, restitution);
    }
    sync_dimensions_and_buffers();
}

uint32_t VecWorld::add_body(const BodyDesc& desc) {
    uint32_t idx = 0;
    for (auto& w : worlds_) {
        idx = w->add_body(desc);
    }
    sync_dimensions_and_buffers();
    return idx;
}

uint32_t VecWorld::add_articulation(const ArticulationDesc& desc) {
    uint32_t idx = 0;
    for (auto& w : worlds_) {
        idx = w->add_articulation(desc);
    }
    sync_dimensions_and_buffers();
    return idx;
}

void VecWorld::set_gravity(float x, float y, float z) {
    for (auto& w : worlds_) {
        w->set_gravity(x, y, z);
    }
}

void VecWorld::set_solver_config(const SolverConfig& cfg) {
    for (auto& w : worlds_) {
        w->set_solver_config(cfg);
    }
}

void VecWorld::optimize_broadphase() {
    for (auto& w : worlds_) {
        w->optimize_broadphase();
    }
}

void VecWorld::set_articulation_motor_config(uint32_t art_idx, uint32_t joint_idx, const MotorConfig& motor) {
    for (auto& w : worlds_) {
        w->set_articulation_motor_config(art_idx, joint_idx, motor);
    }
}

void VecWorld::sync_dimensions_and_buffers() {
    const auto& w0 = *worlds_[0];
    nq_ = w0.nq();
    nv_ = w0.nv();
    nu_ = w0.nu();
    nj_ = w0.num_joints();
    nb_ = w0.num_bodies();

    if (!qpos_.allocate(static_cast<size_t>(num_envs_) * nq_) ||
        !qvel_.allocate(static_cast<size_t>(num_envs_) * nv_) ||
        !ctrl_.allocate(static_cast<size_t>(num_envs_) * nu_) ||
        !qfrc_.allocate(static_cast<size_t>(num_envs_) * nu_) ||
        !joint_error_.allocate(static_cast<size_t>(num_envs_) * nj_) ||
        !body_pos_.allocate(static_cast<size_t>(num_envs_) * nb_ * 3) ||
        !body_quat_.allocate(static_cast<size_t>(num_envs_) * nb_ * 4) ||
        !body_linvel_.allocate(static_cast<size_t>(num_envs_) * nb_ * 3) ||
        !body_angvel_.allocate(static_cast<size_t>(num_envs_) * nb_ * 3)) {
        throw std::bad_alloc();
    }

    for (uint32_t i = 0; i < num_envs_; ++i) {
        gather_world_state(i);
    }
}

void VecWorld::gather_world_state(uint32_t env_idx) {
    const auto& w = *worlds_[env_idx];
    if (nq_ > 0) {
        std::memcpy(qpos_.data() + static_cast<size_t>(env_idx) * nq_, w.qpos_data(), nq_ * sizeof(float));
    }
    if (nv_ > 0) {
        std::memcpy(qvel_.data() + static_cast<size_t>(env_idx) * nv_, w.qvel_data(), nv_ * sizeof(float));
    }
    if (nu_ > 0) {
        std::memcpy(qfrc_.data() + static_cast<size_t>(env_idx) * nu_, w.qfrc_data(), nu_ * sizeof(float));
    }
    if (nj_ > 0) {
        std::memcpy(joint_error_.data() + static_cast<size_t>(env_idx) * nj_, w.joint_error_data(), nj_ * sizeof(float));
    }
    if (nb_ > 0) {
        std::memcpy(body_pos_.data() + static_cast<size_t>(env_idx) * nb_ * 3, w.body_pos_data(), nb_ * 3 * sizeof(float));
        std::memcpy(body_quat_.data() + static_cast<size_t>(env_idx) * nb_ * 4, w.body_quat_data(), nb_ * 4 * sizeof(float));
        std::memcpy(body_linvel_.data() + static_cast<size_t>(env_idx) * nb_ * 3, w.body_linvel_data(), nb_ * 3 * sizeof(float));
        std::memcpy(body_angvel_.data() + static_cast<size_t>(env_idx) * nb_ * 3, w.body_angvel_data(), nb_ * 3 * sizeof(float));
    }
}

void VecWorld::worker_loop(uint32_t worker_idx) {
    uint64_t seen_gen = 0;
    while (true) {
        float dt = 0.0f;
        int substeps = 1;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_work_.wait(lock, [&]() { return stop_workers_ || step_generation_ != seen_gen; });
            if (stop_workers_) {
                return;
            }
            seen_gen = step_generation_;
            dt = step_dt_;
            substeps = step_substeps_;
        }

        uint32_t local_err = 0;
        const uint32_t start = (num_envs_ * worker_idx) / num_threads_;
        const uint32_t end = (num_envs_ * (worker_idx + 1)) / num_threads_;
        for (uint32_t env = start; env < end; ++env) {
            if (nu_ > 0) {
                std::memcpy(
                    worlds_[env]->ctrl_data(),
                    ctrl_.data() + static_cast<size_t>(env) * nu_,
                    nu_ * sizeof(float));
            }
            local_err |= worlds_[env]->step_with(
                dt, substeps, worker_allocators_[worker_idx].get(), worker_job_systems_[worker_idx].get());
            gather_world_state(env);
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            step_error_mask_ |= local_err;
            if (--active_workers_ == 0) {
                cv_done_.notify_one();
            }
        }
    }
}

uint32_t VecWorld::step(float dt, int substeps) {
    if (num_threads_ <= 1) {
        uint32_t err = 0;
        for (uint32_t env = 0; env < num_envs_; ++env) {
            if (nu_ > 0) {
                std::memcpy(
                    worlds_[env]->ctrl_data(),
                    ctrl_.data() + static_cast<size_t>(env) * nu_,
                    nu_ * sizeof(float));
            }
            err |= worlds_[env]->step_with(
                dt, substeps, worker_allocators_[0].get(), worker_job_systems_[0].get());
            gather_world_state(env);
        }
        return err;
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        step_dt_ = dt;
        step_substeps_ = substeps;
        step_error_mask_ = 0;
        active_workers_ = num_threads_;
        ++step_generation_;
    }
    cv_work_.notify_all();

    std::unique_lock<std::mutex> lock(mutex_);
    cv_done_.wait(lock, [&]() { return active_workers_ == 0; });
    return step_error_mask_;
}

void VecWorld::reset_all() {
    ctrl_.zero();
    qfrc_.zero();
    for (uint32_t i = 0; i < num_envs_; ++i) {
        worlds_[i]->reset();
        gather_world_state(i);
    }
}

void VecWorld::reset_envs(const uint32_t* env_ids, uint32_t count) {
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t env = env_ids[k];
        if (env >= num_envs_) {
            continue;
        }
        if (nu_ > 0) {
            std::memset(ctrl_.data() + static_cast<size_t>(env) * nu_, 0, nu_ * sizeof(float));
            std::memset(qfrc_.data() + static_cast<size_t>(env) * nu_, 0, nu_ * sizeof(float));
        }
        worlds_[env]->reset();
        gather_world_state(env);
    }
}

} // namespace joltsim
