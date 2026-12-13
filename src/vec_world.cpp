#include "joltsim/vec_world.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace joltsim {

VecWorld::VecWorld(uint32_t num_envs, uint32_t num_threads, const SolverConfig& cfg)
    : num_envs_(std::max(1u, num_envs)),
      max_contacts_per_env_(cfg.max_contacts) {
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0) {
        hw = 4;
    }
    num_threads_ = (num_threads == 0) ? std::min(num_envs_, hw) : std::min(num_envs_, num_threads);
    num_threads_ = std::max(1u, num_threads_);

    worlds_.reserve(num_envs_);
    for (uint32_t i = 0; i < num_envs_; ++i) {
        auto w = std::make_unique<World>(cfg, 1);
        w->set_env_id(i);
        worlds_.push_back(std::move(w));
    }

    if (!contacts_.allocate(static_cast<size_t>(num_envs_) * max_contacts_per_env_) ||
        !contact_counts_.allocate(num_envs_)) {
        throw std::bad_alloc();
    }

    worker_allocators_.reserve(num_threads_);
    worker_job_systems_.reserve(num_threads_);
    for (uint32_t w = 0; w < num_threads_; ++w) {
        worker_allocators_.push_back(std::make_unique<JPH::TempAllocatorImplWithMallocFallback>(16 * 1024 * 1024));
        worker_job_systems_.push_back(std::make_unique<JPH::JobSystemSingleThreaded>(JPH::cMaxPhysicsJobs));
    }

    if (num_threads_ > 1) {
        workers_.reserve(num_threads_);
        try {
            for (uint32_t w = 0; w < num_threads_; ++w) {
                workers_.emplace_back(&VecWorld::worker_loop, this, w);
            }
        } catch (...) {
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
            throw;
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
    if (cfg.max_contacts != max_contacts_per_env_) {
        if (!contacts_.allocate(static_cast<size_t>(num_envs_) * cfg.max_contacts)) {
            throw std::bad_alloc();
        }
        max_contacts_per_env_ = cfg.max_contacts;
        total_contacts_ = 0;
        contact_counts_.zero();
    }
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

void VecWorld::set_body_poses(const uint32_t* env_ids,
                              uint32_t count,
                              uint32_t body_idx,
                              const float* pos_2d,
                              const float* quat_2d) {
    for (uint32_t k = 0; k < count; ++k) {
        if (env_ids[k] >= num_envs_) {
            throw std::out_of_range("env_idx out of range in set_body_poses");
        }
    }
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t env = env_ids[k];
        worlds_[env]->set_body_pose(body_idx, pos_2d + k * 3, quat_2d + k * 4);
        gather_world_state(env);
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

void VecWorld::gather_contacts() {
    uint32_t total = 0;
    for (uint32_t i = 0; i < num_envs_; ++i) {
        const uint32_t avail = total < contacts_.size()
            ? static_cast<uint32_t>(contacts_.size() - total)
            : 0u;
        const uint32_t c = std::min(worlds_[i]->contact_count(), avail);
        contact_counts_[i] = c;
        if (c > 0) {
            std::memcpy(contacts_.data() + total, worlds_[i]->contacts_data(), c * sizeof(ContactEvent));
            total += c;
        }
    }
    total_contacts_ = total;
}

void VecWorld::worker_loop(uint32_t worker_idx) {
    uint64_t seen_gen = 0;
    while (true) {
        WorkMode mode = WorkMode::Step;
        float dt = 0.0f;
        int substeps = 1;
        const float* r_starts = nullptr;
        const float* r_dirs = nullptr;
        uint32_t r_count = 0;
        float r_max_dist = 10.0f;
        bool r_per_env = false;

        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_work_.wait(lock, [&]() { return stop_workers_ || step_generation_ != seen_gen; });
            if (stop_workers_) {
                return;
            }
            seen_gen = step_generation_;
            mode = work_mode_;
            dt = step_dt_;
            substeps = step_substeps_;
            r_starts = ray_starts_;
            r_dirs = ray_dirs_;
            r_count = ray_count_;
            r_max_dist = ray_max_dist_;
            r_per_env = ray_per_env_;
        }

        uint32_t local_err = 0;
        const uint32_t start = (num_envs_ * worker_idx) / num_threads_;
        const uint32_t end = (num_envs_ * (worker_idx + 1)) / num_threads_;
        std::exception_ptr local_exc;

        try {
            if (mode == WorkMode::Step) {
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
            } else {
                for (uint32_t env = start; env < end; ++env) {
                    const float* s_ptr = r_per_env ? (r_starts + static_cast<size_t>(env) * r_count * 3) : r_starts;
                    const float* d_ptr = r_per_env ? (r_dirs + static_cast<size_t>(env) * r_count * 3) : r_dirs;
                    RayHit* out_ptr = ray_hits_.data() + static_cast<size_t>(env) * r_count;
                    worlds_[env]->raycast_batch_into(s_ptr, d_ptr, r_count, r_max_dist, out_ptr);
                }
            }
        } catch (...) {
            local_exc = std::current_exception();
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            step_error_mask_ |= local_err;
            if (local_exc && !worker_exception_) {
                worker_exception_ = local_exc;
            }
            if (--active_workers_ == 0) {
                cv_done_.notify_one();
            }
        }
    }
}

uint32_t VecWorld::step(float dt, int substeps) {
    uint32_t err = 0;
    if (num_threads_ <= 1) {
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
    } else {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            work_mode_ = WorkMode::Step;
            step_dt_ = dt;
            step_substeps_ = substeps;
            step_error_mask_ = 0;
            worker_exception_ = nullptr;
            active_workers_ = num_threads_;
            ++step_generation_;
        }
        cv_work_.notify_all();

        std::unique_lock<std::mutex> lock(mutex_);
        cv_done_.wait(lock, [&]() { return active_workers_ == 0; });
        std::exception_ptr exc = worker_exception_;
        worker_exception_ = nullptr;
        if (exc) {
            std::rethrow_exception(exc);
        }
        err = step_error_mask_;
    }

    gather_contacts();
    return err;
}

RayHit* VecWorld::raycast_batch(const float* starts,
                                const float* directions,
                                uint32_t num_rays,
                                float max_dist,
                                bool per_env_rays) {
    const size_t total_hits = static_cast<size_t>(num_envs_) * num_rays;
    if (total_hits > ray_hits_.size()) {
        if (!ray_hits_.allocate(total_hits)) {
            throw std::bad_alloc();
        }
    }
    if (num_rays == 0) {
        return ray_hits_.data();
    }

    if (num_threads_ <= 1) {
        for (uint32_t env = 0; env < num_envs_; ++env) {
            const float* s_ptr = per_env_rays ? (starts + static_cast<size_t>(env) * num_rays * 3) : starts;
            const float* d_ptr = per_env_rays ? (directions + static_cast<size_t>(env) * num_rays * 3) : directions;
            worlds_[env]->raycast_batch_into(
                s_ptr, d_ptr, num_rays, max_dist, ray_hits_.data() + static_cast<size_t>(env) * num_rays);
        }
    } else {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            work_mode_ = WorkMode::Raycast;
            ray_starts_ = starts;
            ray_dirs_ = directions;
            ray_count_ = num_rays;
            ray_max_dist_ = max_dist;
            ray_per_env_ = per_env_rays;
            step_error_mask_ = 0;
            worker_exception_ = nullptr;
            active_workers_ = num_threads_;
            ++step_generation_;
        }
        cv_work_.notify_all();

        std::unique_lock<std::mutex> lock(mutex_);
        cv_done_.wait(lock, [&]() { return active_workers_ == 0; });
        std::exception_ptr exc = worker_exception_;
        worker_exception_ = nullptr;
        if (exc) {
            std::rethrow_exception(exc);
        }
    }
    return ray_hits_.data();
}

std::vector<float> VecWorld::calculate_ik(uint32_t env_idx,
                                          uint32_t art_idx,
                                          uint32_t link_idx,
                                          const float target_pos[3],
                                          const float* target_quat_xyzw,
                                          const float* q_init,
                                          int max_iters,
                                          float tol,
                                          float damping) const {
    if (env_idx >= num_envs_) {
        throw std::out_of_range("env_idx out of range");
    }
    return worlds_[env_idx]->calculate_ik(
        art_idx, link_idx, target_pos, target_quat_xyzw, q_init, max_iters, tol, damping);
}

std::vector<std::string> VecWorld::save_state() const {
    std::vector<std::string> out;
    out.reserve(num_envs_);
    for (uint32_t i = 0; i < num_envs_; ++i) {
        if (nu_ > 0) {
            std::memcpy(
                worlds_[i]->ctrl_data(),
                ctrl_.data() + static_cast<size_t>(i) * nu_,
                nu_ * sizeof(float));
        }
        out.push_back(worlds_[i]->save_state());
    }
    return out;
}

void VecWorld::load_state(const std::vector<std::string>& states) {
    if (states.size() != num_envs_) {
        throw std::invalid_argument("states length must match num_envs");
    }
    // Validate all snapshots before mutating any environment so partial corruptions stay atomic.
    for (uint32_t i = 0; i < num_envs_; ++i) {
        worlds_[i]->validate_state(states[i]);
    }
    for (uint32_t i = 0; i < num_envs_; ++i) {
        worlds_[i]->load_state(states[i]);
        if (nu_ > 0) {
            std::memcpy(ctrl_.data() + static_cast<size_t>(i) * nu_, worlds_[i]->ctrl_data(), nu_ * sizeof(float));
        }
        gather_world_state(i);
    }
    gather_contacts();
}

void VecWorld::reset_all() {
    ctrl_.zero();
    qfrc_.zero();
    for (uint32_t i = 0; i < num_envs_; ++i) {
        worlds_[i]->reset();
        gather_world_state(i);
    }
    gather_contacts();
}

void VecWorld::reset_envs(const uint32_t* env_ids, uint32_t count) {
    for (uint32_t k = 0; k < count; ++k) {
        if (env_ids[k] >= num_envs_) {
            throw std::out_of_range("env_idx out of range in reset_envs");
        }
    }
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t env = env_ids[k];
        if (nu_ > 0) {
            std::memset(ctrl_.data() + static_cast<size_t>(env) * nu_, 0, nu_ * sizeof(float));
            std::memset(qfrc_.data() + static_cast<size_t>(env) * nu_, 0, nu_ * sizeof(float));
        }
        worlds_[env]->reset();
        gather_world_state(env);
    }
    gather_contacts();
}

void VecWorld::change_dynamics(uint32_t env_idx,
                               uint32_t body_idx,
                               float mass,
                               float friction,
                               float restitution,
                               float linear_damping,
                               float angular_damping) {
    if (env_idx >= num_envs_) {
        throw std::out_of_range("env_idx out of range");
    }
    worlds_[env_idx]->change_dynamics(body_idx, mass, friction, restitution, linear_damping, angular_damping);
}

void VecWorld::apply_external_force(uint32_t env_idx,
                                    uint32_t body_idx,
                                    const float force[3],
                                    const float* pos,
                                    bool is_local) {
    if (env_idx >= num_envs_) {
        throw std::out_of_range("env_idx out of range");
    }
    worlds_[env_idx]->apply_external_force(body_idx, force, pos, is_local);
}

void VecWorld::apply_external_torque(uint32_t env_idx,
                                     uint32_t body_idx,
                                     const float torque[3],
                                     bool is_local) {
    if (env_idx >= num_envs_) {
        throw std::out_of_range("env_idx out of range");
    }
    worlds_[env_idx]->apply_external_torque(body_idx, torque, is_local);
}

void VecWorld::set_collision_filter_pair(uint32_t body1, uint32_t body2, bool enable) {
    for (auto& w : worlds_) {
        w->set_collision_filter_pair(body1, body2, enable);
    }
}

void VecWorld::set_collision_filter_group_mask(uint32_t body_idx, uint32_t group, uint32_t mask) {
    for (auto& w : worlds_) {
        w->set_collision_filter_group_mask(body_idx, group, mask);
    }
}

uint32_t VecWorld::add_site(const SiteDesc& desc) {
    uint32_t idx = 0;
    for (auto& w : worlds_) {
        idx = w->add_site(desc);
    }
    return idx;
}

uint32_t VecWorld::add_articulation_site(uint32_t art_idx, SiteDesc desc) {
    uint32_t idx = 0;
    for (auto& w : worlds_) {
        idx = w->add_articulation_site(art_idx, desc);
    }
    return idx;
}

std::pair<std::array<float, 3>, std::array<float, 4>> VecWorld::get_site_pose(uint32_t env_idx, uint32_t site_idx) const {
    if (env_idx >= num_envs_) {
        throw std::out_of_range("env_idx out of range");
    }
    return worlds_[env_idx]->get_site_pose(site_idx);
}

std::pair<std::array<float, 3>, std::array<float, 3>> VecWorld::get_aabb(uint32_t env_idx, uint32_t body_idx) const {
    if (env_idx >= num_envs_) {
        throw std::out_of_range("env_idx out of range");
    }
    return worlds_[env_idx]->get_aabb(body_idx);
}

void VecWorld::save_keyframe(const std::string& name) {
    for (uint32_t i = 0; i < num_envs_; ++i) {
        if (nu_ > 0) {
            std::memcpy(
                worlds_[i]->ctrl_data(),
                ctrl_.data() + static_cast<size_t>(i) * nu_,
                nu_ * sizeof(float));
        }
        worlds_[i]->save_keyframe(name);
    }
}

void VecWorld::load_keyframe(const std::string& name) {
    for (auto& w : worlds_) {
        w->load_keyframe(name);
    }
    for (uint32_t env = 0; env < num_envs_; ++env) {
        if (nu_ > 0) {
            std::memcpy(
                ctrl_.data() + static_cast<size_t>(env) * nu_,
                worlds_[env]->ctrl_data(),
                nu_ * sizeof(float));
        }
        gather_world_state(env);
    }
    gather_contacts();
}

void VecWorld::set_mocap_pose(uint32_t env_idx, uint32_t body_idx, const float pos[3], const float quat[4], float dt) {
    if (env_idx >= num_envs_) {
        throw std::out_of_range("env_idx out of range");
    }
    worlds_[env_idx]->set_mocap_pose(body_idx, pos, quat, dt);
    gather_world_state(env_idx);
}

void VecWorld::set_contact_pair_properties(uint32_t body1, uint32_t body2, float friction, float restitution) {
    for (auto& w : worlds_) {
        w->set_contact_pair_properties(body1, body2, friction, restitution);
    }
}

void VecWorld::clear_contact_pair_properties(uint32_t body1, uint32_t body2) {
    for (auto& w : worlds_) {
        w->clear_contact_pair_properties(body1, body2);
    }
}

} // namespace joltsim
