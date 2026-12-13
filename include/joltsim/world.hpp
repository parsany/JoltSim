#pragma once

#include "joltsim/aligned_buffer.hpp"
#include "joltsim/articulation.hpp"
#include "joltsim/jolt_context.hpp"
#include "joltsim/sensors.hpp"
#include "joltsim/types.hpp"

#include <Jolt/Jolt.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/StateRecorderImpl.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace joltsim {

/// Build a Jolt Shape from a BodyDesc (handling Y/Z cylinder/capsule rotation and OffsetCenterOfMass).
JPH::RefConst<JPH::Shape> build_body_shape(const BodyDesc& desc, std::string& out_error);

class World {
public:
    explicit World(const SolverConfig& cfg = SolverConfig{}, uint32_t num_threads = 1);
    ~World();

    World(const World&) = delete;
    World& operator=(const World&) = delete;

    uint32_t add_ground_plane(float z = 0.0f, float friction = 0.8f, float restitution = 0.0f);
    uint32_t add_body(const BodyDesc& desc);
    uint32_t add_articulation(const ArticulationDesc& desc);
    uint32_t add_soft_body(const SoftBodyDesc& desc);

    void set_gravity(float x, float y, float z);
    void set_solver_config(const SolverConfig& cfg);
    SolverConfig get_solver_config() const { return config_; }

    void optimize_broadphase();

    /// Step the world using internal allocator/job system.
    uint32_t step(float dt, int substeps = 1);

    /// Step the world using caller-supplied worker allocator & job system (used by VecWorld).
    uint32_t step_with(float dt, int substeps, JPH::TempAllocator* temp_alloc, JPH::JobSystem* job_sys);

    void reset();
    void sync_buffers(float substep_dt);

    void set_articulation_motor_config(uint32_t art_idx, uint32_t joint_idx, const MotorConfig& motor);
    void set_articulation_state(uint32_t art_idx, const float* qpos_in, const float* qvel_in);
    void set_body_pose(uint32_t body_idx, const float pos[3], const float quat[4]);

    void set_env_id(uint32_t env_id);

    // Phase 2: Sensors, IK, and State Serialization
    uint32_t contact_count() const;
    const ContactEvent* contacts_data() const { return contacts_.data(); }

    void raycast_batch_into(const float* starts,
                            const float* directions,
                            uint32_t num_rays,
                            float max_dist,
                            RayHit* out_hits) const;
    RayHit* raycast_batch(const float* starts, const float* directions, uint32_t num_rays, float max_dist);
    uint32_t ray_hit_count() const { return last_ray_count_; }

    std::vector<float> calculate_ik(uint32_t art_idx,
                                    uint32_t link_idx,
                                    const float target_pos[3],
                                    const float* target_quat_xyzw = nullptr,
                                    const float* q_init = nullptr,
                                    int max_iters = 64,
                                    float tol = 1e-4f,
                                    float damping = 0.05f) const;

    std::string save_state() const;
    void validate_state(const std::string& data) const;
    void load_state(const std::string& data);

    // Phase 5: PyBullet-parity dynamics, domain randomization, constraints & proximity
    void apply_external_force(uint32_t body_idx,
                              const float force[3],
                              const float* pos = nullptr,
                              bool is_local = false);
    void apply_external_torque(uint32_t body_idx, const float torque[3], bool is_local = false);
    void change_dynamics(uint32_t body_idx,
                         float mass = -1.0f,
                         float friction = -1.0f,
                         float restitution = -1.0f,
                         float linear_damping = -1.0f,
                         float angular_damping = -1.0f);

    uint32_t add_constraint(const RuntimeConstraintDesc& desc);
    void remove_constraint(uint32_t constraint_id);

    std::vector<ClosestPointResult> get_closest_points(uint32_t body1, uint32_t body2, float max_dist) const;
    std::vector<uint32_t> get_overlapping_objects(const float aabb_min[3], const float aabb_max[3]) const;
    std::pair<std::array<float, 3>, std::array<float, 3>> get_aabb(uint32_t body_idx) const;

    std::vector<float> calculate_jacobian(uint32_t art_idx,
                                          uint32_t link_idx,
                                          const float* local_point = nullptr) const;
    std::vector<float> calculate_mass_matrix(uint32_t art_idx) const;
    std::vector<float> calculate_inverse_dynamics(uint32_t art_idx,
                                                  const float* qpos,
                                                  const float* qvel,
                                                  const float* qacc) const;

    std::vector<float> get_joint_ft_sensor(uint32_t art_idx) const;
    std::vector<float> get_imu(uint32_t body_idx, bool include_gravity = true) const;

    void set_collision_filter_pair(uint32_t body1, uint32_t body2, bool enable);
    void set_collision_filter_group_mask(uint32_t body_idx, uint32_t group, uint32_t mask);

    // Phase 6: Name lookups & Sites
    int32_t body_id(const std::string& name) const;
    int32_t joint_id(const std::string& name) const;
    int32_t site_id(const std::string& name) const;
    uint32_t add_site(const SiteDesc& desc);
    uint32_t add_articulation_site(uint32_t art_idx, SiteDesc desc);
    uint32_t site_body_idx(uint32_t site_idx) const;
    std::pair<std::array<float, 3>, std::array<float, 4>> get_site_pose(uint32_t site_idx) const;
    const std::vector<SiteDesc>& sites() const { return sites_; }

    // Phase 7: Keyframes, Kinematic Mocap, and Per-Pair Contact Overrides
    void save_keyframe(const std::string& name);
    void load_keyframe(const std::string& name);
    std::vector<std::string> list_keyframes() const;
    void set_mocap_pose(uint32_t body_idx, const float pos[3], const float quat[4], float dt = 0.0f);
    void set_contact_pair_properties(uint32_t body1, uint32_t body2, float friction = -1.0f, float restitution = -1.0f);
    void clear_contact_pair_properties(uint32_t body1, uint32_t body2);

    uint32_t num_bodies() const { return static_cast<uint32_t>(body_ids_.size()); }
    uint32_t num_soft_bodies() const { return static_cast<uint32_t>(soft_bodies_.size()); }
    uint32_t num_articulations() const { return static_cast<uint32_t>(articulations_.size()); }
    uint32_t articulation_nq(uint32_t art_idx) const;
    uint32_t articulation_nv(uint32_t art_idx) const;

    const std::vector<SceneBodyMeta>& scene_bodies() const { return scene_bodies_; }
    const std::vector<SceneJointMeta>& scene_joints() const { return scene_joints_; }
    const std::vector<SceneSoftBodyMeta>& scene_soft_bodies() const { return scene_soft_bodies_; }

    // Soft body accessors
    uint32_t soft_body_vertex_count(uint32_t sb_idx) const;
    uint32_t soft_body_face_count(uint32_t sb_idx) const;
    float* soft_body_vertices_data(uint32_t sb_idx);
    const uint32_t* soft_body_faces_data(uint32_t sb_idx) const;
    void set_soft_body_vertex_inv_mass(uint32_t sb_idx, uint32_t vert_idx, float inv_mass);
    void set_soft_body_pressure(uint32_t sb_idx, float pressure);
    uint32_t nq() const { return total_nq_; }
    uint32_t nv() const { return total_nv_; }
    uint32_t nu() const { return total_nu_; }
    uint32_t num_joints() const { return total_joints_; }

    // Contiguous 64-byte aligned buffers
    float* qpos_data() { return qpos_.data(); }
    float* qvel_data() { return qvel_.data(); }
    float* ctrl_data() { return ctrl_.data(); }
    float* qfrc_data() { return qfrc_.data(); }
    float* joint_error_data() { return joint_error_.data(); }
    float* body_pos_data() { return body_pos_.data(); }
    float* body_quat_data() { return body_quat_.data(); }
    float* body_linvel_data() { return body_linvel_.data(); }
    float* body_angvel_data() { return body_angvel_.data(); }

    const float* qpos_data() const { return qpos_.data(); }
    const float* qvel_data() const { return qvel_.data(); }
    const float* ctrl_data() const { return ctrl_.data(); }
    const float* qfrc_data() const { return qfrc_.data(); }
    const float* joint_error_data() const { return joint_error_.data(); }
    const float* body_pos_data() const { return body_pos_.data(); }
    const float* body_quat_data() const { return body_quat_.data(); }
    const float* body_linvel_data() const { return body_linvel_.data(); }
    const float* body_angvel_data() const { return body_angvel_.data(); }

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
    const std::shared_ptr<AlignedBuffer<float, 64>>& soft_body_vertices_shared(uint32_t sb_idx) const;
    const std::shared_ptr<AlignedBuffer<uint32_t, 64>>& soft_body_faces_shared(uint32_t sb_idx) const;

private:
    void reallocate_buffers();
    void apply_solver_settings();
    void apply_collision_filters_for_new_body(uint32_t body_idx);

    SolverConfig config_;
    BPLayerInterfaceImpl bp_layer_interface_;
    ObjectVsBroadPhaseLayerFilterImpl obj_vs_bp_filter_;
    ObjectLayerPairFilterImpl obj_layer_filter_;

    std::unique_ptr<JPH::PhysicsSystem> physics_system_;
    std::unique_ptr<JPH::TempAllocatorImplWithMallocFallback> temp_allocator_;
    std::unique_ptr<JPH::JobSystem> job_system_;

    struct BodyInitialState {
        JPH::RVec3 pos;
        JPH::Quat quat;
        bool is_static = false;
    };
    std::vector<JPH::BodyID> body_ids_;
    std::vector<BodyInitialState> initial_bodies_;
    std::vector<ArticulationRuntime> articulations_;

    uint32_t total_nq_ = 0;
    uint32_t total_nv_ = 0;
    uint32_t total_nu_ = 0;
    uint32_t total_joints_ = 0;
    uint32_t next_collision_group_id_ = 1;
    bool broadphase_dirty_ = false;
    bool has_initial_snapshot_ = false;
    std::unique_ptr<JPH::StateRecorderImpl> initial_snapshot_;
    float last_substep_dt_ = 1.0f / 240.0f;

    SharedBuffer<float, 64> qpos_;
    SharedBuffer<float, 64> qvel_;
    SharedBuffer<float, 64> ctrl_;
    SharedBuffer<float, 64> qfrc_;
    SharedBuffer<float, 64> joint_error_;
    SharedBuffer<float, 64> body_pos_;
    SharedBuffer<float, 64> body_quat_;
    SharedBuffer<float, 64> body_linvel_;
    SharedBuffer<float, 64> body_angvel_;
    SharedBuffer<float, 64> prev_body_linvel_;
    SharedBuffer<float, 64> body_linacc_;

    SharedBuffer<ContactEvent, 64> contacts_;
    std::atomic<uint32_t> contact_count_{0};
    std::unique_ptr<WorldStepListener> step_listener_;
    std::unique_ptr<WorldContactListener> contact_listener_;

    struct SoftBodyRuntime {
        JPH::BodyID id;
        uint32_t num_vertices = 0;
        uint32_t num_faces = 0;
        SharedBuffer<float, 64> vertices_world;
        SharedBuffer<uint32_t, 64> faces;
    };
    std::vector<SoftBodyRuntime> soft_bodies_;

    AlignedBuffer<RayHit, 32> ray_hits_;
    uint32_t last_ray_count_ = 0;

    std::vector<SceneBodyMeta> scene_bodies_;
    std::vector<SceneJointMeta> scene_joints_;
    std::vector<SceneSoftBodyMeta> scene_soft_bodies_;
    std::vector<SiteDesc> sites_;
    std::unordered_map<std::string, std::string> keyframes_;
    struct RuntimeConstraintEntry {
        JPH::Ref<JPH::Constraint> constraint;
        float max_force = 0.0f;
    };
    std::vector<RuntimeConstraintEntry> runtime_constraints_;

    JPH::Ref<JPH::GroupFilterTable> world_group_filter_;
    std::vector<uint32_t> body_filter_groups_;
    std::vector<uint32_t> body_filter_masks_;
    std::unordered_set<uint64_t> explicit_disabled_pairs_;
};

} // namespace joltsim
