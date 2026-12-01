#pragma once

#include "joltsim/types.hpp"

#include <Jolt/Jolt.h>
#include <Jolt/Core/Reference.h>
#include <Jolt/Physics/Body/BodyID.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <Jolt/Physics/Constraints/SixDOFConstraint.h>

#include <cstdint>
#include <vector>

namespace JPH {
class PhysicsSystem;
}

namespace joltsim {

struct ArticulationJointRuntime {
    std::string name;
    JointType type = JointType::Revolute;
    MotorConfig motor;
    JPH::Ref<JPH::SixDOFConstraint> constraint;
    uint32_t parent_link_idx = 0;
    uint32_t child_link_idx = 0;
    JPH::Vec3 axis_b1 = JPH::Vec3::sAxisZ();
    float lower_limit = -3.14159265f;
    float upper_limit = 3.14159265f;
    float zero_offset = 0.0f;      // Center offset for limits exceeding [-pi, pi]
    float last_raw_angle = 0.0f;   // For continuous joint unwrapping
    float unwrapped_angle = 0.0f;
    bool is_actuated = false;      // True for Revolute, Continuous, Prismatic
    uint32_t qpos_offset = 0;      // Index into articulation qpos slice
    uint32_t qvel_offset = 0;      // Index into articulation qvel slice
    uint32_t ctrl_offset = 0;      // Index into articulation ctrl slice
    int32_t mimic_joint_idx = -1;
    uint32_t mimic_ctrl_offset = 0;
    float mimic_multiplier = 1.0f;
    float mimic_offset = 0.0f;
};

struct ArticulationRuntime {
    bool fixed_base = false;
    uint32_t nq = 0;
    uint32_t nv = 0;
    uint32_t nu = 0;
    uint32_t num_joints = 0;       // All joints (actuated + fixed)
    uint32_t qpos_base = 0;        // Offset in World's flat qpos buffer
    uint32_t qvel_base = 0;
    uint32_t ctrl_base = 0;
    uint32_t joint_err_base = 0;
    uint32_t body_idx_base = 0;    // First body index in World's bodies list

    std::vector<JPH::BodyID> link_body_ids;
    std::vector<JPH::RVec3> initial_link_pos;
    std::vector<JPH::Quat> initial_link_quat;
    std::vector<ArticulationJointRuntime> joints;
    JPH::Ref<JPH::GroupFilterTable> group_filter;

    /// Apply control targets from ctrl_ptr[0..nu) to SixDOFConstraint motors.
    void apply_controls(JPH::PhysicsSystem& sys, const float* ctrl_ptr) const;

    /// Read joint angles/velocities/motor torques and anchor separation into flat buffers.
    void read_state(const JPH::PhysicsSystem& sys,
                    float substep_dt,
                    float* qpos_ptr,
                    float* qvel_ptr,
                    float* qfrc_ptr,
                    float* joint_err_ptr);

    /// Reset all links to initial pose and zero velocity, resetting constraint warm-start.
    void reset(JPH::PhysicsSystem& sys);
};

} // namespace joltsim
