#pragma once

#include "joltsim/articulation.hpp"

#include <Jolt/Jolt.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include <cstdint>
#include <vector>

namespace joltsim {

/// Damped Least-Squares Inverse Kinematics on an articulation kinematic chain.
std::vector<float> solve_dls_ik(const JPH::PhysicsSystem& sys,
                                const ArticulationRuntime& art,
                                uint32_t target_link_idx,
                                const float target_pos[3],
                                const float* target_quat_xyzw,
                                const float* q_init,
                                const float* qpos_world,
                                int max_iters,
                                float tol,
                                float damping);

} // namespace joltsim
