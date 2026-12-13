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

/// Compute 6 x nv spatial Jacobian [J_lin; J_ang] (row-major) for link_idx at local_point.
std::vector<float> compute_jacobian(const JPH::PhysicsSystem& sys,
                                    const ArticulationRuntime& art,
                                    uint32_t target_link_idx,
                                    const float local_point[3],
                                    const float* qpos_world);

/// Compute nv x nv joint-space mass matrix M(q) via link COM Jacobians (CRBA-equivalent).
std::vector<float> compute_mass_matrix(const JPH::PhysicsSystem& sys,
                                       const ArticulationRuntime& art,
                                       const float* qpos_world);

/// Compute nv generalized forces tau = M(q)*qacc + C(q,qvel)*qvel + g(q) via full RNEA (fixed-base, floating-base root wrench, 1-DoF and spherical joints).
std::vector<float> compute_inverse_dynamics(const JPH::PhysicsSystem& sys,
                                            const ArticulationRuntime& art,
                                            const float* qpos,
                                            const float* qvel,
                                            const float* qacc);

} // namespace joltsim
