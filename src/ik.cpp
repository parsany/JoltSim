#include "joltsim/ik.hpp"

#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Body/BodyLock.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace joltsim {

namespace {

struct Transform {
    JPH::Vec3 p = JPH::Vec3::sZero();
    JPH::Quat q = JPH::Quat::sIdentity();
};

Transform compose(const Transform& a, const Transform& b) {
    return {a.p + a.q * b.p, (a.q * b.q).Normalized()};
}

Transform inverse_tf(const Transform& a) {
    JPH::Quat q_inv = a.q.Conjugated();
    return {-(q_inv * a.p), q_inv};
}

JPH::Quat safe_normalize_quat(const JPH::Quat& q) {
    const float len_sq = q.LengthSq();
    if (!std::isfinite(len_sq) || len_sq < 1e-12f) {
        return JPH::Quat::sIdentity();
    }
    return q.Normalized();
}

/// Solve A * x = b for m <= 6 using partial-pivoted Gaussian elimination.
bool solve_linear_small(int m, float A[6][6], float b[6], float x[6]) {
    for (int col = 0; col < m; ++col) {
        int pivot = col;
        float max_val = std::abs(A[col][col]);
        for (int row = col + 1; row < m; ++row) {
            float v = std::abs(A[row][col]);
            if (v > max_val) {
                max_val = v;
                pivot = row;
            }
        }
        if (max_val < 1e-10f) {
            return false;
        }
        if (pivot != col) {
            for (int c = col; c < m; ++c) {
                std::swap(A[col][c], A[pivot][c]);
            }
            std::swap(b[col], b[pivot]);
        }
        const float inv_diag = 1.0f / A[col][col];
        for (int row = col + 1; row < m; ++row) {
            const float factor = A[row][col] * inv_diag;
            for (int c = col; c < m; ++c) {
                A[row][c] -= factor * A[col][c];
            }
            b[row] -= factor * b[col];
        }
    }
    for (int row = m - 1; row >= 0; --row) {
        float sum = b[row];
        for (int c = row + 1; c < m; ++c) {
            sum -= A[row][c] * x[c];
        }
        x[row] = sum / A[row][row];
    }
    return true;
}

} // namespace

std::vector<float> solve_dls_ik(const JPH::PhysicsSystem& sys,
                                const ArticulationRuntime& art,
                                uint32_t target_link_idx,
                                const float target_pos[3],
                                const float* target_quat_xyzw,
                                const float* q_init,
                                const float* qpos_world,
                                int max_iters,
                                float tol,
                                float damping) {
    const uint32_t n_links = static_cast<uint32_t>(art.link_body_ids.size());
    if (target_link_idx >= n_links) {
        throw std::out_of_range("target_link_idx out of range");
    }

    std::vector<float> q_out(art.nq, 0.0f);
    if (q_init != nullptr) {
        std::copy(q_init, q_init + art.nq, q_out.begin());
    } else if (qpos_world != nullptr) {
        std::copy(qpos_world + art.qpos_base, qpos_world + art.qpos_base + art.nq, q_out.begin());
    }

    // Build parent-joint lookup for each link
    std::vector<int> parent_joint(n_links, -1);
    for (uint32_t ji = 0; ji < static_cast<uint32_t>(art.joints.size()); ++ji) {
        parent_joint[art.joints[ji].child_link_idx] = static_cast<int>(ji);
    }

    // Trace chain from root to target_link_idx (reject cycles)
    std::vector<uint32_t> chain_joints;
    std::vector<uint8_t> visited(n_links, 0);
    uint32_t cur = target_link_idx;
    while (parent_joint[cur] >= 0) {
        if (visited[cur]) {
            throw std::invalid_argument("Cyclic articulation graph not supported in IK");
        }
        visited[cur] = 1;
        uint32_t ji = static_cast<uint32_t>(parent_joint[cur]);
        chain_joints.push_back(ji);
        cur = art.joints[ji].parent_link_idx;
    }
    std::reverse(chain_joints.begin(), chain_joints.end());

    if (chain_joints.empty()) {
        return q_out;
    }

    const JPH::BodyLockInterfaceNoLock& lock_iface = sys.GetBodyLockInterfaceNoLock();

    // Base link world transform (link cur at top of chain)
    Transform base_tf;
    {
        JPH::BodyLockRead lock(lock_iface, art.link_body_ids[cur]);
        if (lock.Succeeded()) {
            const JPH::Body& b = lock.GetBody();
            const JPH::RVec3 bp = b.GetPosition();
            base_tf.p = JPH::Vec3(static_cast<float>(bp.GetX()), static_cast<float>(bp.GetY()), static_cast<float>(bp.GetZ()));
            base_tf.q = b.GetRotation();
        }
    }

    // Precompute local joint transforms in link frames
    struct ChainStep {
        uint32_t joint_idx;
        Transform t_parent_to_c1;
        Transform t_c2_to_child;
    };
    std::vector<ChainStep> steps;
    steps.reserve(chain_joints.size());
    for (uint32_t ji : chain_joints) {
        const auto& jr = art.joints[ji];
        JPH::BodyLockRead l1(lock_iface, art.link_body_ids[jr.parent_link_idx]);
        JPH::BodyLockRead l2(lock_iface, art.link_body_ids[jr.child_link_idx]);
        if (!l1.Succeeded() || !l2.Succeeded()) {
            throw std::runtime_error("Failed to lock body during IK");
        }
        const JPH::Vec3 com1 = l1.GetBody().GetShape()->GetCenterOfMass();
        const JPH::Vec3 com2 = l2.GetBody().GetShape()->GetCenterOfMass();
        const JPH::Mat44 c2b1 = jr.constraint->GetConstraintToBody1Matrix();
        const JPH::Mat44 c2b2 = jr.constraint->GetConstraintToBody2Matrix();

        Transform t1{com1 + c2b1.GetTranslation(), c2b1.GetQuaternion()};
        Transform t2{com2 + c2b2.GetTranslation(), c2b2.GetQuaternion()};
        steps.push_back(ChainStep{ji, t1, inverse_tf(t2)});
    }

    const JPH::Vec3 goal_p(target_pos[0], target_pos[1], target_pos[2]);
    const bool use_rot = (target_quat_xyzw != nullptr);
    JPH::Quat goal_q = JPH::Quat::sIdentity();
    if (use_rot) {
        goal_q = safe_normalize_quat(JPH::Quat(target_quat_xyzw[0], target_quat_xyzw[1], target_quat_xyzw[2], target_quat_xyzw[3]));
    }

    const int m = use_rot ? 6 : 3;
    const float lambda2 = damping * damping;

    std::vector<JPH::Vec3> j_lin;
    std::vector<JPH::Vec3> j_ang;
    std::vector<uint32_t> active_q_idx;

    for (int iter = 0; iter < max_iters; ++iter) {
        Transform tf = base_tf;
        j_lin.clear();
        j_ang.clear();
        active_q_idx.clear();

        struct JointWorld {
            JPH::Vec3 p;
            JPH::Vec3 axis;
            JointType type;
            uint32_t q_idx;
        };
        std::vector<JointWorld> jw;
        jw.reserve(steps.size());

        for (const auto& st : steps) {
            const auto& jr = art.joints[st.joint_idx];
            Transform t_j1 = compose(tf, st.t_parent_to_c1);
            const JPH::Vec3 axis_w = t_j1.q.RotateAxisX();

            if (jr.is_actuated) {
                jw.push_back(JointWorld{t_j1.p, axis_w, jr.type, jr.qpos_offset});
                const float q_val = q_out[jr.qpos_offset];
                Transform t_dof;
                if (jr.type == JointType::Prismatic) {
                    t_dof.p = JPH::Vec3(q_val, 0.0f, 0.0f);
                } else {
                    t_dof.q = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), q_val - jr.zero_offset);
                }
                tf = compose(compose(t_j1, t_dof), st.t_c2_to_child);
            } else {
                tf = compose(t_j1, st.t_c2_to_child);
            }
        }

        const JPH::Vec3 err_p = goal_p - tf.p;
        JPH::Vec3 err_r = JPH::Vec3::sZero();
        if (use_rot) {
            JPH::Quat dq = goal_q * tf.q.Conjugated();
            if (dq.GetW() < 0.0f) {
                dq = -dq;
            }
            err_r = 2.0f * JPH::Vec3(dq.GetX(), dq.GetY(), dq.GetZ());
        }

        const float err_norm = std::sqrt(err_p.LengthSq() + (use_rot ? err_r.LengthSq() : 0.0f));
        if (err_norm < tol) {
            break;
        }

        const size_t n_act = jw.size();
        if (n_act == 0) {
            break;
        }

        j_lin.resize(n_act);
        j_ang.resize(n_act);
        for (size_t k = 0; k < n_act; ++k) {
            if (jw[k].type == JointType::Prismatic) {
                j_lin[k] = jw[k].axis;
                j_ang[k] = JPH::Vec3::sZero();
            } else {
                j_lin[k] = jw[k].axis.Cross(tf.p - jw[k].p);
                j_ang[k] = jw[k].axis;
            }
        }

        // Compute A = J * J^T + lambda^2 * I (m x m)
        float A[6][6] = {};
        float b[6] = {err_p.GetX(), err_p.GetY(), err_p.GetZ(), err_r.GetX(), err_r.GetY(), err_r.GetZ()};
        for (int r = 0; r < m; ++r) {
            A[r][r] = lambda2;
        }
        for (size_t k = 0; k < n_act; ++k) {
            const float col[6] = {
                j_lin[k].GetX(), j_lin[k].GetY(), j_lin[k].GetZ(),
                j_ang[k].GetX(), j_ang[k].GetY(), j_ang[k].GetZ(),
            };
            for (int r = 0; r < m; ++r) {
                for (int c = 0; c < m; ++c) {
                    A[r][c] += col[r] * col[c];
                }
            }
        }

        float y[6] = {};
        if (!solve_linear_small(m, A, b, y)) {
            break;
        }

        for (size_t k = 0; k < n_act; ++k) {
            const float col[6] = {
                j_lin[k].GetX(), j_lin[k].GetY(), j_lin[k].GetZ(),
                j_ang[k].GetX(), j_ang[k].GetY(), j_ang[k].GetZ(),
            };
            float dq_k = 0.0f;
            for (int r = 0; r < m; ++r) {
                dq_k += col[r] * y[r];
            }
            const uint32_t qi = jw[k].q_idx;
            float next_q = q_out[qi] + dq_k;

            // Clamp to joint limits if Revolute or Prismatic
            for (const auto& jr : art.joints) {
                if (jr.is_actuated && jr.qpos_offset == qi &&
                    (jr.type == JointType::Revolute || jr.type == JointType::Prismatic)) {
                    next_q = std::clamp(next_q, jr.lower_limit, jr.upper_limit);
                    break;
                }
            }
            q_out[qi] = next_q;
        }
    }

    return q_out;
}

namespace {

void compute_link_jacobian_world(const JPH::PhysicsSystem& sys,
                                 const ArticulationRuntime& art,
                                 uint32_t target_link_idx,
                                 const JPH::Vec3& target_world_pt,
                                 std::vector<float>& out_jac) {
    const uint32_t n_links = static_cast<uint32_t>(art.link_body_ids.size());
    const uint32_t nv = art.nv;
    out_jac.assign(static_cast<size_t>(6) * nv, 0.0f);
    if (nv == 0 || target_link_idx >= n_links) {
        return;
    }

    std::vector<int> parent_joint(n_links, -1);
    for (uint32_t ji = 0; ji < static_cast<uint32_t>(art.joints.size()); ++ji) {
        parent_joint[art.joints[ji].child_link_idx] = static_cast<int>(ji);
    }

    const JPH::BodyLockInterfaceNoLock& lock_iface = sys.GetBodyLockInterfaceNoLock();

    if (!art.fixed_base && nv >= 6) {
        // Floating-base root 6-DoF columns: [v_root; omega_root]
        JPH::Vec3 p_root = JPH::Vec3::sZero();
        JPH::BodyLockRead l0(lock_iface, art.link_body_ids[0]);
        if (l0.Succeeded()) {
            const JPH::RVec3 cp0 = l0.GetBody().GetCenterOfMassPosition();
            p_root = JPH::Vec3(static_cast<float>(cp0.GetX()), static_cast<float>(cp0.GetY()), static_cast<float>(cp0.GetZ()));
        }
        const JPH::Vec3 r0 = target_world_pt - p_root;
        // Columns 0..2: linear translation -> I_3 linear, 0 angular
        out_jac[0 * nv + 0] = 1.0f;
        out_jac[1 * nv + 1] = 1.0f;
        out_jac[2 * nv + 2] = 1.0f;
        // Columns 3..5: world angular velocity e_k -> (e_k x r0; e_k)
        const std::array<JPH::Vec3, 3> basis = {JPH::Vec3::sAxisX(), JPH::Vec3::sAxisY(), JPH::Vec3::sAxisZ()};
        for (int k = 0; k < 3; ++k) {
            const JPH::Vec3 v = basis[k].Cross(r0);
            const uint32_t col = 3u + static_cast<uint32_t>(k);
            out_jac[0 * nv + col] = v.GetX();
            out_jac[1 * nv + col] = v.GetY();
            out_jac[2 * nv + col] = v.GetZ();
            out_jac[(3 + k) * nv + col] = 1.0f;
        }
    }

    std::vector<uint8_t> visited(n_links, 0);
    uint32_t cur = target_link_idx;
    while (parent_joint[cur] >= 0) {
        if (visited[cur]) {
            throw std::invalid_argument("Cyclic articulation graph not supported in Jacobian");
        }
        visited[cur] = 1;
        const uint32_t ji = static_cast<uint32_t>(parent_joint[cur]);
        const auto& jr = art.joints[ji];
        if (jr.type == JointType::Spherical) {
            JPH::BodyLockRead l1(lock_iface, art.link_body_ids[jr.parent_link_idx]);
            if (l1.Succeeded()) {
                const JPH::Body& b1 = l1.GetBody();
                const JPH::RVec3 bp1 = b1.GetCenterOfMassPosition();
                const JPH::Vec3 p1(static_cast<float>(bp1.GetX()), static_cast<float>(bp1.GetY()), static_cast<float>(bp1.GetZ()));
                const JPH::Quat q1 = b1.GetRotation();
                const JPH::Vec3 c1_p = jr.constraint->GetConstraintToBody1Matrix().GetTranslation();
                const JPH::Vec3 anchor_w = p1 + q1 * c1_p;
                const JPH::Vec3 r = target_world_pt - anchor_w;
                const std::array<JPH::Vec3, 3> basis = {JPH::Vec3::sAxisX(), JPH::Vec3::sAxisY(), JPH::Vec3::sAxisZ()};
                for (int k = 0; k < 3; ++k) {
                    const JPH::Vec3 v = basis[k].Cross(r);
                    const uint32_t col = jr.qvel_offset + static_cast<uint32_t>(k);
                    out_jac[0 * nv + col] = v.GetX();
                    out_jac[1 * nv + col] = v.GetY();
                    out_jac[2 * nv + col] = v.GetZ();
                    out_jac[(3 + k) * nv + col] = 1.0f;
                }
            }
        } else if (jr.is_actuated) {
            JPH::BodyLockRead l1(lock_iface, art.link_body_ids[jr.parent_link_idx]);
            if (l1.Succeeded()) {
                const JPH::Body& b1 = l1.GetBody();
                const JPH::RVec3 bp1 = b1.GetCenterOfMassPosition();
                const JPH::Vec3 p1(static_cast<float>(bp1.GetX()), static_cast<float>(bp1.GetY()), static_cast<float>(bp1.GetZ()));
                const JPH::Quat q1 = b1.GetRotation();
                const JPH::Vec3 c1_p = jr.constraint->GetConstraintToBody1Matrix().GetTranslation();
                const JPH::Vec3 anchor_w = p1 + q1 * c1_p;
                const JPH::Vec3 axis_w = (q1 * jr.axis_b1).Normalized();
                const uint32_t col = jr.qvel_offset;

                if (jr.type == JointType::Prismatic) {
                    out_jac[0 * nv + col] = axis_w.GetX();
                    out_jac[1 * nv + col] = axis_w.GetY();
                    out_jac[2 * nv + col] = axis_w.GetZ();
                } else {
                    const JPH::Vec3 r = target_world_pt - anchor_w;
                    const JPH::Vec3 v = axis_w.Cross(r);
                    out_jac[0 * nv + col] = v.GetX();
                    out_jac[1 * nv + col] = v.GetY();
                    out_jac[2 * nv + col] = v.GetZ();
                    out_jac[3 * nv + col] = axis_w.GetX();
                    out_jac[4 * nv + col] = axis_w.GetY();
                    out_jac[5 * nv + col] = axis_w.GetZ();
                }
            }
        }
        cur = jr.parent_link_idx;
    }
}

} // namespace

std::vector<float> compute_jacobian(const JPH::PhysicsSystem& sys,
                                    const ArticulationRuntime& art,
                                    uint32_t target_link_idx,
                                    const float local_point[3],
                                    const float* /*qpos_world*/) {
    if (target_link_idx >= art.link_body_ids.size()) {
        throw std::out_of_range("link_idx out of range");
    }
    const JPH::BodyLockInterfaceNoLock& lock_iface = sys.GetBodyLockInterfaceNoLock();
    JPH::Vec3 target_w = JPH::Vec3::sZero();
    {
        JPH::BodyLockRead l(lock_iface, art.link_body_ids[target_link_idx]);
        if (l.Succeeded()) {
            const JPH::Body& b = l.GetBody();
            const JPH::RVec3 bp = b.GetPosition();
            const JPH::Vec3 p(static_cast<float>(bp.GetX()), static_cast<float>(bp.GetY()), static_cast<float>(bp.GetZ()));
            const JPH::Vec3 lp = local_point ? JPH::Vec3(local_point[0], local_point[1], local_point[2]) : JPH::Vec3::sZero();
            target_w = p + b.GetRotation() * lp;
        }
    }
    std::vector<float> jac;
    compute_link_jacobian_world(sys, art, target_link_idx, target_w, jac);
    return jac;
}

std::vector<float> compute_mass_matrix(const JPH::PhysicsSystem& sys,
                                       const ArticulationRuntime& art,
                                       const float* /*qpos_world*/) {
    const uint32_t nv = art.nv;
    std::vector<float> M(static_cast<size_t>(nv) * nv, 0.0f);
    if (nv == 0) {
        return M;
    }

    const JPH::BodyLockInterfaceNoLock& lock_iface = sys.GetBodyLockInterfaceNoLock();
    std::vector<float> jac;

    for (uint32_t li = 0; li < static_cast<uint32_t>(art.link_body_ids.size()); ++li) {
        JPH::BodyLockRead l(lock_iface, art.link_body_ids[li]);
        if (!l.Succeeded()) {
            continue;
        }
        const JPH::Body& b = l.GetBody();
        if (!b.IsDynamic()) {
            continue;
        }
        const float inv_m = b.GetMotionProperties()->GetInverseMass();
        const float mass = (inv_m > 0.0f) ? (1.0f / inv_m) : 0.0f;
        if (mass <= 0.0f) {
            continue;
        }

        const JPH::RVec3 com = b.GetCenterOfMassPosition();
        const JPH::Vec3 com_f(static_cast<float>(com.GetX()), static_cast<float>(com.GetY()), static_cast<float>(com.GetZ()));
        compute_link_jacobian_world(sys, art, li, com_f, jac);

        // World-space inertia tensor I_w = R * diag(I_local) * R^T
        const JPH::Vec3 inv_i_diag = b.GetMotionProperties()->GetInverseInertiaDiagonal();
        const JPH::Vec3 i_diag(
            inv_i_diag.GetX() > 0.0f ? 1.0f / inv_i_diag.GetX() : 0.0f,
            inv_i_diag.GetY() > 0.0f ? 1.0f / inv_i_diag.GetY() : 0.0f,
            inv_i_diag.GetZ() > 0.0f ? 1.0f / inv_i_diag.GetZ() : 0.0f);
        const JPH::Quat q_i = b.GetRotation() * b.GetMotionProperties()->GetInertiaRotation();
        const JPH::Mat44 R = JPH::Mat44::sRotation(q_i);
        float Iw[3][3] = {};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                Iw[r][c] = R(r, 0) * i_diag.GetX() * R(c, 0) +
                           R(r, 1) * i_diag.GetY() * R(c, 1) +
                           R(r, 2) * i_diag.GetZ() * R(c, 2);
            }
        }

        for (uint32_t i = 0; i < nv; ++i) {
            for (uint32_t j = i; j < nv; ++j) {
                const float lin = jac[0 * nv + i] * jac[0 * nv + j] +
                                  jac[1 * nv + i] * jac[1 * nv + j] +
                                  jac[2 * nv + i] * jac[2 * nv + j];
                float ang = 0.0f;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        ang += jac[(3 + r) * nv + i] * Iw[r][c] * jac[(3 + c) * nv + j];
                    }
                }
                const float val = mass * lin + ang;
                M[i * nv + j] += val;
                if (i != j) {
                    M[j * nv + i] += val;
                }
            }
        }
    }
    return M;
}

std::vector<float> compute_inverse_dynamics(const JPH::PhysicsSystem& sys,
                                            const ArticulationRuntime& art,
                                            const float* qpos,
                                            const float* qvel,
                                            const float* qacc) {
    const uint32_t nv = art.nv;
    const uint32_t n_links = static_cast<uint32_t>(art.link_body_ids.size());
    std::vector<float> tau(nv, 0.0f);
    if (nv == 0 || n_links == 0) {
        return tau;
    }

    const JPH::BodyLockInterfaceNoLock& lock_iface = sys.GetBodyLockInterfaceNoLock();

    // Topological order of joints (parent -> child) via BFS from root link 0 (reject cycles)
    std::vector<std::vector<uint32_t>> child_joints(n_links);
    for (uint32_t ji = 0; ji < static_cast<uint32_t>(art.joints.size()); ++ji) {
        child_joints[art.joints[ji].parent_link_idx].push_back(ji);
    }
    std::vector<uint32_t> joint_order;
    joint_order.reserve(art.joints.size());
    std::vector<uint8_t> visited(n_links, 0);
    std::vector<uint32_t> queue = {0};
    visited[0] = 1;
    for (size_t qi = 0; qi < queue.size(); ++qi) {
        uint32_t u = queue[qi];
        for (uint32_t ji : child_joints[u]) {
            const uint32_t c = art.joints[ji].child_link_idx;
            if (visited[c]) {
                throw std::invalid_argument("Cyclic articulation graph not supported in RNEA");
            }
            visited[c] = 1;
            joint_order.push_back(ji);
            queue.push_back(c);
        }
    }

    // Per-link inertial properties and world COM pose
    std::vector<float> link_mass(n_links, 0.0f);
    std::vector<JPH::Vec3> link_i_diag(n_links, JPH::Vec3::sZero());
    std::vector<JPH::Quat> link_i_rot(n_links, JPH::Quat::sIdentity());
    std::vector<JPH::Vec3> p_com(n_links, JPH::Vec3::sZero());
    std::vector<JPH::Quat> q_com(n_links, JPH::Quat::sIdentity());
    JPH::Vec3 root_com_offset = JPH::Vec3::sZero();

    for (uint32_t li = 0; li < n_links; ++li) {
        JPH::BodyLockRead l(lock_iface, art.link_body_ids[li]);
        if (!l.Succeeded()) continue;
        const JPH::Body& b = l.GetBody();
        const JPH::RVec3 cp = b.GetCenterOfMassPosition();
        p_com[li] = JPH::Vec3(static_cast<float>(cp.GetX()), static_cast<float>(cp.GetY()), static_cast<float>(cp.GetZ()));
        q_com[li] = b.GetRotation();
        if (li == 0 && b.GetShape() != nullptr) {
            root_com_offset = b.GetShape()->GetCenterOfMass();
        }
        if (b.IsDynamic()) {
            const float inv_m = b.GetMotionProperties()->GetInverseMass();
            link_mass[li] = (inv_m > 0.0f) ? (1.0f / inv_m) : 0.0f;
            const JPH::Vec3 inv_i = b.GetMotionProperties()->GetInverseInertiaDiagonal();
            link_i_diag[li] = JPH::Vec3(
                inv_i.GetX() > 0.0f ? 1.0f / inv_i.GetX() : 0.0f,
                inv_i.GetY() > 0.0f ? 1.0f / inv_i.GetY() : 0.0f,
                inv_i.GetZ() > 0.0f ? 1.0f / inv_i.GetZ() : 0.0f);
            link_i_rot[li] = b.GetMotionProperties()->GetInertiaRotation();
        }
    }

    // Forward kinematics from qpos (if provided) + RNEA forward recursion
    std::vector<JPH::Vec3> w(n_links, JPH::Vec3::sZero());
    std::vector<JPH::Vec3> alpha(n_links, JPH::Vec3::sZero());
    std::vector<JPH::Vec3> a(n_links, -sys.GetGravity());
    if (!art.fixed_base) {
        if (qpos != nullptr) {
            const JPH::Vec3 p0(qpos[0], qpos[1], qpos[2]);
            const JPH::Quat q0 = safe_normalize_quat(JPH::Quat(qpos[3], qpos[4], qpos[5], qpos[6]));
            q_com[0] = q0;
            p_com[0] = p0 + q0 * root_com_offset;
        }
        if (qvel != nullptr) {
            w[0] = JPH::Vec3(qvel[3], qvel[4], qvel[5]);
        }
        if (qacc != nullptr) {
            a[0] = JPH::Vec3(qacc[0], qacc[1], qacc[2]) - sys.GetGravity();
            alpha[0] = JPH::Vec3(qacc[3], qacc[4], qacc[5]);
        }
    }
    std::vector<JPH::Vec3> j_axis_w(art.joints.size(), JPH::Vec3::sAxisZ());
    std::vector<JPH::Vec3> j_r_pj(art.joints.size(), JPH::Vec3::sZero());
    std::vector<JPH::Vec3> j_r_jc(art.joints.size(), JPH::Vec3::sZero());

    for (uint32_t ji : joint_order) {
        const auto& jr = art.joints[ji];
        const uint32_t p = jr.parent_link_idx;
        const uint32_t c = jr.child_link_idx;

        const JPH::Mat44 c2b1 = jr.constraint->GetConstraintToBody1Matrix();
        const JPH::Mat44 c2b2 = jr.constraint->GetConstraintToBody2Matrix();
        const JPH::Vec3 t1 = c2b1.GetTranslation();
        const JPH::Quat q1_c = c2b1.GetQuaternion();
        const JPH::Vec3 t2 = c2b2.GetTranslation();
        const JPH::Quat q2_c = c2b2.GetQuaternion();

        JPH::Vec3 jt_p = JPH::Vec3::sZero();
        JPH::Quat jt_q = JPH::Quat::sIdentity();
        if (qpos != nullptr) {
            if (jr.type == JointType::Prismatic) {
                jt_p = JPH::Vec3(qpos[jr.qpos_offset], 0.0f, 0.0f);
            } else if (jr.type == JointType::Revolute || jr.type == JointType::Continuous) {
                jt_q = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), qpos[jr.qpos_offset] - jr.zero_offset);
            } else if (jr.type == JointType::Spherical) {
                jt_q = safe_normalize_quat(JPH::Quat(qpos[jr.qpos_offset], qpos[jr.qpos_offset + 1], qpos[jr.qpos_offset + 2], qpos[jr.qpos_offset + 3]));
            }
            const JPH::Quat q_j_w = q_com[p] * q1_c * jt_q;
            q_com[c] = (q_j_w * q2_c.Conjugated()).Normalized();
            const JPH::Vec3 p_j_w = p_com[p] + q_com[p] * t1 + (q_com[p] * q1_c) * jt_p;
            p_com[c] = p_j_w - q_com[c] * t2;
        }

        const JPH::Vec3 p_j_w = p_com[p] + q_com[p] * t1;
        const JPH::Vec3 ax = (q_com[p] * q1_c).RotateAxisX();
        const JPH::Vec3 r_pj = p_j_w - p_com[p];
        const JPH::Vec3 r_jc = p_com[c] - p_j_w;
        j_axis_w[ji] = ax;
        j_r_pj[ji] = r_pj;
        j_r_jc[ji] = r_jc;

        const JPH::Vec3 a_j = a[p] + alpha[p].Cross(r_pj) + w[p].Cross(w[p].Cross(r_pj));

        if (jr.type == JointType::Spherical) {
            const JPH::Vec3 w_rel = (qvel != nullptr)
                ? JPH::Vec3(qvel[jr.qvel_offset], qvel[jr.qvel_offset + 1], qvel[jr.qvel_offset + 2])
                : JPH::Vec3::sZero();
            const JPH::Vec3 al_rel = (qacc != nullptr)
                ? JPH::Vec3(qacc[jr.qvel_offset], qacc[jr.qvel_offset + 1], qacc[jr.qvel_offset + 2])
                : JPH::Vec3::sZero();
            // w_rel and al_rel are stored in world frame in read_state: d/dt(w_p + w_rel) = alpha_p + al_rel.
            w[c] = w[p] + w_rel;
            alpha[c] = alpha[p] + al_rel;
            a[c] = a_j + alpha[c].Cross(r_jc) + w[c].Cross(w[c].Cross(r_jc));
        } else {
            const float dq = (jr.is_actuated && qvel != nullptr) ? qvel[jr.qvel_offset] : 0.0f;
            const float ddq = (jr.is_actuated && qacc != nullptr) ? qacc[jr.qvel_offset] : 0.0f;
            if (jr.type == JointType::Prismatic) {
                w[c] = w[p];
                alpha[c] = alpha[p];
                a[c] = a_j + ax * ddq + 2.0f * w[p].Cross(ax * dq) + alpha[c].Cross(r_jc) + w[c].Cross(w[c].Cross(r_jc));
            } else {
                w[c] = w[p] + ax * dq;
                alpha[c] = alpha[p] + ax * ddq + w[p].Cross(ax * dq);
                a[c] = a_j + alpha[c].Cross(r_jc) + w[c].Cross(w[c].Cross(r_jc));
            }
        }
    }

    // RNEA backward wrench recursion
    std::vector<JPH::Vec3> f_net(n_links, JPH::Vec3::sZero());
    std::vector<JPH::Vec3> tau_net(n_links, JPH::Vec3::sZero());
    for (uint32_t li = 0; li < n_links; ++li) {
        if (link_mass[li] <= 0.0f) continue;
        f_net[li] = link_mass[li] * a[li];
        const JPH::Quat qi = q_com[li] * link_i_rot[li];
        const JPH::Quat qi_inv = qi.Conjugated();
        const JPH::Vec3 w_loc = qi_inv * w[li];
        const JPH::Vec3 al_loc = qi_inv * alpha[li];
        const JPH::Vec3 Iw_loc = link_i_diag[li] * w_loc;
        const JPH::Vec3 Ial_loc = link_i_diag[li] * al_loc;
        tau_net[li] = qi * (Ial_loc + w_loc.Cross(Iw_loc));
    }

    for (auto it = joint_order.rbegin(); it != joint_order.rend(); ++it) {
        const uint32_t ji = *it;
        const auto& jr = art.joints[ji];
        const uint32_t p = jr.parent_link_idx;
        const uint32_t c = jr.child_link_idx;
        const JPH::Vec3 f_j = f_net[c];
        const JPH::Vec3 tau_j = tau_net[c] + j_r_jc[ji].Cross(f_j);

        if (jr.type == JointType::Spherical) {
            tau[jr.qvel_offset + 0] = tau_j.GetX();
            tau[jr.qvel_offset + 1] = tau_j.GetY();
            tau[jr.qvel_offset + 2] = tau_j.GetZ();
        } else if (jr.is_actuated) {
            tau[jr.qvel_offset] = (jr.type == JointType::Prismatic)
                ? f_j.Dot(j_axis_w[ji])
                : tau_j.Dot(j_axis_w[ji]);
        }
        f_net[p] += f_j;
        tau_net[p] += tau_j + j_r_pj[ji].Cross(f_j);
    }

    if (!art.fixed_base && nv >= 6) {
        tau[0] = f_net[0].GetX();
        tau[1] = f_net[0].GetY();
        tau[2] = f_net[0].GetZ();
        tau[3] = tau_net[0].GetX();
        tau[4] = tau_net[0].GetY();
        tau[5] = tau_net[0].GetZ();
    }

    return tau;
}

} // namespace joltsim
