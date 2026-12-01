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

    // Trace chain from root to target_link_idx
    std::vector<uint32_t> chain_joints;
    uint32_t cur = target_link_idx;
    while (parent_joint[cur] >= 0) {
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
        goal_q = JPH::Quat(target_quat_xyzw[0], target_quat_xyzw[1], target_quat_xyzw[2], target_quat_xyzw[3]).Normalized();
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

} // namespace joltsim
