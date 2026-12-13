#include "joltsim/articulation.hpp"

#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include <algorithm>
#include <cmath>

namespace joltsim {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;

float wrap_pi(float angle) {
    float a = std::fmod(angle + kPi, kTwoPi);
    if (a < 0.0f) {
        a += kTwoPi;
    }
    return a - kPi;
}

float extract_twist_x(JPH::QuatArg q) {
    JPH::Quat q_twist = q.GetTwist(JPH::Vec3::sAxisX());
    if (q_twist.GetW() < 0.0f) {
        q_twist = -q_twist;
    }
    return 2.0f * std::atan2(q_twist.GetX(), q_twist.GetW());
}

} // namespace

void ArticulationRuntime::apply_controls(JPH::PhysicsSystem& sys, const float* ctrl_ptr) const {
    if (ctrl_ptr == nullptr) {
        return;
    }
    JPH::BodyInterface& bi = sys.GetBodyInterfaceNoLock();
    const JPH::BodyLockInterfaceNoLock& lock_iface = sys.GetBodyLockInterfaceNoLock();

    for (const auto& j : joints) {
        if (!j.is_actuated || j.motor.mode == MotorMode::Off) {
            continue;
        }
        const float target = (j.mimic_joint_idx >= 0)
            ? (j.mimic_multiplier * ctrl_ptr[j.mimic_ctrl_offset] + j.mimic_offset)
            : ctrl_ptr[j.ctrl_offset];
        if (!std::isfinite(target)) {
            continue;
        }

        if (j.motor.mode == MotorMode::Torque) {
            const float max_eff = std::max(0.0f, j.motor.max_effort);
            const float effort = std::clamp(target, -max_eff, max_eff);
            const JPH::BodyID b1_id = link_body_ids[j.parent_link_idx];
            const JPH::BodyID b2_id = link_body_ids[j.child_link_idx];
            JPH::Vec3 axis_w = JPH::Vec3::sAxisZ();
            bool b1_dyn = false;
            bool b2_dyn = false;
            {
                JPH::BodyLockRead lock1(lock_iface, b1_id);
                if (lock1.Succeeded()) {
                    axis_w = lock1.GetBody().GetRotation() * j.axis_b1;
                    b1_dyn = lock1.GetBody().IsDynamic();
                }
            }
            {
                JPH::BodyLockRead lock2(lock_iface, b2_id);
                if (lock2.Succeeded()) {
                    b2_dyn = lock2.GetBody().IsDynamic();
                }
            }
            if (j.type == JointType::Prismatic) {
                const JPH::Vec3 f = axis_w * effort;
                if (b2_dyn) bi.AddForce(b2_id, f);
                if (b1_dyn) bi.AddForce(b1_id, -f);
            } else {
                const JPH::Vec3 tau = axis_w * effort;
                if (b2_dyn) bi.AddTorque(b2_id, tau);
                if (b1_dyn) bi.AddTorque(b1_id, -tau);
            }
            continue;
        }

        if (j.type == JointType::Prismatic) {
            if (j.motor.mode == MotorMode::Position) {
                float clamped = std::clamp(target, j.lower_limit, j.upper_limit);
                j.constraint->SetTargetPositionCS(JPH::Vec3(clamped, 0.0f, 0.0f));
            } else if (j.motor.mode == MotorMode::Velocity) {
                j.constraint->SetTargetVelocityCS(JPH::Vec3(target, 0.0f, 0.0f));
            }
        } else {
            // Revolute or Continuous around RotationX
            if (j.motor.mode == MotorMode::Position) {
                float desired = target;
                if (j.type == JointType::Revolute) {
                    desired = std::clamp(desired, j.lower_limit, j.upper_limit);
                }

                // Compute current joint angle to clamp target delta < 0.95 * pi (shortest-arc safety)
                const float raw_cs = extract_twist_x(j.constraint->GetRotationInConstraintSpace());
                float q_cur = (j.type == JointType::Continuous) ? j.unwrapped_angle : (raw_cs + j.zero_offset);

                float delta = desired - q_cur;
                constexpr float kMaxStepDelta = 0.95f * kPi;
                if (delta > kMaxStepDelta) {
                    desired = q_cur + kMaxStepDelta;
                } else if (delta < -kMaxStepDelta) {
                    desired = q_cur - kMaxStepDelta;
                }

                const float target_cs = desired - j.zero_offset;
                j.constraint->SetTargetOrientationCS(JPH::Quat::sRotation(JPH::Vec3::sAxisX(), target_cs));
            } else if (j.motor.mode == MotorMode::Velocity) {
                j.constraint->SetTargetAngularVelocityCS(JPH::Vec3(target, 0.0f, 0.0f));
            }
        }

        // Ensure connected dynamic bodies are awake when motor is active
        const JPH::BodyID b1_id = link_body_ids[j.parent_link_idx];
        const JPH::BodyID b2_id = link_body_ids[j.child_link_idx];
        {
            JPH::BodyLockRead lock1(lock_iface, b1_id);
            if (lock1.Succeeded() && lock1.GetBody().IsDynamic() && !lock1.GetBody().IsActive()) {
                bi.ActivateBody(b1_id);
            }
        }
        {
            JPH::BodyLockRead lock2(lock_iface, b2_id);
            if (lock2.Succeeded() && lock2.GetBody().IsDynamic() && !lock2.GetBody().IsActive()) {
                bi.ActivateBody(b2_id);
            }
        }
    }
}

void ArticulationRuntime::read_state(const JPH::PhysicsSystem& sys,
                                     float substep_dt,
                                     float* qpos_ptr,
                                     float* qvel_ptr,
                                     float* qfrc_ptr,
                                     float* joint_err_ptr) {
    const JPH::BodyLockInterfaceNoLock& lock_iface = sys.GetBodyLockInterfaceNoLock();
    const float inv_dt = (substep_dt > 0.0f) ? (1.0f / substep_dt) : 0.0f;

    // Floating-base root pose and velocity
    if (!fixed_base && !link_body_ids.empty()) {
        JPH::BodyLockRead lock(lock_iface, link_body_ids[0]);
        if (lock.Succeeded()) {
            const JPH::Body& root = lock.GetBody();
            const JPH::RVec3 pos = root.GetPosition();
            const JPH::Quat rot = root.GetRotation();
            const JPH::Vec3 lv = root.GetLinearVelocity();
            const JPH::Vec3 av = root.GetAngularVelocity();

            qpos_ptr[0] = static_cast<float>(pos.GetX());
            qpos_ptr[1] = static_cast<float>(pos.GetY());
            qpos_ptr[2] = static_cast<float>(pos.GetZ());
            qpos_ptr[3] = rot.GetX();
            qpos_ptr[4] = rot.GetY();
            qpos_ptr[5] = rot.GetZ();
            qpos_ptr[6] = rot.GetW();

            qvel_ptr[0] = lv.GetX();
            qvel_ptr[1] = lv.GetY();
            qvel_ptr[2] = lv.GetZ();
            qvel_ptr[3] = av.GetX();
            qvel_ptr[4] = av.GetY();
            qvel_ptr[5] = av.GetZ();
        }
    }

    // Per-joint readout
    for (uint32_t ji = 0; ji < static_cast<uint32_t>(joints.size()); ++ji) {
        auto& j = joints[ji];
        JPH::BodyLockRead lock1(lock_iface, link_body_ids[j.parent_link_idx]);
        JPH::BodyLockRead lock2(lock_iface, link_body_ids[j.child_link_idx]);
        if (!lock1.Succeeded() || !lock2.Succeeded()) {
            continue;
        }
        const JPH::Body& b1 = lock1.GetBody();
        const JPH::Body& b2 = lock2.GetBody();

        const JPH::Mat44 c2b1 = j.constraint->GetConstraintToBody1Matrix();
        const JPH::Mat44 c2b2 = j.constraint->GetConstraintToBody2Matrix();
        const JPH::RVec3 p1_w = b1.GetCenterOfMassTransform() * c2b1.GetTranslation();
        const JPH::RVec3 p2_w = b2.GetCenterOfMassTransform() * c2b2.GetTranslation();
        const JPH::Vec3 anchor_delta(p2_w - p1_w);

        if (joint_err_ptr != nullptr) {
            if (j.type == JointType::Prismatic) {
                // For prismatic, separation is perpendicular to the sliding axis (axis X)
                const JPH::Vec3 axis_x_w = (b1.GetRotation() * c2b1.GetQuaternion()).RotateAxisX();
                const JPH::Vec3 perp = anchor_delta - axis_x_w * anchor_delta.Dot(axis_x_w);
                joint_err_ptr[ji] = perp.Length();
            } else {
                joint_err_ptr[ji] = anchor_delta.Length();
            }
        }

        if (j.type == JointType::Spherical) {
            JPH::Quat q_cs = j.constraint->GetRotationInConstraintSpace();
            if (q_cs.GetW() < 0.0f) {
                q_cs = -q_cs;
            }
            qpos_ptr[j.qpos_offset + 0] = q_cs.GetX();
            qpos_ptr[j.qpos_offset + 1] = q_cs.GetY();
            qpos_ptr[j.qpos_offset + 2] = q_cs.GetZ();
            qpos_ptr[j.qpos_offset + 3] = q_cs.GetW();
            const JPH::Vec3 w_rel = b2.GetAngularVelocity() - b1.GetAngularVelocity();
            qvel_ptr[j.qvel_offset + 0] = w_rel.GetX();
            qvel_ptr[j.qvel_offset + 1] = w_rel.GetY();
            qvel_ptr[j.qvel_offset + 2] = w_rel.GetZ();
            continue;
        }

        if (!j.is_actuated) {
            continue;
        }

        if (j.type == JointType::Prismatic) {
            const JPH::Vec3 axis_x_w = (b1.GetRotation() * c2b1.GetQuaternion()).RotateAxisX();
            const float q = anchor_delta.Dot(axis_x_w);
            const JPH::Vec3 v1 = b1.GetPointVelocity(p1_w);
            const JPH::Vec3 v2 = b2.GetPointVelocity(p2_w);
            const float dq = (v2 - v1).Dot(axis_x_w);
            const float force = j.constraint->GetTotalLambdaMotorTranslation().GetX() * inv_dt;

            qpos_ptr[j.qpos_offset] = q;
            qvel_ptr[j.qvel_offset] = dq;
            if (qfrc_ptr != nullptr) {
                qfrc_ptr[j.ctrl_offset] = force;
            }
        } else {
            const float raw_cs = extract_twist_x(j.constraint->GetRotationInConstraintSpace());
            float q = raw_cs + j.zero_offset;
            if (j.type == JointType::Continuous) {
                const float delta = wrap_pi(raw_cs - j.last_raw_angle);
                j.unwrapped_angle += delta;
                j.last_raw_angle = raw_cs;
                q = j.unwrapped_angle;
            }

            const JPH::Vec3 axis_x_w = (b2.GetRotation() * c2b2.GetQuaternion()).RotateAxisX();
            const JPH::Vec3 w_rel = b2.GetAngularVelocity() - b1.GetAngularVelocity();
            const float dq = w_rel.Dot(axis_x_w);
            const float torque = j.constraint->GetTotalLambdaMotorRotation().GetX() * inv_dt;

            qpos_ptr[j.qpos_offset] = q;
            qvel_ptr[j.qvel_offset] = dq;
            if (qfrc_ptr != nullptr) {
                qfrc_ptr[j.ctrl_offset] = torque;
            }
        }
    }
}

void ArticulationRuntime::reset(JPH::PhysicsSystem& sys) {
    JPH::BodyInterface& bi = sys.GetBodyInterfaceNoLock();
    for (size_t i = 0; i < link_body_ids.size(); ++i) {
        const JPH::BodyID bid = link_body_ids[i];
        bi.SetPositionAndRotation(bid, initial_link_pos[i], initial_link_quat[i], JPH::EActivation::Activate);
        if (bi.GetMotionType(bid) != JPH::EMotionType::Static) {
            bi.SetLinearAndAngularVelocity(bid, JPH::Vec3::sZero(), JPH::Vec3::sZero());
        }
    }
    for (auto& j : joints) {
        j.constraint->ResetWarmStart();
        j.last_raw_angle = -j.zero_offset;
        j.unwrapped_angle = 0.0f;
        if (j.type == JointType::Prismatic) {
            j.constraint->SetTargetPositionCS(JPH::Vec3::sZero());
            j.constraint->SetTargetVelocityCS(JPH::Vec3::sZero());
        } else {
            j.constraint->SetTargetOrientationCS(JPH::Quat::sRotation(JPH::Vec3::sAxisX(), -j.zero_offset));
            j.constraint->SetTargetAngularVelocityCS(JPH::Vec3::sZero());
        }
    }
}

} // namespace joltsim
