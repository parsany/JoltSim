#include "joltsim/world.hpp"
#include "joltsim/ik.hpp"

#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Body/MassProperties.h>
#include <Jolt/Physics/Collision/CollisionGroup.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/EmptyShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/SoftBody/SoftBodyCreationSettings.h>
#include <Jolt/Physics/SoftBody/SoftBodyMotionProperties.h>
#include <Jolt/Physics/SoftBody/SoftBodySharedSettings.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>

namespace joltsim {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;

JPH::Quat to_jph_quat(const float q[4]) {
    JPH::Quat jq(q[0], q[1], q[2], q[3]);
    float len_sq = jq.LengthSq();
    if (len_sq < 1e-12f) {
        return JPH::Quat::sIdentity();
    }
    return jq.Normalized();
}

JPH::Vec3 to_jph_vec3(const float v[3]) {
    return JPH::Vec3(v[0], v[1], v[2]);
}

void build_orthonormal_basis(const JPH::Vec3& axis_x, JPH::Vec3& out_x, JPH::Vec3& out_y) {
    out_x = axis_x.NormalizedOr(JPH::Vec3::sAxisX());
    JPH::Vec3 ref = (std::abs(out_x.GetX()) < 0.9f) ? JPH::Vec3::sAxisX() : JPH::Vec3::sAxisY();
    JPH::Vec3 z = out_x.Cross(ref).Normalized();
    out_y = z.Cross(out_x).Normalized();
}

JPH::RefConst<JPH::Shape> build_single_shape(const ShapeDesc& s, JPH::Quat& out_extra_rot, std::string& out_error) {
    out_extra_rot = JPH::Quat::sIdentity();
    JPH::Ref<JPH::ShapeSettings> settings;

    switch (s.type) {
        case ShapeType::Box: {
            const float min_half = std::min({s.half_extents[0], s.half_extents[1], s.half_extents[2]});
            const float cr = std::min(s.convex_radius, std::max(0.0f, 0.25f * min_half));
            settings = new JPH::BoxShapeSettings(
                JPH::Vec3(std::max(1e-4f, s.half_extents[0]),
                          std::max(1e-4f, s.half_extents[1]),
                          std::max(1e-4f, s.half_extents[2])),
                cr);
            break;
        }
        case ShapeType::Sphere: {
            settings = new JPH::SphereShapeSettings(std::max(1e-4f, s.radius));
            break;
        }
        case ShapeType::Capsule: {
            // URDF capsules are Z-aligned; Jolt capsules are Y-aligned -> rotate +90 deg around X.
            out_extra_rot = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 0.5f * kPi);
            settings = new JPH::CapsuleShapeSettings(std::max(1e-4f, s.half_height), std::max(1e-4f, s.radius));
            break;
        }
        case ShapeType::Cylinder: {
            // URDF cylinders are Z-aligned; Jolt cylinders are Y-aligned -> rotate +90 deg around X.
            out_extra_rot = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 0.5f * kPi);
            const float min_dim = std::min(s.half_height, s.radius);
            const float cr = std::min(s.convex_radius, std::max(0.0f, 0.25f * min_dim));
            settings = new JPH::CylinderShapeSettings(
                std::max(1e-4f, s.half_height), std::max(1e-4f, s.radius), cr);
            break;
        }
        case ShapeType::ConvexHull: {
            if (s.vertices.size() < 12 || (s.vertices.size() % 3) != 0) {
                out_error = "ConvexHull requires at least 4 xyz vertices";
                return nullptr;
            }
            JPH::Array<JPH::Vec3> pts;
            pts.reserve(s.vertices.size() / 3);
            JPH::Vec3 bmin(FLT_MAX, FLT_MAX, FLT_MAX);
            JPH::Vec3 bmax(-FLT_MAX, -FLT_MAX, -FLT_MAX);
            for (size_t i = 0; i < s.vertices.size(); i += 3) {
                JPH::Vec3 p(s.vertices[i], s.vertices[i + 1], s.vertices[i + 2]);
                bmin = JPH::Vec3::sMin(bmin, p);
                bmax = JPH::Vec3::sMax(bmax, p);
                pts.push_back(p);
            }
            const JPH::Vec3 extent = bmax - bmin;
            const float min_half = 0.5f * std::min({extent.GetX(), extent.GetY(), extent.GetZ()});
            const float cr = std::min(s.convex_radius, std::max(1e-4f, 0.2f * min_half));
            auto* hull_settings = new JPH::ConvexHullShapeSettings(pts, cr);
            hull_settings->mMaxErrorConvexRadius = std::min(0.05f, cr);
            hull_settings->mHullTolerance = 1.0e-3f;
            settings = hull_settings;
            break;
        }
        case ShapeType::Mesh: {
            if (s.vertices.empty() || s.indices.empty() || (s.vertices.size() % 3) != 0 || (s.indices.size() % 3) != 0) {
                out_error = "Mesh requires non-empty xyz vertices and triangle indices";
                return nullptr;
            }
            JPH::VertexList verts;
            verts.reserve(s.vertices.size() / 3);
            for (size_t i = 0; i < s.vertices.size(); i += 3) {
                verts.emplace_back(s.vertices[i], s.vertices[i + 1], s.vertices[i + 2]);
            }
            JPH::IndexedTriangleList tris;
            tris.reserve(s.indices.size() / 3);
            for (size_t i = 0; i < s.indices.size(); i += 3) {
                tris.emplace_back(s.indices[i], s.indices[i + 1], s.indices[i + 2]);
            }
            settings = new JPH::MeshShapeSettings(std::move(verts), std::move(tris));
            break;
        }
    }

    JPH::Shape::ShapeResult res = settings->Create();
    if (!res.IsValid()) {
        out_error = res.GetError().c_str();
        return nullptr;
    }
    return res.Get();
}

} // namespace

JPH::RefConst<JPH::Shape> build_body_shape(const BodyDesc& desc, std::string& out_error) {
    JPH::RefConst<JPH::Shape> base_shape;

    if (desc.collision_shapes.empty()) {
        base_shape = new JPH::EmptyShape(JPH::Vec3::sZero());
    } else if (desc.collision_shapes.size() == 1) {
        const auto& s = desc.collision_shapes[0];
        JPH::Quat extra_rot;
        JPH::RefConst<JPH::Shape> leaf = build_single_shape(s, extra_rot, out_error);
        if (leaf == nullptr) {
            return nullptr;
        }
        const JPH::Vec3 lp = to_jph_vec3(s.local_pos);
        const JPH::Quat lq = to_jph_quat(s.local_quat) * extra_rot;
        if (!lp.IsNearZero() || !lq.IsClose(JPH::Quat::sIdentity())) {
            JPH::RotatedTranslatedShapeSettings rt(lp, lq, leaf.GetPtr());
            JPH::Shape::ShapeResult res = rt.Create();
            if (!res.IsValid()) {
                out_error = res.GetError().c_str();
                return nullptr;
            }
            base_shape = res.Get();
        } else {
            base_shape = leaf;
        }
    } else {
        JPH::StaticCompoundShapeSettings compound;
        for (const auto& s : desc.collision_shapes) {
            JPH::Quat extra_rot;
            JPH::RefConst<JPH::Shape> leaf = build_single_shape(s, extra_rot, out_error);
            if (leaf == nullptr) {
                return nullptr;
            }
            const JPH::Vec3 lp = to_jph_vec3(s.local_pos);
            const JPH::Quat lq = to_jph_quat(s.local_quat) * extra_rot;
            compound.AddShape(lp, lq, leaf.GetPtr());
        }
        JPH::Shape::ShapeResult res = compound.Create();
        if (!res.IsValid()) {
            out_error = res.GetError().c_str();
            return nullptr;
        }
        base_shape = res.Get();
    }

    if (desc.has_explicit_inertia) {
        const JPH::Vec3 urdf_com = to_jph_vec3(desc.com_offset);
        const JPH::Vec3 delta_com = urdf_com - base_shape->GetCenterOfMass();
        if (delta_com.LengthSq() > 1e-12f) {
            JPH::OffsetCenterOfMassShapeSettings ocom(delta_com, base_shape.GetPtr());
            JPH::Shape::ShapeResult res = ocom.Create();
            if (!res.IsValid()) {
                out_error = res.GetError().c_str();
                return nullptr;
            }
            base_shape = res.Get();
        }
    }

    return base_shape;
}

World::World(const SolverConfig& cfg, uint32_t num_threads) : config_(cfg) {
    ensure_jolt_initialized();

    temp_allocator_ = std::make_unique<JPH::TempAllocatorImplWithMallocFallback>(16 * 1024 * 1024);
    if (num_threads <= 1) {
        job_system_ = std::make_unique<JPH::JobSystemSingleThreaded>(JPH::cMaxPhysicsJobs);
    } else {
        job_system_ = std::make_unique<JPH::JobSystemThreadPool>(
            JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, static_cast<int>(num_threads) - 1);
    }

    physics_system_ = std::make_unique<JPH::PhysicsSystem>();
    physics_system_->Init(
        cfg.max_bodies,
        0, // auto body mutexes
        cfg.max_body_pairs,
        cfg.max_contact_constraints,
        bp_layer_interface_,
        obj_vs_bp_filter_,
        obj_layer_filter_);

    apply_solver_settings();
    physics_system_->SetGravity(JPH::Vec3(0.0f, 0.0f, -9.81f)); // Robotics Z-up default

    if (!contacts_.allocate(cfg.max_contacts)) {
        throw std::bad_alloc();
    }
    step_listener_ = std::make_unique<WorldStepListener>(&contact_count_);
    contact_listener_ = std::make_unique<WorldContactListener>(0, &contacts_, &contact_count_, cfg.max_contacts);
    physics_system_->AddStepListener(step_listener_.get());
    physics_system_->SetContactListener(contact_listener_.get());
}

World::~World() {
    if (physics_system_) {
        if (contact_listener_) {
            physics_system_->SetContactListener(nullptr);
        }
        if (step_listener_) {
            physics_system_->RemoveStepListener(step_listener_.get());
        }
    }
}

void World::apply_solver_settings() {
    JPH::PhysicsSettings ps = physics_system_->GetPhysicsSettings();
    ps.mNumVelocitySteps = config_.num_velocity_steps;
    ps.mNumPositionSteps = config_.num_position_steps;
    ps.mBaumgarte = config_.baumgarte;
    ps.mPenetrationSlop = config_.penetration_slop;
    ps.mSpeculativeContactDistance = config_.speculative_contact_distance;
    ps.mMaxPenetrationDistance = config_.max_penetration_distance;
    ps.mAllowSleeping = config_.allow_sleeping;
    ps.mConstraintWarmStart = config_.constraint_warm_start;
    physics_system_->SetPhysicsSettings(ps);
}

void World::set_gravity(float x, float y, float z) {
    physics_system_->SetGravity(JPH::Vec3(x, y, z));
}

void World::set_solver_config(const SolverConfig& cfg) {
    config_ = cfg;
    apply_solver_settings();
}

void World::optimize_broadphase() {
    physics_system_->OptimizeBroadPhase();
    broadphase_dirty_ = false;
}

uint32_t World::add_ground_plane(float z, float friction, float restitution) {
    BodyDesc ground;
    ground.name = "ground";
    ground.is_static = true;
    ground.pos[0] = 0.0f;
    ground.pos[1] = 0.0f;
    ground.pos[2] = z - 0.5f;
    ground.friction = friction;
    ground.restitution = restitution;

    ShapeDesc box;
    box.type = ShapeType::Box;
    box.half_extents[0] = 500.0f;
    box.half_extents[1] = 500.0f;
    box.half_extents[2] = 0.5f;
    box.convex_radius = 0.01f;
    ground.collision_shapes.push_back(std::move(box));

    return add_body(ground);
}

uint32_t World::add_body(const BodyDesc& desc) {
    std::string err;
    JPH::RefConst<JPH::Shape> shape = build_body_shape(desc, err);
    if (shape == nullptr) {
        throw std::runtime_error("Failed to build body shape '" + desc.name + "': " + err);
    }

    const JPH::EMotionType motion = desc.is_static ? JPH::EMotionType::Static : JPH::EMotionType::Dynamic;
    const JPH::ObjectLayer layer = desc.is_static ? Layers::NON_MOVING : Layers::MOVING;

    JPH::BodyCreationSettings bcs(
        shape.GetPtr(),
        JPH::RVec3(desc.pos[0], desc.pos[1], desc.pos[2]),
        to_jph_quat(desc.quat),
        motion,
        layer);

    bcs.mFriction = desc.friction;
    bcs.mRestitution = desc.restitution;
    bcs.mLinearDamping = desc.linear_damping;
    bcs.mAngularDamping = desc.angular_damping;
    bcs.mAllowSleeping = config_.allow_sleeping;
    bcs.mUserData = static_cast<uint64_t>(body_ids_.size());

    if (!desc.is_static) {
        if (desc.has_explicit_inertia) {
            bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::MassAndInertiaProvided;
            JPH::MassProperties mp;
            mp.mMass = std::max(1e-5f, desc.mass);
            const float* m = desc.inertia_3x3;
            const float s = std::max(1.0f, desc.inertia_scale);
            const float floor_diag = std::max(0.0f, desc.min_inertia_diag);
            mp.mInertia = JPH::Mat44(
                JPH::Vec4(std::max(floor_diag, m[0] * s), m[3] * s, m[6] * s, 0.0f),
                JPH::Vec4(m[1] * s, std::max(floor_diag, m[4] * s), m[7] * s, 0.0f),
                JPH::Vec4(m[2] * s, m[5] * s, std::max(floor_diag, m[8] * s), 0.0f),
                JPH::Vec4(0.0f, 0.0f, 0.0f, 1.0f));
            bcs.mMassPropertiesOverride = mp;
        } else if (desc.mass > 0.0f) {
            bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
            bcs.mMassPropertiesOverride.mMass = desc.mass;
            bcs.mInertiaMultiplier = std::max(1.0f, desc.inertia_scale);
        }
    }

    JPH::BodyInterface& bi = physics_system_->GetBodyInterface();
    JPH::Body* body = bi.CreateBody(bcs);
    if (body == nullptr) {
        throw std::runtime_error("Jolt CreateBody failed (max_bodies exceeded?) for '" + desc.name + "'");
    }

    const JPH::BodyID bid = body->GetID();
    bi.AddBody(bid, desc.is_static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);

    const uint32_t idx = static_cast<uint32_t>(body_ids_.size());
    body_ids_.push_back(bid);
    initial_bodies_.push_back(BodyInitialState{
        JPH::RVec3(desc.pos[0], desc.pos[1], desc.pos[2]),
        to_jph_quat(desc.quat),
        desc.is_static,
    });
    scene_bodies_.push_back(SceneBodyMeta{
        idx,
        desc.name.empty() ? ("body_" + std::to_string(idx)) : desc.name,
        desc.is_static ? 0.0f : desc.mass,
        desc.is_static,
        -1,
        -1,
        desc.collision_shapes,
    });
    broadphase_dirty_ = true;
    has_initial_snapshot_ = false;

    reallocate_buffers();
    sync_buffers(last_substep_dt_);
    return idx;
}

uint32_t World::add_articulation(const ArticulationDesc& desc) {
    if (desc.links.empty()) {
        throw std::runtime_error("ArticulationDesc must have at least one link");
    }

    ArticulationRuntime art;
    art.fixed_base = desc.fixed_base;
    art.body_idx_base = static_cast<uint32_t>(body_ids_.size());

    const uint32_t n_links = static_cast<uint32_t>(desc.links.size());
    art.group_filter = new JPH::GroupFilterTable(n_links);
    if (desc.disable_adjacent_collisions) {
        for (const auto& jd : desc.joints) {
            if (jd.parent_link_idx < n_links && jd.child_link_idx < n_links && jd.parent_link_idx != jd.child_link_idx) {
                art.group_filter->DisableCollision(jd.parent_link_idx, jd.child_link_idx);
            }
        }
    }
    for (const auto& pair : desc.disabled_collision_pairs) {
        if (pair.first < n_links && pair.second < n_links && pair.first != pair.second) {
            art.group_filter->DisableCollision(pair.first, pair.second);
        }
    }

    const uint32_t group_id = next_collision_group_id_++;
    JPH::BodyInterface& bi = physics_system_->GetBodyInterface();

    for (uint32_t li = 0; li < n_links; ++li) {
        BodyDesc link_desc = desc.links[li];
        if (li == 0 && desc.fixed_base) {
            link_desc.is_static = true;
        }
        std::string err;
        JPH::RefConst<JPH::Shape> shape = build_body_shape(link_desc, err);
        if (shape == nullptr) {
            throw std::runtime_error("Failed to build link shape '" + link_desc.name + "': " + err);
        }

        const JPH::EMotionType motion = link_desc.is_static ? JPH::EMotionType::Static : JPH::EMotionType::Dynamic;
        const JPH::ObjectLayer layer = link_desc.is_static ? Layers::NON_MOVING : Layers::MOVING;
        const JPH::RVec3 pos(link_desc.pos[0], link_desc.pos[1], link_desc.pos[2]);
        const JPH::Quat rot = to_jph_quat(link_desc.quat);

        JPH::BodyCreationSettings bcs(shape.GetPtr(), pos, rot, motion, layer);
        bcs.mCollisionGroup = JPH::CollisionGroup(art.group_filter.GetPtr(), group_id, li);
        bcs.mFriction = link_desc.friction;
        bcs.mRestitution = link_desc.restitution;
        bcs.mLinearDamping = link_desc.linear_damping;
        bcs.mAngularDamping = link_desc.angular_damping;
        bcs.mAllowSleeping = config_.allow_sleeping;
        bcs.mUserData = static_cast<uint64_t>(body_ids_.size());

        if (!link_desc.is_static) {
            if (link_desc.has_explicit_inertia) {
                bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::MassAndInertiaProvided;
                JPH::MassProperties mp;
                mp.mMass = std::max(1e-5f, link_desc.mass);
                const float* m = link_desc.inertia_3x3;
                const float s = std::max(1.0f, link_desc.inertia_scale);
                const float floor_diag = std::max(0.0f, link_desc.min_inertia_diag);
                mp.mInertia = JPH::Mat44(
                    JPH::Vec4(std::max(floor_diag, m[0] * s), m[3] * s, m[6] * s, 0.0f),
                    JPH::Vec4(m[1] * s, std::max(floor_diag, m[4] * s), m[7] * s, 0.0f),
                    JPH::Vec4(m[2] * s, m[5] * s, std::max(floor_diag, m[8] * s), 0.0f),
                    JPH::Vec4(0.0f, 0.0f, 0.0f, 1.0f));
                bcs.mMassPropertiesOverride = mp;
            } else if (link_desc.mass > 0.0f) {
                bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
                bcs.mMassPropertiesOverride.mMass = link_desc.mass;
                bcs.mInertiaMultiplier = std::max(1.0f, link_desc.inertia_scale);
            }
        }

        JPH::Body* body = bi.CreateBody(bcs);
        if (body == nullptr) {
            throw std::runtime_error("Jolt CreateBody failed for articulation link '" + link_desc.name + "'");
        }
        const JPH::BodyID bid = body->GetID();
        bi.AddBody(bid, link_desc.is_static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);

        art.link_body_ids.push_back(bid);
        art.initial_link_pos.push_back(pos);
        art.initial_link_quat.push_back(rot);

        body_ids_.push_back(bid);
        initial_bodies_.push_back(BodyInitialState{pos, rot, link_desc.is_static});
    }

    uint32_t q_offset = desc.fixed_base ? 0 : 7;
    uint32_t v_offset = desc.fixed_base ? 0 : 6;
    uint32_t u_offset = 0;

    const JPH::BodyLockInterfaceNoLock& lock_iface = physics_system_->GetBodyLockInterfaceNoLock();

    for (const auto& jd : desc.joints) {
        if (jd.parent_link_idx >= n_links || jd.child_link_idx >= n_links) {
            throw std::runtime_error("Joint '" + jd.name + "' has out-of-range link index");
        }

        JPH::BodyLockWrite lock1(lock_iface, art.link_body_ids[jd.parent_link_idx]);
        JPH::BodyLockWrite lock2(lock_iface, art.link_body_ids[jd.child_link_idx]);
        if (!lock1.Succeeded() || !lock2.Succeeded()) {
            throw std::runtime_error("Failed to lock bodies for joint '" + jd.name + "'");
        }

        JPH::SixDOFConstraintSettings cs;
        cs.mSpace = JPH::EConstraintSpace::WorldSpace;
        cs.mPosition1 = JPH::RVec3(jd.anchor_world[0], jd.anchor_world[1], jd.anchor_world[2]);
        cs.mPosition2 = cs.mPosition1;
        cs.mNumVelocityStepsOverride = jd.velocity_steps_override;
        cs.mNumPositionStepsOverride = jd.position_steps_override;

        JPH::Vec3 axis_x, axis_y;
        build_orthonormal_basis(to_jph_vec3(jd.axis_world), axis_x, axis_y);

        float zero_offset = 0.0f;
        if (jd.type == JointType::Revolute) {
            const float span = jd.upper_limit - jd.lower_limit;
            if ((jd.lower_limit < -kPi || jd.upper_limit > kPi) && span <= kTwoPi) {
                zero_offset = 0.5f * (jd.lower_limit + jd.upper_limit);
            }
        }

        const JPH::Quat offset_rot = JPH::Quat::sRotation(axis_x, zero_offset);
        cs.mAxisX1 = axis_x;
        cs.mAxisY1 = offset_rot * axis_y;
        cs.mAxisX2 = axis_x;
        cs.mAxisY2 = axis_y;

        using EAxis = JPH::SixDOFConstraintSettings::EAxis;
        cs.MakeFixedAxis(EAxis::TranslationX);
        cs.MakeFixedAxis(EAxis::TranslationY);
        cs.MakeFixedAxis(EAxis::TranslationZ);
        cs.MakeFixedAxis(EAxis::RotationX);
        cs.MakeFixedAxis(EAxis::RotationY);
        cs.MakeFixedAxis(EAxis::RotationZ);

        bool actuated = false;
        EAxis motor_axis = EAxis::RotationX;

        if (jd.type == JointType::Revolute) {
            actuated = true;
            motor_axis = EAxis::RotationX;
            const float l_min = std::clamp(jd.lower_limit - zero_offset, -kPi, kPi);
            const float l_max = std::clamp(jd.upper_limit - zero_offset, -kPi, kPi);
            cs.SetLimitedAxis(EAxis::RotationX, l_min, l_max);
        } else if (jd.type == JointType::Continuous) {
            actuated = true;
            motor_axis = EAxis::RotationX;
            cs.MakeFreeAxis(EAxis::RotationX);
        } else if (jd.type == JointType::Prismatic) {
            actuated = true;
            motor_axis = EAxis::TranslationX;
            cs.SetLimitedAxis(EAxis::TranslationX, jd.lower_limit, jd.upper_limit);
        }

        if (actuated) {
            cs.mMaxFriction[motor_axis] = jd.motor.max_friction;
            auto& ms = cs.mMotorSettings[motor_axis];
            ms.mSpringSettings = JPH::SpringSettings(
                JPH::ESpringMode::StiffnessAndDamping, jd.motor.kp, jd.motor.kd);
            if (jd.type == JointType::Prismatic) {
                ms.SetForceLimit(jd.motor.max_effort);
            } else {
                ms.SetTorqueLimit(jd.motor.max_effort);
            }
        }

        auto* raw_constraint = static_cast<JPH::SixDOFConstraint*>(cs.Create(lock1.GetBody(), lock2.GetBody()));
        if (actuated) {
            if (jd.motor.mode == MotorMode::Position) {
                raw_constraint->SetMotorState(motor_axis, JPH::EMotorState::Position);
                if (jd.type != JointType::Prismatic) {
                    raw_constraint->SetTargetOrientationCS(JPH::Quat::sRotation(JPH::Vec3::sAxisX(), -zero_offset));
                }
            } else if (jd.motor.mode == MotorMode::Velocity) {
                raw_constraint->SetMotorState(motor_axis, JPH::EMotorState::Velocity);
            } else {
                raw_constraint->SetMotorState(motor_axis, JPH::EMotorState::Off);
            }
        }

        physics_system_->AddConstraint(raw_constraint);

        ArticulationJointRuntime jr;
        jr.name = jd.name;
        jr.type = jd.type;
        jr.motor = jd.motor;
        jr.constraint = raw_constraint;
        jr.parent_link_idx = jd.parent_link_idx;
        jr.child_link_idx = jd.child_link_idx;
        jr.lower_limit = jd.lower_limit;
        jr.upper_limit = jd.upper_limit;
        jr.zero_offset = zero_offset;
        jr.last_raw_angle = -zero_offset;
        jr.unwrapped_angle = 0.0f;
        jr.is_actuated = actuated;
        if (actuated) {
            jr.qpos_offset = q_offset++;
            jr.qvel_offset = v_offset++;
            jr.ctrl_offset = u_offset++;
        }
        art.joints.push_back(std::move(jr));
    }

    art.nq = q_offset;
    art.nv = v_offset;
    art.nu = u_offset;
    art.num_joints = static_cast<uint32_t>(art.joints.size());
    art.qpos_base = total_nq_;
    art.qvel_base = total_nv_;
    art.ctrl_base = total_nu_;
    art.joint_err_base = total_joints_;

    total_nq_ += art.nq;
    total_nv_ += art.nv;
    total_nu_ += art.nu;
    total_joints_ += art.num_joints;

    const uint32_t art_idx = static_cast<uint32_t>(articulations_.size());
    for (uint32_t li = 0; li < desc.links.size(); ++li) {
        const auto& ld = desc.links[li];
        const bool link_static = ld.is_static || (desc.fixed_base && li == 0);
        scene_bodies_.push_back(SceneBodyMeta{
            art.body_idx_base + li,
            ld.name.empty() ? ("link_" + std::to_string(li)) : ld.name,
            link_static ? 0.0f : ld.mass,
            link_static,
            static_cast<int32_t>(art_idx),
            static_cast<int32_t>(li),
            ld.collision_shapes,
        });
    }
    for (uint32_t ji = 0; ji < art.joints.size(); ++ji) {
        const auto& jr = art.joints[ji];
        scene_joints_.push_back(SceneJointMeta{
            art_idx,
            ji,
            jr.name.empty() ? ("joint_" + std::to_string(ji)) : jr.name,
            jr.type,
            art.body_idx_base + jr.parent_link_idx,
            art.body_idx_base + jr.child_link_idx,
            jr.lower_limit,
            jr.upper_limit,
            jr.is_actuated,
            art.ctrl_base + jr.ctrl_offset,
            art.qpos_base + jr.qpos_offset,
        });
    }
    articulations_.push_back(std::move(art));
    broadphase_dirty_ = true;
    has_initial_snapshot_ = false;

    reallocate_buffers();
    sync_buffers(last_substep_dt_);
    return art_idx;
}

void World::reallocate_buffers() {
    const uint32_t nb = static_cast<uint32_t>(body_ids_.size());
    if (!qpos_.allocate(total_nq_) ||
        !qvel_.allocate(total_nv_) ||
        !ctrl_.allocate(total_nu_) ||
        !qfrc_.allocate(total_nu_) ||
        !joint_error_.allocate(total_joints_) ||
        !body_pos_.allocate(nb * 3) ||
        !body_quat_.allocate(nb * 4) ||
        !body_linvel_.allocate(nb * 3) ||
        !body_angvel_.allocate(nb * 3)) {
        throw std::bad_alloc();
    }
}

uint32_t World::step(float dt, int substeps) {
    return step_with(dt, substeps, temp_allocator_.get(), job_system_.get());
}

uint32_t World::step_with(float dt, int substeps, JPH::TempAllocator* temp_alloc, JPH::JobSystem* job_sys) {
    if (broadphase_dirty_) {
        optimize_broadphase();
    }
    if (!has_initial_snapshot_) {
        if (!initial_snapshot_) {
            initial_snapshot_ = std::make_unique<JPH::StateRecorderImpl>();
        } else {
            initial_snapshot_->Clear();
        }
        physics_system_->SaveState(*initial_snapshot_);
        has_initial_snapshot_ = true;
    }
    const int steps = std::max(1, substeps);
    last_substep_dt_ = dt / static_cast<float>(steps);

    for (const auto& art : articulations_) {
        art.apply_controls(*physics_system_, ctrl_.data() + art.ctrl_base);
    }

    const JPH::EPhysicsUpdateError err = physics_system_->Update(dt, steps, temp_alloc, job_sys);
    sync_buffers(last_substep_dt_);
    return static_cast<uint32_t>(err);
}

void World::sync_buffers(float substep_dt) {
    for (auto& art : articulations_) {
        art.read_state(
            *physics_system_,
            substep_dt,
            qpos_.data() + art.qpos_base,
            qvel_.data() + art.qvel_base,
            qfrc_.data() + art.ctrl_base,
            joint_error_.data() + art.joint_err_base);
    }

    const JPH::BodyLockInterfaceNoLock& lock_iface = physics_system_->GetBodyLockInterfaceNoLock();
    for (size_t i = 0; i < body_ids_.size(); ++i) {
        JPH::BodyLockRead lock(lock_iface, body_ids_[i]);
        if (!lock.Succeeded()) {
            continue;
        }
        const JPH::Body& b = lock.GetBody();
        const JPH::RVec3 pos = b.GetPosition();
        const JPH::Quat rot = b.GetRotation();
        const JPH::Vec3 lv = b.GetLinearVelocity();
        const JPH::Vec3 av = b.GetAngularVelocity();

        body_pos_[i * 3 + 0] = static_cast<float>(pos.GetX());
        body_pos_[i * 3 + 1] = static_cast<float>(pos.GetY());
        body_pos_[i * 3 + 2] = static_cast<float>(pos.GetZ());

        body_quat_[i * 4 + 0] = rot.GetX();
        body_quat_[i * 4 + 1] = rot.GetY();
        body_quat_[i * 4 + 2] = rot.GetZ();
        body_quat_[i * 4 + 3] = rot.GetW();

        body_linvel_[i * 3 + 0] = lv.GetX();
        body_linvel_[i * 3 + 1] = lv.GetY();
        body_linvel_[i * 3 + 2] = lv.GetZ();

        body_angvel_[i * 3 + 0] = av.GetX();
        body_angvel_[i * 3 + 1] = av.GetY();
        body_angvel_[i * 3 + 2] = av.GetZ();
    }

    for (auto& sb : soft_bodies_) {
        JPH::BodyLockRead lock(lock_iface, sb.id);
        if (!lock.Succeeded()) {
            continue;
        }
        const JPH::Body& b = lock.GetBody();
        const JPH::RMat44 com_tf = b.GetCenterOfMassTransform();
        const auto* mp = static_cast<const JPH::SoftBodyMotionProperties*>(b.GetMotionPropertiesUnchecked());
        const auto& verts = mp->GetVertices();
        const uint32_t nv = std::min(sb.num_vertices, static_cast<uint32_t>(verts.size()));
        for (uint32_t vi = 0; vi < nv; ++vi) {
            const JPH::RVec3 wp = com_tf * verts[vi].mPosition;
            sb.vertices_world[vi * 3 + 0] = static_cast<float>(wp.GetX());
            sb.vertices_world[vi * 3 + 1] = static_cast<float>(wp.GetY());
            sb.vertices_world[vi * 3 + 2] = static_cast<float>(wp.GetZ());
        }
    }
}

void World::reset() {
    if (has_initial_snapshot_ && initial_snapshot_) {
        initial_snapshot_->Rewind();
        physics_system_->RestoreState(*initial_snapshot_);
        for (auto& art : articulations_) {
            for (auto& j : art.joints) {
                j.last_raw_angle = -j.zero_offset;
                j.unwrapped_angle = 0.0f;
            }
        }
    } else {
        JPH::BodyInterface& bi = physics_system_->GetBodyInterfaceNoLock();
        for (size_t i = 0; i < body_ids_.size(); ++i) {
            const auto& init = initial_bodies_[i];
            bi.SetPositionAndRotation(
                body_ids_[i], init.pos, init.quat,
                init.is_static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);
            if (!init.is_static) {
                bi.SetLinearAndAngularVelocity(body_ids_[i], JPH::Vec3::sZero(), JPH::Vec3::sZero());
            }
        }
        for (auto& art : articulations_) {
            art.reset(*physics_system_);
        }
    }
    ctrl_.zero();
    qfrc_.zero();
    contact_count_.store(0, std::memory_order_relaxed);
    sync_buffers(last_substep_dt_);
}

void World::set_articulation_motor_config(uint32_t art_idx, uint32_t joint_idx, const MotorConfig& motor) {
    if (art_idx >= articulations_.size()) {
        throw std::out_of_range("art_idx out of range");
    }
    auto& art = articulations_[art_idx];
    if (joint_idx >= art.joints.size()) {
        throw std::out_of_range("joint_idx out of range");
    }
    auto& jr = art.joints[joint_idx];
    jr.motor = motor;
    if (!jr.is_actuated) {
        return;
    }

    using EAxis = JPH::SixDOFConstraintSettings::EAxis;
    const EAxis axis = (jr.type == JointType::Prismatic) ? EAxis::TranslationX : EAxis::RotationX;
    jr.constraint->SetMaxFriction(axis, motor.max_friction);
    auto& ms = jr.constraint->GetMotorSettings(axis);
    ms.mSpringSettings = JPH::SpringSettings(JPH::ESpringMode::StiffnessAndDamping, motor.kp, motor.kd);
    if (jr.type == JointType::Prismatic) {
        ms.SetForceLimit(motor.max_effort);
    } else {
        ms.SetTorqueLimit(motor.max_effort);
    }

    if (motor.mode == MotorMode::Position) {
        jr.constraint->SetMotorState(axis, JPH::EMotorState::Position);
    } else if (motor.mode == MotorMode::Velocity) {
        jr.constraint->SetMotorState(axis, JPH::EMotorState::Velocity);
    } else {
        jr.constraint->SetMotorState(axis, JPH::EMotorState::Off);
    }
}

void World::set_articulation_state(uint32_t art_idx, const float* qpos_in, const float* qvel_in) {
    if (art_idx >= articulations_.size()) {
        throw std::out_of_range("art_idx out of range");
    }
    auto& art = articulations_[art_idx];
    if (qpos_in != nullptr && !art.fixed_base && !art.link_body_ids.empty()) {
        JPH::BodyInterface& bi = physics_system_->GetBodyInterfaceNoLock();
        bi.SetPositionAndRotation(
            art.link_body_ids[0],
            JPH::RVec3(qpos_in[0], qpos_in[1], qpos_in[2]),
            JPH::Quat(qpos_in[3], qpos_in[4], qpos_in[5], qpos_in[6]).Normalized(),
            JPH::EActivation::Activate);
    }
    if (qvel_in != nullptr && !art.fixed_base && !art.link_body_ids.empty()) {
        JPH::BodyInterface& bi = physics_system_->GetBodyInterfaceNoLock();
        bi.SetLinearAndAngularVelocity(
            art.link_body_ids[0],
            JPH::Vec3(qvel_in[0], qvel_in[1], qvel_in[2]),
            JPH::Vec3(qvel_in[3], qvel_in[4], qvel_in[5]));
    }
    sync_buffers(last_substep_dt_);
}

void World::set_body_pose(uint32_t body_idx, const float pos[3], const float quat[4]) {
    if (body_idx >= body_ids_.size()) {
        throw std::out_of_range("body_idx out of range");
    }
    JPH::BodyInterface& bi = physics_system_->GetBodyInterfaceNoLock();
    const JPH::BodyID bid = body_ids_[body_idx];
    const bool is_static = (bi.GetMotionType(bid) == JPH::EMotionType::Static);
    bi.SetPositionAndRotation(
        bid,
        JPH::RVec3(pos[0], pos[1], pos[2]),
        to_jph_quat(quat),
        is_static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);
    if (!is_static) {
        bi.SetLinearAndAngularVelocity(bid, JPH::Vec3::sZero(), JPH::Vec3::sZero());
    }
    sync_buffers(last_substep_dt_);
}

void World::set_env_id(uint32_t env_id) {
    if (contact_listener_) {
        contact_listener_->set_env_id(env_id);
    }
}

uint32_t World::contact_count() const {
    const uint32_t c = contact_count_.load(std::memory_order_relaxed);
    return std::min(c, config_.max_contacts);
}

void World::raycast_batch_into(const float* starts,
                               const float* directions,
                               uint32_t num_rays,
                               float max_dist,
                               RayHit* out_hits) const {
    cast_ray_batch(*physics_system_, starts, directions, num_rays, max_dist, out_hits);
}

RayHit* World::raycast_batch(const float* starts,
                             const float* directions,
                             uint32_t num_rays,
                             float max_dist) {
    if (num_rays > ray_hits_.size()) {
        if (!ray_hits_.allocate(num_rays)) {
            throw std::bad_alloc();
        }
    }
    last_ray_count_ = num_rays;
    if (num_rays > 0) {
        cast_ray_batch(*physics_system_, starts, directions, num_rays, max_dist, ray_hits_.data());
    }
    return ray_hits_.data();
}

std::vector<float> World::calculate_ik(uint32_t art_idx,
                                       uint32_t link_idx,
                                       const float target_pos[3],
                                       const float* target_quat_xyzw,
                                       const float* q_init,
                                       int max_iters,
                                       float tol,
                                       float damping) const {
    if (art_idx >= articulations_.size()) {
        throw std::out_of_range("art_idx out of range");
    }
    return solve_dls_ik(
        *physics_system_,
        articulations_[art_idx],
        link_idx,
        target_pos,
        target_quat_xyzw,
        q_init,
        qpos_.data(),
        max_iters,
        tol,
        damping);
}

std::string World::save_state() const {
    JPH::StateRecorderImpl rec;
    physics_system_->SaveState(rec);
    const std::string jolt_bytes = rec.GetData();

    std::string out;
    const uint32_t magic = 0x4A534D31; // 'JSM1'
    const uint32_t jolt_len = static_cast<uint32_t>(jolt_bytes.size());
    const uint32_t ctrl_len = total_nu_;
    const uint32_t art_count = static_cast<uint32_t>(articulations_.size());

    auto append_raw = [&out](const void* ptr, size_t n) {
        out.append(reinterpret_cast<const char*>(ptr), n);
    };
    append_raw(&magic, sizeof(magic));
    append_raw(&jolt_len, sizeof(jolt_len));
    append_raw(&ctrl_len, sizeof(ctrl_len));
    append_raw(&art_count, sizeof(art_count));
    out.append(jolt_bytes);
    if (ctrl_len > 0) {
        append_raw(ctrl_.data(), ctrl_len * sizeof(float));
    }
    for (const auto& art : articulations_) {
        const uint32_t nj = static_cast<uint32_t>(art.joints.size());
        append_raw(&nj, sizeof(nj));
        for (const auto& j : art.joints) {
            append_raw(&j.last_raw_angle, sizeof(float));
            append_raw(&j.unwrapped_angle, sizeof(float));
        }
    }
    return out;
}

void World::load_state(const std::string& data) {
    size_t offset = 0;
    auto read_raw = [&data, &offset](void* dst, size_t n) {
        if (offset + n > data.size()) {
            throw std::runtime_error("Corrupt state snapshot (truncated)");
        }
        std::memcpy(dst, data.data() + offset, n);
        offset += n;
    };

    uint32_t magic = 0, jolt_len = 0, ctrl_len = 0, art_count = 0;
    read_raw(&magic, sizeof(magic));
    if (magic != 0x4A534D31) {
        throw std::runtime_error("Invalid state snapshot magic");
    }
    read_raw(&jolt_len, sizeof(jolt_len));
    read_raw(&ctrl_len, sizeof(ctrl_len));
    read_raw(&art_count, sizeof(art_count));

    if (offset + jolt_len > data.size() || ctrl_len != total_nu_ || art_count != articulations_.size()) {
        throw std::runtime_error("State snapshot dimensions do not match World");
    }

    JPH::StateRecorderImpl rec;
    rec.WriteBytes(data.data() + offset, jolt_len);
    offset += jolt_len;
    rec.Rewind();
    if (!physics_system_->RestoreState(rec)) {
        throw std::runtime_error("Jolt RestoreState failed");
    }

    if (ctrl_len > 0) {
        read_raw(ctrl_.data(), ctrl_len * sizeof(float));
    }
    for (auto& art : articulations_) {
        uint32_t nj = 0;
        read_raw(&nj, sizeof(nj));
        if (nj != art.joints.size()) {
            throw std::runtime_error("Articulation joint count mismatch in snapshot");
        }
        for (auto& j : art.joints) {
            read_raw(&j.last_raw_angle, sizeof(float));
            read_raw(&j.unwrapped_angle, sizeof(float));
        }
    }

    contact_count_.store(0, std::memory_order_relaxed);
    sync_buffers(last_substep_dt_);
}

uint32_t World::add_soft_body(const SoftBodyDesc& desc) {
    if (desc.vertices.empty() || (desc.vertices.size() % 3) != 0) {
        throw std::invalid_argument("SoftBodyDesc.vertices must be non-empty flat xyz");
    }
    if ((desc.faces.size() % 3) != 0) {
        throw std::invalid_argument("SoftBodyDesc.faces must be a multiple of 3");
    }
    const uint32_t nv = static_cast<uint32_t>(desc.vertices.size() / 3);
    const uint32_t nf = static_cast<uint32_t>(desc.faces.size() / 3);

    JPH::Ref<JPH::SoftBodySharedSettings> shared = new JPH::SoftBodySharedSettings();
    shared->mVertices.reserve(nv);
    for (uint32_t i = 0; i < nv; ++i) {
        const float inv_m = (i < desc.inv_masses.size()) ? desc.inv_masses[i] : 1.0f;
        shared->mVertices.emplace_back(
            JPH::Float3(desc.vertices[i * 3 + 0], desc.vertices[i * 3 + 1], desc.vertices[i * 3 + 2]),
            JPH::Float3(0.0f, 0.0f, 0.0f),
            inv_m);
    }
    shared->mFaces.reserve(nf);
    for (uint32_t i = 0; i < nf; ++i) {
        JPH::SoftBodySharedSettings::Face f(desc.faces[i * 3 + 0], desc.faces[i * 3 + 1], desc.faces[i * 3 + 2]);
        if (!f.IsDegenerate()) {
            shared->AddFace(f);
        }
    }

    JPH::SoftBodySharedSettings::VertexAttributes va(
        desc.compliance, desc.shear_compliance, desc.bend_compliance);
    JPH::SoftBodySharedSettings::EBendType bt = JPH::SoftBodySharedSettings::EBendType::Distance;
    if (desc.bend_type == SoftBendType::None) {
        bt = JPH::SoftBodySharedSettings::EBendType::None;
    } else if (desc.bend_type == SoftBendType::Dihedral) {
        bt = JPH::SoftBodySharedSettings::EBendType::Dihedral;
    }
    shared->CreateConstraints(&va, 1, bt);
    shared->Optimize();

    JPH::SoftBodyCreationSettings sbcs(
        shared.GetPtr(),
        JPH::RVec3(desc.pos[0], desc.pos[1], desc.pos[2]),
        to_jph_quat(desc.quat),
        Layers::MOVING);
    sbcs.mNumIterations = desc.num_iterations;
    sbcs.mLinearDamping = desc.linear_damping;
    sbcs.mFriction = desc.friction;
    sbcs.mRestitution = desc.restitution;
    sbcs.mPressure = desc.pressure;
    sbcs.mVertexRadius = desc.vertex_radius;
    sbcs.mFacesDoubleSided = desc.faces_double_sided;
    sbcs.mAllowSleeping = config_.allow_sleeping;

    JPH::BodyInterface& bi = physics_system_->GetBodyInterface();
    JPH::BodyID bid = bi.CreateAndAddSoftBody(sbcs, JPH::EActivation::Activate);
    if (bid.IsInvalid()) {
        throw std::runtime_error("CreateAndAddSoftBody failed for '" + desc.name + "'");
    }

    SoftBodyRuntime rt;
    rt.id = bid;
    rt.num_vertices = nv;
    rt.num_faces = static_cast<uint32_t>(shared->mFaces.size());
    if (!rt.vertices_world.allocate(static_cast<size_t>(nv) * 3) ||
        !rt.faces.allocate(static_cast<size_t>(rt.num_faces) * 3)) {
        throw std::bad_alloc();
    }
    for (uint32_t i = 0; i < rt.num_faces; ++i) {
        rt.faces[i * 3 + 0] = shared->mFaces[i].mVertex[0];
        rt.faces[i * 3 + 1] = shared->mFaces[i].mVertex[1];
        rt.faces[i * 3 + 2] = shared->mFaces[i].mVertex[2];
    }

    const uint32_t sb_idx = static_cast<uint32_t>(soft_bodies_.size());
    SceneSoftBodyMeta sb_meta;
    sb_meta.sb_idx = sb_idx;
    sb_meta.name = desc.name.empty() ? ("soft_body_" + std::to_string(sb_idx)) : desc.name;
    sb_meta.num_vertices = rt.num_vertices;
    sb_meta.num_faces = rt.num_faces;
    sb_meta.faces.assign(rt.faces.data(), rt.faces.data() + static_cast<size_t>(rt.num_faces) * 3);
    scene_soft_bodies_.push_back(std::move(sb_meta));
    soft_bodies_.push_back(std::move(rt));
    broadphase_dirty_ = true;
    has_initial_snapshot_ = false;
    sync_buffers(last_substep_dt_);
    return sb_idx;
}

uint32_t World::soft_body_vertex_count(uint32_t sb_idx) const {
    if (sb_idx >= soft_bodies_.size()) {
        throw std::out_of_range("sb_idx out of range");
    }
    return soft_bodies_[sb_idx].num_vertices;
}

uint32_t World::soft_body_face_count(uint32_t sb_idx) const {
    if (sb_idx >= soft_bodies_.size()) {
        throw std::out_of_range("sb_idx out of range");
    }
    return soft_bodies_[sb_idx].num_faces;
}

float* World::soft_body_vertices_data(uint32_t sb_idx) {
    if (sb_idx >= soft_bodies_.size()) {
        throw std::out_of_range("sb_idx out of range");
    }
    return soft_bodies_[sb_idx].vertices_world.data();
}

const uint32_t* World::soft_body_faces_data(uint32_t sb_idx) const {
    if (sb_idx >= soft_bodies_.size()) {
        throw std::out_of_range("sb_idx out of range");
    }
    return soft_bodies_[sb_idx].faces.data();
}

void World::set_soft_body_vertex_inv_mass(uint32_t sb_idx, uint32_t vert_idx, float inv_mass) {
    if (sb_idx >= soft_bodies_.size()) {
        throw std::out_of_range("sb_idx out of range");
    }
    const auto& sb = soft_bodies_[sb_idx];
    if (vert_idx >= sb.num_vertices) {
        throw std::out_of_range("vert_idx out of range");
    }
    JPH::BodyLockWrite lock(physics_system_->GetBodyLockInterface(), sb.id);
    if (lock.Succeeded()) {
        auto* mp = static_cast<JPH::SoftBodyMotionProperties*>(lock.GetBody().GetMotionProperties());
        mp->GetVertex(vert_idx).mInvMass = inv_mass;
    }
}

void World::set_soft_body_pressure(uint32_t sb_idx, float pressure) {
    if (sb_idx >= soft_bodies_.size()) {
        throw std::out_of_range("sb_idx out of range");
    }
    JPH::BodyLockWrite lock(physics_system_->GetBodyLockInterface(), soft_bodies_[sb_idx].id);
    if (lock.Succeeded()) {
        auto* mp = static_cast<JPH::SoftBodyMotionProperties*>(lock.GetBody().GetMotionProperties());
        mp->SetPressure(pressure);
    }
}

} // namespace joltsim
