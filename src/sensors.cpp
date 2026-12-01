#include "joltsim/sensors.hpp"

#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/EstimateCollisionResponse.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include <cmath>
#include <cstring>

namespace joltsim {

void WorldStepListener::OnStep(const JPH::PhysicsStepListenerContext&) {
    if (contact_count_ != nullptr) {
        contact_count_->store(0, std::memory_order_relaxed);
    }
}

void WorldContactListener::OnContactAdded(const JPH::Body& inBody1,
                                          const JPH::Body& inBody2,
                                          const JPH::ContactManifold& inManifold,
                                          JPH::ContactSettings& ioSettings) {
    record_contact(inBody1, inBody2, inManifold, ioSettings, false);
}

void WorldContactListener::OnContactPersisted(const JPH::Body& inBody1,
                                              const JPH::Body& inBody2,
                                              const JPH::ContactManifold& inManifold,
                                              JPH::ContactSettings& ioSettings) {
    record_contact(inBody1, inBody2, inManifold, ioSettings, true);
}

void WorldContactListener::record_contact(const JPH::Body& inBody1,
                                          const JPH::Body& inBody2,
                                          const JPH::ContactManifold& inManifold,
                                          const JPH::ContactSettings& ioSettings,
                                          bool persisted) {
    if (buffer_ == nullptr || contact_count_ == nullptr || max_contacts_ == 0) {
        return;
    }
    const uint32_t slot = contact_count_->fetch_add(1, std::memory_order_relaxed);
    if (slot >= max_contacts_) {
        return;
    }

    const uint32_t raw_b1 = static_cast<uint32_t>(inBody1.GetUserData());
    const uint32_t raw_b2 = static_cast<uint32_t>(inBody2.GetUserData());
    const bool swapped = (raw_b1 > raw_b2);

    ContactEvent& ev = (*buffer_)[slot];
    ev.env_id = env_id_;
    ev.body1 = swapped ? raw_b2 : raw_b1;
    ev.body2 = swapped ? raw_b1 : raw_b2;
    ev.flags = (persisted ? 1u : 0u) | ((inBody1.IsSensor() || inBody2.IsSensor()) ? 2u : 0u);

    const JPH::RVec3 pos = !inManifold.mRelativeContactPointsOn1.empty()
        ? (swapped ? inManifold.GetWorldSpaceContactPointOn2(0) : inManifold.GetWorldSpaceContactPointOn1(0))
        : inManifold.mBaseOffset;

    const JPH::Vec3 normal = swapped ? -inManifold.mWorldSpaceNormal : inManifold.mWorldSpaceNormal;

    ev.px = static_cast<float>(pos.GetX());
    ev.py = static_cast<float>(pos.GetY());
    ev.pz = static_cast<float>(pos.GetZ());
    ev.nx = normal.GetX();
    ev.ny = normal.GetY();
    ev.nz = normal.GetZ();
    ev.penetration = inManifold.mPenetrationDepth;

    if (inBody1.IsSensor() || inBody2.IsSensor()) {
        ev.impulse = 0.0f;
    } else {
        JPH::CollisionEstimationResult est;
        JPH::EstimateCollisionResponse(inBody1, inBody2, inManifold, est, ioSettings, 1.0f, 4);
        float total_imp = 0.0f;
        for (float imp : est.mContactImpulse) {
            total_imp += imp;
        }
        ev.impulse = total_imp;
    }
    std::memset(ev._pad, 0, sizeof(ev._pad));
}

void cast_ray_batch(const JPH::PhysicsSystem& sys,
                    const float* starts,
                    const float* directions,
                    uint32_t num_rays,
                    float max_dist,
                    RayHit* out_hits) {
    const JPH::NarrowPhaseQuery& nq = sys.GetNarrowPhaseQueryNoLock();
    const JPH::BodyLockInterfaceNoLock& lock_iface = sys.GetBodyLockInterfaceNoLock();

    for (uint32_t i = 0; i < num_rays; ++i) {
        const float sx = starts[i * 3 + 0];
        const float sy = starts[i * 3 + 1];
        const float sz = starts[i * 3 + 2];
        const float dx = directions[i * 3 + 0];
        const float dy = directions[i * 3 + 1];
        const float dz = directions[i * 3 + 2];

        RayHit& out = out_hits[i];
        const float len_sq = dx * dx + dy * dy + dz * dz;
        if (len_sq < 1e-12f || max_dist <= 0.0f) {
            out.body_idx = -1;
            out.fraction = 1.0f;
            out.px = sx;
            out.py = sy;
            out.pz = sz;
            out.nx = 0.0f;
            out.ny = 0.0f;
            out.nz = 0.0f;
            continue;
        }

        const float inv_len = 1.0f / std::sqrt(len_sq);
        const JPH::RVec3 origin(sx, sy, sz);
        const JPH::Vec3 ray_vec(dx * inv_len * max_dist, dy * inv_len * max_dist, dz * inv_len * max_dist);
        const JPH::RRayCast ray(origin, ray_vec);

        JPH::RayCastResult hit;
        if (nq.CastRay(ray, hit)) {
            const JPH::RVec3 hit_pos = ray.GetPointOnRay(hit.mFraction);
            JPH::BodyLockRead lock(lock_iface, hit.mBodyID);
            if (lock.Succeeded()) {
                const JPH::Body& b = lock.GetBody();
                const JPH::Vec3 n = b.GetWorldSpaceSurfaceNormal(hit.mSubShapeID2, hit_pos);
                out.body_idx = static_cast<int32_t>(b.GetUserData());
                out.fraction = hit.mFraction;
                out.px = static_cast<float>(hit_pos.GetX());
                out.py = static_cast<float>(hit_pos.GetY());
                out.pz = static_cast<float>(hit_pos.GetZ());
                out.nx = n.GetX();
                out.ny = n.GetY();
                out.nz = n.GetZ();
                continue;
            }
        }

        out.body_idx = -1;
        out.fraction = 1.0f;
        out.px = sx + ray_vec.GetX();
        out.py = sy + ray_vec.GetY();
        out.pz = sz + ray_vec.GetZ();
        out.nx = 0.0f;
        out.ny = 0.0f;
        out.nz = 0.0f;
    }
}

} // namespace joltsim
