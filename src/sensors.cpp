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

void WorldContactListener::set_pair_override(uint32_t body1, uint32_t body2, float friction, float restitution) {
    const uint32_t lo = std::min(body1, body2);
    const uint32_t hi = std::max(body1, body2);
    const uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    pair_overrides_[key] = ContactPairOverride{friction, restitution};
}

void WorldContactListener::clear_pair_override(uint32_t body1, uint32_t body2) {
    const uint32_t lo = std::min(body1, body2);
    const uint32_t hi = std::max(body1, body2);
    const uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    pair_overrides_.erase(key);
}

void WorldContactListener::apply_pair_override(const JPH::Body& inBody1,
                                               const JPH::Body& inBody2,
                                               JPH::ContactSettings& ioSettings) const {
    if (pair_overrides_.empty()) {
        return;
    }
    const uint64_t ud1 = inBody1.GetUserData();
    const uint64_t ud2 = inBody2.GetUserData();
    if ((ud1 & kSoftBodyUserDataTag) != 0ULL || (ud2 & kSoftBodyUserDataTag) != 0ULL) {
        return;
    }
    const uint32_t b1 = static_cast<uint32_t>(ud1);
    const uint32_t b2 = static_cast<uint32_t>(ud2);
    const uint32_t lo = std::min(b1, b2);
    const uint32_t hi = std::max(b1, b2);
    const uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    auto it = pair_overrides_.find(key);
    if (it == pair_overrides_.end()) {
        return;
    }
    if (it->second.friction >= 0.0f) {
        ioSettings.mCombinedFriction = it->second.friction;
    }
    if (it->second.restitution >= 0.0f) {
        ioSettings.mCombinedRestitution = it->second.restitution;
    }
}

void WorldContactListener::OnContactAdded(const JPH::Body& inBody1,
                                          const JPH::Body& inBody2,
                                          const JPH::ContactManifold& inManifold,
                                          JPH::ContactSettings& ioSettings) {
    apply_pair_override(inBody1, inBody2, ioSettings);
    record_contact(inBody1, inBody2, inManifold, ioSettings, false);
}

void WorldContactListener::OnContactPersisted(const JPH::Body& inBody1,
                                              const JPH::Body& inBody2,
                                              const JPH::ContactManifold& inManifold,
                                              JPH::ContactSettings& ioSettings) {
    apply_pair_override(inBody1, inBody2, ioSettings);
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

    const uint64_t ud1 = inBody1.GetUserData();
    const uint64_t ud2 = inBody2.GetUserData();
    const uint32_t raw_b1 = static_cast<uint32_t>(ud1);
    const uint32_t raw_b2 = static_cast<uint32_t>(ud2);
    const bool has_soft = ((ud1 & kSoftBodyUserDataTag) != 0ULL) || ((ud2 & kSoftBodyUserDataTag) != 0ULL);
    const bool swapped = (raw_b1 > raw_b2);

    ContactEvent& ev = (*buffer_)[slot];
    ev.env_id = env_id_;
    ev.body1 = swapped ? raw_b2 : raw_b1;
    ev.body2 = swapped ? raw_b1 : raw_b2;
    ev.flags = (persisted ? 1u : 0u) | ((inBody1.IsSensor() || inBody2.IsSensor()) ? 2u : 0u) | (has_soft ? 4u : 0u);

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
                const uint64_t ud = b.GetUserData();
                if ((ud & WorldContactListener::kSoftBodyUserDataTag) != 0ULL) {
                    const uint32_t sb_idx = static_cast<uint32_t>(ud & 0x7FFFFFFFULL);
                    out.body_idx = -2 - static_cast<int32_t>(sb_idx);
                } else {
                    out.body_idx = static_cast<int32_t>(ud);
                }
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
