#pragma once

#include "joltsim/aligned_buffer.hpp"
#include "joltsim/types.hpp"

#include <Jolt/Jolt.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/PhysicsStepListener.h>

#include <atomic>
#include <cstdint>
#include <unordered_map>

namespace JPH {
class PhysicsSystem;
}

namespace joltsim {

class WorldStepListener final : public JPH::PhysicsStepListener {
public:
    explicit WorldStepListener(std::atomic<uint32_t>* contact_count)
        : contact_count_(contact_count) {}

    void OnStep(const JPH::PhysicsStepListenerContext& inContext) override;

private:
    std::atomic<uint32_t>* contact_count_;
};

class WorldContactListener final : public JPH::ContactListener {
public:
    static constexpr uint64_t kSoftBodyUserDataTag = 0x80000000ULL;

    WorldContactListener(uint32_t env_id,
                         SharedBuffer<ContactEvent, 64>* buffer,
                         std::atomic<uint32_t>* contact_count,
                         uint32_t max_contacts)
        : env_id_(env_id),
          buffer_(buffer),
          contact_count_(contact_count),
          max_contacts_(max_contacts) {}

    void set_env_id(uint32_t env_id) { env_id_ = env_id; }
    void set_max_contacts(uint32_t max_contacts) { max_contacts_ = max_contacts; }

    struct ContactPairOverride {
        float friction = -1.0f;
        float restitution = -1.0f;
    };
    void set_pair_override(uint32_t body1, uint32_t body2, float friction, float restitution);
    void clear_pair_override(uint32_t body1, uint32_t body2);

    void OnContactAdded(const JPH::Body& inBody1,
                        const JPH::Body& inBody2,
                        const JPH::ContactManifold& inManifold,
                        JPH::ContactSettings& ioSettings) override;

    void OnContactPersisted(const JPH::Body& inBody1,
                            const JPH::Body& inBody2,
                            const JPH::ContactManifold& inManifold,
                            JPH::ContactSettings& ioSettings) override;

private:
    void apply_pair_override(const JPH::Body& inBody1,
                             const JPH::Body& inBody2,
                             JPH::ContactSettings& ioSettings) const;
    void record_contact(const JPH::Body& inBody1,
                        const JPH::Body& inBody2,
                        const JPH::ContactManifold& inManifold,
                        const JPH::ContactSettings& ioSettings,
                        bool persisted);

    uint32_t env_id_ = 0;
    SharedBuffer<ContactEvent, 64>* buffer_ = nullptr;
    std::atomic<uint32_t>* contact_count_ = nullptr;
    uint32_t max_contacts_ = 0;
    std::unordered_map<uint64_t, ContactPairOverride> pair_overrides_;
};

void cast_ray_batch(const JPH::PhysicsSystem& sys,
                    const float* starts,
                    const float* directions,
                    uint32_t num_rays,
                    float max_dist,
                    RayHit* out_hits);

} // namespace joltsim
