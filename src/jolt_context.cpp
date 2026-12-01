#include "joltsim/jolt_context.hpp"

#include <Jolt/Core/Factory.h>
#include <Jolt/RegisterTypes.h>

#include <mutex>

namespace joltsim {

void ensure_jolt_initialized() {
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        JPH::RegisterDefaultAllocator();
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
    });
}

} // namespace joltsim
