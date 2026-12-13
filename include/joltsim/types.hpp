#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace joltsim {

struct SolverConfig {
    uint32_t num_velocity_steps = 16;
    uint32_t num_position_steps = 4;
    float baumgarte = 0.2f;
    float penetration_slop = 0.005f;
    float speculative_contact_distance = 0.01f;
    float max_penetration_distance = 0.2f;
    bool allow_sleeping = false;
    bool constraint_warm_start = true;
    uint32_t max_bodies = 1024;
    uint32_t max_body_pairs = 8192;
    uint32_t max_contact_constraints = 4096;
    uint32_t max_contacts = 1024;
};

struct alignas(64) ContactEvent {
    uint32_t env_id = 0;
    uint32_t body1 = 0;
    uint32_t body2 = 0;
    uint32_t flags = 0;       // bit 0: persisted, bit 1: sensor, bit 2: soft body
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
    float impulse = 0.0f;
    float penetration = 0.0f;
    uint32_t _pad[4] = {0, 0, 0, 0};
};
static_assert(sizeof(ContactEvent) == 64, "ContactEvent must be 64 bytes");
static_assert(alignof(ContactEvent) == 64, "ContactEvent must be 64-byte aligned");

struct alignas(32) RayHit {
    int32_t body_idx = -1;
    float fraction = 1.0f;
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
};
static_assert(sizeof(RayHit) == 32, "RayHit must be 32 bytes");
static_assert(alignof(RayHit) == 32, "RayHit must be 32-byte aligned");

enum class ShapeType : uint8_t {
    Box = 0,
    Sphere = 1,
    Capsule = 2,
    Cylinder = 3,
    ConvexHull = 4,
    Mesh = 5,
    HeightField = 6,
};

enum class JointType : uint8_t {
    Revolute = 0,
    Continuous = 1,
    Prismatic = 2,
    Fixed = 3,
    Spherical = 4,
};

enum class MotorMode : uint8_t {
    Off = 0,
    Position = 1,
    Velocity = 2,
    Torque = 3,
};

struct MotorConfig {
    MotorMode mode = MotorMode::Position;
    float kp = 100.0f;
    float kd = 10.0f;
    float max_effort = 100.0f;
    float max_friction = 0.0f;
};

struct ShapeDesc {
    ShapeType type = ShapeType::Box;
    float half_extents[3] = {0.5f, 0.5f, 0.5f};
    float radius = 0.5f;
    float half_height = 0.5f;
    float convex_radius = 0.01f;
    float local_pos[3] = {0.0f, 0.0f, 0.0f};
    float local_quat[4] = {0.0f, 0.0f, 0.0f, 1.0f}; // x, y, z, w
    std::vector<float> vertices;                     // flat xyz (or heightfield samples)
    std::vector<uint32_t> indices;                   // triangle indices for Mesh
    uint32_t heightfield_size = 0;                   // N for N x N HeightField
    float heightfield_scale[3] = {1.0f, 1.0f, 1.0f}; // (sx, sy, sz) in Z-up world
};

struct BodyDesc {
    std::string name;
    bool is_static = false;
    bool is_kinematic = false;
    float pos[3] = {0.0f, 0.0f, 0.0f};
    float quat[4] = {0.0f, 0.0f, 0.0f, 1.0f}; // x, y, z, w
    float mass = 1.0f;
    bool has_explicit_inertia = false;
    float com_offset[3] = {0.0f, 0.0f, 0.0f};
    float inertia_3x3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}; // row-major in link frame
    float inertia_scale = 1.0f;
    float min_inertia_diag = 0.0f;
    float friction = 0.5f;
    float restitution = 0.0f;
    float linear_damping = 0.0f;
    float angular_damping = 0.0f;
    std::vector<ShapeDesc> collision_shapes;
};

struct JointDesc {
    std::string name;
    JointType type = JointType::Revolute;
    uint32_t parent_link_idx = 0;
    uint32_t child_link_idx = 0;
    float anchor_world[3] = {0.0f, 0.0f, 0.0f};
    float axis_world[3] = {0.0f, 0.0f, 1.0f};
    float lower_limit = -3.14159265f;
    float upper_limit = 3.14159265f;
    uint32_t velocity_steps_override = 0;
    uint32_t position_steps_override = 0;
    MotorConfig motor;
    int32_t mimic_joint_idx = -1;
    float mimic_multiplier = 1.0f;
    float mimic_offset = 0.0f;
};

struct SiteDesc {
    std::string name;
    uint32_t body_idx = 0;
    float local_pos[3] = {0.0f, 0.0f, 0.0f};
    float local_quat[4] = {0.0f, 0.0f, 0.0f, 1.0f};
};

struct ArticulationDesc {
    std::vector<BodyDesc> links;
    std::vector<JointDesc> joints;
    std::vector<std::pair<uint32_t, uint32_t>> disabled_collision_pairs;
    bool disable_adjacent_collisions = true;
    bool fixed_base = false;
};

enum class SoftBendType : uint8_t {
    None = 0,
    Distance = 1,
    Dihedral = 2,
};

struct SoftBodyDesc {
    std::string name;
    float pos[3] = {0.0f, 0.0f, 0.0f};
    float quat[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    std::vector<float> vertices;   // flat xyz (3 * V)
    std::vector<float> inv_masses; // optional per-vertex inv_mass (V), 0 = pinned
    std::vector<uint32_t> faces;   // triangle indices (3 * F)
    float compliance = 1e-4f;
    float shear_compliance = 1e-4f;
    float bend_compliance = 1e-3f;
    SoftBendType bend_type = SoftBendType::Distance;
    uint32_t num_iterations = 8;
    float linear_damping = 0.1f;
    float friction = 0.4f;
    float restitution = 0.0f;
    float pressure = 0.0f;
    float vertex_radius = 0.01f;
    bool faces_double_sided = true;
};

struct SceneBodyMeta {
    uint32_t body_idx = 0;
    std::string name;
    float mass = 1.0f;
    bool is_static = false;
    int32_t art_idx = -1;
    int32_t link_idx = -1;
    std::vector<ShapeDesc> shapes;
};

struct SceneJointMeta {
    uint32_t art_idx = 0;
    uint32_t joint_idx = 0;
    std::string name;
    JointType type = JointType::Revolute;
    uint32_t parent_body_idx = 0;
    uint32_t child_body_idx = 0;
    float lower_limit = -3.14159265f;
    float upper_limit = 3.14159265f;
    bool is_actuated = false;
    uint32_t ctrl_offset = 0;
    uint32_t qpos_offset = 0;
};

struct SceneSoftBodyMeta {
    uint32_t sb_idx = 0;
    std::string name;
    uint32_t num_vertices = 0;
    uint32_t num_faces = 0;
    std::vector<uint32_t> faces;
};

enum class RuntimeConstraintType : uint8_t {
    Fixed = 0,
    Point = 1,
    Hinge = 2,
    Slider = 3,
};

struct RuntimeConstraintDesc {
    RuntimeConstraintType type = RuntimeConstraintType::Fixed;
    uint32_t body1 = 0;
    int32_t body2 = -1; // -1 = world fixed body
    float pivot1[3] = {0.0f, 0.0f, 0.0f};
    float pivot2[3] = {0.0f, 0.0f, 0.0f};
    float axis[3] = {0.0f, 0.0f, 1.0f};
    float max_force = 0.0f; // 0 = unlimited
};

struct ClosestPointResult {
    uint32_t body1 = 0;
    uint32_t body2 = 0;
    float pos1[3] = {0.0f, 0.0f, 0.0f};
    float pos2[3] = {0.0f, 0.0f, 0.0f};
    float normal[3] = {0.0f, 0.0f, 1.0f};
    float distance = 0.0f;
};

} // namespace joltsim
