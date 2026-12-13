#include "joltsim/types.hpp"
#include "joltsim/vec_world.hpp"
#include "joltsim/world.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <stdexcept>

namespace nb = nanobind;

namespace {

using FloatArray1D = nb::ndarray<nb::numpy, float, nb::ndim<1>, nb::c_contig>;
using FloatArray2D = nb::ndarray<nb::numpy, float, nb::ndim<2>, nb::c_contig>;
using FloatArray3D = nb::ndarray<nb::numpy, float, nb::ndim<3>, nb::c_contig>;
using ConstFloatArray1D = nb::ndarray<nb::numpy, const float, nb::ndim<1>, nb::c_contig>;
using ConstFloatArray2D = nb::ndarray<nb::numpy, const float, nb::ndim<2>, nb::c_contig>;
using UIntArray1D = nb::ndarray<nb::numpy, const uint32_t, nb::ndim<1>, nb::c_contig>;
using UIntOutArray1D = nb::ndarray<nb::numpy, uint32_t, nb::ndim<1>, nb::c_contig>;
using ByteArray1D = nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>, nb::c_contig>;
using ByteArray2D = nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>, nb::c_contig>;

std::array<float, 3> vec3_to_arr(const float v[3]) { return {v[0], v[1], v[2]}; }
void arr_to_vec3(const std::array<float, 3>& a, float v[3]) { v[0] = a[0]; v[1] = a[1]; v[2] = a[2]; }

std::array<float, 4> quat_to_arr(const float q[4]) { return {q[0], q[1], q[2], q[3]}; }
void arr_to_quat(const std::array<float, 4>& a, float q[4]) { q[0] = a[0]; q[1] = a[1]; q[2] = a[2]; q[3] = a[3]; }

std::array<float, 9> mat3_to_arr(const float m[9]) {
    return {m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]};
}
void arr_to_mat3(const std::array<float, 9>& a, float m[9]) {
    for (int i = 0; i < 9; ++i) m[i] = a[i];
}

nb::object get_contact_dtype() {
    nb::module_ np = nb::module_::import_("numpy");
    nb::dict d;
    d["names"] = nb::make_tuple(
        "env_id", "body1", "body2", "flags",
        "px", "py", "pz", "nx", "ny", "nz",
        "impulse", "penetration");
    d["formats"] = nb::make_tuple(
        "u4", "u4", "u4", "u4",
        "f4", "f4", "f4", "f4", "f4", "f4",
        "f4", "f4");
    d["offsets"] = nb::make_tuple(
        offsetof(joltsim::ContactEvent, env_id),
        offsetof(joltsim::ContactEvent, body1),
        offsetof(joltsim::ContactEvent, body2),
        offsetof(joltsim::ContactEvent, flags),
        offsetof(joltsim::ContactEvent, px),
        offsetof(joltsim::ContactEvent, py),
        offsetof(joltsim::ContactEvent, pz),
        offsetof(joltsim::ContactEvent, nx),
        offsetof(joltsim::ContactEvent, ny),
        offsetof(joltsim::ContactEvent, nz),
        offsetof(joltsim::ContactEvent, impulse),
        offsetof(joltsim::ContactEvent, penetration));
    d["itemsize"] = sizeof(joltsim::ContactEvent);
    return np.attr("dtype")(d);
}

nb::object get_rayhit_dtype() {
    nb::module_ np = nb::module_::import_("numpy");
    nb::dict d;
    d["names"] = nb::make_tuple("body_idx", "fraction", "px", "py", "pz", "nx", "ny", "nz");
    d["formats"] = nb::make_tuple("i4", "f4", "f4", "f4", "f4", "f4", "f4", "f4");
    d["offsets"] = nb::make_tuple(
        offsetof(joltsim::RayHit, body_idx),
        offsetof(joltsim::RayHit, fraction),
        offsetof(joltsim::RayHit, px),
        offsetof(joltsim::RayHit, py),
        offsetof(joltsim::RayHit, pz),
        offsetof(joltsim::RayHit, nx),
        offsetof(joltsim::RayHit, ny),
        offsetof(joltsim::RayHit, nz));
    d["itemsize"] = sizeof(joltsim::RayHit);
    return np.attr("dtype")(d);
}

template <typename T, std::size_t Align>
nb::capsule make_shared_capsule(const std::shared_ptr<joltsim::AlignedBuffer<T, Align>>& buf) {
    auto* holder = new std::shared_ptr<joltsim::AlignedBuffer<T, Align>>(buf);
    return nb::capsule(holder, [](void* p) noexcept {
        delete static_cast<std::shared_ptr<joltsim::AlignedBuffer<T, Align>>*>(p);
    });
}

nb::object make_contact_view(
    const std::shared_ptr<joltsim::AlignedBuffer<joltsim::ContactEvent, 64>>& buf,
    nb::handle contact_dtype,
    size_t count) {
    nb::capsule owner = make_shared_capsule(buf);
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(buf ? buf->data() : nullptr);
    auto u8 = ByteArray1D(const_cast<uint8_t*>(ptr), {count * sizeof(joltsim::ContactEvent)}, owner);
    nb::object py_u8 = nb::cast(u8);
    return py_u8.attr("view")(contact_dtype).attr("reshape")(nb::make_tuple(count));
}

nb::object make_rayhit_copy_1d(nb::handle rayhit_dtype, const joltsim::RayHit* ptr, size_t count) {
    nb::module_ np = nb::module_::import_("numpy");
    nb::object arr = np.attr("empty")(count, rayhit_dtype);
    if (count > 0 && ptr != nullptr) {
        auto dst = nb::cast<nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>, nb::c_contig>>(
            arr.attr("view")(np.attr("uint8")));
        std::memcpy(dst.data(), ptr, count * sizeof(joltsim::RayHit));
    }
    return arr;
}

nb::object make_rayhit_copy_2d(nb::handle rayhit_dtype, const joltsim::RayHit* ptr, size_t n_envs, size_t n_rays) {
    nb::module_ np = nb::module_::import_("numpy");
    nb::object arr = np.attr("empty")(nb::make_tuple(n_envs, n_rays), rayhit_dtype);
    const size_t total = n_envs * n_rays;
    if (total > 0 && ptr != nullptr) {
        auto dst = nb::cast<nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>, nb::c_contig>>(
            arr.attr("reshape")(nb::make_tuple(-1)).attr("view")(np.attr("uint8")));
        std::memcpy(dst.data(), ptr, total * sizeof(joltsim::RayHit));
    }
    return arr;
}

} // namespace

static nb::dict scene_metadata_to_dict(
    const std::vector<joltsim::SceneBodyMeta>& bodies,
    const std::vector<joltsim::SceneJointMeta>& joints,
    const std::vector<joltsim::SceneSoftBodyMeta>& soft_bodies,
    const std::vector<joltsim::SiteDesc>& sites) {
    nb::list b_list;
    for (const auto& b : bodies) {
        nb::dict bd;
        bd["body_idx"] = b.body_idx;
        bd["name"] = b.name;
        bd["mass"] = b.mass;
        bd["is_static"] = b.is_static;
        bd["art_idx"] = b.art_idx;
        bd["link_idx"] = b.link_idx;
        nb::list shapes;
        for (const auto& s : b.shapes) {
            nb::dict sd;
            sd["type"] = static_cast<int>(s.type);
            sd["half_extents"] = std::vector<float>{s.half_extents[0], s.half_extents[1], s.half_extents[2]};
            sd["radius"] = s.radius;
            sd["half_height"] = s.half_height;
            sd["local_pos"] = std::vector<float>{s.local_pos[0], s.local_pos[1], s.local_pos[2]};
            sd["local_quat"] = std::vector<float>{s.local_quat[0], s.local_quat[1], s.local_quat[2], s.local_quat[3]};
            if (s.type == joltsim::ShapeType::ConvexHull || s.type == joltsim::ShapeType::Mesh) {
                sd["vertices"] = s.vertices;
                sd["indices"] = s.indices;
            }
            shapes.append(std::move(sd));
        }
        bd["shapes"] = std::move(shapes);
        b_list.append(std::move(bd));
    }

    nb::list j_list;
    for (const auto& j : joints) {
        nb::dict jd;
        jd["art_idx"] = j.art_idx;
        jd["joint_idx"] = j.joint_idx;
        jd["name"] = j.name;
        jd["type"] = static_cast<int>(j.type);
        jd["parent_body_idx"] = j.parent_body_idx;
        jd["child_body_idx"] = j.child_body_idx;
        jd["lower_limit"] = j.lower_limit;
        jd["upper_limit"] = j.upper_limit;
        jd["is_actuated"] = j.is_actuated;
        jd["ctrl_offset"] = j.ctrl_offset;
        jd["qpos_offset"] = j.qpos_offset;
        j_list.append(std::move(jd));
    }

    nb::list sb_list;
    for (const auto& sb : soft_bodies) {
        nb::dict sbd;
        sbd["sb_idx"] = sb.sb_idx;
        sbd["name"] = sb.name;
        sbd["num_vertices"] = sb.num_vertices;
        sbd["num_faces"] = sb.num_faces;
        sbd["faces"] = sb.faces;
        sb_list.append(std::move(sbd));
    }

    nb::list site_list;
    for (size_t i = 0; i < sites.size(); ++i) {
        const auto& s = sites[i];
        nb::dict sd;
        sd["site_idx"] = static_cast<uint32_t>(i);
        sd["name"] = s.name;
        sd["body_idx"] = s.body_idx;
        sd["local_pos"] = std::vector<float>{s.local_pos[0], s.local_pos[1], s.local_pos[2]};
        sd["local_quat"] = std::vector<float>{s.local_quat[0], s.local_quat[1], s.local_quat[2], s.local_quat[3]};
        site_list.append(std::move(sd));
    }

    nb::dict out;
    out["bodies"] = std::move(b_list);
    out["joints"] = std::move(j_list);
    out["soft_bodies"] = std::move(sb_list);
    out["sites"] = std::move(site_list);
    return out;
}

NB_MODULE(_core, m) {
    m.doc() = "JoltSim C++17 core bindings";

    nb::object contact_dtype = get_contact_dtype();
    nb::object rayhit_dtype = get_rayhit_dtype();
    m.attr("CONTACT_DTYPE") = contact_dtype;
    m.attr("RAY_HIT_DTYPE") = rayhit_dtype;

    nb::enum_<joltsim::ShapeType>(m, "ShapeType")
        .value("Box", joltsim::ShapeType::Box)
        .value("Sphere", joltsim::ShapeType::Sphere)
        .value("Capsule", joltsim::ShapeType::Capsule)
        .value("Cylinder", joltsim::ShapeType::Cylinder)
        .value("ConvexHull", joltsim::ShapeType::ConvexHull)
        .value("Mesh", joltsim::ShapeType::Mesh)
        .value("HeightField", joltsim::ShapeType::HeightField);

    nb::enum_<joltsim::JointType>(m, "JointType")
        .value("Revolute", joltsim::JointType::Revolute)
        .value("Continuous", joltsim::JointType::Continuous)
        .value("Prismatic", joltsim::JointType::Prismatic)
        .value("Fixed", joltsim::JointType::Fixed)
        .value("Spherical", joltsim::JointType::Spherical);

    nb::enum_<joltsim::MotorMode>(m, "MotorMode")
        .value("Off", joltsim::MotorMode::Off)
        .value("Position", joltsim::MotorMode::Position)
        .value("Velocity", joltsim::MotorMode::Velocity)
        .value("Torque", joltsim::MotorMode::Torque);

    nb::enum_<joltsim::RuntimeConstraintType>(m, "RuntimeConstraintType")
        .value("Fixed", joltsim::RuntimeConstraintType::Fixed)
        .value("Point", joltsim::RuntimeConstraintType::Point)
        .value("Hinge", joltsim::RuntimeConstraintType::Hinge)
        .value("Slider", joltsim::RuntimeConstraintType::Slider);

    nb::class_<joltsim::RuntimeConstraintDesc>(m, "RuntimeConstraintDesc")
        .def(nb::init<>())
        .def_rw("type", &joltsim::RuntimeConstraintDesc::type)
        .def_rw("body1", &joltsim::RuntimeConstraintDesc::body1)
        .def_rw("body2", &joltsim::RuntimeConstraintDesc::body2)
        .def_prop_rw("pivot1",
            [](const joltsim::RuntimeConstraintDesc& d) { return vec3_to_arr(d.pivot1); },
            [](joltsim::RuntimeConstraintDesc& d, const std::array<float, 3>& a) { arr_to_vec3(a, d.pivot1); })
        .def_prop_rw("pivot2",
            [](const joltsim::RuntimeConstraintDesc& d) { return vec3_to_arr(d.pivot2); },
            [](joltsim::RuntimeConstraintDesc& d, const std::array<float, 3>& a) { arr_to_vec3(a, d.pivot2); })
        .def_prop_rw("axis",
            [](const joltsim::RuntimeConstraintDesc& d) { return vec3_to_arr(d.axis); },
            [](joltsim::RuntimeConstraintDesc& d, const std::array<float, 3>& a) { arr_to_vec3(a, d.axis); })
        .def_rw("max_force", &joltsim::RuntimeConstraintDesc::max_force);

    nb::class_<joltsim::ClosestPointResult>(m, "ClosestPointResult")
        .def_ro("body1", &joltsim::ClosestPointResult::body1)
        .def_ro("body2", &joltsim::ClosestPointResult::body2)
        .def_prop_ro("pos1", [](const joltsim::ClosestPointResult& r) { return vec3_to_arr(r.pos1); })
        .def_prop_ro("pos2", [](const joltsim::ClosestPointResult& r) { return vec3_to_arr(r.pos2); })
        .def_prop_ro("normal", [](const joltsim::ClosestPointResult& r) { return vec3_to_arr(r.normal); })
        .def_ro("distance", &joltsim::ClosestPointResult::distance);

    nb::enum_<joltsim::SoftBendType>(m, "SoftBendType")
        .value("None", joltsim::SoftBendType::None)
        .value("Distance", joltsim::SoftBendType::Distance)
        .value("Dihedral", joltsim::SoftBendType::Dihedral);

    nb::class_<joltsim::SolverConfig>(m, "SolverConfig")
        .def(nb::init<>())
        .def_rw("num_velocity_steps", &joltsim::SolverConfig::num_velocity_steps)
        .def_rw("num_position_steps", &joltsim::SolverConfig::num_position_steps)
        .def_rw("baumgarte", &joltsim::SolverConfig::baumgarte)
        .def_rw("penetration_slop", &joltsim::SolverConfig::penetration_slop)
        .def_rw("speculative_contact_distance", &joltsim::SolverConfig::speculative_contact_distance)
        .def_rw("max_penetration_distance", &joltsim::SolverConfig::max_penetration_distance)
        .def_rw("allow_sleeping", &joltsim::SolverConfig::allow_sleeping)
        .def_rw("constraint_warm_start", &joltsim::SolverConfig::constraint_warm_start)
        .def_rw("max_bodies", &joltsim::SolverConfig::max_bodies)
        .def_rw("max_body_pairs", &joltsim::SolverConfig::max_body_pairs)
        .def_rw("max_contact_constraints", &joltsim::SolverConfig::max_contact_constraints)
        .def_rw("max_contacts", &joltsim::SolverConfig::max_contacts);

    nb::class_<joltsim::MotorConfig>(m, "MotorConfig")
        .def(nb::init<>())
        .def_rw("mode", &joltsim::MotorConfig::mode)
        .def_rw("kp", &joltsim::MotorConfig::kp)
        .def_rw("kd", &joltsim::MotorConfig::kd)
        .def_rw("max_effort", &joltsim::MotorConfig::max_effort)
        .def_rw("max_friction", &joltsim::MotorConfig::max_friction);

    nb::class_<joltsim::ShapeDesc>(m, "ShapeDesc")
        .def(nb::init<>())
        .def_rw("type", &joltsim::ShapeDesc::type)
        .def_prop_rw("half_extents",
            [](const joltsim::ShapeDesc& s) { return vec3_to_arr(s.half_extents); },
            [](joltsim::ShapeDesc& s, const std::array<float, 3>& a) { arr_to_vec3(a, s.half_extents); })
        .def_rw("radius", &joltsim::ShapeDesc::radius)
        .def_rw("half_height", &joltsim::ShapeDesc::half_height)
        .def_rw("convex_radius", &joltsim::ShapeDesc::convex_radius)
        .def_prop_rw("local_pos",
            [](const joltsim::ShapeDesc& s) { return vec3_to_arr(s.local_pos); },
            [](joltsim::ShapeDesc& s, const std::array<float, 3>& a) { arr_to_vec3(a, s.local_pos); })
        .def_prop_rw("local_quat",
            [](const joltsim::ShapeDesc& s) { return quat_to_arr(s.local_quat); },
            [](joltsim::ShapeDesc& s, const std::array<float, 4>& a) { arr_to_quat(a, s.local_quat); })
        .def_rw("vertices", &joltsim::ShapeDesc::vertices)
        .def_rw("indices", &joltsim::ShapeDesc::indices)
        .def_rw("heightfield_size", &joltsim::ShapeDesc::heightfield_size)
        .def_prop_rw("heightfield_scale",
            [](const joltsim::ShapeDesc& s) { return vec3_to_arr(s.heightfield_scale); },
            [](joltsim::ShapeDesc& s, const std::array<float, 3>& a) { arr_to_vec3(a, s.heightfield_scale); });

    nb::class_<joltsim::BodyDesc>(m, "BodyDesc")
        .def(nb::init<>())
        .def_rw("name", &joltsim::BodyDesc::name)
        .def_rw("is_static", &joltsim::BodyDesc::is_static)
        .def_rw("is_kinematic", &joltsim::BodyDesc::is_kinematic)
        .def_prop_rw("pos",
            [](const joltsim::BodyDesc& b) { return vec3_to_arr(b.pos); },
            [](joltsim::BodyDesc& b, const std::array<float, 3>& a) { arr_to_vec3(a, b.pos); })
        .def_prop_rw("quat",
            [](const joltsim::BodyDesc& b) { return quat_to_arr(b.quat); },
            [](joltsim::BodyDesc& b, const std::array<float, 4>& a) { arr_to_quat(a, b.quat); })
        .def_rw("mass", &joltsim::BodyDesc::mass)
        .def_rw("has_explicit_inertia", &joltsim::BodyDesc::has_explicit_inertia)
        .def_prop_rw("com_offset",
            [](const joltsim::BodyDesc& b) { return vec3_to_arr(b.com_offset); },
            [](joltsim::BodyDesc& b, const std::array<float, 3>& a) { arr_to_vec3(a, b.com_offset); })
        .def_prop_rw("inertia_3x3",
            [](const joltsim::BodyDesc& b) { return mat3_to_arr(b.inertia_3x3); },
            [](joltsim::BodyDesc& b, const std::array<float, 9>& a) { arr_to_mat3(a, b.inertia_3x3); })
        .def_rw("inertia_scale", &joltsim::BodyDesc::inertia_scale)
        .def_rw("min_inertia_diag", &joltsim::BodyDesc::min_inertia_diag)
        .def_rw("friction", &joltsim::BodyDesc::friction)
        .def_rw("restitution", &joltsim::BodyDesc::restitution)
        .def_rw("linear_damping", &joltsim::BodyDesc::linear_damping)
        .def_rw("angular_damping", &joltsim::BodyDesc::angular_damping)
        .def_rw("collision_shapes", &joltsim::BodyDesc::collision_shapes);

    nb::class_<joltsim::JointDesc>(m, "JointDesc")
        .def(nb::init<>())
        .def_rw("name", &joltsim::JointDesc::name)
        .def_rw("type", &joltsim::JointDesc::type)
        .def_rw("parent_link_idx", &joltsim::JointDesc::parent_link_idx)
        .def_rw("child_link_idx", &joltsim::JointDesc::child_link_idx)
        .def_prop_rw("anchor_world",
            [](const joltsim::JointDesc& j) { return vec3_to_arr(j.anchor_world); },
            [](joltsim::JointDesc& j, const std::array<float, 3>& a) { arr_to_vec3(a, j.anchor_world); })
        .def_prop_rw("axis_world",
            [](const joltsim::JointDesc& j) { return vec3_to_arr(j.axis_world); },
            [](joltsim::JointDesc& j, const std::array<float, 3>& a) { arr_to_vec3(a, j.axis_world); })
        .def_rw("lower_limit", &joltsim::JointDesc::lower_limit)
        .def_rw("upper_limit", &joltsim::JointDesc::upper_limit)
        .def_rw("velocity_steps_override", &joltsim::JointDesc::velocity_steps_override)
        .def_rw("position_steps_override", &joltsim::JointDesc::position_steps_override)
        .def_rw("motor", &joltsim::JointDesc::motor)
        .def_rw("mimic_joint_idx", &joltsim::JointDesc::mimic_joint_idx)
        .def_rw("mimic_multiplier", &joltsim::JointDesc::mimic_multiplier)
        .def_rw("mimic_offset", &joltsim::JointDesc::mimic_offset);

    nb::class_<joltsim::SiteDesc>(m, "SiteDesc")
        .def(nb::init<>())
        .def_rw("name", &joltsim::SiteDesc::name)
        .def_rw("body_idx", &joltsim::SiteDesc::body_idx)
        .def_prop_rw("local_pos",
            [](const joltsim::SiteDesc& s) { return vec3_to_arr(s.local_pos); },
            [](joltsim::SiteDesc& s, const std::array<float, 3>& a) { arr_to_vec3(a, s.local_pos); })
        .def_prop_rw("local_quat",
            [](const joltsim::SiteDesc& s) { return quat_to_arr(s.local_quat); },
            [](joltsim::SiteDesc& s, const std::array<float, 4>& a) { arr_to_quat(a, s.local_quat); });

    nb::class_<joltsim::ArticulationDesc>(m, "ArticulationDesc")
        .def(nb::init<>())
        .def_rw("links", &joltsim::ArticulationDesc::links)
        .def_rw("joints", &joltsim::ArticulationDesc::joints)
        .def_rw("disabled_collision_pairs", &joltsim::ArticulationDesc::disabled_collision_pairs)
        .def_rw("disable_adjacent_collisions", &joltsim::ArticulationDesc::disable_adjacent_collisions)
        .def_rw("fixed_base", &joltsim::ArticulationDesc::fixed_base);

    nb::class_<joltsim::SoftBodyDesc>(m, "SoftBodyDesc")
        .def(nb::init<>())
        .def_rw("name", &joltsim::SoftBodyDesc::name)
        .def_prop_rw("pos",
            [](const joltsim::SoftBodyDesc& s) { return vec3_to_arr(s.pos); },
            [](joltsim::SoftBodyDesc& s, const std::array<float, 3>& a) { arr_to_vec3(a, s.pos); })
        .def_prop_rw("quat",
            [](const joltsim::SoftBodyDesc& s) { return quat_to_arr(s.quat); },
            [](joltsim::SoftBodyDesc& s, const std::array<float, 4>& a) { arr_to_quat(a, s.quat); })
        .def_rw("vertices", &joltsim::SoftBodyDesc::vertices)
        .def_rw("inv_masses", &joltsim::SoftBodyDesc::inv_masses)
        .def_rw("faces", &joltsim::SoftBodyDesc::faces)
        .def_rw("compliance", &joltsim::SoftBodyDesc::compliance)
        .def_rw("shear_compliance", &joltsim::SoftBodyDesc::shear_compliance)
        .def_rw("bend_compliance", &joltsim::SoftBodyDesc::bend_compliance)
        .def_rw("bend_type", &joltsim::SoftBodyDesc::bend_type)
        .def_rw("num_iterations", &joltsim::SoftBodyDesc::num_iterations)
        .def_rw("linear_damping", &joltsim::SoftBodyDesc::linear_damping)
        .def_rw("friction", &joltsim::SoftBodyDesc::friction)
        .def_rw("restitution", &joltsim::SoftBodyDesc::restitution)
        .def_rw("pressure", &joltsim::SoftBodyDesc::pressure)
        .def_rw("vertex_radius", &joltsim::SoftBodyDesc::vertex_radius)
        .def_rw("faces_double_sided", &joltsim::SoftBodyDesc::faces_double_sided);

    nb::class_<joltsim::World>(m, "World")
        .def(nb::init<const joltsim::SolverConfig&, uint32_t>(),
             nb::arg("config") = joltsim::SolverConfig{}, nb::arg("num_threads") = 1)
        .def("add_ground_plane", &joltsim::World::add_ground_plane,
             nb::arg("z") = 0.0f, nb::arg("friction") = 0.8f, nb::arg("restitution") = 0.0f)
        .def("add_body", &joltsim::World::add_body, nb::arg("desc"))
        .def("add_articulation", &joltsim::World::add_articulation, nb::arg("desc"))
        .def("add_soft_body", &joltsim::World::add_soft_body, nb::arg("desc"))
        .def("soft_body_vertices", [](joltsim::World& w, uint32_t sb_idx) {
            const auto& shared = w.soft_body_vertices_shared(sb_idx);
            return FloatArray2D(shared->data(), {w.soft_body_vertex_count(sb_idx), 3}, make_shared_capsule(shared));
        }, nb::arg("sb_idx"))
        .def("soft_body_faces", [](const joltsim::World& w, uint32_t sb_idx) {
            const auto& shared = w.soft_body_faces_shared(sb_idx);
            return nb::ndarray<nb::numpy, const uint32_t, nb::ndim<2>, nb::c_contig>(
                shared->data(), {w.soft_body_face_count(sb_idx), 3}, make_shared_capsule(shared));
        }, nb::arg("sb_idx"))
        .def("set_soft_body_vertex_inv_mass", &joltsim::World::set_soft_body_vertex_inv_mass,
             nb::arg("sb_idx"), nb::arg("vert_idx"), nb::arg("inv_mass"))
        .def("set_soft_body_pressure", &joltsim::World::set_soft_body_pressure,
             nb::arg("sb_idx"), nb::arg("pressure"))
        .def_prop_ro("num_soft_bodies", &joltsim::World::num_soft_bodies)
        .def("set_gravity", &joltsim::World::set_gravity, nb::arg("x"), nb::arg("y"), nb::arg("z"))
        .def("set_solver_config", &joltsim::World::set_solver_config, nb::arg("config"))
        .def("get_solver_config", &joltsim::World::get_solver_config)
        .def("optimize_broadphase", &joltsim::World::optimize_broadphase)
        .def("step", &joltsim::World::step, nb::arg("dt"), nb::arg("substeps") = 1,
             nb::call_guard<nb::gil_scoped_release>())
        .def("reset", &joltsim::World::reset)
        .def("set_articulation_motor_config", &joltsim::World::set_articulation_motor_config,
             nb::arg("art_idx"), nb::arg("joint_idx"), nb::arg("motor"))
        .def("set_body_pose", [](joltsim::World& w, uint32_t body_idx, std::array<float, 3> pos, std::array<float, 4> quat) {
            w.set_body_pose(body_idx, pos.data(), quat.data());
        }, nb::arg("body_idx"), nb::arg("pos"), nb::arg("quat") = std::array<float, 4>{0, 0, 0, 1})
        .def("save_state", [](const joltsim::World& w) {
            std::string s;
            {
                nb::gil_scoped_release release;
                s = w.save_state();
            }
            return nb::bytes(s.data(), s.size());
        })
        .def("load_state", [](joltsim::World& w, nb::bytes data) {
            std::string buf(data.c_str(), data.size());
            nb::gil_scoped_release release;
            w.load_state(buf);
        }, nb::arg("data"))
        .def("get_scene_metadata", [](const joltsim::World& w) {
            return scene_metadata_to_dict(w.scene_bodies(), w.scene_joints(), w.scene_soft_bodies(), w.sites());
        })
        .def("body_id", &joltsim::World::body_id, nb::arg("name"))
        .def("joint_id", &joltsim::World::joint_id, nb::arg("name"))
        .def("site_id", &joltsim::World::site_id, nb::arg("name"))
        .def("add_site", &joltsim::World::add_site, nb::arg("desc"))
        .def("add_articulation_site", &joltsim::World::add_articulation_site, nb::arg("art_idx"), nb::arg("desc"))
        .def("site_body_idx", &joltsim::World::site_body_idx, nb::arg("site_idx"))
        .def("get_site_pose", [](const joltsim::World& w, uint32_t site_idx) {
            auto [p, q] = w.get_site_pose(site_idx);
            nb::module_ np = nb::module_::import_("numpy");
            return nb::make_tuple(
                np.attr("array")(std::vector<float>(p.begin(), p.end()), np.attr("float32")),
                np.attr("array")(std::vector<float>(q.begin(), q.end()), np.attr("float32")));
        }, nb::arg("site_idx"))
        .def("save_keyframe", &joltsim::World::save_keyframe, nb::arg("name"))
        .def("load_keyframe", &joltsim::World::load_keyframe, nb::arg("name"))
        .def("list_keyframes", &joltsim::World::list_keyframes)
        .def("set_mocap_pose", [](joltsim::World& w,
                                  uint32_t body_idx,
                                  const std::array<float, 3>& pos,
                                  const std::array<float, 4>& quat,
                                  float dt) {
            w.set_mocap_pose(body_idx, pos.data(), quat.data(), dt);
        }, nb::arg("body_idx"), nb::arg("pos"), nb::arg("quat"), nb::arg("dt") = 0.0f)
        .def("set_contact_pair_properties", &joltsim::World::set_contact_pair_properties,
             nb::arg("body1"), nb::arg("body2"), nb::arg("friction") = -1.0f, nb::arg("restitution") = -1.0f)
        .def("clear_contact_pair_properties", &joltsim::World::clear_contact_pair_properties,
             nb::arg("body1"), nb::arg("body2"))
        .def("apply_external_force", [](joltsim::World& w,
                                        uint32_t body_idx,
                                        const std::array<float, 3>& force,
                                        nb::object pos_obj,
                                        bool is_local) {
            const float* p_ptr = nullptr;
            std::array<float, 3> p_arr{};
            if (!pos_obj.is_none()) {
                p_arr = nb::cast<std::array<float, 3>>(pos_obj);
                p_ptr = p_arr.data();
            }
            w.apply_external_force(body_idx, force.data(), p_ptr, is_local);
        }, nb::arg("body_idx"), nb::arg("force"), nb::arg("pos") = nb::none(), nb::arg("is_local") = false)
        .def("apply_external_torque", [](joltsim::World& w,
                                         uint32_t body_idx,
                                         const std::array<float, 3>& torque,
                                         bool is_local) {
            w.apply_external_torque(body_idx, torque.data(), is_local);
        }, nb::arg("body_idx"), nb::arg("torque"), nb::arg("is_local") = false)
        .def("change_dynamics", &joltsim::World::change_dynamics,
             nb::arg("body_idx"),
             nb::arg("mass") = -1.0f,
             nb::arg("friction") = -1.0f,
             nb::arg("restitution") = -1.0f,
             nb::arg("linear_damping") = -1.0f,
             nb::arg("angular_damping") = -1.0f)
        .def("add_constraint", &joltsim::World::add_constraint, nb::arg("desc"))
        .def("remove_constraint", &joltsim::World::remove_constraint, nb::arg("constraint_id"))
        .def("get_closest_points", &joltsim::World::get_closest_points,
             nb::arg("body1"), nb::arg("body2"), nb::arg("max_dist") = 0.5f)
        .def("get_overlapping_objects", [](const joltsim::World& w,
                                           const std::array<float, 3>& aabb_min,
                                           const std::array<float, 3>& aabb_max) {
            return w.get_overlapping_objects(aabb_min.data(), aabb_max.data());
        }, nb::arg("aabb_min"), nb::arg("aabb_max"))
        .def("get_aabb", [](const joltsim::World& w, uint32_t body_idx) {
            auto [bmin, bmax] = w.get_aabb(body_idx);
            nb::module_ np = nb::module_::import_("numpy");
            return nb::make_tuple(
                np.attr("array")(std::vector<float>(bmin.begin(), bmin.end()), np.attr("float32")),
                np.attr("array")(std::vector<float>(bmax.begin(), bmax.end()), np.attr("float32")));
        }, nb::arg("body_idx"))
        .def("calculate_jacobian", [](const joltsim::World& w,
                                      uint32_t art_idx,
                                      uint32_t link_idx,
                                      nb::object local_point_obj) {
            const float* lp_ptr = nullptr;
            std::array<float, 3> lp{};
            if (!local_point_obj.is_none()) {
                lp = nb::cast<std::array<float, 3>>(local_point_obj);
                lp_ptr = lp.data();
            }
            std::vector<float> jac = w.calculate_jacobian(art_idx, link_idx, lp_ptr);
            nb::module_ np = nb::module_::import_("numpy");
            nb::object arr = np.attr("array")(jac, np.attr("float32"));
            size_t nv = jac.size() / 6;
            return arr.attr("reshape")(nb::make_tuple(6, nv));
        }, nb::arg("art_idx"), nb::arg("link_idx"), nb::arg("local_point") = nb::none())
        .def("calculate_mass_matrix", [](const joltsim::World& w, uint32_t art_idx) {
            std::vector<float> M = w.calculate_mass_matrix(art_idx);
            nb::module_ np = nb::module_::import_("numpy");
            nb::object arr = np.attr("array")(M, np.attr("float32"));
            size_t nv = static_cast<size_t>(std::sqrt(static_cast<double>(M.size())));
            return arr.attr("reshape")(nb::make_tuple(nv, nv));
        }, nb::arg("art_idx"))
        .def("calculate_inverse_dynamics", [](const joltsim::World& w,
                                              uint32_t art_idx,
                                              ConstFloatArray1D qpos,
                                              ConstFloatArray1D qvel,
                                              ConstFloatArray1D qacc) {
            const size_t nq = w.articulation_nq(art_idx);
            const size_t nv = w.articulation_nv(art_idx);
            if (qpos.shape(0) < nq || qvel.shape(0) < nv || qacc.shape(0) < nv) {
                throw std::invalid_argument("qpos must have length >= nq and qvel/qacc must have length >= nv");
            }
            return w.calculate_inverse_dynamics(art_idx, qpos.data(), qvel.data(), qacc.data());
        }, nb::arg("art_idx"), nb::arg("qpos"), nb::arg("qvel"), nb::arg("qacc"),
        "Compute full RNEA inverse dynamics tau = M(q)*qacc + C(q,qvel)*qvel + g(q).")
        .def("get_joint_ft_sensor", [](const joltsim::World& w, uint32_t art_idx) {
            std::vector<float> ft = w.get_joint_ft_sensor(art_idx);
            nb::module_ np = nb::module_::import_("numpy");
            nb::object arr = np.attr("array")(ft, np.attr("float32"));
            size_t nj = ft.size() / 6;
            return arr.attr("reshape")(nb::make_tuple(nj, 6));
        }, nb::arg("art_idx"))
        .def("get_imu", [](const joltsim::World& w, uint32_t body_idx, bool include_gravity) {
            std::vector<float> imu = w.get_imu(body_idx, include_gravity);
            nb::module_ np = nb::module_::import_("numpy");
            return np.attr("array")(imu, np.attr("float32"));
        }, nb::arg("body_idx"), nb::arg("include_gravity") = true)
        .def("set_collision_filter_pair", &joltsim::World::set_collision_filter_pair,
             nb::arg("body1"), nb::arg("body2"), nb::arg("enable"))
        .def("set_collision_filter_group_mask", &joltsim::World::set_collision_filter_group_mask,
             nb::arg("body_idx"), nb::arg("group"), nb::arg("mask"))
        .def("raycast_batch", [rayhit_dtype](nb::handle self, ConstFloatArray2D starts, ConstFloatArray2D directions, float max_dist) {
            auto& w = nb::cast<joltsim::World&>(self);
            if (starts.shape(1) != 3 || directions.shape(1) != 3 || starts.shape(0) != directions.shape(0)) {
                throw std::invalid_argument("starts and directions must have shape (M, 3)");
            }
            const uint32_t m_rays = static_cast<uint32_t>(starts.shape(0));
            const joltsim::RayHit* ptr = nullptr;
            {
                nb::gil_scoped_release release;
                ptr = w.raycast_batch(starts.data(), directions.data(), m_rays, max_dist);
            }
            return make_rayhit_copy_1d(rayhit_dtype, ptr, m_rays);
        }, nb::arg("starts"), nb::arg("directions"), nb::arg("max_dist") = 10.0f)
        .def("calculate_ik", [](const joltsim::World& w,
                                uint32_t art_idx,
                                uint32_t link_idx,
                                std::array<float, 3> target_pos,
                                std::optional<std::array<float, 4>> target_quat,
                                std::optional<ConstFloatArray1D> q_init,
                                int max_iters,
                                float tol,
                                float damping) {
            if (q_init && q_init->shape(0) < w.articulation_nq(art_idx)) {
                throw std::invalid_argument("q_init must have length >= articulation nq");
            }
            const float* tq_ptr = target_quat ? target_quat->data() : nullptr;
            const float* qi_ptr = q_init ? q_init->data() : nullptr;
            std::vector<float> res = w.calculate_ik(
                art_idx, link_idx, target_pos.data(), tq_ptr, qi_ptr, max_iters, tol, damping);
            return res;
        }, nb::arg("art_idx"), nb::arg("link_idx"), nb::arg("target_pos"),
           nb::arg("target_quat") = nb::none(), nb::arg("q_init") = nb::none(),
           nb::arg("max_iters") = 64, nb::arg("tol") = 1e-4f, nb::arg("damping") = 0.05f)
        .def("articulation_nq", &joltsim::World::articulation_nq, nb::arg("art_idx"))
        .def("articulation_nv", &joltsim::World::articulation_nv, nb::arg("art_idx"))
        .def_prop_ro("contact_count", &joltsim::World::contact_count)
        .def_prop_ro("contacts", [contact_dtype](const joltsim::World& w) {
            return make_contact_view(w.contacts_shared(), contact_dtype, w.contact_count());
        })
        .def_prop_ro("num_bodies", &joltsim::World::num_bodies)
        .def_prop_ro("num_articulations", &joltsim::World::num_articulations)
        .def_prop_ro("nq", &joltsim::World::nq)
        .def_prop_ro("nv", &joltsim::World::nv)
        .def_prop_ro("nu", &joltsim::World::nu)
        .def_prop_ro("num_joints", &joltsim::World::num_joints)
        .def_prop_ro("qpos", [](joltsim::World& w) {
            return FloatArray1D(w.qpos_data(), {w.nq()}, make_shared_capsule(w.qpos_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("qvel", [](joltsim::World& w) {
            return FloatArray1D(w.qvel_data(), {w.nv()}, make_shared_capsule(w.qvel_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("ctrl", [](joltsim::World& w) {
            return FloatArray1D(w.ctrl_data(), {w.nu()}, make_shared_capsule(w.ctrl_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("qfrc_motor", [](joltsim::World& w) {
            return FloatArray1D(w.qfrc_data(), {w.nu()}, make_shared_capsule(w.qfrc_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("joint_error", [](joltsim::World& w) {
            return FloatArray1D(w.joint_error_data(), {w.num_joints()}, make_shared_capsule(w.joint_error_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("body_pos", [](joltsim::World& w) {
            return FloatArray2D(w.body_pos_data(), {w.num_bodies(), 3}, make_shared_capsule(w.body_pos_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("body_quat", [](joltsim::World& w) {
            return FloatArray2D(w.body_quat_data(), {w.num_bodies(), 4}, make_shared_capsule(w.body_quat_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("body_linvel", [](joltsim::World& w) {
            return FloatArray2D(w.body_linvel_data(), {w.num_bodies(), 3}, make_shared_capsule(w.body_linvel_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("body_angvel", [](joltsim::World& w) {
            return FloatArray2D(w.body_angvel_data(), {w.num_bodies(), 3}, make_shared_capsule(w.body_angvel_shared()));
        }, nb::rv_policy::automatic);

    nb::class_<joltsim::VecWorld>(m, "VecWorld")
        .def(nb::init<uint32_t, uint32_t, const joltsim::SolverConfig&>(),
             nb::arg("num_envs"), nb::arg("num_threads") = 0, nb::arg("config") = joltsim::SolverConfig{})
        .def("add_ground_plane", &joltsim::VecWorld::add_ground_plane,
             nb::arg("z") = 0.0f, nb::arg("friction") = 0.8f, nb::arg("restitution") = 0.0f)
        .def("add_body", &joltsim::VecWorld::add_body, nb::arg("desc"))
        .def("add_articulation", &joltsim::VecWorld::add_articulation, nb::arg("desc"))
        .def("set_gravity", &joltsim::VecWorld::set_gravity, nb::arg("x"), nb::arg("y"), nb::arg("z"))
        .def("set_solver_config", &joltsim::VecWorld::set_solver_config, nb::arg("config"))
        .def("optimize_broadphase", &joltsim::VecWorld::optimize_broadphase)
        .def("step", &joltsim::VecWorld::step, nb::arg("dt"), nb::arg("substeps") = 1,
             nb::call_guard<nb::gil_scoped_release>())
        .def("reset_all", &joltsim::VecWorld::reset_all, nb::call_guard<nb::gil_scoped_release>())
        .def("reset_envs", [](joltsim::VecWorld& vw, UIntArray1D env_ids) {
            const uint32_t cnt = static_cast<uint32_t>(env_ids.shape(0));
            std::vector<uint32_t> ids(env_ids.data(), env_ids.data() + cnt);
            nb::gil_scoped_release release;
            vw.reset_envs(ids.data(), cnt);
        }, nb::arg("env_ids"))
        .def("set_articulation_motor_config", &joltsim::VecWorld::set_articulation_motor_config,
             nb::arg("art_idx"), nb::arg("joint_idx"), nb::arg("motor"))
        .def("set_body_poses", [](joltsim::VecWorld& vw, UIntArray1D env_ids, uint32_t body_idx,
                                  ConstFloatArray2D pos_2d, ConstFloatArray2D quat_2d) {
            const uint32_t cnt = static_cast<uint32_t>(env_ids.shape(0));
            if (pos_2d.shape(0) != cnt || pos_2d.shape(1) != 3 ||
                quat_2d.shape(0) != cnt || quat_2d.shape(1) != 4) {
                throw std::invalid_argument("pos_2d must be (K, 3) and quat_2d must be (K, 4)");
            }
            vw.set_body_poses(env_ids.data(), cnt, body_idx, pos_2d.data(), quat_2d.data());
        }, nb::arg("env_ids"), nb::arg("body_idx"), nb::arg("pos"), nb::arg("quat"))
        .def("save_state", [](const joltsim::VecWorld& vw) {
            std::vector<std::string> raw;
            {
                nb::gil_scoped_release release;
                raw = vw.save_state();
            }
            nb::list out;
            for (const auto& s : raw) {
                out.append(nb::bytes(s.data(), s.size()));
            }
            return out;
        })
        .def("load_state", [](joltsim::VecWorld& vw, nb::list states) {
            std::vector<std::string> raw;
            raw.reserve(states.size());
            for (nb::handle item : states) {
                nb::bytes b = nb::cast<nb::bytes>(item);
                raw.emplace_back(b.c_str(), b.size());
            }
            nb::gil_scoped_release release;
            vw.load_state(raw);
        }, nb::arg("states"))
        .def("get_scene_metadata", [](const joltsim::VecWorld& vw) {
            return scene_metadata_to_dict(vw.scene_bodies(), vw.scene_joints(), vw.scene_soft_bodies(), vw.sites());
        })
        .def("body_id", &joltsim::VecWorld::body_id, nb::arg("name"))
        .def("joint_id", &joltsim::VecWorld::joint_id, nb::arg("name"))
        .def("site_id", &joltsim::VecWorld::site_id, nb::arg("name"))
        .def("add_site", &joltsim::VecWorld::add_site, nb::arg("desc"))
        .def("add_articulation_site", &joltsim::VecWorld::add_articulation_site, nb::arg("art_idx"), nb::arg("desc"))
        .def("site_body_idx", &joltsim::VecWorld::site_body_idx, nb::arg("site_idx"))
        .def("get_site_pose", [](const joltsim::VecWorld& vw, uint32_t env_idx, uint32_t site_idx) {
            auto [p, q] = vw.get_site_pose(env_idx, site_idx);
            nb::module_ np = nb::module_::import_("numpy");
            return nb::make_tuple(
                np.attr("array")(std::vector<float>(p.begin(), p.end()), np.attr("float32")),
                np.attr("array")(std::vector<float>(q.begin(), q.end()), np.attr("float32")));
        }, nb::arg("env_idx"), nb::arg("site_idx"))
        .def("get_aabb", [](const joltsim::VecWorld& vw, uint32_t env_idx, uint32_t body_idx) {
            auto [bmin, bmax] = vw.get_aabb(env_idx, body_idx);
            nb::module_ np = nb::module_::import_("numpy");
            return nb::make_tuple(
                np.attr("array")(std::vector<float>(bmin.begin(), bmin.end()), np.attr("float32")),
                np.attr("array")(std::vector<float>(bmax.begin(), bmax.end()), np.attr("float32")));
        }, nb::arg("env_idx"), nb::arg("body_idx"))
        .def("save_keyframe", &joltsim::VecWorld::save_keyframe, nb::arg("name"))
        .def("load_keyframe", &joltsim::VecWorld::load_keyframe, nb::arg("name"))
        .def("list_keyframes", &joltsim::VecWorld::list_keyframes)
        .def("set_mocap_pose", [](joltsim::VecWorld& vw,
                                  uint32_t env_idx,
                                  uint32_t body_idx,
                                  const std::array<float, 3>& pos,
                                  const std::array<float, 4>& quat,
                                  float dt) {
            vw.set_mocap_pose(env_idx, body_idx, pos.data(), quat.data(), dt);
        }, nb::arg("env_idx"), nb::arg("body_idx"), nb::arg("pos"), nb::arg("quat"), nb::arg("dt") = 0.0f)
        .def("set_contact_pair_properties", &joltsim::VecWorld::set_contact_pair_properties,
             nb::arg("body1"), nb::arg("body2"), nb::arg("friction") = -1.0f, nb::arg("restitution") = -1.0f)
        .def("clear_contact_pair_properties", &joltsim::VecWorld::clear_contact_pair_properties,
             nb::arg("body1"), nb::arg("body2"))
        .def("change_dynamics", &joltsim::VecWorld::change_dynamics,
             nb::arg("env_idx"),
             nb::arg("body_idx"),
             nb::arg("mass") = -1.0f,
             nb::arg("friction") = -1.0f,
             nb::arg("restitution") = -1.0f,
             nb::arg("linear_damping") = -1.0f,
             nb::arg("angular_damping") = -1.0f)
        .def("apply_external_force", [](joltsim::VecWorld& vw,
                                        uint32_t env_idx,
                                        uint32_t body_idx,
                                        const std::array<float, 3>& force,
                                        nb::object pos_obj,
                                        bool is_local) {
            const float* p_ptr = nullptr;
            std::array<float, 3> p_arr{};
            if (!pos_obj.is_none()) {
                p_arr = nb::cast<std::array<float, 3>>(pos_obj);
                p_ptr = p_arr.data();
            }
            vw.apply_external_force(env_idx, body_idx, force.data(), p_ptr, is_local);
        }, nb::arg("env_idx"), nb::arg("body_idx"), nb::arg("force"), nb::arg("pos") = nb::none(), nb::arg("is_local") = false)
        .def("apply_external_torque", [](joltsim::VecWorld& vw,
                                         uint32_t env_idx,
                                         uint32_t body_idx,
                                         const std::array<float, 3>& torque,
                                         bool is_local) {
            vw.apply_external_torque(env_idx, body_idx, torque.data(), is_local);
        }, nb::arg("env_idx"), nb::arg("body_idx"), nb::arg("torque"), nb::arg("is_local") = false)
        .def("set_collision_filter_pair", &joltsim::VecWorld::set_collision_filter_pair,
             nb::arg("body1"), nb::arg("body2"), nb::arg("enable"))
        .def("set_collision_filter_group_mask", &joltsim::VecWorld::set_collision_filter_group_mask,
             nb::arg("body_idx"), nb::arg("group"), nb::arg("mask"))
        .def("raycast_batch", [rayhit_dtype](nb::handle self, nb::object starts_obj, nb::object dirs_obj, float max_dist) {
            auto& vw = nb::cast<joltsim::VecWorld&>(self);
            nb::module_ np = nb::module_::import_("numpy");
            nb::object s_np = np.attr("ascontiguousarray")(starts_obj, np.attr("float32"));
            nb::object d_np = np.attr("ascontiguousarray")(dirs_obj, np.attr("float32"));
            int ndim = nb::cast<int>(s_np.attr("ndim"));
            const joltsim::RayHit* ptr = nullptr;
            uint32_t m_rays = 0;

            if (ndim == 2) {
                auto starts = nb::cast<ConstFloatArray2D>(s_np);
                auto dirs = nb::cast<ConstFloatArray2D>(d_np);
                if (starts.shape(1) != 3 || dirs.shape(1) != 3 || starts.shape(0) != dirs.shape(0)) {
                    throw std::invalid_argument("starts and directions must have shape (M, 3)");
                }
                m_rays = static_cast<uint32_t>(starts.shape(0));
                nb::gil_scoped_release release;
                ptr = vw.raycast_batch(starts.data(), dirs.data(), m_rays, max_dist, false);
            } else if (ndim == 3) {
                auto starts = nb::cast<nb::ndarray<nb::numpy, const float, nb::ndim<3>, nb::c_contig>>(s_np);
                auto dirs = nb::cast<nb::ndarray<nb::numpy, const float, nb::ndim<3>, nb::c_contig>>(d_np);
                if (starts.shape(0) != vw.num_envs() || starts.shape(2) != 3 ||
                    dirs.shape(0) != vw.num_envs() || dirs.shape(2) != 3 ||
                    starts.shape(1) != dirs.shape(1)) {
                    throw std::invalid_argument("3D starts/directions must have shape (N, M, 3)");
                }
                m_rays = static_cast<uint32_t>(starts.shape(1));
                nb::gil_scoped_release release;
                ptr = vw.raycast_batch(starts.data(), dirs.data(), m_rays, max_dist, true);
            } else {
                throw std::invalid_argument("starts and directions must be 2D (M, 3) or 3D (N, M, 3)");
            }
            return make_rayhit_copy_2d(rayhit_dtype, ptr, vw.num_envs(), m_rays);
        }, nb::arg("starts"), nb::arg("directions"), nb::arg("max_dist") = 10.0f)
        .def("calculate_ik", [](const joltsim::VecWorld& vw,
                                uint32_t env_idx,
                                uint32_t art_idx,
                                uint32_t link_idx,
                                std::array<float, 3> target_pos,
                                std::optional<std::array<float, 4>> target_quat,
                                std::optional<ConstFloatArray1D> q_init,
                                int max_iters,
                                float tol,
                                float damping) {
            if (q_init && q_init->shape(0) < vw.articulation_nq(art_idx)) {
                throw std::invalid_argument("q_init must have length >= articulation nq");
            }
            const float* tq_ptr = target_quat ? target_quat->data() : nullptr;
            const float* qi_ptr = q_init ? q_init->data() : nullptr;
            return vw.calculate_ik(
                env_idx, art_idx, link_idx, target_pos.data(), tq_ptr, qi_ptr, max_iters, tol, damping);
        }, nb::arg("env_idx"), nb::arg("art_idx"), nb::arg("link_idx"), nb::arg("target_pos"),
           nb::arg("target_quat") = nb::none(), nb::arg("q_init") = nb::none(),
           nb::arg("max_iters") = 64, nb::arg("tol") = 1e-4f, nb::arg("damping") = 0.05f)
        .def("articulation_nq", &joltsim::VecWorld::articulation_nq, nb::arg("art_idx"))
        .def("articulation_nv", &joltsim::VecWorld::articulation_nv, nb::arg("art_idx"))
        .def_prop_ro("total_contact_count", &joltsim::VecWorld::total_contact_count)
        .def_prop_ro("contact_counts", [](joltsim::VecWorld& vw) {
            return UIntOutArray1D(const_cast<uint32_t*>(vw.contact_counts_data()), {vw.num_envs()}, make_shared_capsule(vw.contact_counts_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("contacts", [contact_dtype](const joltsim::VecWorld& vw) {
            return make_contact_view(vw.contacts_shared(), contact_dtype, vw.total_contact_count());
        })
        .def_prop_ro("num_envs", &joltsim::VecWorld::num_envs)
        .def_prop_ro("num_threads", &joltsim::VecWorld::num_threads)
        .def_prop_ro("num_bodies", &joltsim::VecWorld::num_bodies)
        .def_prop_ro("nq", &joltsim::VecWorld::nq)
        .def_prop_ro("nv", &joltsim::VecWorld::nv)
        .def_prop_ro("nu", &joltsim::VecWorld::nu)
        .def_prop_ro("num_joints", &joltsim::VecWorld::num_joints)
        .def_prop_ro("qpos", [](joltsim::VecWorld& vw) {
            return FloatArray2D(vw.qpos_data(), {vw.num_envs(), vw.nq()}, make_shared_capsule(vw.qpos_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("qvel", [](joltsim::VecWorld& vw) {
            return FloatArray2D(vw.qvel_data(), {vw.num_envs(), vw.nv()}, make_shared_capsule(vw.qvel_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("ctrl", [](joltsim::VecWorld& vw) {
            return FloatArray2D(vw.ctrl_data(), {vw.num_envs(), vw.nu()}, make_shared_capsule(vw.ctrl_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("qfrc_motor", [](joltsim::VecWorld& vw) {
            return FloatArray2D(vw.qfrc_data(), {vw.num_envs(), vw.nu()}, make_shared_capsule(vw.qfrc_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("joint_error", [](joltsim::VecWorld& vw) {
            return FloatArray2D(vw.joint_error_data(), {vw.num_envs(), vw.num_joints()}, make_shared_capsule(vw.joint_error_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("body_pos", [](joltsim::VecWorld& vw) {
            return FloatArray3D(vw.body_pos_data(), {vw.num_envs(), vw.num_bodies(), 3}, make_shared_capsule(vw.body_pos_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("body_quat", [](joltsim::VecWorld& vw) {
            return FloatArray3D(vw.body_quat_data(), {vw.num_envs(), vw.num_bodies(), 4}, make_shared_capsule(vw.body_quat_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("body_linvel", [](joltsim::VecWorld& vw) {
            return FloatArray3D(vw.body_linvel_data(), {vw.num_envs(), vw.num_bodies(), 3}, make_shared_capsule(vw.body_linvel_shared()));
        }, nb::rv_policy::automatic)
        .def_prop_ro("body_angvel", [](joltsim::VecWorld& vw) {
            return FloatArray3D(vw.body_angvel_data(), {vw.num_envs(), vw.num_bodies(), 3}, make_shared_capsule(vw.body_angvel_shared()));
        }, nb::rv_policy::automatic);
}
