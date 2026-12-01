#include "joltsim/types.hpp"
#include "joltsim/vec_world.hpp"
#include "joltsim/world.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <array>

namespace nb = nanobind;

namespace {

using FloatArray1D = nb::ndarray<nb::numpy, float, nb::ndim<1>, nb::c_contig>;
using FloatArray2D = nb::ndarray<nb::numpy, float, nb::ndim<2>, nb::c_contig>;
using FloatArray3D = nb::ndarray<nb::numpy, float, nb::ndim<3>, nb::c_contig>;
using UIntArray1D = nb::ndarray<nb::numpy, const uint32_t, nb::ndim<1>, nb::c_contig>;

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

} // namespace

NB_MODULE(_core, m) {
    m.doc() = "JoltSim C++17 core bindings";

    nb::enum_<joltsim::ShapeType>(m, "ShapeType")
        .value("Box", joltsim::ShapeType::Box)
        .value("Sphere", joltsim::ShapeType::Sphere)
        .value("Capsule", joltsim::ShapeType::Capsule)
        .value("Cylinder", joltsim::ShapeType::Cylinder)
        .value("ConvexHull", joltsim::ShapeType::ConvexHull)
        .value("Mesh", joltsim::ShapeType::Mesh);

    nb::enum_<joltsim::JointType>(m, "JointType")
        .value("Revolute", joltsim::JointType::Revolute)
        .value("Continuous", joltsim::JointType::Continuous)
        .value("Prismatic", joltsim::JointType::Prismatic)
        .value("Fixed", joltsim::JointType::Fixed);

    nb::enum_<joltsim::MotorMode>(m, "MotorMode")
        .value("Off", joltsim::MotorMode::Off)
        .value("Position", joltsim::MotorMode::Position)
        .value("Velocity", joltsim::MotorMode::Velocity);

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
        .def_rw("max_contact_constraints", &joltsim::SolverConfig::max_contact_constraints);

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
        .def_rw("indices", &joltsim::ShapeDesc::indices);

    nb::class_<joltsim::BodyDesc>(m, "BodyDesc")
        .def(nb::init<>())
        .def_rw("name", &joltsim::BodyDesc::name)
        .def_rw("is_static", &joltsim::BodyDesc::is_static)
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
        .def_rw("motor", &joltsim::JointDesc::motor);

    nb::class_<joltsim::ArticulationDesc>(m, "ArticulationDesc")
        .def(nb::init<>())
        .def_rw("links", &joltsim::ArticulationDesc::links)
        .def_rw("joints", &joltsim::ArticulationDesc::joints)
        .def_rw("disabled_collision_pairs", &joltsim::ArticulationDesc::disabled_collision_pairs)
        .def_rw("disable_adjacent_collisions", &joltsim::ArticulationDesc::disable_adjacent_collisions)
        .def_rw("fixed_base", &joltsim::ArticulationDesc::fixed_base);

    nb::class_<joltsim::World>(m, "World")
        .def(nb::init<const joltsim::SolverConfig&, uint32_t>(),
             nb::arg("config") = joltsim::SolverConfig{}, nb::arg("num_threads") = 1)
        .def("add_ground_plane", &joltsim::World::add_ground_plane,
             nb::arg("z") = 0.0f, nb::arg("friction") = 0.8f, nb::arg("restitution") = 0.0f)
        .def("add_body", &joltsim::World::add_body, nb::arg("desc"))
        .def("add_articulation", &joltsim::World::add_articulation, nb::arg("desc"))
        .def("set_gravity", &joltsim::World::set_gravity, nb::arg("x"), nb::arg("y"), nb::arg("z"))
        .def("set_solver_config", &joltsim::World::set_solver_config, nb::arg("config"))
        .def("get_solver_config", &joltsim::World::get_solver_config)
        .def("optimize_broadphase", &joltsim::World::optimize_broadphase)
        .def("step", &joltsim::World::step, nb::arg("dt"), nb::arg("substeps") = 1,
             nb::call_guard<nb::gil_scoped_release>())
        .def("reset", &joltsim::World::reset)
        .def("set_articulation_motor_config", &joltsim::World::set_articulation_motor_config,
             nb::arg("art_idx"), nb::arg("joint_idx"), nb::arg("motor"))
        .def_prop_ro("num_bodies", &joltsim::World::num_bodies)
        .def_prop_ro("num_articulations", &joltsim::World::num_articulations)
        .def_prop_ro("nq", &joltsim::World::nq)
        .def_prop_ro("nv", &joltsim::World::nv)
        .def_prop_ro("nu", &joltsim::World::nu)
        .def_prop_ro("num_joints", &joltsim::World::num_joints)
        .def_prop_ro("qpos", [](joltsim::World& w) {
            return FloatArray1D(w.qpos_data(), {w.nq()});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("qvel", [](joltsim::World& w) {
            return FloatArray1D(w.qvel_data(), {w.nv()});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("ctrl", [](joltsim::World& w) {
            return FloatArray1D(w.ctrl_data(), {w.nu()});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("qfrc_motor", [](joltsim::World& w) {
            return FloatArray1D(w.qfrc_data(), {w.nu()});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("joint_error", [](joltsim::World& w) {
            return FloatArray1D(w.joint_error_data(), {w.num_joints()});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("body_pos", [](joltsim::World& w) {
            return FloatArray2D(w.body_pos_data(), {w.num_bodies(), 3});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("body_quat", [](joltsim::World& w) {
            return FloatArray2D(w.body_quat_data(), {w.num_bodies(), 4});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("body_linvel", [](joltsim::World& w) {
            return FloatArray2D(w.body_linvel_data(), {w.num_bodies(), 3});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("body_angvel", [](joltsim::World& w) {
            return FloatArray2D(w.body_angvel_data(), {w.num_bodies(), 3});
        }, nb::rv_policy::reference_internal);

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
        .def("reset_all", &joltsim::VecWorld::reset_all)
        .def("reset_envs", [](joltsim::VecWorld& vw, UIntArray1D env_ids) {
            vw.reset_envs(env_ids.data(), static_cast<uint32_t>(env_ids.shape(0)));
        }, nb::arg("env_ids"))
        .def("set_articulation_motor_config", &joltsim::VecWorld::set_articulation_motor_config,
             nb::arg("art_idx"), nb::arg("joint_idx"), nb::arg("motor"))
        .def_prop_ro("num_envs", &joltsim::VecWorld::num_envs)
        .def_prop_ro("num_threads", &joltsim::VecWorld::num_threads)
        .def_prop_ro("num_bodies", &joltsim::VecWorld::num_bodies)
        .def_prop_ro("nq", &joltsim::VecWorld::nq)
        .def_prop_ro("nv", &joltsim::VecWorld::nv)
        .def_prop_ro("nu", &joltsim::VecWorld::nu)
        .def_prop_ro("num_joints", &joltsim::VecWorld::num_joints)
        .def_prop_ro("qpos", [](joltsim::VecWorld& vw) {
            return FloatArray2D(vw.qpos_data(), {vw.num_envs(), vw.nq()});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("qvel", [](joltsim::VecWorld& vw) {
            return FloatArray2D(vw.qvel_data(), {vw.num_envs(), vw.nv()});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("ctrl", [](joltsim::VecWorld& vw) {
            return FloatArray2D(vw.ctrl_data(), {vw.num_envs(), vw.nu()});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("qfrc_motor", [](joltsim::VecWorld& vw) {
            return FloatArray2D(vw.qfrc_data(), {vw.num_envs(), vw.nu()});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("joint_error", [](joltsim::VecWorld& vw) {
            return FloatArray2D(vw.joint_error_data(), {vw.num_envs(), vw.num_joints()});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("body_pos", [](joltsim::VecWorld& vw) {
            return FloatArray3D(vw.body_pos_data(), {vw.num_envs(), vw.num_bodies(), 3});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("body_quat", [](joltsim::VecWorld& vw) {
            return FloatArray3D(vw.body_quat_data(), {vw.num_envs(), vw.num_bodies(), 4});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("body_linvel", [](joltsim::VecWorld& vw) {
            return FloatArray3D(vw.body_linvel_data(), {vw.num_envs(), vw.num_bodies(), 3});
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("body_angvel", [](joltsim::VecWorld& vw) {
            return FloatArray3D(vw.body_angvel_data(), {vw.num_envs(), vw.num_bodies(), 3});
        }, nb::rv_policy::reference_internal);
}
