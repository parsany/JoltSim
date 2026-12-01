diff --git a/include/joltsim/vec_world.hpp b/include/joltsim/vec_world.hpp
index 397d880..5d0fb6d 100644
--- a/include/joltsim/vec_world.hpp
+++ b/include/joltsim/vec_world.hpp
@@ -106,6 +106,7 @@ public:
     int32_t site_id(const std::string& name) const { return worlds_[0]->site_id(name); }
     uint32_t add_site(const SiteDesc& desc);
     std::pair<std::array<float, 3>, std::array<float, 4>> get_site_pose(uint32_t env_idx, uint32_t site_idx) const;
+    std::pair<std::array<float, 3>, std::array<float, 3>> get_aabb(uint32_t env_idx, uint32_t body_idx) const;
 
     // Phase 7: Keyframes, Mocap, Per-Pair Contact Overrides
     void save_keyframe(const std::string& name);
diff --git a/include/joltsim/world.hpp b/include/joltsim/world.hpp
index 4300171..62e2ca5 100644
--- a/include/joltsim/world.hpp
+++ b/include/joltsim/world.hpp
@@ -103,6 +103,7 @@ public:
 
     std::vector<ClosestPointResult> get_closest_points(uint32_t body1, uint32_t body2, float max_dist) const;
     std::vector<uint32_t> get_overlapping_objects(const float aabb_min[3], const float aabb_max[3]) const;
+    std::pair<std::array<float, 3>, std::array<float, 3>> get_aabb(uint32_t body_idx) const;
 
     std::vector<float> calculate_jacobian(uint32_t art_idx,
                                           uint32_t link_idx,
diff --git a/python/joltsim/viewer/server.py b/python/joltsim/viewer/server.py
index d0c8a4b..0b165e1 100644
--- a/python/joltsim/viewer/server.py
+++ b/python/joltsim/viewer/server.py
@@ -81,6 +81,44 @@ class ViewerServer:
         self._pick_phase = 0
         self._pick_phase_applied = 0
         self._pick_timer = 0.0
+        self._debug_lines: dict[int, tuple[float, float, float, float, float, float, float, Optional[float]]] = {}
+        self._next_debug_line_id = 0
+
+    def add_debug_line(
+        self,
+        line_from: tuple[float, float, float] | list[float] | np.ndarray,
+        line_to: tuple[float, float, float] | list[float] | np.ndarray,
+        color: tuple[float, float, float] = (1.0, 0.0, 0.0),
+        width: float = 1.0,
+        life_time: float = 0.0,
+        replace_item_unique_id: int = -1,
+    ) -> int:
+        """Add or replace a 3D debug line segment rendered in JoltSim Studio."""
+        del color, width  # Reserved for per-line styling in future protocol versions
+        with self._lock:
+            if replace_item_unique_id >= 0 and replace_item_unique_id in self._debug_lines:
+                line_id = int(replace_item_unique_id)
+            else:
+                line_id = self._next_debug_line_id
+                self._next_debug_line_id += 1
+            expires_at = (self.sim_time + float(life_time)) if life_time > 0.0 else None
+            self._debug_lines[line_id] = (
+                float(line_from[0]), float(line_from[1]), float(line_from[2]),
+                float(line_to[0]), float(line_to[1]), float(line_to[2]),
+                -2.0,
+                expires_at,
+            )
+            return line_id
+
+    def remove_debug_line(self, line_id: int) -> None:
+        """Remove a debug line by ID."""
+        with self._lock:
+            self._debug_lines.pop(int(line_id), None)
+
+    def clear_debug_lines(self) -> None:
+        """Remove all debug lines."""
+        with self._lock:
+            self._debug_lines.clear()
 
     @property
     def url(self) -> str:
@@ -210,15 +248,27 @@ class ViewerServer:
                     ]).astype(np.float32, copy=False)
 
             rays_arr = np.empty((0, 7), dtype=np.float32)
-            if self.show_rays and self.ray_provider is not None and not self.is_vec:
-                starts, dirs = self.ray_provider()
-                if starts.shape[0] > 0:
-                    hits = self.world.raycast_batch(starts, dirs, 10.0)
-                    rays_arr = np.column_stack([
-                        starts[:, 0], starts[:, 1], starts[:, 2],
-                        hits["px"], hits["py"], hits["pz"],
-                        hits["body_idx"].astype(np.float32),
-                    ]).astype(np.float32, copy=False)
+            if self.show_rays:
+                ray_parts = []
+                if self.ray_provider is not None and not self.is_vec:
+                    starts, dirs = self.ray_provider()
+                    if starts.shape[0] > 0:
+                        hits = self.world.raycast_batch(starts, dirs, 10.0)
+                        ray_parts.append(np.column_stack([
+                            starts[:, 0], starts[:, 1], starts[:, 2],
+                            hits["px"], hits["py"], hits["pz"],
+                            hits["body_idx"].astype(np.float32),
+                        ]).astype(np.float32, copy=False))
+                if self._debug_lines:
+                    expired = [lid for lid, item in self._debug_lines.items()
+                               if item[7] is not None and self.sim_time >= item[7]]
+                    for lid in expired:
+                        del self._debug_lines[lid]
+                    if self._debug_lines:
+                        dbg = np.array([item[:7] for item in self._debug_lines.values()], dtype=np.float32)
+                        ray_parts.append(dbg)
+                if ray_parts:
+                    rays_arr = np.vstack(ray_parts) if len(ray_parts) > 1 else ray_parts[0]
 
             soft_chunks = []
             num_soft_verts = 0
diff --git a/src/python/module.cpp b/src/python/module.cpp
index 0bb7658..a2cafc0 100644
--- a/src/python/module.cpp
+++ b/src/python/module.cpp
@@ -492,6 +492,13 @@ NB_MODULE(_core, m) {
                                            const std::array<float, 3>& aabb_max) {
             return w.get_overlapping_objects(aabb_min.data(), aabb_max.data());
         }, nb::arg("aabb_min"), nb::arg("aabb_max"))
+        .def("get_aabb", [](const joltsim::World& w, uint32_t body_idx) {
+            auto [bmin, bmax] = w.get_aabb(body_idx);
+            nb::module_ np = nb::module_::import_("numpy");
+            return nb::make_tuple(
+                np.attr("array")(std::vector<float>(bmin.begin(), bmin.end()), np.attr("float32")),
+                np.attr("array")(std::vector<float>(bmax.begin(), bmax.end()), np.attr("float32")));
+        }, nb::arg("body_idx"))
         .def("calculate_jacobian", [](const joltsim::World& w,
                                       uint32_t art_idx,
                                       uint32_t link_idx,
@@ -671,6 +678,13 @@ NB_MODULE(_core, m) {
                 np.attr("array")(std::vector<float>(p.begin(), p.end()), np.attr("float32")),
                 np.attr("array")(std::vector<float>(q.begin(), q.end()), np.attr("float32")));
         }, nb::arg("env_idx"), nb::arg("site_idx"))
+        .def("get_aabb", [](const joltsim::VecWorld& vw, uint32_t env_idx, uint32_t body_idx) {
+            auto [bmin, bmax] = vw.get_aabb(env_idx, body_idx);
+            nb::module_ np = nb::module_::import_("numpy");
+            return nb::make_tuple(
+                np.attr("array")(std::vector<float>(bmin.begin(), bmin.end()), np.attr("float32")),
+                np.attr("array")(std::vector<float>(bmax.begin(), bmax.end()), np.attr("float32")));
+        }, nb::arg("env_idx"), nb::arg("body_idx"))
         .def("save_keyframe", &joltsim::VecWorld::save_keyframe, nb::arg("name"))
         .def("load_keyframe", &joltsim::VecWorld::load_keyframe, nb::arg("name"))
         .def("list_keyframes", &joltsim::VecWorld::list_keyframes)
diff --git a/src/vec_world.cpp b/src/vec_world.cpp
index a832f4b..9767c34 100644
--- a/src/vec_world.cpp
+++ b/src/vec_world.cpp
@@ -451,6 +451,13 @@ std::pair<std::array<float, 3>, std::array<float, 4>> VecWorld::get_site_pose(ui
     return worlds_[env_idx]->get_site_pose(site_idx);
 }
 
+std::pair<std::array<float, 3>, std::array<float, 3>> VecWorld::get_aabb(uint32_t env_idx, uint32_t body_idx) const {
+    if (env_idx >= num_envs_) {
+        throw std::out_of_range("env_idx out of range");
+    }
+    return worlds_[env_idx]->get_aabb(body_idx);
+}
+
 void VecWorld::save_keyframe(const std::string& name) {
     for (auto& w : worlds_) {
         w->save_keyframe(name);
diff --git a/src/world.cpp b/src/world.cpp
index 8860e17..7f60bdc 100644
--- a/src/world.cpp
+++ b/src/world.cpp
@@ -1463,6 +1463,21 @@ std::vector<uint32_t> World::get_overlapping_objects(const float aabb_min[3], co
     return out;
 }
 
+std::pair<std::array<float, 3>, std::array<float, 3>> World::get_aabb(uint32_t body_idx) const {
+    if (body_idx >= body_ids_.size()) {
+        throw std::out_of_range("body_idx out of range");
+    }
+    const JPH::BodyLockRead lock(physics_system_->GetBodyLockInterface(), body_ids_[body_idx]);
+    if (!lock.Succeeded()) {
+        throw std::runtime_error("Failed to lock body for get_aabb");
+    }
+    const JPH::AABox& bounds = lock.GetBody().GetWorldSpaceBounds();
+    return {
+        {bounds.mMin.GetX(), bounds.mMin.GetY(), bounds.mMin.GetZ()},
+        {bounds.mMax.GetX(), bounds.mMax.GetY(), bounds.mMax.GetZ()}
+    };
+}
+
 std::vector<float> World::calculate_jacobian(uint32_t art_idx,
                                              uint32_t link_idx,
                                              const float* local_point) const {
diff --git a/tests/test_viewer_protocol.py b/tests/test_viewer_protocol.py
index 012cc12..11af549 100644
--- a/tests/test_viewer_protocol.py
+++ b/tests/test_viewer_protocol.py
@@ -73,3 +73,45 @@ def test_scene_metadata_and_viewer_protocol():
         asyncio.run(_check_ws())
     finally:
         srv.stop()
+
+
+def test_debug_lines_and_get_aabb():
+    import numpy as np
+
+    w = joltsim.World()
+    bd = joltsim.BodyDesc()
+    bd.mass = 1.0
+    bd.pos = [1.0, -2.0, 0.5]
+    s = joltsim.ShapeDesc()
+    s.type = joltsim.ShapeType.Box
+    s.half_extents = [0.2, 0.3, 0.4]
+    bd.collision_shapes = [s]
+    idx = w.add_body(bd)
+
+    bmin, bmax = w.get_aabb(idx)
+    assert np.allclose(bmin, [0.8, -2.3, 0.1], atol=0.05)
+    assert np.allclose(bmax, [1.2, -1.7, 0.9], atol=0.05)
+
+    vw = joltsim.VecWorld(num_envs=2, num_threads=1)
+    v_idx = vw.add_body(bd)
+    vmin, vmax = vw.get_aabb(1, v_idx)
+    assert np.allclose(vmin, [0.8, -2.3, 0.1], atol=0.05)
+    assert np.allclose(vmax, [1.2, -1.7, 0.9], atol=0.05)
+
+    srv = ViewerServer(w, host="127.0.0.1", port=0)
+    lid = srv.add_debug_line([0.0, 0.0, 0.0], [1.0, 2.0, 3.0], color=(0.0, 1.0, 0.0))
+    frame = srv._pack_frame()
+    _, _, _, _, _, _, _, _, _, _, _, nr, _ = struct.unpack("<4sIfffBB2xIIIIII", frame[:48])
+    assert nr == 1
+
+    # Replace in place
+    lid2 = srv.add_debug_line([0.0, 0.0, 0.0], [2.0, 2.0, 2.0], replace_item_unique_id=lid)
+    assert lid2 == lid
+    frame2 = srv._pack_frame()
+    _, _, _, _, _, _, _, _, _, _, _, nr2, _ = struct.unpack("<4sIfffBB2xIIIIII", frame2[:48])
+    assert nr2 == 1
+
+    srv.clear_debug_lines()
+    frame3 = srv._pack_frame()
+    _, _, _, _, _, _, _, _, _, _, _, nr3, _ = struct.unpack("<4sIfffBB2xIIIIII", frame3[:48])
+    assert nr3 == 0
