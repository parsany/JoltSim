diff --git a/.github/workflows/wheels.yml b/.github/workflows/wheels.yml
index 65daffb..7da046b 100644
--- a/.github/workflows/wheels.yml
+++ b/.github/workflows/wheels.yml
@@ -19,6 +19,15 @@ jobs:
     steps:
       - uses: actions/checkout@v4
 
+      - uses: actions/setup-node@v4
+        with:
+          node-version: "22"
+
+      - name: Build Studio Web UI
+        run: |
+          npm --prefix web ci
+          npm --prefix web run build
+
       - name: Build wheels
         uses: pypa/cibuildwheel@v2.22
         env:
diff --git a/.gitignore b/.gitignore
index 811584a..414341e 100644
--- a/.gitignore
+++ b/.gitignore
@@ -171,3 +171,7 @@ cython_debug/
 
 # PyPI configuration file
 .pypirc
+
+# Node / Studio Web UI
+web/node_modules/
+web/tsconfig.tsbuildinfo
diff --git a/README.md b/README.md
index f16c014..520c6e0 100644
--- a/README.md
+++ b/README.md
@@ -64,3 +64,7 @@ q_sol = w.calculate_ik(0, len(model.link_names) - 3, target_pos=[0.45, 0.20, 0.4
 
 - **Stability:** Franka Panda steady-state joint anchor separation is **0.037–0.046 mm** across 0x–20x payloads; Unitree A1 10s stand+trot steady separation is **0.390 mm**.
 - **CUDA PPO (`PandaReach-v0`, 32 envs, RTX 3070 Ti):** **8,594 SPS** end-to-end (`examples/train_ppo.py`).
+
+## Roadmap
+
+See [ROADMAP.md](ROADMAP.md) for upcoming PyBullet-parity APIs, offscreen headless camera (`joltsim.camera`), ROS 2 bridge, and post-v1 Studio features.
diff --git a/ROADMAP.md b/ROADMAP.md
new file mode 100644
index 0000000..f9300e9
--- /dev/null
+++ b/ROADMAP.md
@@ -0,0 +1,44 @@
+# JoltSim Roadmap (Post-Studio v1)
+
+This document tracks capabilities intentionally deferred from **JoltSim Studio (v1)** as well as upcoming **C++ Core (PyBullet Parity)** and **Ecosystem** milestones.
+
+---
+
+## 1. PyBullet Drop-In Parity (C++ Core)
+
+- **Direct Force/Torque & Dynamics APIs:**
+  - `MotorMode::Torque` for raw torque control (beyond `Off`, `Position`, and `Velocity`).
+  - `apply_external_force` / `apply_external_torque` on rigid bodies and articulation links.
+  - `calculate_jacobian` (expose internal `src/ik.cpp` Jacobian to Python).
+  - `calculate_mass_matrix` and `calculate_inverse_dynamics` (RNEA / CRBA pass).
+- **Domain Randomization & Runtime Scene Mutation:**
+  - `change_dynamics` to randomize mass, friction, restitution, and damping per environment at reset time without rebuilding the world.
+  - Runtime `add_constraint` / `remove_constraint` (suction grippers, magnetic welds, closed kinematic loops).
+- **Terrain & Proximity Queries:**
+  - `HeightFieldShape` wrapper (`GEOM_HEIGHTFIELD`) for rough-terrain quadruped locomotion.
+  - `get_closest_points` / `get_overlapping_objects` (signed distance / proximity queries before contact).
+- **Sensors & Importers:**
+  - Full 6-axis joint force/torque sensors (beyond scalar `qfrc_motor`).
+  - IMU helper (linear acceleration + angular velocity).
+  - SDF (Simulation Description Format) importer.
+
+---
+
+## 2. Offscreen Headless Camera (`joltsim.camera`)
+
+- `get_camera_image()` returning batched **RGB**, **depth**, and **per-body segmentation masks** via headless `wgpu` (Vulkan/Metal/DX12/software fallback) or `moderngl` (EGL).
+- Optional zero-copy / pinned-memory PyTorch CUDA tensor output (`pip install joltsim[render]`) for vision-based RL.
+
+---
+
+## 3. ROS 2 Bridge (`joltsim.ros2`)
+
+- Thin optional `rclpy` bridge publishing `/joint_states`, `/tf`, `/scan` (from `raycast_batch`), and `/camera/image_raw`, while subscribing to `/joint_commands`.
+
+---
+
+## 4. JoltSim Studio UI (Deferred from v1)
+
+- **Built-in Code / Script Editor:** Webots-style in-browser IDE (deferred in favor of VS Code + Python `joltsim.viewer.launch(world)`).
+- **Drag-and-Drop Scene / URDF Authoring:** Visual scene builder (deferred in favor of URDF/MJCF/Python API).
+- **Photorealistic PBR / Raytracing Pipeline:** Heavy physically-based materials and path-traced rendering (v1 uses clean Three.js studio lighting + soft shadows).
diff --git a/include/joltsim/types.hpp b/include/joltsim/types.hpp
index eb4c27b..7060d02 100644
--- a/include/joltsim/types.hpp
+++ b/include/joltsim/types.hpp
@@ -153,4 +153,36 @@ struct SoftBodyDesc {
     bool faces_double_sided = true;
 };
 
+struct SceneBodyMeta {
+    uint32_t body_idx = 0;
+    std::string name;
+    float mass = 1.0f;
+    bool is_static = false;
+    int32_t art_idx = -1;
+    int32_t link_idx = -1;
+    std::vector<ShapeDesc> shapes;
+};
+
+struct SceneJointMeta {
+    uint32_t art_idx = 0;
+    uint32_t joint_idx = 0;
+    std::string name;
+    JointType type = JointType::Revolute;
+    uint32_t parent_body_idx = 0;
+    uint32_t child_body_idx = 0;
+    float lower_limit = -3.14159265f;
+    float upper_limit = 3.14159265f;
+    bool is_actuated = false;
+    uint32_t ctrl_offset = 0;
+    uint32_t qpos_offset = 0;
+};
+
+struct SceneSoftBodyMeta {
+    uint32_t sb_idx = 0;
+    std::string name;
+    uint32_t num_vertices = 0;
+    uint32_t num_faces = 0;
+    std::vector<uint32_t> faces;
+};
+
 } // namespace joltsim
diff --git a/include/joltsim/vec_world.hpp b/include/joltsim/vec_world.hpp
index e737311..fdff0db 100644
--- a/include/joltsim/vec_world.hpp
+++ b/include/joltsim/vec_world.hpp
@@ -76,6 +76,10 @@ public:
     uint32_t nu() const { return nu_; }
     uint32_t num_joints() const { return nj_; }
 
+    const std::vector<SceneBodyMeta>& scene_bodies() const { return worlds_[0]->scene_bodies(); }
+    const std::vector<SceneJointMeta>& scene_joints() const { return worlds_[0]->scene_joints(); }
+    const std::vector<SceneSoftBodyMeta>& scene_soft_bodies() const { return worlds_[0]->scene_soft_bodies(); }
+
     // Contiguous (N, D) 64-byte aligned buffers
     float* qpos_data() { return qpos_.data(); }
     float* qvel_data() { return qvel_.data(); }
diff --git a/include/joltsim/world.hpp b/include/joltsim/world.hpp
index cfdd72a..9adc6ef 100644
--- a/include/joltsim/world.hpp
+++ b/include/joltsim/world.hpp
@@ -86,6 +86,10 @@ public:
     uint32_t num_soft_bodies() const { return static_cast<uint32_t>(soft_bodies_.size()); }
     uint32_t num_articulations() const { return static_cast<uint32_t>(articulations_.size()); }
 
+    const std::vector<SceneBodyMeta>& scene_bodies() const { return scene_bodies_; }
+    const std::vector<SceneJointMeta>& scene_joints() const { return scene_joints_; }
+    const std::vector<SceneSoftBodyMeta>& scene_soft_bodies() const { return scene_soft_bodies_; }
+
     // Soft body accessors
     uint32_t soft_body_vertex_count(uint32_t sb_idx) const;
     uint32_t soft_body_face_count(uint32_t sb_idx) const;
@@ -177,6 +181,10 @@ private:
 
     AlignedBuffer<RayHit, 32> ray_hits_;
     uint32_t last_ray_count_ = 0;
+
+    std::vector<SceneBodyMeta> scene_bodies_;
+    std::vector<SceneJointMeta> scene_joints_;
+    std::vector<SceneSoftBodyMeta> scene_soft_bodies_;
 };
 
 } // namespace joltsim
diff --git a/pyproject.toml b/pyproject.toml
index 8d92349..213570d 100644
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -13,6 +13,7 @@ dependencies = ["numpy>=1.26"]
 
 [project.optional-dependencies]
 rl = ["gymnasium>=1.0", "torch>=2.2"]
+ui = ["websockets>=13.0"]
 
 [tool.scikit-build]
 cmake.build-type = "Release"
diff --git a/python/joltsim/viewer/__init__.py b/python/joltsim/viewer/__init__.py
new file mode 100644
index 0000000..87e6c8b
--- /dev/null
+++ b/python/joltsim/viewer/__init__.py
@@ -0,0 +1,3 @@
+from joltsim.viewer.server import ViewerServer, launch
+
+__all__ = ["ViewerServer", "launch"]
diff --git a/python/joltsim/viewer/server.py b/python/joltsim/viewer/server.py
new file mode 100644
index 0000000..4c8a758
--- /dev/null
+++ b/python/joltsim/viewer/server.py
@@ -0,0 +1,414 @@
+from __future__ import annotations
+
+import asyncio
+import json
+import mimetypes
+import struct
+import threading
+import time
+import webbrowser
+from http import HTTPStatus
+from pathlib import Path
+from typing import Any, Callable, Optional, Set
+
+import numpy as np
+
+_STATIC_DIR = Path(__file__).resolve().parent / "static"
+_HEADER_FMT = "<4sIfffBB2xIIIIII"
+_HEADER_MAGIC = b"JSV1"
+
+
+def _ensure_websockets():
+    try:
+        import websockets  # noqa: F401
+        from websockets.asyncio.server import serve  # noqa: F401
+        return serve
+    except ImportError as exc:
+        raise ImportError(
+            "joltsim.viewer requires 'websockets>=13.0'. "
+            "Install with: pip install 'joltsim[ui]'"
+        ) from exc
+
+
+class ViewerServer:
+    """Single-port HTTP + WebSocket server streaming World/VecWorld state at 60 FPS."""
+
+    def __init__(
+        self,
+        world: Any,
+        host: str = "127.0.0.1",
+        port: int = 8765,
+        dt: float = 1.0 / 60.0,
+        substeps: int = 4,
+        title: str = "JoltSim Studio",
+        ray_provider: Optional[Callable[[], tuple[np.ndarray, np.ndarray]]] = None,
+    ) -> None:
+        self.world = world
+        self.host = host
+        self.port = port
+        self.dt = float(dt)
+        self.substeps = int(substeps)
+        self.title = title
+        self.ray_provider = ray_provider
+
+        self.is_vec = hasattr(world, "num_envs")
+        self.num_envs = int(world.num_envs) if self.is_vec else 1
+        self.paused = False
+        self.speed = 1.0
+        self.sim_time = 0.0
+        self.frame_id = 0
+        self.step_requested = False
+
+        self.show_contacts = True
+        self.show_rays = True
+        self.show_soft_bodies = True
+        self.view_mode = "grid" if (self.is_vec and self.num_envs > 1) else "single"
+        self.selected_env = 0
+        self.max_grid_envs = 16
+
+        self._snapshot: Optional[Any] = None
+        self._clients: Set[Any] = set()
+        self._lock = threading.Lock()
+        self._stop_event: Optional[asyncio.Event] = None
+        self._loop: Optional[asyncio.AbstractEventLoop] = None
+        self._thread: Optional[threading.Thread] = None
+        self._actual_port = port
+
+        self._last_sps_time = time.perf_counter()
+        self._sps_steps = 0
+        self._current_sps = 0.0
+        self._step_accum = 0.0
+
+    @property
+    def url(self) -> str:
+        return f"http://{self.host}:{self._actual_port}"
+
+    def _get_metadata_json(self) -> str:
+        meta = self.world.get_scene_metadata()
+        payload = {
+            "type": "scene_metadata",
+            "title": self.title,
+            "is_vec": self.is_vec,
+            "num_envs": self.num_envs,
+            "nb": int(self.world.num_bodies),
+            "nq": int(self.world.nq),
+            "nu": int(self.world.nu),
+            "bodies": meta["bodies"],
+            "joints": meta["joints"],
+            "soft_bodies": meta["soft_bodies"],
+        }
+        return json.dumps(payload)
+
+    def _pack_frame(self) -> bytes:
+        with self._lock:
+            nb = int(self.world.num_bodies)
+            nu = int(self.world.nu)
+            env_idx = min(max(0, self.selected_env), self.num_envs - 1)
+
+            if self.is_vec:
+                stream_envs = min(self.num_envs, self.max_grid_envs) if self.view_mode == "grid" else 1
+                if self.view_mode == "grid":
+                    bpos = np.ascontiguousarray(self.world.body_pos[:stream_envs], dtype=np.float32)
+                    bquat = np.ascontiguousarray(self.world.body_quat[:stream_envs], dtype=np.float32)
+                else:
+                    bpos = np.ascontiguousarray(self.world.body_pos[env_idx : env_idx + 1], dtype=np.float32)
+                    bquat = np.ascontiguousarray(self.world.body_quat[env_idx : env_idx + 1], dtype=np.float32)
+                qpos = np.ascontiguousarray(self.world.qpos[env_idx, :nu], dtype=np.float32) if nu > 0 else np.empty(0, np.float32)
+                qfrc = np.ascontiguousarray(self.world.qfrc_motor[env_idx, :nu], dtype=np.float32) if nu > 0 else np.empty(0, np.float32)
+                jerr = self.world.joint_error[env_idx]
+            else:
+                stream_envs = 1
+                bpos = np.ascontiguousarray(self.world.body_pos, dtype=np.float32)
+                bquat = np.ascontiguousarray(self.world.body_quat, dtype=np.float32)
+                qpos = np.ascontiguousarray(self.world.qpos[:nu], dtype=np.float32) if nu > 0 else np.empty(0, np.float32)
+                qfrc = np.ascontiguousarray(self.world.qfrc_motor[:nu], dtype=np.float32) if nu > 0 else np.empty(0, np.float32)
+                jerr = self.world.joint_error
+
+            max_err_mm = float(np.max(jerr) * 1000.0) if jerr.size > 0 else 0.0
+
+            contacts_arr = np.empty((0, 7), dtype=np.float32)
+            if self.show_contacts:
+                c = self.world.contacts
+                if self.is_vec and c.shape[0] > 0:
+                    c = c[c["env_id"] == env_idx]
+                if c.shape[0] > 0:
+                    contacts_arr = np.column_stack([
+                        c["px"], c["py"], c["pz"],
+                        c["nx"], c["ny"], c["nz"],
+                        c["impulse"],
+                    ]).astype(np.float32, copy=False)
+
+            rays_arr = np.empty((0, 7), dtype=np.float32)
+            if self.show_rays and self.ray_provider is not None and not self.is_vec:
+                starts, dirs = self.ray_provider()
+                if starts.shape[0] > 0:
+                    hits = self.world.raycast_batch(starts, dirs, 10.0)
+                    rays_arr = np.column_stack([
+                        starts[:, 0], starts[:, 1], starts[:, 2],
+                        hits["px"], hits["py"], hits["pz"],
+                        hits["body_idx"].astype(np.float32),
+                    ]).astype(np.float32, copy=False)
+
+            soft_chunks = []
+            num_soft_verts = 0
+            if self.show_soft_bodies and not self.is_vec:
+                n_sb = int(self.world.num_soft_bodies)
+                for sb_idx in range(n_sb):
+                    v = np.ascontiguousarray(self.world.soft_body_vertices(sb_idx), dtype=np.float32)
+                    num_soft_verts += v.shape[0]
+                    soft_chunks.append(v.tobytes())
+
+            header = struct.pack(
+                _HEADER_FMT,
+                _HEADER_MAGIC,
+                self.frame_id,
+                float(self.sim_time),
+                float(self._current_sps),
+                float(max_err_mm),
+                1 if self.paused else 0,
+                1 if self.view_mode == "grid" else 0,
+                stream_envs,
+                nb,
+                nu,
+                int(contacts_arr.shape[0]),
+                int(rays_arr.shape[0]),
+                num_soft_verts,
+            )
+            parts = [
+                header,
+                bpos.tobytes(),
+                bquat.tobytes(),
+                qpos.tobytes(),
+                qfrc.tobytes(),
+                np.ascontiguousarray(contacts_arr, dtype=np.float32).tobytes(),
+                np.ascontiguousarray(rays_arr, dtype=np.float32).tobytes(),
+            ]
+            parts.extend(soft_chunks)
+            return b"".join(parts)
+
+    def _handle_command(self, msg: str) -> None:
+        data = json.loads(msg)
+        cmd = data.get("cmd")
+        with self._lock:
+            if cmd == "play":
+                self.paused = False
+            elif cmd == "pause":
+                self.paused = True
+            elif cmd == "step":
+                self.paused = True
+                self.step_requested = True
+            elif cmd == "reset":
+                if self.is_vec:
+                    self.world.reset_all()
+                else:
+                    self.world.reset()
+                self.sim_time = 0.0
+            elif cmd == "set_speed":
+                self.speed = max(0.1, min(8.0, float(data.get("speed", 1.0))))
+            elif cmd == "save_snapshot":
+                self._snapshot = self.world.save_state()
+            elif cmd == "load_snapshot":
+                if self._snapshot is not None:
+                    self.world.load_state(self._snapshot)
+            elif cmd == "set_ctrl":
+                idx = int(data["index"])
+                val = float(data["value"])
+                if self.is_vec:
+                    self.world.ctrl[:, idx] = val
+                else:
+                    self.world.ctrl[idx] = val
+            elif cmd == "set_ctrl_all":
+                vals = np.asarray(data["values"], dtype=np.float32)
+                if self.is_vec:
+                    self.world.ctrl[:, : vals.shape[0]] = vals
+                else:
+                    self.world.ctrl[: vals.shape[0]] = vals
+            elif cmd == "solve_ik":
+                art_idx = int(data.get("art_idx", 0))
+                link_idx = int(data.get("link_idx", 0))
+                pos = np.asarray(data["pos"], dtype=np.float32)
+                quat = data.get("quat")
+                q_arr = np.asarray(quat, dtype=np.float32) if quat is not None else None
+                if self.is_vec:
+                    q_sol = np.asarray(
+                        self.world.calculate_ik(self.selected_env, art_idx, link_idx, pos, q_arr),
+                        dtype=np.float32,
+                    )
+                    n_u = min(q_sol.shape[0], int(self.world.nu))
+                    self.world.ctrl[self.selected_env, :n_u] = q_sol[:n_u]
+                else:
+                    q_sol = np.asarray(
+                        self.world.calculate_ik(art_idx, link_idx, pos, q_arr),
+                        dtype=np.float32,
+                    )
+                    n_u = min(q_sol.shape[0], int(self.world.nu))
+                    self.world.ctrl[:n_u] = q_sol[:n_u]
+            elif cmd == "set_overlays":
+                if "contacts" in data:
+                    self.show_contacts = bool(data["contacts"])
+                if "rays" in data:
+                    self.show_rays = bool(data["rays"])
+                if "soft_bodies" in data:
+                    self.show_soft_bodies = bool(data["soft_bodies"])
+            elif cmd == "set_view_mode":
+                self.view_mode = str(data.get("mode", "single"))
+                if "env_idx" in data:
+                    self.selected_env = int(data["env_idx"])
+
+    async def _process_request(self, connection: Any, request: Any):
+        upgrade = request.headers.get("Upgrade", "")
+        if upgrade.lower() == "websocket":
+            return None
+
+        req_path = request.path.split("?", 1)[0]
+        if req_path == "/" or req_path == "":
+            req_path = "/index.html"
+        rel = req_path.lstrip("/")
+        file_path = (_STATIC_DIR / rel).resolve()
+        if not str(file_path).startswith(str(_STATIC_DIR.resolve())) or not file_path.is_file():
+            return connection.respond(HTTPStatus.NOT_FOUND, "Not Found\n")
+
+        from websockets.datastructures import Headers
+        from websockets.http11 import Response
+
+        mime, _ = mimetypes.guess_type(str(file_path))
+        hdrs = Headers([("Content-Type", mime or "application/octet-stream")])
+        return Response(HTTPStatus.OK, "OK", hdrs, file_path.read_bytes())
+
+    async def _ws_handler(self, websocket: Any) -> None:
+        self._clients.add(websocket)
+        try:
+            await websocket.send(self._get_metadata_json())
+            async for message in websocket:
+                if isinstance(message, str):
+                    self._handle_command(message)
+        except Exception:
+            pass
+        finally:
+            self._clients.discard(websocket)
+
+    async def _sim_and_broadcast_loop(self) -> None:
+        target_period = 1.0 / 60.0
+        while not self._stop_event.is_set():
+            t0 = time.perf_counter()
+            steps_this_tick = 0
+            with self._lock:
+                if self.step_requested:
+                    n_steps = 1
+                    self.step_requested = False
+                elif not self.paused:
+                    self._step_accum += self.speed
+                    n_steps = int(self._step_accum)
+                    self._step_accum -= n_steps
+                else:
+                    n_steps = 0
+
+                for _ in range(n_steps):
+                    self.world.step(self.dt, substeps=self.substeps)
+                    self.sim_time += self.dt
+                    steps_this_tick += 1
+
+            self._sps_steps += steps_this_tick * (self.num_envs if self.is_vec else 1)
+            now = time.perf_counter()
+            elapsed_sps = now - self._last_sps_time
+            if elapsed_sps >= 0.5:
+                self._current_sps = self._sps_steps / elapsed_sps
+                self._sps_steps = 0
+                self._last_sps_time = now
+
+            if self._clients:
+                self.frame_id += 1
+                frame = self._pack_frame()
+                dead = []
+                for ws in list(self._clients):
+                    try:
+                        await ws.send(frame)
+                    except Exception:
+                        dead.append(ws)
+                for ws in dead:
+                    self._clients.discard(ws)
+
+            dt_loop = time.perf_counter() - t0
+            await asyncio.sleep(max(0.001, target_period - dt_loop))
+
+    async def _run_async(self) -> None:
+        serve = _ensure_websockets()
+        self._stop_event = asyncio.Event()
+        async with serve(
+            self._ws_handler,
+            self.host,
+            self.port,
+            process_request=self._process_request,
+        ) as server:
+            sock = server.sockets[0]
+            self._actual_port = sock.getsockname()[1]
+            await self._sim_and_broadcast_loop()
+
+    def start(self, block: bool = False, open_browser: bool = False) -> "ViewerServer":
+        if block:
+            if open_browser:
+                threading.Timer(0.4, lambda: webbrowser.open(self.url)).start()
+            asyncio.run(self._run_async())
+            return self
+
+        ready = threading.Event()
+
+        def _runner():
+            self._loop = asyncio.new_event_loop()
+            asyncio.set_event_loop(self._loop)
+
+            async def _main():
+                serve = _ensure_websockets()
+                self._stop_event = asyncio.Event()
+                async with serve(
+                    self._ws_handler,
+                    self.host,
+                    self.port,
+                    process_request=self._process_request,
+                ) as server:
+                    self._actual_port = server.sockets[0].getsockname()[1]
+                    ready.set()
+                    await self._sim_and_broadcast_loop()
+
+            try:
+                self._loop.run_until_complete(_main())
+            finally:
+                self._loop.close()
+
+        self._thread = threading.Thread(target=_runner, daemon=True)
+        self._thread.start()
+        ready.wait(timeout=5.0)
+        if open_browser:
+            webbrowser.open(self.url)
+        return self
+
+    def stop(self) -> None:
+        if self._loop is not None and self._stop_event is not None:
+            self._loop.call_soon_threadsafe(self._stop_event.set)
+        if self._thread is not None:
+            self._thread.join(timeout=2.0)
+
+
+def launch(
+    world: Any,
+    host: str = "127.0.0.1",
+    port: int = 8765,
+    dt: float = 1.0 / 60.0,
+    substeps: int = 4,
+    open_browser: bool = True,
+    block: bool = True,
+    title: str = "JoltSim Studio",
+    ray_provider: Optional[Callable[[], tuple[np.ndarray, np.ndarray]]] = None,
+) -> ViewerServer:
+    """Launch JoltSim Studio in the browser for a World or VecWorld."""
+    server = ViewerServer(
+        world=world,
+        host=host,
+        port=port,
+        dt=dt,
+        substeps=substeps,
+        title=title,
+        ray_provider=ray_provider,
+    )
+    print(f"JoltSim Studio listening on http://{host}:{port}")
+    return server.start(block=block, open_browser=open_browser)
diff --git a/src/python/module.cpp b/src/python/module.cpp
index e37594b..d476833 100644
--- a/src/python/module.cpp
+++ b/src/python/module.cpp
@@ -108,6 +108,73 @@ nb::object make_rayhit_view_2d(nb::handle owner, nb::handle rayhit_dtype, const
 
 } // namespace
 
+static nb::dict scene_metadata_to_dict(
+    const std::vector<joltsim::SceneBodyMeta>& bodies,
+    const std::vector<joltsim::SceneJointMeta>& joints,
+    const std::vector<joltsim::SceneSoftBodyMeta>& soft_bodies) {
+    nb::list b_list;
+    for (const auto& b : bodies) {
+        nb::dict bd;
+        bd["body_idx"] = b.body_idx;
+        bd["name"] = b.name;
+        bd["mass"] = b.mass;
+        bd["is_static"] = b.is_static;
+        bd["art_idx"] = b.art_idx;
+        bd["link_idx"] = b.link_idx;
+        nb::list shapes;
+        for (const auto& s : b.shapes) {
+            nb::dict sd;
+            sd["type"] = static_cast<int>(s.type);
+            sd["half_extents"] = std::vector<float>{s.half_extents[0], s.half_extents[1], s.half_extents[2]};
+            sd["radius"] = s.radius;
+            sd["half_height"] = s.half_height;
+            sd["local_pos"] = std::vector<float>{s.local_pos[0], s.local_pos[1], s.local_pos[2]};
+            sd["local_quat"] = std::vector<float>{s.local_quat[0], s.local_quat[1], s.local_quat[2], s.local_quat[3]};
+            if (s.type == joltsim::ShapeType::ConvexHull || s.type == joltsim::ShapeType::Mesh) {
+                sd["vertices"] = s.vertices;
+                sd["indices"] = s.indices;
+            }
+            shapes.append(std::move(sd));
+        }
+        bd["shapes"] = std::move(shapes);
+        b_list.append(std::move(bd));
+    }
+
+    nb::list j_list;
+    for (const auto& j : joints) {
+        nb::dict jd;
+        jd["art_idx"] = j.art_idx;
+        jd["joint_idx"] = j.joint_idx;
+        jd["name"] = j.name;
+        jd["type"] = static_cast<int>(j.type);
+        jd["parent_body_idx"] = j.parent_body_idx;
+        jd["child_body_idx"] = j.child_body_idx;
+        jd["lower_limit"] = j.lower_limit;
+        jd["upper_limit"] = j.upper_limit;
+        jd["is_actuated"] = j.is_actuated;
+        jd["ctrl_offset"] = j.ctrl_offset;
+        jd["qpos_offset"] = j.qpos_offset;
+        j_list.append(std::move(jd));
+    }
+
+    nb::list sb_list;
+    for (const auto& sb : soft_bodies) {
+        nb::dict sbd;
+        sbd["sb_idx"] = sb.sb_idx;
+        sbd["name"] = sb.name;
+        sbd["num_vertices"] = sb.num_vertices;
+        sbd["num_faces"] = sb.num_faces;
+        sbd["faces"] = sb.faces;
+        sb_list.append(std::move(sbd));
+    }
+
+    nb::dict out;
+    out["bodies"] = std::move(b_list);
+    out["joints"] = std::move(j_list);
+    out["soft_bodies"] = std::move(sb_list);
+    return out;
+}
+
 NB_MODULE(_core, m) {
     m.doc() = "JoltSim C++17 core bindings";
 
@@ -296,6 +363,9 @@ NB_MODULE(_core, m) {
         .def("load_state", [](joltsim::World& w, nb::bytes data) {
             w.load_state(std::string(data.c_str(), data.size()));
         }, nb::arg("data"))
+        .def("get_scene_metadata", [](const joltsim::World& w) {
+            return scene_metadata_to_dict(w.scene_bodies(), w.scene_joints(), w.scene_soft_bodies());
+        })
         .def("raycast_batch", [rayhit_dtype](nb::handle self, ConstFloatArray2D starts, ConstFloatArray2D directions, float max_dist) {
             auto& w = nb::cast<joltsim::World&>(self);
             if (starts.shape(1) != 3 || directions.shape(1) != 3 || starts.shape(0) != directions.shape(0)) {
@@ -409,6 +479,9 @@ NB_MODULE(_core, m) {
             }
             vw.load_state(raw);
         }, nb::arg("states"))
+        .def("get_scene_metadata", [](const joltsim::VecWorld& vw) {
+            return scene_metadata_to_dict(vw.scene_bodies(), vw.scene_joints(), vw.scene_soft_bodies());
+        })
         .def("raycast_batch", [rayhit_dtype](nb::handle self, nb::object starts_obj, nb::object dirs_obj, float max_dist) {
             auto& vw = nb::cast<joltsim::VecWorld&>(self);
             nb::module_ np = nb::module_::import_("numpy");
diff --git a/src/world.cpp b/src/world.cpp
index 37a604d..c7ff859 100644
--- a/src/world.cpp
+++ b/src/world.cpp
@@ -357,6 +357,15 @@ uint32_t World::add_body(const BodyDesc& desc) {
         to_jph_quat(desc.quat),
         desc.is_static,
     });
+    scene_bodies_.push_back(SceneBodyMeta{
+        idx,
+        desc.name.empty() ? ("body_" + std::to_string(idx)) : desc.name,
+        desc.is_static ? 0.0f : desc.mass,
+        desc.is_static,
+        -1,
+        -1,
+        desc.collision_shapes,
+    });
     broadphase_dirty_ = true;
     has_initial_snapshot_ = false;
 
@@ -585,6 +594,35 @@ uint32_t World::add_articulation(const ArticulationDesc& desc) {
     total_joints_ += art.num_joints;
 
     const uint32_t art_idx = static_cast<uint32_t>(articulations_.size());
+    for (uint32_t li = 0; li < desc.links.size(); ++li) {
+        const auto& ld = desc.links[li];
+        const bool link_static = ld.is_static || (desc.fixed_base && li == 0);
+        scene_bodies_.push_back(SceneBodyMeta{
+            art.body_idx_base + li,
+            ld.name.empty() ? ("link_" + std::to_string(li)) : ld.name,
+            link_static ? 0.0f : ld.mass,
+            link_static,
+            static_cast<int32_t>(art_idx),
+            static_cast<int32_t>(li),
+            ld.collision_shapes,
+        });
+    }
+    for (uint32_t ji = 0; ji < art.joints.size(); ++ji) {
+        const auto& jr = art.joints[ji];
+        scene_joints_.push_back(SceneJointMeta{
+            art_idx,
+            ji,
+            jr.name.empty() ? ("joint_" + std::to_string(ji)) : jr.name,
+            jr.type,
+            art.body_idx_base + jr.parent_link_idx,
+            art.body_idx_base + jr.child_link_idx,
+            jr.lower_limit,
+            jr.upper_limit,
+            jr.is_actuated,
+            art.ctrl_base + jr.ctrl_offset,
+            art.qpos_base + jr.qpos_offset,
+        });
+    }
     articulations_.push_back(std::move(art));
     broadphase_dirty_ = true;
     has_initial_snapshot_ = false;
@@ -1019,6 +1057,13 @@ uint32_t World::add_soft_body(const SoftBodyDesc& desc) {
     }
 
     const uint32_t sb_idx = static_cast<uint32_t>(soft_bodies_.size());
+    SceneSoftBodyMeta sb_meta;
+    sb_meta.sb_idx = sb_idx;
+    sb_meta.name = desc.name.empty() ? ("soft_body_" + std::to_string(sb_idx)) : desc.name;
+    sb_meta.num_vertices = rt.num_vertices;
+    sb_meta.num_faces = rt.num_faces;
+    sb_meta.faces.assign(rt.faces.data(), rt.faces.data() + static_cast<size_t>(rt.num_faces) * 3);
+    scene_soft_bodies_.push_back(std::move(sb_meta));
     soft_bodies_.push_back(std::move(rt));
     broadphase_dirty_ = true;
     has_initial_snapshot_ = false;
diff --git a/tests/test_viewer_protocol.py b/tests/test_viewer_protocol.py
new file mode 100644
index 0000000..63bb9c5
--- /dev/null
+++ b/tests/test_viewer_protocol.py
@@ -0,0 +1,62 @@
+import asyncio
+import json
+import struct
+import urllib.request
+
+import joltsim
+from joltsim.viewer import ViewerServer
+import websockets
+
+
+def test_scene_metadata_and_viewer_protocol():
+    w = joltsim.World()
+    w.add_ground_plane()
+    panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
+    w.add_articulation(panda.desc)
+
+    meta = w.get_scene_metadata()
+    assert len(meta["bodies"]) == w.num_bodies
+    assert len(meta["joints"]) > 0
+    assert any(j["is_actuated"] for j in meta["joints"])
+
+    srv = ViewerServer(w, host="127.0.0.1", port=0)
+    srv.start(block=False, open_browser=False)
+    try:
+        # 1. HTTP static serving
+        with urllib.request.urlopen(srv.url + "/") as resp:
+            assert resp.status == 200
+            html = resp.read().decode("utf-8")
+            assert "JoltSim Studio" in html
+
+        # 2. WebSocket metadata + binary JSV1 frame + commands
+        async def _check_ws():
+            ws_url = srv.url.replace("http://", "ws://") + "/ws"
+            async with websockets.connect(ws_url) as ws:
+                meta_msg = json.loads(await ws.recv())
+                assert meta_msg["type"] == "scene_metadata"
+                assert meta_msg["nb"] == w.num_bodies
+
+                frame = await ws.recv()
+                assert isinstance(frame, (bytes, bytearray))
+                assert frame[:4] == b"JSV1"
+                magic, frame_id, sim_time, sps, err_mm, paused, vmode, n_envs, nb, nu, nc, nr, nsv = struct.unpack(
+                    "<4sIfffBB2xIIIIII", frame[:48]
+                )
+                assert nb == w.num_bodies
+                assert nu == w.nu
+                assert (len(frame) - 48) % 4 == 0
+
+                await ws.send(json.dumps({"cmd": "pause"}))
+                await ws.send(json.dumps({"cmd": "save_snapshot"}))
+                await ws.send(json.dumps({"cmd": "set_ctrl", "index": 0, "value": 0.25}))
+                art0_links = [b for b in meta_msg["bodies"] if b["art_idx"] == 0]
+                last_link_idx = art0_links[-1]["link_idx"]
+                await ws.send(json.dumps({"cmd": "solve_ik", "art_idx": 0, "link_idx": last_link_idx, "pos": [0.4, 0.0, 0.5]}))
+                await ws.send(json.dumps({"cmd": "set_speed", "speed": 0.5}))
+                await ws.send(json.dumps({"cmd": "step"}))
+                await ws.send(json.dumps({"cmd": "load_snapshot"}))
+                await ws.send(json.dumps({"cmd": "reset"}))
+
+        asyncio.run(_check_ws())
+    finally:
+        srv.stop()
diff --git a/web/index.html b/web/index.html
new file mode 100644
index 0000000..b070e6b
--- /dev/null
+++ b/web/index.html
@@ -0,0 +1,12 @@
+<!doctype html>
+<html lang="en" class="dark">
+  <head>
+    <meta charset="UTF-8" />
+    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
+    <title>JoltSim Studio</title>
+  </head>
+  <body class="bg-slate-950 text-slate-100 antialiased overflow-hidden select-none">
+    <div id="root"></div>
+    <script type="module" src="/src/main.tsx"></script>
+  </body>
+</html>
diff --git a/web/package.json b/web/package.json
new file mode 100644
index 0000000..3b1c8a4
--- /dev/null
+++ b/web/package.json
@@ -0,0 +1,30 @@
+{
+  "name": "joltsim-studio",
+  "private": true,
+  "version": "0.1.0",
+  "type": "module",
+  "scripts": {
+    "dev": "vite",
+    "build": "tsc -b && vite build",
+    "preview": "vite preview"
+  },
+  "dependencies": {
+    "@react-three/drei": "^9.121.4",
+    "@react-three/fiber": "^8.17.10",
+    "lucide-react": "^0.468.0",
+    "react": "^18.3.1",
+    "react-dom": "^18.3.1",
+    "three": "^0.170.0"
+  },
+  "devDependencies": {
+    "@types/react": "^18.3.12",
+    "@types/react-dom": "^18.3.1",
+    "@types/three": "^0.170.0",
+    "@vitejs/plugin-react": "^4.3.4",
+    "autoprefixer": "^10.4.20",
+    "postcss": "^8.4.49",
+    "tailwindcss": "^3.4.16",
+    "typescript": "^5.6.3",
+    "vite": "^6.0.3"
+  }
+}
diff --git a/web/postcss.config.js b/web/postcss.config.js
new file mode 100644
index 0000000..2aa7205
--- /dev/null
+++ b/web/postcss.config.js
@@ -0,0 +1,6 @@
+export default {
+  plugins: {
+    tailwindcss: {},
+    autoprefixer: {},
+  },
+};
diff --git a/web/src/App.tsx b/web/src/App.tsx
new file mode 100644
index 0000000..5d6f312
--- /dev/null
+++ b/web/src/App.tsx
@@ -0,0 +1,177 @@
+import React, { useEffect, useRef, useState } from "react";
+import { useJoltSocket } from "./hooks/useJoltSocket";
+import { TransportBar } from "./components/TransportBar";
+import { SceneTree } from "./components/SceneTree";
+import { JointControls } from "./components/JointControls";
+import { CameraPreset, Viewport3D } from "./components/Viewport3D";
+import { TelemetryHUD } from "./components/TelemetryHUD";
+
+export function App() {
+  const { connected, metadata, hudState, latestFrameRef, sendCommand } = useJoltSocket();
+  const [selectedBodyIdx, setSelectedBodyIdx] = useState<number | null>(null);
+  const [speed, setSpeed] = useState(1);
+  const [ctrlValues, setCtrlValues] = useState<number[]>([]);
+  const [showContacts, setShowContacts] = useState(true);
+  const [showRays, setShowRays] = useState(true);
+  const [showSoftWireframe, setShowSoftWireframe] = useState(false);
+  const [ikEnabled, setIkEnabled] = useState(false);
+  const [preset, setPreset] = useState<CameraPreset>("persp");
+  const [presetNonce, setPresetNonce] = useState(0);
+  const [recording, setRecording] = useState(false);
+
+  const canvasRef = useRef<HTMLCanvasElement | null>(null);
+  const recorderRef = useRef<MediaRecorder | null>(null);
+  const chunksRef = useRef<Blob[]>([]);
+
+  useEffect(() => {
+    if (metadata) {
+      setCtrlValues(new Array(metadata.nu).fill(0));
+    }
+  }, [metadata]);
+
+  const art0Links = metadata?.bodies.filter((b) => b.art_idx === 0) ?? [];
+  const selectedLink = selectedBodyIdx !== null ? metadata?.bodies[selectedBodyIdx] : undefined;
+  const ikLinkIdx =
+    selectedLink && selectedLink.art_idx === 0
+      ? selectedLink.link_idx
+      : art0Links.length > 0
+        ? art0Links[art0Links.length - 1].link_idx
+        : 0;
+
+  const handleToggleRecord = () => {
+    if (recording) {
+      recorderRef.current?.stop();
+      setRecording(false);
+      return;
+    }
+    const canvas = canvasRef.current;
+    if (!canvas) return;
+    const stream = canvas.captureStream(60);
+    const rec = new MediaRecorder(stream, { mimeType: "video/webm" });
+    chunksRef.current = [];
+    rec.ondataavailable = (e) => {
+      if (e.data.size > 0) chunksRef.current.push(e.data);
+    };
+    rec.onstop = () => {
+      const blob = new Blob(chunksRef.current, { type: "video/webm" });
+      const url = URL.createObjectURL(blob);
+      const a = document.createElement("a");
+      a.href = url;
+      a.download = `joltsim-studio-${Date.now()}.webm`;
+      a.click();
+      URL.revokeObjectURL(url);
+    };
+    rec.start();
+    recorderRef.current = rec;
+    setRecording(true);
+  };
+
+  return (
+    <div className="w-screen h-screen flex flex-col bg-slate-950 text-slate-100">
+      <TransportBar
+        title={metadata?.title ?? "JoltSim Studio"}
+        connected={connected}
+        paused={hudState.paused}
+        speed={speed}
+        isVec={metadata?.is_vec ?? false}
+        viewMode={hudState.viewMode}
+        recording={recording}
+        onPlayPause={() => sendCommand({ cmd: hudState.paused ? "play" : "pause" })}
+        onStep={() => sendCommand({ cmd: "step" })}
+        onReset={() => sendCommand({ cmd: "reset" })}
+        onSpeedChange={(s) => {
+          setSpeed(s);
+          sendCommand({ cmd: "set_speed", speed: s });
+        }}
+        onSaveSnapshot={() => sendCommand({ cmd: "save_snapshot" })}
+        onLoadSnapshot={() => sendCommand({ cmd: "load_snapshot" })}
+        onToggleViewMode={() =>
+          sendCommand({
+            cmd: "set_view_mode",
+            mode: hudState.viewMode === "grid" ? "single" : "grid",
+          })
+        }
+        onPreset={(p) => {
+          setPreset(p);
+          setPresetNonce((n) => n + 1);
+        }}
+        onToggleRecord={handleToggleRecord}
+      />
+
+      <div className="flex-1 flex min-h-0">
+        <SceneTree
+          metadata={metadata}
+          selectedBodyIdx={selectedBodyIdx}
+          onSelectBody={setSelectedBodyIdx}
+          latestFrameRef={latestFrameRef}
+        />
+
+        <main className="flex-1 relative min-w-0">
+          <Viewport3D
+            metadata={metadata}
+            latestFrameRef={latestFrameRef}
+            selectedBodyIdx={selectedBodyIdx}
+            onSelectBody={setSelectedBodyIdx}
+            showContacts={showContacts}
+            showRays={showRays}
+            showSoftWireframe={showSoftWireframe}
+            ikEnabled={ikEnabled}
+            ikLinkIdx={ikLinkIdx}
+            onSolveIK={(artIdx, linkIdx, pos) =>
+              sendCommand({ cmd: "solve_ik", art_idx: artIdx, link_idx: linkIdx, pos })
+            }
+            preset={preset}
+            presetNonce={presetNonce}
+            canvasRef={canvasRef}
+          />
+          <TelemetryHUD
+            simTime={hudState.simTime}
+            sps={hudState.sps}
+            maxJointErrorMm={hudState.maxJointErrorMm}
+            numContacts={hudState.numContacts}
+            numRays={hudState.numRays}
+            qpos0={hudState.qpos0}
+            qfrc0={hudState.qfrc0}
+            hasJoints={(metadata?.nu ?? 0) > 0}
+          />
+        </main>
+
+        <JointControls
+          metadata={metadata}
+          ctrlValues={ctrlValues}
+          onCtrlChange={(idx, val) => {
+            setCtrlValues((prev) => {
+              const next = [...prev];
+              next[idx] = val;
+              return next;
+            });
+            sendCommand({ cmd: "set_ctrl", index: idx, value: val });
+          }}
+          onZeroAll={() => {
+            const zeros = new Array(metadata?.nu ?? 0).fill(0);
+            setCtrlValues(zeros);
+            sendCommand({ cmd: "set_ctrl_all", values: zeros });
+          }}
+          ikEnabled={ikEnabled}
+          onToggleIK={() => setIkEnabled((v) => !v)}
+          showContacts={showContacts}
+          onToggleContacts={() => {
+            const next = !showContacts;
+            setShowContacts(next);
+            sendCommand({ cmd: "set_overlays", contacts: next });
+          }}
+          showRays={showRays}
+          onToggleRays={() => {
+            const next = !showRays;
+            setShowRays(next);
+            sendCommand({ cmd: "set_overlays", rays: next });
+          }}
+          showSoftWireframe={showSoftWireframe}
+          onToggleSoftWireframe={() => setShowSoftWireframe((v) => !v)}
+        />
+      </div>
+    </div>
+  );
+}
+
+export default App;
diff --git a/web/src/components/JointControls.tsx b/web/src/components/JointControls.tsx
new file mode 100644
index 0000000..9342868
--- /dev/null
+++ b/web/src/components/JointControls.tsx
@@ -0,0 +1,134 @@
+import React from "react";
+import { Crosshair, Sliders } from "lucide-react";
+import { SceneMetadata } from "../types/protocol";
+
+interface JointControlsProps {
+  metadata: SceneMetadata | null;
+  ctrlValues: number[];
+  onCtrlChange: (idx: number, val: number) => void;
+  onZeroAll: () => void;
+  ikEnabled: boolean;
+  onToggleIK: () => void;
+  showContacts: boolean;
+  onToggleContacts: () => void;
+  showRays: boolean;
+  onToggleRays: () => void;
+  showSoftWireframe: boolean;
+  onToggleSoftWireframe: () => void;
+}
+
+export const JointControls: React.FC<JointControlsProps> = ({
+  metadata,
+  ctrlValues,
+  onCtrlChange,
+  onZeroAll,
+  ikEnabled,
+  onToggleIK,
+  showContacts,
+  onToggleContacts,
+  showRays,
+  onToggleRays,
+  showSoftWireframe,
+  onToggleSoftWireframe,
+}) => {
+  const actuated = metadata?.joints.filter((j) => j.is_actuated) ?? [];
+
+  return (
+    <aside className="w-72 bg-slate-900 border-l border-slate-800 flex flex-col text-xs overflow-hidden">
+      <div className="px-3 py-2 border-b border-slate-800 font-semibold text-slate-300 flex items-center justify-between">
+        <span className="flex items-center gap-1.5">
+          <Sliders className="w-3.5 h-3.5 text-sky-400" />
+          Controls & Overlays
+        </span>
+        {actuated.length > 0 && (
+          <button
+            onClick={onZeroAll}
+            className="text-[11px] px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300"
+          >
+            Zero
+          </button>
+        )}
+      </div>
+
+      <div className="p-3 border-b border-slate-800 space-y-2">
+        <div className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold">
+          Physics Overlays
+        </div>
+        <div className="grid grid-cols-2 gap-1.5">
+          <button
+            onClick={onToggleContacts}
+            className={`px-2 py-1 rounded border text-left ${
+              showContacts
+                ? "bg-rose-500/20 border-rose-500/40 text-rose-300"
+                : "bg-slate-800 border-slate-700 text-slate-400"
+            }`}
+          >
+            Contacts
+          </button>
+          <button
+            onClick={onToggleRays}
+            className={`px-2 py-1 rounded border text-left ${
+              showRays
+                ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-300"
+                : "bg-slate-800 border-slate-700 text-slate-400"
+            }`}
+          >
+            LiDAR Rays
+          </button>
+          <button
+            onClick={onToggleSoftWireframe}
+            className={`px-2 py-1 rounded border text-left ${
+              showSoftWireframe
+                ? "bg-sky-500/20 border-sky-500/40 text-sky-300"
+                : "bg-slate-800 border-slate-700 text-slate-400"
+            }`}
+          >
+            Soft Wireframe
+          </button>
+          <button
+            onClick={onToggleIK}
+            disabled={actuated.length === 0}
+            className={`px-2 py-1 rounded border flex items-center gap-1 ${
+              ikEnabled
+                ? "bg-amber-500/20 border-amber-500/40 text-amber-300"
+                : "bg-slate-800 border-slate-700 text-slate-400 disabled:opacity-40"
+            }`}
+          >
+            <Crosshair className="w-3 h-3" /> IK Gizmo
+          </button>
+        </div>
+      </div>
+
+      <div className="flex-1 overflow-y-auto p-3 space-y-3">
+        <div className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold">
+          Joint Targets ({actuated.length})
+        </div>
+        {actuated.length === 0 && (
+          <div className="text-slate-500">No actuated joints in scene.</div>
+        )}
+        {actuated.map((j) => {
+          const val = ctrlValues[j.ctrl_offset] ?? 0;
+          const lo = Math.max(-6.28, j.lower_limit);
+          const hi = Math.min(6.28, j.upper_limit);
+          return (
+            <div key={`${j.art_idx}-${j.joint_idx}`} className="space-y-1">
+              <div className="flex justify-between text-slate-300">
+                <span className="truncate">{j.name}</span>
+                <span className="font-mono text-sky-400">{val.toFixed(2)}</span>
+              </div>
+              <input
+                type="range"
+                min={lo}
+                max={hi}
+                step={0.01}
+                value={val}
+                onChange={(e) => onCtrlChange(j.ctrl_offset, parseFloat(e.target.value))}
+                className="w-full accent-sky-500 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
+              />
+            </div>
+          );
+        })}
+      </div>
+    </aside>
+  );
+};
diff --git a/web/src/components/Overlays3D.tsx b/web/src/components/Overlays3D.tsx
new file mode 100644
index 0000000..5fa2f1e
--- /dev/null
+++ b/web/src/components/Overlays3D.tsx
@@ -0,0 +1,97 @@
+import React, { useMemo, useRef } from "react";
+import { useFrame } from "@react-three/fiber";
+import * as THREE from "three";
+import { SimFrame } from "../types/protocol";
+
+interface Overlays3DProps {
+  latestFrameRef: React.MutableRefObject<SimFrame | null>;
+  showContacts: boolean;
+  showRays: boolean;
+}
+
+const MAX_CONTACTS = 512;
+const MAX_RAYS = 512;
+
+export const Overlays3D: React.FC<Overlays3DProps> = ({
+  latestFrameRef,
+  showContacts,
+  showRays,
+}) => {
+  const contactLinesRef = useRef<THREE.LineSegments | null>(null);
+  const rayLinesRef = useRef<THREE.LineSegments | null>(null);
+
+  const contactGeo = useMemo(() => {
+    const g = new THREE.BufferGeometry();
+    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAX_CONTACTS * 6), 3));
+    g.setDrawRange(0, 0);
+    return g;
+  }, []);
+
+  const rayGeo = useMemo(() => {
+    const g = new THREE.BufferGeometry();
+    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAX_RAYS * 6), 3));
+    g.setDrawRange(0, 0);
+    return g;
+  }, []);
+
+  useFrame(() => {
+    const frame = latestFrameRef.current;
+    if (!frame) return;
+
+    if (showContacts && contactLinesRef.current) {
+      const n = Math.min(frame.numContacts, MAX_CONTACTS);
+      const attr = contactGeo.getAttribute("position") as THREE.BufferAttribute;
+      const arr = attr.array as Float32Array;
+      for (let i = 0; i < n; i++) {
+        const off = i * 7;
+        const px = frame.contacts[off];
+        const py = frame.contacts[off + 1];
+        const pz = frame.contacts[off + 2];
+        const nx = frame.contacts[off + 3];
+        const ny = frame.contacts[off + 4];
+        const nz = frame.contacts[off + 5];
+        const imp = Math.min(0.4, Math.max(0.05, frame.contacts[off + 6] * 0.02));
+        arr[i * 6 + 0] = px;
+        arr[i * 6 + 1] = py;
+        arr[i * 6 + 2] = pz;
+        arr[i * 6 + 3] = px + nx * imp;
+        arr[i * 6 + 4] = py + ny * imp;
+        arr[i * 6 + 5] = pz + nz * imp;
+      }
+      attr.needsUpdate = true;
+      contactGeo.setDrawRange(0, n * 2);
+    } else {
+      contactGeo.setDrawRange(0, 0);
+    }
+
+    if (showRays && rayLinesRef.current) {
+      const n = Math.min(frame.numRays, MAX_RAYS);
+      const attr = rayGeo.getAttribute("position") as THREE.BufferAttribute;
+      const arr = attr.array as Float32Array;
+      for (let i = 0; i < n; i++) {
+        const off = i * 7;
+        arr[i * 6 + 0] = frame.rays[off];
+        arr[i * 6 + 1] = frame.rays[off + 1];
+        arr[i * 6 + 2] = frame.rays[off + 2];
+        arr[i * 6 + 3] = frame.rays[off + 3];
+        arr[i * 6 + 4] = frame.rays[off + 4];
+        arr[i * 6 + 5] = frame.rays[off + 5];
+      }
+      attr.needsUpdate = true;
+      rayGeo.setDrawRange(0, n * 2);
+    } else {
+      rayGeo.setDrawRange(0, 0);
+    }
+  });
+
+  return (
+    <group>
+      <lineSegments ref={contactLinesRef} geometry={contactGeo}>
+        <lineBasicMaterial color="#ef4444" />
+      </lineSegments>
+      <lineSegments ref={rayLinesRef} geometry={rayGeo}>
+        <lineBasicMaterial color="#22c55e" />
+      </lineSegments>
+    </group>
+  );
+};
diff --git a/web/src/components/SceneMeshes.tsx b/web/src/components/SceneMeshes.tsx
new file mode 100644
index 0000000..d891d99
--- /dev/null
+++ b/web/src/components/SceneMeshes.tsx
@@ -0,0 +1,222 @@
+import React, { useMemo, useRef } from "react";
+import { useFrame } from "@react-three/fiber";
+import * as THREE from "three";
+import { ConvexGeometry } from "three/examples/jsm/geometries/ConvexGeometry.js";
+import { BodyMeta, SceneMetadata, ShapeMeta, SimFrame } from "../types/protocol";
+
+function buildShapeGeometry(shape: ShapeMeta): THREE.BufferGeometry {
+  switch (shape.type) {
+    case 0: {
+      // Box
+      const [hx, hy, hz] = shape.half_extents;
+      return new THREE.BoxGeometry(hx * 2, hy * 2, hz * 2);
+    }
+    case 1: {
+      // Sphere
+      return new THREE.SphereGeometry(shape.radius, 24, 16);
+    }
+    case 2: {
+      // Capsule (Z-aligned in JoltSim)
+      const g = new THREE.CapsuleGeometry(shape.radius, shape.half_height * 2, 10, 20);
+      g.rotateX(Math.PI / 2);
+      return g;
+    }
+    case 3: {
+      // Cylinder (Z-aligned in JoltSim)
+      const g = new THREE.CylinderGeometry(shape.radius, shape.radius, shape.half_height * 2, 24);
+      g.rotateX(Math.PI / 2);
+      return g;
+    }
+    case 4: {
+      // ConvexHull
+      if (shape.vertices && shape.vertices.length >= 12) {
+        const pts: THREE.Vector3[] = [];
+        for (let i = 0; i + 2 < shape.vertices.length; i += 3) {
+          pts.push(new THREE.Vector3(shape.vertices[i], shape.vertices[i + 1], shape.vertices[i + 2]));
+        }
+        if (pts.length >= 4) {
+          return new ConvexGeometry(pts);
+        }
+      }
+      return new THREE.BoxGeometry(0.05, 0.05, 0.05);
+    }
+    case 5: {
+      // Mesh
+      const g = new THREE.BufferGeometry();
+      if (shape.vertices && shape.vertices.length >= 9) {
+        g.setAttribute("position", new THREE.Float32BufferAttribute(shape.vertices, 3));
+        if (shape.indices && shape.indices.length >= 3) {
+          g.setIndex(shape.indices);
+        }
+        g.computeVertexNormals();
+      }
+      return g;
+    }
+    default:
+      return new THREE.BoxGeometry(0.1, 0.1, 0.1);
+  }
+}
+
+function bodyColor(body: BodyMeta, selected: boolean): string {
+  if (selected) return "#38bdf8";
+  if (body.name === "ground") return "#1e293b";
+  if (body.art_idx >= 0) {
+    return body.link_idx % 2 === 0 ? "#e2e8f0" : "#94a3b8";
+  }
+  return body.is_static ? "#475569" : "#f59e0b";
+}
+
+interface SceneMeshesProps {
+  metadata: SceneMetadata;
+  latestFrameRef: React.MutableRefObject<SimFrame | null>;
+  selectedBodyIdx: number | null;
+  onSelectBody: (idx: number) => void;
+  showSoftWireframe: boolean;
+}
+
+export const SceneMeshes: React.FC<SceneMeshesProps> = ({
+  metadata,
+  latestFrameRef,
+  selectedBodyIdx,
+  onSelectBody,
+  showSoftWireframe,
+}) => {
+  const groupRefs = useRef<(THREE.Group | null)[]>([]);
+  const softGeoRefs = useRef<(THREE.BufferGeometry | null)[]>([]);
+
+  const bodyGeometries = useMemo(() => {
+    return metadata.bodies.map((b) =>
+      b.shapes.map((s) => ({
+        geometry: buildShapeGeometry(s),
+        localPos: s.local_pos,
+        localQuat: s.local_quat,
+      }))
+    );
+  }, [metadata]);
+
+  const softGeometries = useMemo(() => {
+    return metadata.soft_bodies.map((sb) => {
+      const g = new THREE.BufferGeometry();
+      const pos = new Float32Array(sb.num_vertices * 3);
+      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
+      g.setIndex(sb.faces);
+      return g;
+    });
+  }, [metadata]);
+
+  useFrame(() => {
+    const frame = latestFrameRef.current;
+    if (!frame) return;
+
+    const nb = frame.nb;
+    const nEnvs = frame.viewMode === "grid" ? frame.numEnvsStreamed : 1;
+    const cols = Math.ceil(Math.sqrt(nEnvs));
+    const spacing = 2.4;
+
+    // Update rigid bodies (env 0 in single mode, or tiled grid)
+    for (let e = 0; e < nEnvs; e++) {
+      const ox = nEnvs > 1 ? ((e % cols) - (cols - 1) / 2) * spacing : 0;
+      const oy = nEnvs > 1 ? (Math.floor(e / cols) - (Math.ceil(nEnvs / cols) - 1) / 2) * spacing : 0;
+
+      for (let b = 0; b < nb; b++) {
+        const refIdx = e * nb + b;
+        const grp = groupRefs.current[refIdx];
+        if (!grp) continue;
+        const pOff = (e * nb + b) * 3;
+        const qOff = (e * nb + b) * 4;
+        const isGround = metadata.bodies[b]?.name === "ground";
+        grp.position.set(
+          frame.bodyPos[pOff] + (isGround ? 0 : ox),
+          frame.bodyPos[pOff + 1] + (isGround ? 0 : oy),
+          frame.bodyPos[pOff + 2]
+        );
+        grp.quaternion.set(
+          frame.bodyQuat[qOff],
+          frame.bodyQuat[qOff + 1],
+          frame.bodyQuat[qOff + 2],
+          frame.bodyQuat[qOff + 3]
+        );
+      }
+    }
+
+    // Update soft bodies
+    let vCursor = 0;
+    for (let s = 0; s < metadata.soft_bodies.length; s++) {
+      const sb = metadata.soft_bodies[s];
+      const geo = softGeoRefs.current[s];
+      if (!geo) continue;
+      const count = sb.num_vertices * 3;
+      if (vCursor + count <= frame.softVerts.length) {
+        const attr = geo.getAttribute("position") as THREE.BufferAttribute;
+        (attr.array as Float32Array).set(frame.softVerts.subarray(vCursor, vCursor + count));
+        attr.needsUpdate = true;
+        geo.computeVertexNormals();
+      }
+      vCursor += count;
+    }
+  });
+
+  const maxEnvs = metadata.is_vec ? Math.min(metadata.num_envs, 16) : 1;
+
+  return (
+    <group>
+      {Array.from({ length: maxEnvs }).map((_, envIdx) =>
+        metadata.bodies.map((body, bIdx) => {
+          if (envIdx > 0 && body.name === "ground") return null;
+          const refIdx = envIdx * metadata.nb + bIdx;
+          const isGround = body.name === "ground";
+          const color = bodyColor(body, selectedBodyIdx === bIdx && envIdx === 0);
+          return (
+            <group
+              key={`${envIdx}-${bIdx}`}
+              ref={(el) => {
+                groupRefs.current[refIdx] = el;
+              }}
+              onClick={(e) => {
+                e.stopPropagation();
+                onSelectBody(bIdx);
+              }}
+            >
+              {bodyGeometries[bIdx]?.map((sg, sIdx) => (
+                <mesh
+                  key={sIdx}
+                  geometry={sg.geometry}
+                  position={sg.localPos}
+                  quaternion={sg.localQuat}
+                  castShadow={!isGround}
+                  receiveShadow
+                >
+                  <meshStandardMaterial
+                    color={color}
+                    roughness={isGround ? 0.9 : 0.45}
+                    metalness={isGround ? 0.05 : 0.25}
+                  />
+                </mesh>
+              ))}
+            </group>
+          );
+        })
+      )}
+
+      {metadata.soft_bodies.map((sb, sIdx) => (
+        <mesh
+          key={`sb-${sb.sb_idx}`}
+          geometry={softGeometries[sIdx]}
+          ref={(el) => {
+            softGeoRefs.current[sIdx] = el ? el.geometry : null;
+          }}
+          castShadow
+          receiveShadow
+        >
+          <meshStandardMaterial
+            color="#38bdf8"
+            roughness={0.5}
+            metalness={0.1}
+            side={THREE.DoubleSide}
+            wireframe={showSoftWireframe}
+          />
+        </mesh>
+      ))}
+    </group>
+  );
+};
diff --git a/web/src/components/SceneTree.tsx b/web/src/components/SceneTree.tsx
new file mode 100644
index 0000000..b7e008d
--- /dev/null
+++ b/web/src/components/SceneTree.tsx
@@ -0,0 +1,83 @@
+import React from "react";
+import { Box, ChevronRight, Layers } from "lucide-react";
+import { SceneMetadata, SimFrame } from "../types/protocol";
+
+interface SceneTreeProps {
+  metadata: SceneMetadata | null;
+  selectedBodyIdx: number | null;
+  onSelectBody: (idx: number) => void;
+  latestFrameRef: React.MutableRefObject<SimFrame | null>;
+}
+
+export const SceneTree: React.FC<SceneTreeProps> = ({
+  metadata,
+  selectedBodyIdx,
+  onSelectBody,
+  latestFrameRef,
+}) => {
+  if (!metadata) {
+    return (
+      <aside className="w-64 bg-slate-900 border-r border-slate-800 p-3 text-xs text-slate-400">
+        Connecting to JoltSim...
+      </aside>
+    );
+  }
+
+  const selectedBody = selectedBodyIdx !== null ? metadata.bodies[selectedBodyIdx] : null;
+  const frame = latestFrameRef.current;
+  let posText = "—";
+  if (selectedBody && frame && selectedBodyIdx !== null) {
+    const o = selectedBodyIdx * 3;
+    if (o + 2 < frame.bodyPos.length) {
+      posText = `${frame.bodyPos[o].toFixed(3)}, ${frame.bodyPos[o + 1].toFixed(3)}, ${frame.bodyPos[o + 2].toFixed(3)}`;
+    }
+  }
+
+  return (
+    <aside className="w-64 bg-slate-900 border-r border-slate-800 flex flex-col text-xs overflow-hidden">
+      <div className="px-3 py-2 border-b border-slate-800 font-semibold text-slate-300 flex items-center gap-1.5">
+        <Layers className="w-3.5 h-3.5 text-sky-400" />
+        Scene Tree ({metadata.nb} bodies)
+      </div>
+
+      <div className="flex-1 overflow-y-auto p-2 space-y-1">
+        {metadata.bodies.map((b) => (
+          <button
+            key={b.body_idx}
+            onClick={() => onSelectBody(b.body_idx)}
+            className={`w-full text-left px-2 py-1 rounded flex items-center justify-between ${
+              selectedBodyIdx === b.body_idx
+                ? "bg-sky-600/20 text-sky-300 border border-sky-500/40"
+                : "hover:bg-slate-800 text-slate-300"
+            }`}
+          >
+            <span className="flex items-center gap-1.5 truncate">
+              <Box className="w-3 h-3 shrink-0 text-slate-400" />
+              <span className="truncate">{b.name}</span>
+            </span>
+            <ChevronRight className="w-3 h-3 text-slate-500 shrink-0" />
+          </button>
+        ))}
+
+        {metadata.soft_bodies.map((sb) => (
+          <div
+            key={`sb-${sb.sb_idx}`}
+            className="px-2 py-1 rounded bg-sky-950/40 text-sky-300 flex items-center justify-between"
+          >
+            <span className="truncate">{sb.name} (soft)</span>
+            <span className="text-[10px] text-slate-400">{sb.num_vertices}v</span>
+          </div>
+        ))}
+      </div>
+
+      {selectedBody && (
+        <div className="p-3 border-t border-slate-800 bg-slate-950/60 space-y-1">
+          <div className="font-semibold text-slate-200 truncate">{selectedBody.name}</div>
+          <div className="text-slate-400">Mass: {selectedBody.mass.toFixed(3)} kg</div>
+          <div className="text-slate-400 font-mono text-[11px]">Pos: {posText}</div>
+          <div className="text-slate-400">Shapes: {selectedBody.shapes.length}</div>
+        </div>
+      )}
+    </aside>
+  );
+};
diff --git a/web/src/components/TelemetryHUD.tsx b/web/src/components/TelemetryHUD.tsx
new file mode 100644
index 0000000..742b283
--- /dev/null
+++ b/web/src/components/TelemetryHUD.tsx
@@ -0,0 +1,107 @@
+import React, { useEffect, useRef, useState } from "react";
+
+interface TelemetryHUDProps {
+  simTime: number;
+  sps: number;
+  maxJointErrorMm: number;
+  numContacts: number;
+  numRays: number;
+  qpos0: number;
+  qfrc0: number;
+  hasJoints: boolean;
+}
+
+function buildSparklinePath(values: number[], width: number, height: number): string {
+  if (values.length < 2) return "";
+  let min = values[0];
+  let max = values[0];
+  for (const v of values) {
+    if (v < min) min = v;
+    if (v > max) max = v;
+  }
+  const span = Math.max(1e-4, max - min);
+  return values
+    .map((v, i) => {
+      const x = (i / (values.length - 1)) * width;
+      const y = height - ((v - min) / span) * (height - 4) - 2;
+      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
+    })
+    .join(" ");
+}
+
+export const TelemetryHUD: React.FC<TelemetryHUDProps> = ({
+  simTime,
+  sps,
+  maxJointErrorMm,
+  numContacts,
+  numRays,
+  qpos0,
+  qfrc0,
+  hasJoints,
+}) => {
+  const qposHistRef = useRef<number[]>([]);
+  const qfrcHistRef = useRef<number[]>([]);
+  const [, setTick] = useState(0);
+
+  useEffect(() => {
+    if (!hasJoints) return;
+    qposHistRef.current.push(qpos0);
+    qfrcHistRef.current.push(qfrc0);
+    if (qposHistRef.current.length > 60) qposHistRef.current.shift();
+    if (qfrcHistRef.current.length > 60) qfrcHistRef.current.shift();
+    setTick((t) => t + 1);
+  }, [simTime, qpos0, qfrc0, hasJoints]);
+
+  return (
+    <div className="pointer-events-none absolute top-3 left-3 flex flex-col gap-2 text-[11px] font-mono">
+      <div className="flex flex-wrap gap-2">
+        <div className="px-2.5 py-1 rounded bg-slate-900/85 border border-slate-700/70 text-slate-200 backdrop-blur">
+          SPS: <span className="text-emerald-400 font-semibold">{sps.toFixed(0)}</span>
+        </div>
+        <div className="px-2.5 py-1 rounded bg-slate-900/85 border border-slate-700/70 text-slate-200 backdrop-blur">
+          t: <span className="text-sky-400">{simTime.toFixed(2)}s</span>
+        </div>
+        <div className="px-2.5 py-1 rounded bg-slate-900/85 border border-slate-700/70 text-slate-200 backdrop-blur">
+          Joint Err: <span className="text-amber-400">{maxJointErrorMm.toFixed(2)} mm</span>
+        </div>
+        <div className="px-2.5 py-1 rounded bg-slate-900/85 border border-slate-700/70 text-slate-200 backdrop-blur">
+          Contacts: <span className="text-rose-400">{numContacts}</span>
+        </div>
+        {numRays > 0 && (
+          <div className="px-2.5 py-1 rounded bg-slate-900/85 border border-slate-700/70 text-slate-200 backdrop-blur">
+            Rays: <span className="text-emerald-400">{numRays}</span>
+          </div>
+        )}
+      </div>
+
+      {hasJoints && (
+        <div className="flex gap-2">
+          <div className="px-2 py-1 rounded bg-slate-900/85 border border-slate-700/70 backdrop-blur flex items-center gap-2">
+            <span className="text-slate-400">qpos[0]</span>
+            <svg width="72" height="20" className="overflow-visible">
+              <path
+                d={buildSparklinePath(qposHistRef.current, 72, 20)}
+                fill="none"
+                stroke="#38bdf8"
+                strokeWidth="1.5"
+              />
+            </svg>
+            <span className="text-sky-400 w-10 text-right">{qpos0.toFixed(2)}</span>
+          </div>
+          <div className="px-2 py-1 rounded bg-slate-900/85 border border-slate-700/70 backdrop-blur flex items-center gap-2">
+            <span className="text-slate-400">qfrc[0]</span>
+            <svg width="72" height="20" className="overflow-visible">
+              <path
+                d={buildSparklinePath(qfrcHistRef.current, 72, 20)}
+                fill="none"
+                stroke="#f59e0b"
+                strokeWidth="1.5"
+              />
+            </svg>
+            <span className="text-amber-400 w-10 text-right">{qfrc0.toFixed(1)}</span>
+          </div>
+        </div>
+      )}
+    </div>
+  );
+};
diff --git a/web/src/components/TransportBar.tsx b/web/src/components/TransportBar.tsx
new file mode 100644
index 0000000..7a18b1c
--- /dev/null
+++ b/web/src/components/TransportBar.tsx
@@ -0,0 +1,153 @@
+import React from "react";
+import {
+  Camera,
+  Download,
+  Grid2x2,
+  Pause,
+  Play,
+  RotateCcw,
+  Save,
+  SkipForward,
+  Video,
+} from "lucide-react";
+import { CameraPreset } from "./Viewport3D";
+
+interface TransportBarProps {
+  title: string;
+  connected: boolean;
+  paused: boolean;
+  speed: number;
+  isVec: boolean;
+  viewMode: "single" | "grid";
+  recording: boolean;
+  onPlayPause: () => void;
+  onStep: () => void;
+  onReset: () => void;
+  onSpeedChange: (s: number) => void;
+  onSaveSnapshot: () => void;
+  onLoadSnapshot: () => void;
+  onToggleViewMode: () => void;
+  onPreset: (p: CameraPreset) => void;
+  onToggleRecord: () => void;
+}
+
+export const TransportBar: React.FC<TransportBarProps> = ({
+  title,
+  connected,
+  paused,
+  speed,
+  isVec,
+  viewMode,
+  recording,
+  onPlayPause,
+  onStep,
+  onReset,
+  onSpeedChange,
+  onSaveSnapshot,
+  onLoadSnapshot,
+  onToggleViewMode,
+  onPreset,
+  onToggleRecord,
+}) => {
+  return (
+    <header className="h-12 px-3 bg-slate-900 border-b border-slate-800 flex items-center justify-between gap-3 text-xs">
+      <div className="flex items-center gap-2.5">
+        <span
+          className={`w-2.5 h-2.5 rounded-full ${
+            connected ? "bg-emerald-400 shadow-[0_0_8px_#34d399]" : "bg-rose-500"
+          }`}
+        />
+        <span className="font-semibold text-sm tracking-tight text-slate-100">{title}</span>
+        <span className="text-[11px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-400">v1</span>
+      </div>
+
+      <div className="flex items-center gap-1.5">
+        <button
+          onClick={onPlayPause}
+          className="px-2.5 py-1.5 rounded bg-sky-600 hover:bg-sky-500 text-white font-medium flex items-center gap-1"
+        >
+          {paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
+          {paused ? "Play" : "Pause"}
+        </button>
+        <button
+          onClick={onStep}
+          title="Single Step"
+          className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
+        >
+          <SkipForward className="w-3.5 h-3.5" />
+        </button>
+        <button
+          onClick={onReset}
+          title="Reset World"
+          className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
+        >
+          <RotateCcw className="w-3.5 h-3.5" />
+        </button>
+
+        <select
+          value={speed}
+          onChange={(e) => onSpeedChange(parseFloat(e.target.value))}
+          className="ml-1 bg-slate-800 border border-slate-700 rounded px-2 py-1 text-slate-200"
+        >
+          {[0.25, 0.5, 1, 2, 4].map((s) => (
+            <option key={s} value={s}>
+              {s}x
+            </option>
+          ))}
+        </select>
+
+        <div className="h-4 w-px bg-slate-800 mx-1" />
+
+        <button
+          onClick={onSaveSnapshot}
+          title="Save Snapshot (save_state)"
+          className="px-2 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 flex items-center gap-1"
+        >
+          <Save className="w-3.5 h-3.5" /> Save
+        </button>
+        <button
+          onClick={onLoadSnapshot}
+          title="Restore Snapshot (load_state)"
+          className="px-2 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 flex items-center gap-1"
+        >
+          <Download className="w-3.5 h-3.5" /> Restore
+        </button>
+      </div>
+
+      <div className="flex items-center gap-1.5">
+        <Camera className="w-3.5 h-3.5 text-slate-400 mr-0.5" />
+        {(["persp", "top", "front", "side"] as CameraPreset[]).map((p) => (
+          <button
+            key={p}
+            onClick={() => onPreset(p)}
+            className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 capitalize"
+          >
+            {p}
+          </button>
+        ))}
+
+        {isVec && (
+          <button
+            onClick={onToggleViewMode}
+            className={`ml-1 px-2 py-1 rounded flex items-center gap-1 ${
+              viewMode === "grid" ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300"
+            }`}
+          >
+            <Grid2x2 className="w-3.5 h-3.5" />
+            {viewMode === "grid" ? "Grid" : "Single"}
+          </button>
+        )}
+
+        <button
+          onClick={onToggleRecord}
+          className={`ml-1 px-2 py-1 rounded flex items-center gap-1 ${
+            recording ? "bg-rose-600 text-white animate-pulse" : "bg-slate-800 hover:bg-slate-700 text-slate-200"
+          }`}
+        >
+          <Video className="w-3.5 h-3.5" />
+          {recording ? "Stop" : "Rec"}
+        </button>
+      </div>
+    </header>
+  );
+};
diff --git a/web/src/components/Viewport3D.tsx b/web/src/components/Viewport3D.tsx
new file mode 100644
index 0000000..e65e75f
--- /dev/null
+++ b/web/src/components/Viewport3D.tsx
@@ -0,0 +1,142 @@
+import React, { useEffect, useRef } from "react";
+import { Canvas, useThree } from "@react-three/fiber";
+import { Grid, OrbitControls, TransformControls } from "@react-three/drei";
+import * as THREE from "three";
+import { SceneMetadata, SimFrame } from "../types/protocol";
+import { SceneMeshes } from "./SceneMeshes";
+import { Overlays3D } from "./Overlays3D";
+
+THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
+
+export type CameraPreset = "persp" | "top" | "front" | "side";
+
+interface CameraControllerProps {
+  preset: CameraPreset;
+  presetNonce: number;
+}
+
+const CameraController: React.FC<CameraControllerProps> = ({ preset, presetNonce }) => {
+  const { camera } = useThree();
+  useEffect(() => {
+    if (preset === "persp") camera.position.set(2.2, -2.2, 1.6);
+    else if (preset === "top") camera.position.set(0, -0.01, 4.0);
+    else if (preset === "front") camera.position.set(0, -3.2, 0.9);
+    else if (preset === "side") camera.position.set(3.2, 0, 0.9);
+    camera.lookAt(0, 0, 0.4);
+    camera.updateProjectionMatrix();
+  }, [preset, presetNonce, camera]);
+  return null;
+};
+
+interface Viewport3DProps {
+  metadata: SceneMetadata | null;
+  latestFrameRef: React.MutableRefObject<SimFrame | null>;
+  selectedBodyIdx: number | null;
+  onSelectBody: (idx: number | null) => void;
+  showContacts: boolean;
+  showRays: boolean;
+  showSoftWireframe: boolean;
+  ikEnabled: boolean;
+  ikLinkIdx: number;
+  onSolveIK: (artIdx: number, linkIdx: number, pos: [number, number, number]) => void;
+  preset: CameraPreset;
+  presetNonce: number;
+  canvasRef: React.MutableRefObject<HTMLCanvasElement | null>;
+}
+
+export const Viewport3D: React.FC<Viewport3DProps> = ({
+  metadata,
+  latestFrameRef,
+  selectedBodyIdx,
+  onSelectBody,
+  showContacts,
+  showRays,
+  showSoftWireframe,
+  ikEnabled,
+  ikLinkIdx,
+  onSolveIK,
+  preset,
+  presetNonce,
+  canvasRef,
+}) => {
+  const ikTargetRef = useRef<THREE.Mesh | null>(null);
+
+  return (
+    <div className="relative w-full h-full bg-slate-950">
+      <Canvas
+        shadows
+        camera={{ position: [2.2, -2.2, 1.6], fov: 45, up: [0, 0, 1], near: 0.02, far: 200 }}
+        onCreated={({ gl }) => {
+          canvasRef.current = gl.domElement;
+        }}
+        onPointerMissed={() => onSelectBody(null)}
+      >
+        <color attach="background" args={["#0b1120"]} />
+        <ambientLight intensity={0.45} />
+        <directionalLight
+          position={[4, -4, 7]}
+          intensity={1.3}
+          castShadow
+          shadow-mapSize-width={2048}
+          shadow-mapSize-height={2048}
+          shadow-camera-near={0.5}
+          shadow-camera-far={25}
+          shadow-camera-left={-4}
+          shadow-camera-right={4}
+          shadow-camera-top={4}
+          shadow-camera-bottom={-4}
+        />
+        <hemisphereLight args={["#93c5fd", "#1e293b", 0.35]} />
+
+        <Grid
+          rotation={[Math.PI / 2, 0, 0]}
+          position={[0, 0, 0.001]}
+          args={[20, 20]}
+          cellSize={0.5}
+          cellThickness={0.6}
+          cellColor="#1e293b"
+          sectionSize={2}
+          sectionThickness={1.2}
+          sectionColor="#334155"
+          fadeDistance={18}
+        />
+
+        <CameraController preset={preset} presetNonce={presetNonce} />
+        <OrbitControls makeDefault target={[0, 0, 0.4]} />
+
+        {metadata && (
+          <SceneMeshes
+            metadata={metadata}
+            latestFrameRef={latestFrameRef}
+            selectedBodyIdx={selectedBodyIdx}
+            onSelectBody={onSelectBody}
+            showSoftWireframe={showSoftWireframe}
+          />
+        )}
+
+        <Overlays3D
+          latestFrameRef={latestFrameRef}
+          showContacts={showContacts}
+          showRays={showRays}
+        />
+
+        {ikEnabled && (
+          <TransformControls
+            mode="translate"
+            onObjectChange={() => {
+              if (ikTargetRef.current) {
+                const p = ikTargetRef.current.position;
+                onSolveIK(0, ikLinkIdx, [p.x, p.y, p.z]);
+              }
+            }}
+          >
+            <mesh ref={ikTargetRef} position={[0.45, 0.0, 0.55]}>
+              <sphereGeometry args={[0.04, 16, 16]} />
+              <meshStandardMaterial color="#f43f5e" emissive="#f43f5e" emissiveIntensity={0.4} />
+            </mesh>
+          </TransformControls>
+        )}
+      </Canvas>
+    </div>
+  );
+};
diff --git a/web/src/hooks/useJoltSocket.ts b/web/src/hooks/useJoltSocket.ts
new file mode 100644
index 0000000..c55a6fc
--- /dev/null
+++ b/web/src/hooks/useJoltSocket.ts
@@ -0,0 +1,104 @@
+import { useCallback, useEffect, useRef, useState } from "react";
+import { parseBinaryFrame, SceneMetadata, SimFrame } from "../types/protocol";
+
+export function useJoltSocket() {
+  const [connected, setConnected] = useState(false);
+  const [metadata, setMetadata] = useState<SceneMetadata | null>(null);
+  const [hudState, setHudState] = useState<{
+    simTime: number;
+    sps: number;
+    maxJointErrorMm: number;
+    paused: boolean;
+    viewMode: "single" | "grid";
+    numContacts: number;
+    numRays: number;
+    qpos0: number;
+    qfrc0: number;
+  }>({
+    simTime: 0,
+    sps: 0,
+    maxJointErrorMm: 0,
+    paused: false,
+    viewMode: "single",
+    numContacts: 0,
+    numRays: 0,
+    qpos0: 0,
+    qfrc0: 0,
+  });
+
+  const latestFrameRef = useRef<SimFrame | null>(null);
+  const wsRef = useRef<WebSocket | null>(null);
+
+  useEffect(() => {
+    let alive = true;
+    let reconnectTimer: number | undefined;
+
+    const connect = () => {
+      if (!alive) return;
+      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
+      const wsUrl = `${proto}//${window.location.host}/ws`;
+      const ws = new WebSocket(wsUrl);
+      ws.binaryType = "arraybuffer";
+      wsRef.current = ws;
+
+      ws.onopen = () => {
+        if (alive) setConnected(true);
+      };
+
+      ws.onclose = () => {
+        if (!alive) return;
+        setConnected(false);
+        reconnectTimer = window.setTimeout(connect, 1000);
+      };
+
+      ws.onmessage = (ev) => {
+        if (typeof ev.data === "string") {
+          try {
+            const msg = JSON.parse(ev.data);
+            if (msg.type === "scene_metadata") {
+              setMetadata(msg as SceneMetadata);
+            }
+          } catch {
+            // ignore malformed JSON
+          }
+          return;
+        }
+        if (ev.data instanceof ArrayBuffer) {
+          const frame = parseBinaryFrame(ev.data);
+          if (frame) {
+            latestFrameRef.current = frame;
+            if (frame.frameId % 4 === 0) {
+              setHudState({
+                simTime: frame.simTime,
+                sps: frame.sps,
+                maxJointErrorMm: frame.maxJointErrorMm,
+                paused: frame.paused,
+                viewMode: frame.viewMode,
+                numContacts: frame.numContacts,
+                numRays: frame.numRays,
+                qpos0: frame.qpos.length > 0 ? frame.qpos[0] : 0,
+                qfrc0: frame.qfrc.length > 0 ? frame.qfrc[0] : 0,
+              });
+            }
+          }
+        }
+      };
+    };
+
+    connect();
+    return () => {
+      alive = false;
+      if (reconnectTimer) window.clearTimeout(reconnectTimer);
+      wsRef.current?.close();
+    };
+  }, []);
+
+  const sendCommand = useCallback((cmd: Record<string, unknown>) => {
+    const ws = wsRef.current;
+    if (ws && ws.readyState === WebSocket.OPEN) {
+      ws.send(JSON.stringify(cmd));
+    }
+  }, []);
+
+  return { connected, metadata, hudState, latestFrameRef, sendCommand };
+}
diff --git a/web/src/index.css b/web/src/index.css
new file mode 100644
index 0000000..c4b6f43
--- /dev/null
+++ b/web/src/index.css
@@ -0,0 +1,12 @@
+@tailwind base;
+@tailwind components;
+@tailwind utilities;
+
+html,
+body,
+#root {
+  width: 100%;
+  height: 100%;
+  margin: 0;
+  padding: 0;
+}
diff --git a/web/src/main.tsx b/web/src/main.tsx
new file mode 100644
index 0000000..9b67590
--- /dev/null
+++ b/web/src/main.tsx
@@ -0,0 +1,10 @@
+import React from "react";
+import ReactDOM from "react-dom/client";
+import App from "./App";
+import "./index.css";
+
+ReactDOM.createRoot(document.getElementById("root")!).render(
+  <React.StrictMode>
+    <App />
+  </React.StrictMode>
+);
diff --git a/web/src/types/protocol.ts b/web/src/types/protocol.ts
new file mode 100644
index 0000000..8e9ce46
--- /dev/null
+++ b/web/src/types/protocol.ts
@@ -0,0 +1,140 @@
+export interface ShapeMeta {
+  type: number; // 0=Box, 1=Sphere, 2=Capsule, 3=Cylinder, 4=ConvexHull, 5=Mesh
+  half_extents: [number, number, number];
+  radius: number;
+  half_height: number;
+  local_pos: [number, number, number];
+  local_quat: [number, number, number, number];
+  vertices?: number[];
+  indices?: number[];
+}
+
+export interface BodyMeta {
+  body_idx: number;
+  name: string;
+  mass: number;
+  is_static: boolean;
+  art_idx: number;
+  link_idx: number;
+  shapes: ShapeMeta[];
+}
+
+export interface JointMeta {
+  art_idx: number;
+  joint_idx: number;
+  name: string;
+  type: number;
+  parent_body_idx: number;
+  child_body_idx: number;
+  lower_limit: number;
+  upper_limit: number;
+  is_actuated: boolean;
+  ctrl_offset: number;
+  qpos_offset: number;
+}
+
+export interface SoftBodyMeta {
+  sb_idx: number;
+  name: string;
+  num_vertices: number;
+  num_faces: number;
+  faces: number[];
+}
+
+export interface SceneMetadata {
+  type: "scene_metadata";
+  title: string;
+  is_vec: boolean;
+  num_envs: number;
+  nb: number;
+  nq: number;
+  nu: number;
+  bodies: BodyMeta[];
+  joints: JointMeta[];
+  soft_bodies: SoftBodyMeta[];
+}
+
+export interface SimFrame {
+  frameId: number;
+  simTime: number;
+  sps: number;
+  maxJointErrorMm: number;
+  paused: boolean;
+  viewMode: "single" | "grid";
+  numEnvsStreamed: number;
+  nb: number;
+  nu: number;
+  numContacts: number;
+  numRays: number;
+  numSoftVerts: number;
+  bodyPos: Float32Array;
+  bodyQuat: Float32Array;
+  qpos: Float32Array;
+  qfrc: Float32Array;
+  contacts: Float32Array;
+  rays: Float32Array;
+  softVerts: Float32Array;
+}
+
+export function parseBinaryFrame(buffer: ArrayBuffer): SimFrame | null {
+  if (buffer.byteLength < 48) return null;
+  const view = new DataView(buffer);
+  const magic =
+    String.fromCharCode(view.getUint8(0)) +
+    String.fromCharCode(view.getUint8(1)) +
+    String.fromCharCode(view.getUint8(2)) +
+    String.fromCharCode(view.getUint8(3));
+  if (magic !== "JSV1") return null;
+
+  const frameId = view.getUint32(4, true);
+  const simTime = view.getFloat32(8, true);
+  const sps = view.getFloat32(12, true);
+  const maxJointErrorMm = view.getFloat32(16, true);
+  const paused = view.getUint8(20) !== 0;
+  const viewMode = view.getUint8(21) === 1 ? "grid" : "single";
+  // bytes 22..23 are 2-byte alignment padding
+  const numEnvsStreamed = view.getUint32(24, true);
+  const nb = view.getUint32(28, true);
+  const nu = view.getUint32(32, true);
+  const numContacts = view.getUint32(36, true);
+  const numRays = view.getUint32(40, true);
+  const numSoftVerts = view.getUint32(44, true);
+
+  let offset = 48;
+  const takeF32 = (count: number): Float32Array => {
+    const byteLen = count * 4;
+    const arr = new Float32Array(buffer, offset, count);
+    offset += byteLen;
+    return arr;
+  };
+
+  const bodyPos = takeF32(numEnvsStreamed * nb * 3);
+  const bodyQuat = takeF32(numEnvsStreamed * nb * 4);
+  const qpos = takeF32(nu);
+  const qfrc = takeF32(nu);
+  const contacts = takeF32(numContacts * 7);
+  const rays = takeF32(numRays * 7);
+  const softVerts = takeF32(numSoftVerts * 3);
+
+  return {
+    frameId,
+    simTime,
+    sps,
+    maxJointErrorMm,
+    paused,
+    viewMode,
+    numEnvsStreamed,
+    nb,
+    nu,
+    numContacts,
+    numRays,
+    numSoftVerts,
+    bodyPos,
+    bodyQuat,
+    qpos,
+    qfrc,
+    contacts,
+    rays,
+    softVerts,
+  };
+}
diff --git a/web/tailwind.config.js b/web/tailwind.config.js
new file mode 100644
index 0000000..614c86b
--- /dev/null
+++ b/web/tailwind.config.js
@@ -0,0 +1,8 @@
+/** @type {import('tailwindcss').Config} */
+export default {
+  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
+  theme: {
+    extend: {},
+  },
+  plugins: [],
+};
diff --git a/web/tsconfig.json b/web/tsconfig.json
new file mode 100644
index 0000000..42e0521
--- /dev/null
+++ b/web/tsconfig.json
@@ -0,0 +1,17 @@
+{
+  "compilerOptions": {
+    "target": "ES2020",
+    "useDefineForClassFields": true,
+    "lib": ["ES2020", "DOM", "DOM.Iterable"],
+    "module": "ESNext",
+    "skipLibCheck": true,
+    "moduleResolution": "bundler",
+    "allowImportingTsExtensions": true,
+    "resolveJsonModule": true,
+    "isolatedModules": true,
+    "noEmit": true,
+    "jsx": "react-jsx",
+    "strict": true
+  },
+  "include": ["src"]
+}
diff --git a/web/vite.config.ts b/web/vite.config.ts
new file mode 100644
index 0000000..4169aa9
--- /dev/null
+++ b/web/vite.config.ts
@@ -0,0 +1,11 @@
+import { defineConfig } from "vite";
+import react from "@vitejs/plugin-react";
+
+export default defineConfig({
+  plugins: [react()],
+  build: {
+    outDir: "../python/joltsim/viewer/static",
+    emptyOutDir: true,
+    sourcemap: false,
+  },
+});
