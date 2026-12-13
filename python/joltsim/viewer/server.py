from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import struct
import threading
import time
import webbrowser
from http import HTTPStatus
from pathlib import Path
from typing import Any, Callable, Optional, Set
from urllib.parse import urlparse

import numpy as np

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_HEADER_FMT = "<4sIfffBB2xIIIIII"
_HEADER_MAGIC = b"JSV1"
_LOGGER = logging.getLogger(__name__)


def _ensure_websockets():
    try:
        import websockets  # noqa: F401
        from websockets.asyncio.server import serve  # noqa: F401
        return serve
    except ImportError as exc:
        raise ImportError(
            "joltsim.viewer requires 'websockets>=13.0'. "
            "Install with: pip install 'joltsim[ui]'"
        ) from exc


class ViewerServer:
    """Single-port HTTP + WebSocket server streaming World/VecWorld state at 60 FPS."""

    def __init__(
        self,
        world: Any,
        host: str = "127.0.0.1",
        port: int = 8765,
        dt: float = 1.0 / 60.0,
        substeps: int = 4,
        title: str = "JoltSim Studio",
        ray_provider: Optional[Callable[[], tuple[np.ndarray, np.ndarray]]] = None,
    ) -> None:
        self.world = world
        self.host = host
        self.port = port
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.title = title
        self.ray_provider = ray_provider

        self.is_vec = hasattr(world, "num_envs")
        self.num_envs = int(world.num_envs) if self.is_vec else 1
        self.paused = False
        self.speed = 1.0
        self.sim_time = 0.0
        self.frame_id = 0
        self.step_requested = False

        self.show_contacts = True
        self.show_rays = True
        self.show_soft_bodies = True
        self.view_mode = "grid" if (self.is_vec and self.num_envs > 1) else "single"
        self.selected_env = 0
        self.max_grid_envs = 16

        self._snapshot: Optional[Any] = None
        self._clients: Set[Any] = set()
        self._lock = threading.Lock()
        self._stop_event: Optional[asyncio.Event] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._actual_port = port

        self._last_sps_time = time.perf_counter()
        self._sps_steps = 0
        self._current_sps = 0.0
        self._step_accum = 0.0
        self._pick_phase = 0
        self._pick_phase_applied = 0
        self._pick_timer = 0.0
        self._pick_step_count = 0
        self._pick_target = np.array([0.45, 0.0, 0.022], dtype=np.float32)
        self._pick_quat = np.array([0.9239, -0.3827, 0.0, 0.0], dtype=np.float32)
        self._debug_lines: dict[int, tuple[float, float, float, float, float, float, float, Optional[float]]] = {}
        self._next_debug_line_id = 0
        self._cached_qpos_sig: Optional[tuple[int, int]] = None
        self._cached_act_qpos_idx: Optional[np.ndarray] = None
        self._pick_cache: Optional[tuple[int, int, int, int, Optional[int]]] = None

    def _get_actuated_qpos_indices(self, nu: int, nq: int) -> np.ndarray:
        sig = (nq, nu)
        if self._cached_qpos_sig != sig or self._cached_act_qpos_idx is None:
            meta = self.world.get_scene_metadata()
            idx = [int(j["qpos_offset"]) for j in meta.get("joints", []) if j.get("is_actuated")]
            if len(idx) == nu:
                self._cached_act_qpos_idx = np.asarray(idx, dtype=np.intp)
            else:
                self._cached_act_qpos_idx = np.arange(min(nu, nq), dtype=np.intp)
            self._cached_qpos_sig = sig
        return self._cached_act_qpos_idx

    def add_debug_line(
        self,
        line_from: tuple[float, float, float] | list[float] | np.ndarray,
        line_to: tuple[float, float, float] | list[float] | np.ndarray,
        color: tuple[float, float, float] = (1.0, 0.0, 0.0),
        width: float = 1.0,
        life_time: float = 0.0,
        replace_item_unique_id: int = -1,
    ) -> int:
        """Add or replace a 3D debug line segment rendered in JoltSim Studio."""
        del color, width  # Reserved for per-line styling in future protocol versions
        with self._lock:
            if replace_item_unique_id >= 0 and replace_item_unique_id in self._debug_lines:
                line_id = int(replace_item_unique_id)
            else:
                line_id = self._next_debug_line_id
                self._next_debug_line_id += 1
            expires_at = (self.sim_time + float(life_time)) if life_time > 0.0 else None
            self._debug_lines[line_id] = (
                float(line_from[0]), float(line_from[1]), float(line_from[2]),
                float(line_to[0]), float(line_to[1]), float(line_to[2]),
                -2.0,
                expires_at,
            )
            return line_id

    def remove_debug_line(self, line_id: int) -> None:
        """Remove a debug line by ID."""
        with self._lock:
            self._debug_lines.pop(int(line_id), None)

    def clear_debug_lines(self) -> None:
        """Remove all debug lines."""
        with self._lock:
            self._debug_lines.clear()

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self._actual_port}"

    def _step_pick_demo(self) -> None:
        """Closed-loop 4-phase pick-and-lift animation using finger-midpoint IK servoing."""
        self._pick_timer += self.dt
        self._pick_step_count += 1

        if self._pick_cache is None:
            meta = self.world.get_scene_metadata()
            art0_links = [b for b in meta["bodies"] if b["art_idx"] == 0]
            if len(art0_links) < 3:
                self._pick_phase = 0
                return
            target_body = next(
                (int(b["body_idx"]) for b in meta["bodies"] if b["art_idx"] < 0 and not b["is_static"]),
                None,
            )
            self._pick_cache = (
                int(art0_links[-3]["link_idx"]),
                int(art0_links[-3]["body_idx"]),
                int(art0_links[-2]["body_idx"]),
                int(art0_links[-1]["body_idx"]),
                target_body,
            )

        ee_link, ee_body, lf_body, rf_body, target_body = self._pick_cache

        if self._pick_phase_applied != self._pick_phase:
            if self._pick_phase == 1:
                if target_body is not None:
                    self._pick_target = np.array(self.world.body_pos[target_body], dtype=np.float32)
                self._pick_quat = np.array(self.world.body_quat[ee_body], dtype=np.float32)
            self._pick_step_count = 0
            self._pick_phase_applied = self._pick_phase

        if self._pick_phase in (1, 2, 4) and (self._pick_step_count % 2 == 0):
            if self._pick_phase == 1:
                goal_finger = self._pick_target + np.array([0.0, 0.0, 0.14], dtype=np.float32)
                self.world.ctrl[7:9] = 0.04
            elif self._pick_phase == 2:
                goal_finger = self._pick_target + np.array([0.0, 0.0, 0.045], dtype=np.float32)
                self.world.ctrl[7:9] = 0.04
            else:
                goal_finger = self._pick_target + np.array([0.0, 0.0, 0.28], dtype=np.float32)
                self.world.ctrl[7:9] = -0.02

            f_mid = 0.5 * (self.world.body_pos[lf_body] + self.world.body_pos[rf_body])
            err = goal_finger - f_mid
            l7_target = np.asarray(self.world.body_pos[ee_body], dtype=np.float32) + 1.8 * err
            q = np.asarray(
                self.world.calculate_ik(0, ee_link, l7_target, self._pick_quat),
                dtype=np.float32,
            )
            self.world.ctrl[:7] = q[:7]
        elif self._pick_phase == 3:
            self.world.ctrl[7:9] = -0.02

        if self._pick_phase == 1 and self._pick_timer >= 1.2:
            self._pick_phase = 2
            self._pick_timer = 0.0
        elif self._pick_phase == 2 and self._pick_timer >= 1.2:
            self._pick_phase = 3
            self._pick_timer = 0.0
        elif self._pick_phase == 3 and self._pick_timer >= 0.9:
            self._pick_phase = 4
            self._pick_timer = 0.0
        elif self._pick_phase == 4 and self._pick_timer >= 1.5:
            self._pick_phase = 0

    def _get_metadata_json(self) -> str:
        meta = self.world.get_scene_metadata()
        payload = {
            "type": "scene_metadata",
            "title": self.title,
            "is_vec": self.is_vec,
            "num_envs": self.num_envs,
            "nb": int(self.world.num_bodies),
            "nq": int(self.world.nq),
            "nu": int(self.world.nu),
            "bodies": meta["bodies"],
            "joints": meta["joints"],
            "soft_bodies": meta["soft_bodies"],
            "sites": meta.get("sites", []),
        }
        return json.dumps(payload)

    def _pack_frame(self) -> bytes:
        with self._lock:
            nb = int(self.world.num_bodies)
            nq = int(self.world.nq)
            nu = int(self.world.nu)
            env_idx = min(max(0, self.selected_env), self.num_envs - 1)
            q_act_idx = self._get_actuated_qpos_indices(nu, nq) if nu > 0 else np.empty(0, np.intp)

            if self.is_vec:
                stream_envs = min(self.num_envs, self.max_grid_envs) if self.view_mode == "grid" else 1
                if self.view_mode == "grid":
                    bpos = np.ascontiguousarray(self.world.body_pos[:stream_envs], dtype=np.float32)
                    bquat = np.ascontiguousarray(self.world.body_quat[:stream_envs], dtype=np.float32)
                else:
                    bpos = np.ascontiguousarray(self.world.body_pos[env_idx : env_idx + 1], dtype=np.float32)
                    bquat = np.ascontiguousarray(self.world.body_quat[env_idx : env_idx + 1], dtype=np.float32)
                qpos = np.ascontiguousarray(self.world.qpos[env_idx, q_act_idx], dtype=np.float32) if nu > 0 else np.empty(0, np.float32)
                qfrc = np.ascontiguousarray(self.world.qfrc_motor[env_idx, :nu], dtype=np.float32) if nu > 0 else np.empty(0, np.float32)
                ctrl = np.ascontiguousarray(self.world.ctrl[env_idx, :nu], dtype=np.float32) if nu > 0 else np.empty(0, np.float32)
                jerr = self.world.joint_error[env_idx]
            else:
                stream_envs = 1
                bpos = np.ascontiguousarray(self.world.body_pos, dtype=np.float32)
                bquat = np.ascontiguousarray(self.world.body_quat, dtype=np.float32)
                qpos = np.ascontiguousarray(self.world.qpos[q_act_idx], dtype=np.float32) if nu > 0 else np.empty(0, np.float32)
                qfrc = np.ascontiguousarray(self.world.qfrc_motor[:nu], dtype=np.float32) if nu > 0 else np.empty(0, np.float32)
                ctrl = np.ascontiguousarray(self.world.ctrl[:nu], dtype=np.float32) if nu > 0 else np.empty(0, np.float32)
                jerr = self.world.joint_error

            max_err_mm = float(np.max(jerr) * 1000.0) if jerr.size > 0 else 0.0

            contacts_arr = np.empty((0, 7), dtype=np.float32)
            if self.show_contacts:
                c = self.world.contacts
                if self.is_vec and c.shape[0] > 0:
                    c = c[c["env_id"] == env_idx]
                if c.shape[0] > 0:
                    contacts_arr = np.column_stack([
                        c["px"], c["py"], c["pz"],
                        c["nx"], c["ny"], c["nz"],
                        c["impulse"],
                    ]).astype(np.float32, copy=False)

            rays_arr = np.empty((0, 7), dtype=np.float32)
            if self.show_rays:
                ray_parts = []
                if self.ray_provider is not None and not self.is_vec:
                    starts, dirs = self.ray_provider()
                    if starts.shape[0] > 0:
                        hits = self.world.raycast_batch(starts, dirs, 10.0)
                        ray_parts.append(np.column_stack([
                            starts[:, 0], starts[:, 1], starts[:, 2],
                            hits["px"], hits["py"], hits["pz"],
                            hits["body_idx"].astype(np.float32),
                        ]).astype(np.float32, copy=False))
                if self._debug_lines:
                    expired = [lid for lid, item in self._debug_lines.items()
                               if item[7] is not None and self.sim_time >= item[7]]
                    for lid in expired:
                        del self._debug_lines[lid]
                    if self._debug_lines:
                        dbg = np.array([item[:7] for item in self._debug_lines.values()], dtype=np.float32)
                        ray_parts.append(dbg)
                if ray_parts:
                    rays_arr = np.vstack(ray_parts) if len(ray_parts) > 1 else ray_parts[0]

            soft_chunks = []
            num_soft_verts = 0
            if self.show_soft_bodies and not self.is_vec:
                n_sb = int(self.world.num_soft_bodies)
                for sb_idx in range(n_sb):
                    v = np.ascontiguousarray(self.world.soft_body_vertices(sb_idx), dtype=np.float32)
                    num_soft_verts += v.shape[0]
                    soft_chunks.append(v.tobytes())

            header = struct.pack(
                _HEADER_FMT,
                _HEADER_MAGIC,
                self.frame_id,
                float(self.sim_time),
                float(self._current_sps),
                float(max_err_mm),
                1 if self.paused else 0,
                1 if self.view_mode == "grid" else 0,
                stream_envs,
                nb,
                nu,
                int(contacts_arr.shape[0]),
                int(rays_arr.shape[0]),
                num_soft_verts,
            )
            parts = [
                header,
                bpos.tobytes(),
                bquat.tobytes(),
                qpos.tobytes(),
                qfrc.tobytes(),
                ctrl.tobytes(),
                np.ascontiguousarray(contacts_arr, dtype=np.float32).tobytes(),
                np.ascontiguousarray(rays_arr, dtype=np.float32).tobytes(),
            ]
            parts.extend(soft_chunks)
            return b"".join(parts)

    def _handle_command(self, msg: str) -> None:
        data = json.loads(msg)
        cmd = data.get("cmd")
        with self._lock:
            if cmd == "play":
                self.paused = False
            elif cmd == "pause":
                self.paused = True
            elif cmd == "step":
                self.paused = True
                self.step_requested = True
            elif cmd == "reset":
                if self.is_vec:
                    self.world.reset_all()
                else:
                    self.world.reset()
                self.sim_time = 0.0
            elif cmd == "set_speed":
                self.speed = max(0.1, min(8.0, float(data.get("speed", 1.0))))
            elif cmd == "save_snapshot":
                self._snapshot = self.world.save_state()
            elif cmd == "load_snapshot":
                if self._snapshot is not None:
                    self.world.load_state(self._snapshot)
            elif cmd == "set_ctrl":
                idx = int(data["index"])
                val = float(data["value"])
                if self.is_vec:
                    self.world.ctrl[:, idx] = val
                else:
                    self.world.ctrl[idx] = val
            elif cmd == "set_ctrl_all":
                vals = np.asarray(data["values"], dtype=np.float32)
                if self.is_vec:
                    self.world.ctrl[:, : vals.shape[0]] = vals
                else:
                    self.world.ctrl[: vals.shape[0]] = vals
            elif cmd == "solve_ik":
                art_idx = int(data.get("art_idx", 0))
                link_idx = int(data.get("link_idx", 0))
                pos = np.asarray(data["pos"], dtype=np.float32)
                quat = data.get("quat")
                q_arr = np.asarray(quat, dtype=np.float32) if quat is not None else None
                if self.is_vec:
                    q_sol = np.asarray(
                        self.world.calculate_ik(self.selected_env, art_idx, link_idx, pos, q_arr),
                        dtype=np.float32,
                    )
                else:
                    q_sol = np.asarray(
                        self.world.calculate_ik(art_idx, link_idx, pos, q_arr),
                        dtype=np.float32,
                    )
                meta = self.world.get_scene_metadata()
                art_qpos_base = sum(int(self.world.articulation_nq(a)) for a in range(art_idx))
                act_joints = [
                    j for j in meta.get("joints", [])
                    if int(j["art_idx"]) == art_idx and j.get("is_actuated")
                ]
                if act_joints:
                    for j in act_joints:
                        lq = int(j["qpos_offset"]) - art_qpos_base
                        cu = int(j["ctrl_offset"])
                        if 0 <= lq < q_sol.shape[0] and 0 <= cu < int(self.world.nu):
                            if self.is_vec:
                                self.world.ctrl[self.selected_env, cu] = q_sol[lq]
                            else:
                                self.world.ctrl[cu] = q_sol[lq]
                else:
                    n_u = min(q_sol.shape[0], int(self.world.nu))
                    if self.is_vec:
                        self.world.ctrl[self.selected_env, :n_u] = q_sol[:n_u]
                    else:
                        self.world.ctrl[:n_u] = q_sol[:n_u]
            elif cmd == "set_overlays":
                if "contacts" in data:
                    self.show_contacts = bool(data["contacts"])
                if "rays" in data:
                    self.show_rays = bool(data["rays"])
                if "soft_bodies" in data:
                    self.show_soft_bodies = bool(data["soft_bodies"])
            elif cmd == "set_view_mode":
                mode = str(data.get("mode", "single"))
                self.view_mode = mode if mode in ("single", "grid") else "single"
                if "env_idx" in data:
                    self.selected_env = max(0, min(int(data["env_idx"]), max(0, self.num_envs - 1)))
            elif cmd == "apply_force":
                b_idx = int(data["body_idx"])
                force = [float(x) for x in data["force"][:3]]
                pos = [float(x) for x in data["pos"][:3]] if "pos" in data and data["pos"] is not None else None
                if self.is_vec:
                    self.world.apply_external_force(self.selected_env, b_idx, force, pos=pos)
                else:
                    self.world.apply_external_force(b_idx, force, pos=pos)
            elif cmd == "pick_demo":
                self.paused = False
                self._pick_phase = 1
                self._pick_phase_applied = 0
                self._pick_timer = 0.0

    def _is_allowed_origin(self, origin: str) -> bool:
        try:
            parsed = urlparse(origin)
            if parsed.scheme not in ("http", "https"):
                return False
            host = (parsed.hostname or "").lower()
            allowed_hosts = {"127.0.0.1", "localhost", "::1"}
            if self.host and self.host not in ("0.0.0.0", "::"):
                allowed_hosts.add(self.host.lower())
            if host not in allowed_hosts:
                return False
            if self._actual_port > 0:
                origin_port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
                if origin_port != self._actual_port:
                    return False
        except ValueError:
            return False
        return True

    async def _process_request(self, connection: Any, request: Any):
        upgrade = request.headers.get("Upgrade", "")
        if upgrade.lower() == "websocket":
            origin = request.headers.get("Origin")
            if origin is not None and not self._is_allowed_origin(origin):
                return connection.respond(HTTPStatus.FORBIDDEN, "Forbidden WebSocket Origin\n")
            return None

        req_path = request.path.split("?", 1)[0]
        if req_path == "/" or req_path == "":
            req_path = "/index.html"
        rel = req_path.lstrip("/")
        file_path = (_STATIC_DIR / rel).resolve()
        if not file_path.is_relative_to(_STATIC_DIR.resolve()) or not file_path.is_file():
            return connection.respond(HTTPStatus.NOT_FOUND, "Not Found\n")

        from websockets.datastructures import Headers
        from websockets.http11 import Response

        mime, _ = mimetypes.guess_type(str(file_path))
        hdrs = Headers([("Content-Type", mime or "application/octet-stream")])
        return Response(HTTPStatus.OK, "OK", hdrs, file_path.read_bytes())

    async def _ws_handler(self, websocket: Any) -> None:
        self._clients.add(websocket)
        try:
            await websocket.send(self._get_metadata_json())
            async for message in websocket:
                if isinstance(message, str):
                    try:
                        self._handle_command(message)
                    except (json.JSONDecodeError, KeyError, ValueError, TypeError, IndexError) as exc:
                        _LOGGER.warning("Ignoring invalid WebSocket command: %s", exc)
        except Exception as exc:
            _LOGGER.debug("WebSocket client disconnected: %s", exc)
        finally:
            self._clients.discard(websocket)

    async def _sim_and_broadcast_loop(self) -> None:
        target_period = 1.0 / 60.0
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            steps_this_tick = 0
            with self._lock:
                if self.step_requested:
                    n_steps = 1
                    self.step_requested = False
                elif not self.paused:
                    self._step_accum += self.speed
                    n_steps = int(self._step_accum)
                    self._step_accum -= n_steps
                else:
                    n_steps = 0

                for _ in range(n_steps):
                    if self._pick_phase > 0 and not self.is_vec and int(self.world.nu) >= 9:
                        self._step_pick_demo()
                    self.world.step(self.dt, substeps=self.substeps)
                    self.sim_time += self.dt
                    steps_this_tick += 1

            self._sps_steps += steps_this_tick * (self.num_envs if self.is_vec else 1)
            now = time.perf_counter()
            elapsed_sps = now - self._last_sps_time
            if elapsed_sps >= 0.5:
                self._current_sps = self._sps_steps / elapsed_sps
                self._sps_steps = 0
                self._last_sps_time = now

            if self._clients:
                self.frame_id += 1
                frame = self._pack_frame()
                clients = list(self._clients)

                async def _send_one(ws: Any) -> Any:
                    try:
                        await asyncio.wait_for(ws.send(frame), timeout=0.25)
                        return None
                    except Exception:
                        return ws

                results = await asyncio.gather(*(_send_one(ws) for ws in clients))
                for ws in results:
                    if ws is not None:
                        self._clients.discard(ws)
                        try:
                            await asyncio.wait_for(ws.close(), timeout=0.05)
                        except Exception:
                            pass

            dt_loop = time.perf_counter() - t0
            await asyncio.sleep(max(0.001, target_period - dt_loop))

    async def _run_async(self, on_ready: Optional[Callable[["ViewerServer"], None]] = None) -> None:
        serve = _ensure_websockets()
        self._stop_event = asyncio.Event()
        async with serve(
            self._ws_handler,
            self.host,
            self.port,
            process_request=self._process_request,
            max_size=1_048_576,
        ) as server:
            sock = server.sockets[0]
            self._actual_port = sock.getsockname()[1]
            if on_ready is not None:
                on_ready(self)
            await self._sim_and_broadcast_loop()

    def start(
        self,
        block: bool = False,
        open_browser: bool = False,
        _on_ready: Optional[Callable[["ViewerServer"], None]] = None,
    ) -> "ViewerServer":
        if block:
            def _ready_cb(srv: "ViewerServer") -> None:
                if _on_ready is not None:
                    _on_ready(srv)
                if open_browser:
                    webbrowser.open(srv.url)

            asyncio.run(self._run_async(on_ready=_ready_cb))
            return self

        ready = threading.Event()
        start_error: list[BaseException] = []

        def _runner():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)

            async def _main():
                serve = _ensure_websockets()
                self._stop_event = asyncio.Event()
                async with serve(
                    self._ws_handler,
                    self.host,
                    self.port,
                    process_request=self._process_request,
                    max_size=1_048_576,
                ) as server:
                    self._actual_port = server.sockets[0].getsockname()[1]
                    ready.set()
                    await self._sim_and_broadcast_loop()

            try:
                self._loop.run_until_complete(_main())
            except BaseException as exc:
                if not ready.is_set():
                    start_error.append(exc)
                    ready.set()
                else:
                    _LOGGER.exception("ViewerServer background loop failed")
            finally:
                self._loop.close()

        self._thread = threading.Thread(target=_runner, daemon=True)
        self._thread.start()
        if not ready.wait(timeout=5.0):
            raise TimeoutError(f"ViewerServer failed to start within 5.0s on {self.host}:{self.port}")
        if start_error:
            raise start_error[0]
        if open_browser:
            webbrowser.open(self.url)
        return self

    def stop(self) -> None:
        if self._loop is not None and self._stop_event is not None:
            self._loop.call_soon_threadsafe(self._stop_event.set)
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def launch(
    world: Any,
    host: str = "127.0.0.1",
    port: int = 8765,
    dt: float = 1.0 / 60.0,
    substeps: int = 4,
    open_browser: bool = True,
    block: bool = True,
    title: str = "JoltSim Studio",
    ray_provider: Optional[Callable[[], tuple[np.ndarray, np.ndarray]]] = None,
) -> ViewerServer:
    """Launch JoltSim Studio in the browser for a World or VecWorld."""
    server = ViewerServer(
        world=world,
        host=host,
        port=port,
        dt=dt,
        substeps=substeps,
        title=title,
        ray_provider=ray_provider,
    )
    if not block:
        server.start(block=False, open_browser=open_browser)
        print(f"JoltSim Studio listening on {server.url}")
        return server
    return server.start(
        block=True,
        open_browser=open_browser,
        _on_ready=lambda s: print(f"JoltSim Studio listening on {s.url}"),
    )
