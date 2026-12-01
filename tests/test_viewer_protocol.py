import asyncio
import json
import struct
import urllib.request

import joltsim
from joltsim.viewer import ViewerServer
import websockets


def test_scene_metadata_and_viewer_protocol():
    w = joltsim.World()
    w.add_ground_plane()
    panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
    w.add_articulation(panda.desc)

    meta = w.get_scene_metadata()
    assert len(meta["bodies"]) == w.num_bodies
    assert len(meta["joints"]) > 0
    assert any(j["is_actuated"] for j in meta["joints"])

    srv = ViewerServer(w, host="127.0.0.1", port=0)
    srv.start(block=False, open_browser=False)
    try:
        # 1. HTTP static serving
        with urllib.request.urlopen(srv.url + "/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "JoltSim Studio" in html

        # 2. WebSocket metadata + binary JSV1 frame + commands
        async def _check_ws():
            ws_url = srv.url.replace("http://", "ws://") + "/ws"
            async with websockets.connect(ws_url) as ws:
                meta_msg = json.loads(await ws.recv())
                assert meta_msg["type"] == "scene_metadata"
                assert meta_msg["nb"] == w.num_bodies

                frame = await ws.recv()
                assert isinstance(frame, (bytes, bytearray))
                assert frame[:4] == b"JSV1"
                magic, frame_id, sim_time, sps, err_mm, paused, vmode, n_envs, nb, nu, nc, nr, nsv = struct.unpack(
                    "<4sIfffBB2xIIIIII", frame[:48]
                )
                assert nb == w.num_bodies
                assert nu == w.nu
                expected_len = 48 + (n_envs * nb * 3 + n_envs * nb * 4 + nu * 3 + nc * 7 + nr * 7 + nsv * 3) * 4
                assert len(frame) == expected_len

                await ws.send(json.dumps({"cmd": "pause"}))
                await ws.send(json.dumps({"cmd": "save_snapshot"}))
                await ws.send(json.dumps({"cmd": "set_ctrl", "index": 0, "value": 0.25}))
                # Drain until we observe ctrl[0] == 0.25 in the JSV1 payload
                ctrl_offset = 48 + (n_envs * nb * 7 + nu * 2) * 4
                observed_ctrl0 = None
                for _ in range(10):
                    f2 = await ws.recv()
                    _, _, _, _, _, _, _, ne2, nb2, nu2, _, _, _ = struct.unpack("<4sIfffBB2xIIIIII", f2[:48])
                    c_off = 48 + (ne2 * nb2 * 7 + nu2 * 2) * 4
                    c0 = struct.unpack("<f", f2[c_off : c_off + 4])[0]
                    if abs(c0 - 0.25) < 1e-5:
                        observed_ctrl0 = c0
                        break
                assert observed_ctrl0 is not None and abs(observed_ctrl0 - 0.25) < 1e-5
                art0_links = [b for b in meta_msg["bodies"] if b["art_idx"] == 0]
                last_link_idx = art0_links[-1]["link_idx"]
                await ws.send(json.dumps({"cmd": "solve_ik", "art_idx": 0, "link_idx": last_link_idx, "pos": [0.4, 0.0, 0.5]}))
                await ws.send(json.dumps({"cmd": "set_speed", "speed": 0.5}))
                await ws.send(json.dumps({"cmd": "step"}))
                await ws.send(json.dumps({"cmd": "load_snapshot"}))
                await ws.send(json.dumps({"cmd": "reset"}))

        asyncio.run(_check_ws())
    finally:
        srv.stop()


def test_debug_lines_and_get_aabb():
    import numpy as np

    w = joltsim.World()
    bd = joltsim.BodyDesc()
    bd.mass = 1.0
    bd.pos = [1.0, -2.0, 0.5]
    s = joltsim.ShapeDesc()
    s.type = joltsim.ShapeType.Box
    s.half_extents = [0.2, 0.3, 0.4]
    bd.collision_shapes = [s]
    idx = w.add_body(bd)

    bmin, bmax = w.get_aabb(idx)
    assert np.allclose(bmin, [0.8, -2.3, 0.1], atol=0.05)
    assert np.allclose(bmax, [1.2, -1.7, 0.9], atol=0.05)

    vw = joltsim.VecWorld(num_envs=2, num_threads=1)
    v_idx = vw.add_body(bd)
    vmin, vmax = vw.get_aabb(1, v_idx)
    assert np.allclose(vmin, [0.8, -2.3, 0.1], atol=0.05)
    assert np.allclose(vmax, [1.2, -1.7, 0.9], atol=0.05)

    srv = ViewerServer(w, host="127.0.0.1", port=0)
    lid = srv.add_debug_line([0.0, 0.0, 0.0], [1.0, 2.0, 3.0], color=(0.0, 1.0, 0.0))
    frame = srv._pack_frame()
    _, _, _, _, _, _, _, _, _, _, _, nr, _ = struct.unpack("<4sIfffBB2xIIIIII", frame[:48])
    assert nr == 1

    # Replace in place
    lid2 = srv.add_debug_line([0.0, 0.0, 0.0], [2.0, 2.0, 2.0], replace_item_unique_id=lid)
    assert lid2 == lid
    frame2 = srv._pack_frame()
    _, _, _, _, _, _, _, _, _, _, _, nr2, _ = struct.unpack("<4sIfffBB2xIIIIII", frame2[:48])
    assert nr2 == 1

    srv.clear_debug_lines()
    frame3 = srv._pack_frame()
    _, _, _, _, _, _, _, _, _, _, _, nr3, _ = struct.unpack("<4sIfffBB2xIIIIII", frame3[:48])
    assert nr3 == 0
