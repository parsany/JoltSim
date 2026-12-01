# JoltSim Studio (Browser 3D UI)

**JoltSim Studio** is an interactive Three.js 3D inspector served over a single local HTTP + WebSocket port from Python. It works locally and over SSH port-forwarding.

## Launching from Python

```python
import joltsim
from joltsim.viewer import launch

w = joltsim.World()
w.add_ground_plane()
panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
w.add_articulation(panda.desc)
w.optimize_broadphase()

launch(w, port=8765)
```

Or run the bundled demo directly:
```bash
# Single Franka Panda + dynamic cube (with interactive Pick Demo)
python examples/viewer_demo.py

# 16-env VecWorld grid view
python examples/viewer_demo.py --vec

# Headless / SSH server (open http://localhost:8765 after ssh -L 8765:localhost:8765)
python examples/viewer_demo.py --no-browser --port 8765
```

## Interactive Features
- **Transport Controls:** Play / Pause, Single-Step, Speed multiplier (`0.25x`–`4x`), Reset, and Save/Load Snapshots.
- **Joint Sliders & IK:** Drag individual joint targets in the right panel or run the built-in Panda Pick Demo.
- **Physics Overlays:** Toggle contact points/normals, LiDAR rays, soft-body wireframes, body frames, and sites.
- **3D Perturbation:** Hold `Shift + Drag` on any dynamic body to apply spring-like external forces directly in 3D.

## Programmatic Debug Lines (`add_debug_line`)
When driving `ViewerServer` from Python, you can draw 3D trajectories, target frames, or grasp axes:

```python
from joltsim.viewer import ViewerServer

srv = ViewerServer(w, port=8765).start(block=False, open_browser=True)
line_id = srv.add_debug_line([0.0, 0.0, 0.0], [0.45, 0.0, 0.25], life_time=0.0)
# Update in place:
srv.add_debug_line([0.0, 0.0, 0.0], [0.50, 0.1, 0.30], replace_item_unique_id=line_id)
# Clear all:
srv.clear_debug_lines()
```
