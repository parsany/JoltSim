# JoltSim Studio (Browser 3D UI)

**JoltSim Studio** (`joltsim.viewer`) is a single-port HTTP + WebSocket Three.js inspector for `World` and `VecWorld` (requiring the optional `[ui]` extra: `websockets`).

## Launching from Python or CLI

```python
import joltsim
from joltsim.viewer import ViewerServer, launch

w = joltsim.World()
w.add_ground_plane()
panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
w.add_articulation(panda.desc)
w.optimize_broadphase()

launch(w, host="127.0.0.1", port=8765, open_browser=True, block=True)
```

## Interactive Features
- **Light / Dark Theme:** Toggle via the Sun/Moon button in the top bar (persisted in `localStorage`).
- **Shift+Drag Perturbation:** Hold `Shift` and drag any dynamic body to apply a critically damped spring-damper force toward the cursor.
- **IK Gizmo & Joint Sliders:** Enable the IK gizmo or adjust joint targets directly from the right panel.
- **Multi-Env Grid View:** Pass a `VecWorld` (or run `python examples/viewer_demo.py --vec`) to inspect parallel environments in a grid or single-env view.

## Programmatic Debug Lines

When driving `ViewerServer` non-blockingly from Python, overlay 3D trajectories, target axes, or grasp vectors:

```python
srv = ViewerServer(w, port=8765).start(block=False, open_browser=True)
line_id = srv.add_debug_line([0.0, 0.0, 0.0], [0.45, 0.0, 0.25], life_time=0.0)
srv.add_debug_line([0.0, 0.0, 0.0], [0.50, 0.1, 0.30], replace_item_unique_id=line_id)
srv.remove_debug_line(line_id)
srv.clear_debug_lines()
```
