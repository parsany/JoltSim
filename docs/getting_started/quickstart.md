# Quickstart

## Single World (`World`)

```python
import numpy as np
import joltsim

w = joltsim.World()
w.add_ground_plane(z=0.0, friction=0.8)

panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
art_idx = w.add_articulation(panda.desc)
w.optimize_broadphase()

w.ctrl[:7] = [0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.8]
for _ in range(120):
    w.step(1.0 / 60.0, substeps=4)

print("qpos:", np.round(w.qpos, 3))
print("EE pos:", np.round(w.body_pos[w.body_id("panda_link7")], 3))
```

## Parallel Vectorized World (`VecWorld`)

```python
import numpy as np
import joltsim

vw = joltsim.VecWorld(num_envs=32, num_threads=0)
vw.add_ground_plane(z=-0.01)

panda = joltsim.load_urdf(joltsim.get_asset_path("franka_panda/panda.urdf"), fixed_base=True)
vw.add_articulation(panda.desc)
vw.optimize_broadphase()

vw.ctrl[:] = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7, 0.03, 0.03], dtype=np.float32)
for _ in range(120):
    vw.step(1.0 / 60.0, substeps=4)

print("qpos shape:", vw.qpos.shape, "max joint err (mm):", np.max(vw.joint_error) * 1000.0)
```
