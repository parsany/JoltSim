# JoltSim Examples & Cross-Engine Validation

This folder holds both quickstart/RL examples and the 5-part cross-engine validation & speed-vs-accuracy suite comparing **JoltSim** against **MuJoCo 4.0.1**, **PyBullet 3.2.7**, and **analytical physics**.

## Quickstart, Studio & RL Examples
| Script | Description | Command |
| --- | --- | --- |
| [`verify_install.py`](verify_install.py) | Standalone install check across single `World`, `VecWorld`, camera + optical flow, and `PandaReach-v0` | `python examples/verify_install.py` |
| [`viewer_demo.py`](viewer_demo.py) | Launch JoltSim Studio in browser (single Franka Panda + target cube, or `--vec` 16-env grid) | `python examples/viewer_demo.py` |
| [`train_ppo.py`](train_ppo.py) | End-to-end PyTorch CUDA PPO training on `PandaReach-v0` (`VecWorld` CPU physics + GPU policy updates) | `python examples/train_ppo.py` |
| [`colab_quickstart.ipynb`](colab_quickstart.ipynb) | Interactive Colab notebook quickstart | — |

## Validation & Speed-vs-Accuracy Suite
| Script | Scope & Reference Engines | Outputs (`examples/results/`) |
| --- | --- | --- |
| [`01_panda_validation.py`](01_panda_validation.py) | Franka Panda $M(q)$, $J(q)$, full RNEA $\tau$, sine-tracking trajectories, 10s hold stability, and solver Pareto sweep vs. **MuJoCo** & **PyBullet** | `01_panda_validation.csv`, `01_panda_pareto.svg` |
| [`02_a1_validation.py`](02_a1_validation.py) | Unitree A1 10s stand + trot contact stability, trunk tilt, joint drift, linear momentum, and `dt`/substep sweep vs. **MuJoCo** & **PyBullet** | `02_a1_validation.csv`, `02_a1_pareto.svg` |
| [`03_contacts_and_energy.py`](03_contacts_and_energy.py) | Double-pendulum energy drift ($K+U$) vs. **MuJoCo**; analytical restitution ($h_1/h_0 \approx e^2$), Coulomb sliding/rolling ramp, and 5-box stack penetration | `03_contacts_and_energy.csv`, `03_double_pendulum_energy.svg` |
| [`04_clutter_666_pareto.py`](04_clutter_666_pareto.py) | 666 falling boxes/spheres across **JoltSim**, **MuJoCo CPU**, and **PyBullet** sweeping `dt` & solver iterations (throughput vs. ground penetration) | `04_clutter_666_pareto.csv`, `04_clutter_666_pareto.svg` |
| [`05_lidar_validation.py`](05_lidar_validation.py) | Batched raycast hit distance & surface normal accuracy vs. **Analytical** & **MuJoCo `mj_multiRay`**, plus 1–64 env scaling | `05_lidar_validation.csv`, `05_lidar_scaling.svg` |
| [`run_validation_suite.py`](run_validation_suite.py) | Unified runner for Experiments `01`–`05` (`--quick` for fast smoke run) | All CSV + SVG reports |

### Run All Validations
```bash
# Quick check (~15s)
python examples/run_validation_suite.py --quick

# Full sweeps (writes CSVs + SVGs to examples/results/)
python examples/run_validation_suite.py
```
