# Benchmarks & Cross-Engine Validation

All benchmarks below were measured on a 16-thread `x86_64` CPU (`dt = 1/60s`, `substeps = 4` / `240 Hz`).

## 1. JoltSim vs. MuJoCo 4.0.1 CPU (`benchmarks/bench_mujoco.py`)

| Benchmark | Envs | JoltSim | MuJoCo 4.0.1 CPU | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Batched Raycast / LiDAR (4,096 rays/env) | 1 | 4.98 Mrays/s | 1.17 Mrays/s | **4.24x** |
| Batched Raycast / LiDAR (4,096 rays/env) | 16 | 32.75 Mrays/s | 7.13 Mrays/s | **4.59x** |
| Batched Raycast / LiDAR (4,096 rays/env) | 64 | 39.28 Mrays/s | 8.46 Mrays/s | **4.64x** |
| 100-Object Clutter (`dt=1/60s`, 4 substeps) | 1 | 987.1 steps/s | 867.2 steps/s | 1.14x |
| 100-Object Clutter (`dt=1/60s`, 4 substeps) | 16 | 5,800.3 steps/s | 3,955.1 steps/s | 1.47x |
| 100-Object Clutter (`dt=1/60s`, 4 substeps) | 64 | 6,354.1 steps/s | 4,515.9 steps/s | 1.41x |

## 2. JoltSim vs. PyBullet (`benchmarks/bench_throughput.py`, `num_velocity_steps=16`, `num_position_steps=4`)

| Scene | Envs | JoltSim (steps/s) | PyBullet-1Proc | PyBullet-MultiProc (16w) | Speedup vs MP |
| --- | ---: | ---: | ---: | ---: | ---: |
| `panda` (9 DoF) | 8 | 58,849 | 7,109 | 36,938 | 1.59x |
| `panda` (9 DoF) | 32 | 66,936 | — | 36,797 | 1.82x |
| `panda` (9 DoF) | 64 | 61,474 | — | 17,029 | 3.61x |
| `a1` (12 DoF) | 8 | 20,316 | 1,832 | 11,947 | 1.70x |
| `a1` (12 DoF) | 32 | 37,958 | — | 12,500 | 3.04x |
| `clutter` (Panda + 100 objs) | 8 | 8,265 | 535 | 2,729 | 3.03x |
| `clutter` (Panda + 100 objs) | 64 | 10,869 | — | 1,676 | **6.48x** |

## 3. Joint Stability & 3-Engine Validation
- **Franka Panda steady-state joint separation:** `0.037–0.046 mm` across 0x–20x payloads (`benchmarks/bench_stability.py`).
- **Unitree A1 10s stand+trot steady separation:** `0.390 mm`.
- **3-Way RNEA & Contact Validation (`tests/test_cross_engine_validation.py`, `tests/test_dynamics_crosscheck.py`):** Full inverse dynamics $\tau = M(q)\ddot{q} + C(q, \dot{q})\dot{q} + g(q)$, Jacobians, mass matrices, restitution ($h_1/h_0 \approx e^2$), Coulomb sliding/rolling friction, double-pendulum energy conservation, and LiDAR hit accuracy are cross-checked against **MuJoCo 4.0.1**, **PyBullet 3.2.7**, and analytical physics.

## 4. Repeatable Validation & Speed-vs-Accuracy Suite (`examples/`)

Run all 5 experiments together (exports CSVs + Pareto SVG charts to `examples/results/`):

```bash
python examples/run_validation_suite.py --quick   # Fast check (~10s)
python examples/run_validation_suite.py           # Full sweeps
```

| Experiment | Scope | Observed Highlights |
| --- | --- | --- |
| `examples/01_panda_validation.py` | Panda $M(q)$, $J(q)$, RNEA, sine tracking, 10s hold & solver sweep vs. MuJoCo/PyBullet | `M0` RMSE `1.29e-07`, `RNEA` RMSE `1.65e-06 Nm`, `J0` RMSE `4.13e-09`, trajectory RMSE `0.0156 rad` vs. MuJoCo |
| `examples/02_a1_validation.py` | Unitree A1 stand + trot tilt, momentum, & `dt`/substep sweep vs. MuJoCo (`implicitfast`) & PyBullet | `0.399 mm` steady joint separation at `60 Hz / 4 substeps` |
| `examples/03_contacts_and_energy.py` | Double-pendulum energy drift, restitution $e^2$, Coulomb ramp, & 5-box stack | Restitution error `< 0.001`, ramp sliding/rolling error `0.26–0.51%`, stack pen `0.002 mm` |
| `examples/04_clutter_666_pareto.py` | 666 falling boxes/spheres across JoltSim, MuJoCo 4.0.1, PyBullet | `60Hz/s2/v8`: **238.5 steps/s** (`1.62x` MJ, `9.9x` PB, `1.29 mm` pen); `60Hz/s4/v16`: **108.4 steps/s** (`1.36x` MJ, `7.1x` PB, `0.79 mm` pen) |
| `examples/05_lidar_validation.py` | Hit distance/normal accuracy vs. Analytical & MuJoCo `mj_multiRay`, 1–64 env scaling | Distance RMSE `4.01e-07 m`, normal RMSE `2.78e-07` (`0.72x–0.77x` on 2 spheres; `4.24x–4.64x` on 100-object clutter in `bench_mujoco.py`) |
