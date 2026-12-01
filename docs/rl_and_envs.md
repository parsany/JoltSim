# Vectorized RL & Gymnasium Environments

JoltSim provides a `gymnasium.vector.VectorEnv` wrapper (`joltsim.envs`) backed directly by `VecWorld` for multi-core CPU physics + optional CUDA policy training.

## Built-in Environments

| Env ID | Description |
| --- | --- |
| `PandaReach-v0` | 7-DoF Franka Panda end-effector reaching task |
| `A1Walk-v0` | 12-DoF Unitree A1 quadruped locomotion task |
| `ClutteredGrasp-v0` | Franka Panda reaching/grasping in cluttered multi-object scenes |

```python
import joltsim.envs as jenvs

env = jenvs.make("PandaReach-v0", num_envs=32)
obs, infos = env.reset(seed=0)

for _ in range(100):
    actions = env.action_space.sample()
    obs, rewards, terminated, truncated, infos = env.step(actions)

env.close()
```

## CUDA PPO Training Example

Install the RL extras (`pip install "joltsim[rl]"`) and run the bundled PPO script:

```bash
python examples/train_ppo.py --env PandaReach-v0 --num-envs 32 --total-steps 200000
```

On an RTX 3070 Ti + 16-core CPU, `PandaReach-v0` (32 envs) trains end-to-end at **8,594 SPS**.
