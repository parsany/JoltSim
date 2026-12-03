# Reinforcement Learning & PyTorch CUDA Bridge

## Gymnasium `VectorEnv` (`joltsim.envs`, `joltsim.gym`)

`JoltVectorEnv` wraps a `VecWorld` as a standard `gymnasium.vector.VectorEnv` with zero-copy stepping and automatic per-environment resets (`reset_envs`).

Built-in environments registered via `joltsim.envs.make(env_id, **kwargs)`:
- `PandaReach-v0` (`joltsim.envs.PandaReachEnv`): 7-DoF Franka Panda end-effector reaching.
- `A1Walk-v0` (`joltsim.envs.A1WalkEnv`): 12-DoF Unitree A1 quadruped locomotion.
- `ClutteredGrasp-v0` (`joltsim.envs.ClutteredGraspEnv`): Franka Panda manipulation in multi-object clutter.

```python
import joltsim.envs as jenvs

env = jenvs.make("PandaReach-v0", num_envs=32)
obs, infos = env.reset(seed=0)
obs, rewards, terminated, truncated, infos = env.step(env.action_space.sample())
env.close()
```

## PyTorch CUDA Bridge (`joltsim.to_torch`)

`joltsim.to_torch(array, device="cuda", non_blocking=True)` lazily imports `torch`, ensures C-contiguity via `np.ascontiguousarray(array)`, wraps with `torch.from_numpy(...)`, and transfers CUDA tensors via `.pin_memory().to(device=device, non_blocking=non_blocking)` (falling back cleanly to CPU if CUDA is unavailable).

Import `joltsim` never requires `torch` or `gymnasium` unless `to_torch()` or `joltsim.gym` / `joltsim.envs` is called.
