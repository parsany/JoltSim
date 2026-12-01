import numpy as np
import pytest

import joltsim
import joltsim.envs as jenvs


@pytest.mark.parametrize("env_id", ["PandaReach-v0", "A1Walk-v0", "ClutteredGrasp-v0"])
def test_gym_vector_envs_step_and_autoreset(env_id):
    env = jenvs.make(env_id, num_envs=4, num_threads=2, max_episode_steps=20)
    obs, info = env.reset(seed=123)
    assert obs.shape == (4, *env.single_observation_space.shape)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))

    saw_reset = False
    for _ in range(25):
        actions = env.action_space.sample()
        obs, rewards, terminated, truncated, infos = env.step(actions)
        assert obs.shape == (4, *env.single_observation_space.shape)
        assert rewards.shape == (4,)
        assert np.all(np.isfinite(obs))
        assert np.all(np.isfinite(rewards))
        if "final_observation" in infos:
            saw_reset = True
    assert saw_reset


def test_to_torch_cuda_bridge():
    torch = pytest.importorskip("torch")
    arr1 = np.arange(24, dtype=np.float32).reshape(4, 6)
    arr2 = (np.arange(24, dtype=np.float32).reshape(4, 6) + 100.0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t1 = joltsim.to_torch(arr1, device=dev, non_blocking=True)
    t2 = joltsim.to_torch(arr2, device=dev, non_blocking=True)
    assert t1.shape == (4, 6) and t2.shape == (4, 6)
    assert t1.dtype == torch.float32
    assert np.allclose(t1.cpu().numpy(), arr1)
    assert np.allclose(t2.cpu().numpy(), arr2)
