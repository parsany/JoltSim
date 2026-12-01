from __future__ import annotations

from pathlib import Path
from typing import Tuple

import gymnasium as gym
import numpy as np

import joltsim
from joltsim.gym import JoltVectorEnv

_DEFAULT_PANDA_URDF = (
    Path(__file__).resolve().parents[4]
    / "bullet3/examples/pybullet/gym/pybullet_data/franka_panda/panda.urdf"
)


class PandaReachEnv(JoltVectorEnv):
    """Fixed-base 7-DoF Franka Panda reaching randomized 3D end-effector goals."""

    def __init__(
        self,
        num_envs: int = 16,
        num_threads: int = 0,
        urdf_path: str | Path = _DEFAULT_PANDA_URDF,
        max_episode_steps: int = 150,
    ) -> None:
        cfg = joltsim.SolverConfig()
        cfg.num_velocity_steps = 16
        cfg.num_position_steps = 4
        cfg.max_bodies = 64
        cfg.max_body_pairs = 512
        cfg.max_contact_constraints = 256

        vw = joltsim.VecWorld(num_envs=num_envs, num_threads=num_threads, config=cfg)
        vw.add_ground_plane(z=-0.01)
        model = joltsim.load_urdf(urdf_path, fixed_base=True, default_kp=250.0, default_kd=25.0)
        vw.add_articulation(model.desc)
        vw.optimize_broadphase()

        # Ground is body 0; links start at body 1. Last merged link is panda_hand (before 2 fingers).
        self._ee_body_idx = 1 + len(model.link_names) - 3
        self._nominal = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7], dtype=np.float32)
        self._goals = np.zeros((num_envs, 3), dtype=np.float32)

        obs_dim = 7 + 7 + 3 + 3  # qpos[:7], qvel[:7], ee_pos(3), goal(3)
        single_obs = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        single_act = gym.spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        super().__init__(vw, single_obs, single_act, dt=1.0 / 60.0, substeps=4, max_episode_steps=max_episode_steps)

    def _reset_task_envs(self, env_ids: np.ndarray) -> None:
        n = len(env_ids)
        self._goals[env_ids, 0] = self.np_random.uniform(0.30, 0.65, size=n).astype(np.float32)
        self._goals[env_ids, 1] = self.np_random.uniform(-0.30, 0.30, size=n).astype(np.float32)
        self._goals[env_ids, 2] = self.np_random.uniform(0.25, 0.65, size=n).astype(np.float32)
        self.vec_world.ctrl[env_ids, :7] = self._nominal
        self.vec_world.ctrl[env_ids, 7:9] = 0.03

    def _apply_actions(self, actions: np.ndarray) -> None:
        # Residual target around nominal pose
        self.vec_world.ctrl[:, :7] = self._nominal + 0.8 * actions
        self.vec_world.ctrl[:, 7:9] = 0.03

    def _compute_observations(self) -> np.ndarray:
        q = self.vec_world.qpos[:, :7]
        dq = np.clip(self.vec_world.qvel[:, :7], -10.0, 10.0)
        ee = self.vec_world.body_pos[:, self._ee_body_idx, :]
        return np.concatenate([q, dq, ee, self._goals], axis=1).astype(np.float32)

    def _compute_rewards_and_dones(self) -> Tuple[np.ndarray, np.ndarray]:
        ee = self.vec_world.body_pos[:, self._ee_body_idx, :]
        dist = np.linalg.norm(ee - self._goals, axis=1)
        success = dist < 0.03
        rewards = (-dist + 1.0 * success.astype(np.float32)).astype(np.float32)
        terminated = np.zeros(self.num_envs, dtype=bool)
        return rewards, terminated
