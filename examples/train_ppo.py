#!/usr/bin/env python3
"""Minimal PyTorch PPO smoke test running CPU JoltSim rollouts with CUDA policy updates."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

import joltsim
import joltsim.envs as jenvs


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.mu = nn.Linear(128, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))
        self.v = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        return self.mu(h), self.v(h).squeeze(-1)

    def act(self, x: torch.Tensor):
        mu, val = self(x)
        std = torch.exp(self.log_std.clamp(-4.0, 1.0))
        dist = Normal(mu, std)
        a = dist.sample()
        logp = dist.log_prob(a).sum(dim=-1)
        return a, logp, val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="PandaReach-v0")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--total-steps", type=int, default=32768)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"

    env = jenvs.make(args.env, num_envs=args.num_envs)
    obs_dim = env.single_observation_space.shape[0]
    act_dim = env.single_action_space.shape[0]

    model = ActorCritic(obs_dim, act_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    obs_np, _ = env.reset(seed=0)
    obs = joltsim.to_torch(obs_np, device=device)

    n_envs = args.num_envs
    T = args.rollout_steps
    num_updates = max(1, args.total_steps // (n_envs * T))

    t_start = time.perf_counter()
    completed_returns = []

    for upd in range(1, num_updates + 1):
        buf_obs = torch.zeros((T, n_envs, obs_dim), device=device)
        buf_act = torch.zeros((T, n_envs, act_dim), device=device)
        buf_logp = torch.zeros((T, n_envs), device=device)
        buf_rew = torch.zeros((T, n_envs), device=device)
        buf_done = torch.zeros((T, n_envs), device=device)
        buf_val = torch.zeros((T, n_envs), device=device)

        for t in range(T):
            with torch.no_grad():
                act, logp, val = model.act(obs)
            act_np = act.cpu().numpy()
            next_obs_np, rew_np, term_np, trunc_np, infos = env.step(act_np)
            if "episode_returns" in infos:
                completed_returns.extend(infos["episode_returns"].tolist())

            buf_obs[t] = obs
            buf_act[t] = act
            buf_logp[t] = logp
            buf_val[t] = val
            buf_rew[t] = joltsim.to_torch(rew_np, device=device)
            buf_done[t] = joltsim.to_torch(np.logical_or(term_np, trunc_np).astype(np.float32), device=device)
            obs = joltsim.to_torch(next_obs_np, device=device)

        with torch.no_grad():
            _, next_val = model(obs)

        # GAE
        adv = torch.zeros_like(buf_rew)
        last_gae = torch.zeros(n_envs, device=device)
        gamma, lam = 0.99, 0.95
        for t in reversed(range(T)):
            next_nonterminal = 1.0 - buf_done[t]
            next_v = next_val if t == T - 1 else buf_val[t + 1]
            delta = buf_rew[t] + gamma * next_v * next_nonterminal - buf_val[t]
            last_gae = delta + gamma * lam * next_nonterminal * last_gae
            adv[t] = last_gae
        ret = adv + buf_val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        b_obs = buf_obs.reshape(-1, obs_dim)
        b_act = buf_act.reshape(-1, act_dim)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)

        for _ in range(4):
            mu, v_pred = model(b_obs)
            std = torch.exp(model.log_std.clamp(-4.0, 1.0))
            dist = Normal(mu, std)
            new_logp = dist.log_prob(b_act).sum(dim=-1)
            ratio = torch.exp(new_logp - b_logp)
            pg_loss = -torch.min(ratio * b_adv, torch.clamp(ratio, 0.8, 1.2) * b_adv).mean()
            v_loss = 0.5 * ((v_pred - b_ret) ** 2).mean()
            loss = pg_loss + 0.5 * v_loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()

        if upd % 4 == 0 or upd == num_updates:
            elapsed = time.perf_counter() - t_start
            sps = (upd * n_envs * T) / elapsed
            mean_ret = float(np.mean(completed_returns[-32:])) if completed_returns else float("nan")
            print(f"[upd {upd:3d}/{num_updates}] steps={upd*n_envs*T:6d} | SPS={sps:8.1f} | mean_ret={mean_ret:7.2f} | device={device}")


if __name__ == "__main__":
    main()
