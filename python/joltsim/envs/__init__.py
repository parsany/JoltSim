from __future__ import annotations

from joltsim.envs.a1_walk import A1WalkEnv
from joltsim.envs.cluttered_grasp import ClutteredGraspEnv
from joltsim.envs.panda_reach import PandaReachEnv

_REGISTRY = {
    "PandaReach-v0": PandaReachEnv,
    "A1Walk-v0": A1WalkEnv,
    "ClutteredGrasp-v0": ClutteredGraspEnv,
}


def make(env_id: str, **kwargs):
    if env_id not in _REGISTRY:
        raise KeyError(f"Unknown JoltSim env '{env_id}'. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[env_id](**kwargs)


__all__ = ["A1WalkEnv", "ClutteredGraspEnv", "PandaReachEnv", "make"]
