"""Experience collection for the world model."""
from __future__ import annotations

import numpy as np

from .astar import AStarAgent
from .env import GridKeyEnv


class RandomAgent:
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self, env, obs):
        pass

    def act(self, env, obs):
        return int(self.rng.integers(4))


def collect_episodes(layout_seeds, n_transitions, seed=0, slip_prob=0.1, gate_period=6,
                     astar_fraction=0.5, astar_eps=0.3):
    """Collect trajectories until >= n_transitions.

    Half the episodes use a random policy, half use an epsilon-noisy A* policy
    (a pure random policy almost never reaches key/door/goal, so the model would
    never see those rewards).  A* is used ONLY to generate training experience.
    """
    rng = np.random.default_rng(seed)
    env = GridKeyEnv(slip_prob=slip_prob, gate_period=gate_period)
    rand_agent = RandomAgent(seed)
    astar_agent = AStarAgent(epsilon=astar_eps, seed=seed)
    episodes, total, i = [], 0, 0
    while total < n_transitions:
        ls = layout_seeds[int(rng.integers(len(layout_seeds)))]
        agent = astar_agent if rng.random() < astar_fraction else rand_agent
        obs, _ = env.reset(seed=int(rng.integers(1 << 30)), options={"layout_seed": ls})
        ep = {"obs": [obs], "act": [], "rew": [], "done": [], "layout": ls}
        while True:
            a = agent.act(env, obs)
            obs, r, term, trunc, _ = env.step(a)
            ep["obs"].append(obs)
            ep["act"].append(a)
            ep["rew"].append(r)
            ep["done"].append(float(term))
            if term or trunc:
                break
        ep["obs"] = np.array(ep["obs"], dtype=np.float32)
        episodes.append(ep)
        total += len(ep["act"])
        i += 1
    return episodes
