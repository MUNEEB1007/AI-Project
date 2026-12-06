"""Model-free baseline: tabular Q-learning (Experiment 2).

The Q-table is keyed by (layout_seed, x, y, has_key, door_open, gate_phase,
rival_stage, rival_near) - the last two are a coarse view of the other agent.
It never sees a world model; it learns only from rewards.  On a layout it has
never trained on, the table is empty, so behaviour is random - this is exactly
the generalisation weakness we want to measure.
"""
from __future__ import annotations

import pickle

import numpy as np

from .env import N_ACTIONS, SIZE

MAX_PHASE = 8
N_STATES = SIZE * SIZE * 2 * 2 * MAX_PHASE * 3 * 2


def _idx(env):
    # (x, y, has_key, door_open, gate phase, rival stage 0-2, rival near 0/1)
    x, y, k, d, p, rs, rn = env.tabular_state()
    i = (((x * SIZE + y) * 2 + k) * 2 + d) * MAX_PHASE + (p % MAX_PHASE)
    return (i * 3 + rs) * 2 + rn


class QLearningAgent:
    name = "Q-learning"

    def __init__(self, alpha=0.1, gamma=0.99, eps_start=1.0, eps_end=0.05, seed=0):
        self.alpha, self.gamma = alpha, gamma
        self.eps_start, self.eps_end = eps_start, eps_end
        self.rng = np.random.default_rng(seed)
        self.tables = {}
        self.epsilon = 0.0  # greedy at evaluation time

    def _table(self, layout_seed):
        if layout_seed not in self.tables:
            self.tables[layout_seed] = np.zeros((N_STATES, N_ACTIONS))
        return self.tables[layout_seed]

    def reset(self, env, obs):
        pass

    def act(self, env, obs):
        q = self._table(env.layout_seed)[_idx(env)]
        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def train(self, env, layout_seeds, episodes_per_layout, seed=0):
        """Round-robin over the training layouts. Returns a per-episode log."""
        total = episodes_per_layout * len(layout_seeds)
        log = {"episode": [], "reward": [], "success": [], "steps": [], "env_steps": []}
        env_steps = 0
        for ep in range(total):
            frac = min(1.0, ep / (0.7 * total))
            self.epsilon = self.eps_start + frac * (self.eps_end - self.eps_start)
            ls = layout_seeds[ep % len(layout_seeds)]
            env.reset(seed=seed * 1_000_003 + ep, options={"layout_seed": ls})
            Q = self._table(ls)
            total_r, steps, ok = 0.0, 0, False
            while True:
                s = _idx(env)
                a = self.act(env, None)
                _, r, term, trunc, info = env.step(a)
                s2 = _idx(env)
                target = r + (0.0 if term else self.gamma * Q[s2].max())
                Q[s, a] += self.alpha * (target - Q[s, a])
                total_r += r
                steps += 1
                ok = ok or info["success"]
                if term or trunc:
                    break
            env_steps += steps
            log["episode"].append(ep)
            log["reward"].append(total_r)
            log["success"].append(float(ok))
            log["steps"].append(steps)
            log["env_steps"].append(env_steps)
        self.epsilon = 0.0
        return log

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.tables, f)

    def load(self, path):
        with open(path, "rb") as f:
            self.tables = pickle.load(f)
