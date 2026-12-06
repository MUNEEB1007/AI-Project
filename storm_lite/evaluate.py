"""Shared evaluation loop: every method is evaluated under identical conditions."""
from __future__ import annotations

import time

import numpy as np

from .env import GridKeyEnv


def run_episode(env, agent, layout_seed, seed, options=None):
    opts = {"layout_seed": layout_seed}
    if options:
        opts.update(options)
    obs, _ = env.reset(seed=seed, options=opts)
    agent.reset(env, obs)
    total, steps, ok, lost, plan_time = 0.0, 0, False, False, 0.0
    while True:
        t0 = time.perf_counter()
        a = agent.act(env, obs)
        plan_time += time.perf_counter() - t0
        obs, r, term, trunc, info = env.step(a)
        total += r
        steps += 1
        ok = ok or info["success"]
        lost = lost or info["rival_won"]
        if term or trunc:
            break
    return {"reward": total, "steps": steps, "success": float(ok), "rival_won": float(lost),
            "plan_time": plan_time}


def evaluate(agent, layout_seeds, episodes_per_layout, options=None, seed=12345):
    """Returns aggregate metrics over len(layout_seeds)*episodes_per_layout episodes."""
    env = GridKeyEnv()
    rows = []
    for li, ls in enumerate(layout_seeds):
        for e in range(episodes_per_layout):
            rows.append(run_episode(env, agent, ls, seed + 1000 * li + e, options))
    succ = np.array([r["success"] for r in rows])
    steps = np.array([r["steps"] for r in rows])
    n_steps = steps.sum()
    return {
        "success_rate": float(succ.mean()),
        "avg_reward": float(np.mean([r["reward"] for r in rows])),
        "rival_win_rate": float(np.mean([r["rival_won"] for r in rows])),
        "avg_steps": float(steps.mean()),
        "avg_steps_success": float(steps[succ > 0].mean()) if succ.any() else float("nan"),
        "ms_per_step": float(1000 * sum(r["plan_time"] for r in rows) / max(n_steps, 1)),
        "n_episodes": len(rows),
    }
