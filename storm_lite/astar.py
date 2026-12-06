"""Classical baseline: A* over the TRUE static dynamics (Experiment 1).

A* ignores the rival (it plans as if alone) and re-plans every step, so it only
reacts to the rival when the rival physically blocks a cell.

Search state = (x, y, has_key, door_open, gate_phase).  Including the gate phase
makes this a time-expanded search, so the plan can wait for gates to open.  The
plan is recomputed every step, which handles random "slip" disturbances.
"""
from __future__ import annotations

import heapq
import itertools

import numpy as np

from .env import DOOR, GATE, GOAL, MOVES, N_ACTIONS, SIZE, TRAP, WALL


def astar_plan(env):
    L = env.layout
    grid = L.grid
    period = env.gate_period
    half = period // 2
    gx, gy = L.goal
    start = (env.x, env.y, env.has_key, env.door_open, env.t % period)

    def h(s):
        return abs(s[0] - gx) + abs(s[1] - gy)

    tie = itertools.count()
    open_ = [(h(start), next(tie), 0, start, None)]
    best = {start: 0}
    parent = {}
    while open_:
        _, _, g, s, _ = heapq.heappop(open_)
        if (s[0], s[1]) == (gx, gy):
            acts = []
            while s in parent:
                s, a = parent[s]
                acts.append(a)
            return acts[::-1]
        if g > best.get(s, 1e9):
            continue
        x, y, k, d, p = s
        for a, (dx, dy) in enumerate(MOVES):
            nx, ny = x + dx, y + dy
            nk, nd = k, d
            if 0 <= nx < SIZE and 0 <= ny < SIZE:
                c = grid[ny, nx]
                if c == WALL or c == TRAP:
                    nx, ny = x, y
                elif c == DOOR and not (k or d):
                    nx, ny = x, y
                elif c == GATE and p < half:
                    nx, ny = x, y
                else:
                    if c == DOOR and k:
                        nd = 1
                    if (nx, ny) == L.key:
                        nk = 1
            else:
                nx, ny = x, y
            ns = (nx, ny, nk, nd, (p + 1) % period)
            ng = g + 1
            if ng < best.get(ns, 1e9):
                best[ns] = ng
                parent[ns] = (s, a)
                heapq.heappush(open_, (ng + h(ns), next(tie), ng, ns, a))
    return None


class AStarAgent:
    name = "A*"

    def __init__(self, epsilon=0.0, seed=0):
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    def reset(self, env, obs):
        pass

    def act(self, env, obs):
        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        plan = astar_plan(env)
        if plan:
            return plan[0]
        return int(self.rng.integers(N_ACTIONS))
