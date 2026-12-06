"""Imagination planners (the core of the project).

Both planners do the same thing, only the source of the imagined future differs:

    for every action sequence of length H:
        imagine the next H states (and rewards)
        score = sum_t gamma^t * reward_t  -  lam * remaining_distance(final state)   <- goal-aware
    execute only the FIRST action of the best sequence, then re-plan.

WMPlanner       -> futures come from the LEARNED transformer world model (Exp 4/5).
TrueModelPlanner-> futures come from the REAL simulator (Exp 3, reference).

horizon=1 is the baseline "1-step imagination"; horizon=3 (or 5) is our proposed
Multi-Horizon Goal-Aware Imagination.  goal_aware=False scores by reward only.

remaining_distance = Manhattan distance along the remaining task stages
(position -> key -> door -> goal, skipping completed stages).
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import torch

from .env import N_ACTIONS, SIZE
from .worldmodel import SEQ_LEN


def _seqs(horizon):
    return torch.tensor(list(itertools.product(range(N_ACTIONS), repeat=horizon)), dtype=torch.long)


def remaining_distance(x, y, has_key, door_open, lm):
    """Vectorised (torch) or scalar remaining Manhattan distance.  x, y in cells."""
    kx, ky = lm["key"]
    dx_, dy_ = lm["door"]
    gx, gy = lm["goal"]

    def d(ax, ay, bx, by):
        return abs(ax - bx) + abs(ay - by)

    if isinstance(x, torch.Tensor):
        s0 = d(x, y, kx, ky) + d(kx, ky, dx_, dy_) + d(dx_, dy_, gx, gy)
        s1 = d(x, y, dx_, dy_) + d(dx_, dy_, gx, gy)
        s2 = d(x, y, gx, gy)
        return torch.where(door_open, s2, torch.where(has_key, s1, s0))
    if door_open:
        return d(x, y, gx, gy)
    if has_key:
        return d(x, y, dx_, dy_) + d(dx_, dy_, gx, gy)
    return d(x, y, kx, ky) + d(kx, ky, dx_, dy_) + d(dx_, dy_, gx, gy)


class WMPlanner:
    """Plans inside the learned world model (imagination)."""

    def __init__(self, model, horizon=3, goal_aware=True, lam=0.2, gamma=0.95, seed=0, mu=0.0):
        self.model, self.horizon = model, horizon
        self.goal_aware, self.lam, self.gamma = goal_aware, lam, gamma
        # mu > 0 = race-aware score: + mu * (rival's remaining distance - our remaining distance)
        # evaluated at the imagined final state (experiment in run_race_aware.py). mu = 0 is the original planner.
        self.mu = mu
        # optional hook(planner, env, obs, fin, ret, rem, score) -> score, used by run_generalization_ablation.py. None = off.
        self.score_hook = None
        self.rng = np.random.default_rng(seed)
        self.seqs = _seqs(horizon)
        self.name = f"WM-{horizon}step" + ("-goal" if goal_aware else "-reward")
        self.last_imagined = []  # [(x, y), ...] of the best imagined trajectory (for the demo)
        self.last_pred_reward = 0.0
        self.last_pred_obs = None
        self.last_candidates = []

    def reset(self, env, obs):
        self.h_obs, self.h_act = [], []

    @torch.no_grad()
    def act(self, env, obs):
        L, H, S = SEQ_LEN, self.horizon, len(self.seqs)
        self.h_obs.append(obs)
        n = len(self.h_obs)
        idx = range(n - L, n)
        O0 = np.stack([self.h_obs[max(i, 0)] for i in idx])
        A0 = np.array([self.h_act[i] if 0 <= i < len(self.h_act) else -1 for i in idx])
        O = torch.tensor(O0, dtype=torch.float32).unsqueeze(0).repeat(S, 1, 1)
        A = torch.tensor(A0, dtype=torch.long).unsqueeze(0).repeat(S, 1)
        ret = torch.zeros(S)
        alive = torch.ones(S)
        disc = 1.0
        path = []
        first_reward = None
        for k in range(H):
            A[:, -1] = self.seqs[:, k]
            nxt, rew, pdone = self.model.predict(O, A)
            if k == 0:
                first_reward = rew
            ret += disc * alive * rew
            alive = alive * (pdone < 0.5).float()
            disc *= self.gamma
            path.append(nxt)
            O = torch.cat([O[:, 1:], nxt.unsqueeze(1)], 1)
            A = torch.cat([A[:, 1:], torch.full((S, 1), -1, dtype=torch.long)], 1)
        score = ret
        rem = torch.zeros(S)
        if self.goal_aware:
            fin = path[-1]
            rem = remaining_distance(fin[:, 0] * (SIZE - 1), fin[:, 1] * (SIZE - 1),
                                     fin[:, 2] > 0.5, fin[:, 3] > 0.5, env.landmarks())
            score = ret - self.lam * rem
            if self.mu:
                rem_riv = remaining_distance(fin[:, 6] * (SIZE - 1), fin[:, 7] * (SIZE - 1),
                                             fin[:, 8] > 0.5, fin[:, 3] > 0.5, env.landmarks())
                score = score + self.mu * (rem_riv - rem)
        if self.score_hook is not None:
            score = self.score_hook(self, env, obs, path[-1], ret, rem, score)
        score = score + 1e-6 * torch.rand(S)  # random tie-break
        best = int(torch.argmax(score))
        # numbers behind the decision, shown by the arena UI (does not affect behaviour)
        top = torch.topk(score, min(3, S)).indices.tolist()
        self.last_candidates = [{"seq": tuple(self.seqs[i].tolist()), "ret": float(ret[i]),
                                 "dist": float(rem[i]), "score": float(score[i]), "chosen": i == best} for i in top]
        self.last_imagined = [(float(p[best, 0]) * (SIZE - 1), float(p[best, 1]) * (SIZE - 1)) for p in path]
        self.last_pred_reward = float(first_reward[best])
        self.last_pred_obs = path[0][best].numpy().copy()
        a = int(self.seqs[best, 0])
        self.h_act.append(a)
        return a


class TrueModelPlanner:
    """Same planner, but imagination = the real simulator (known dynamics, Exp 3)."""

    def __init__(self, horizon=3, goal_aware=True, lam=0.2, gamma=0.95, seed=0):
        self.horizon, self.goal_aware, self.lam, self.gamma = horizon, goal_aware, lam, gamma
        self.rng = np.random.default_rng(seed)
        self.seqs = list(itertools.product(range(N_ACTIONS), repeat=horizon))
        self.name = f"TrueModel-{horizon}step"
        self.last_imagined = []
        self.last_candidates = []

    def reset(self, env, obs):
        pass

    def act(self, env, obs):
        lm = env.landmarks()
        best_score, best_seqs = -1e9, []
        cands = []
        for seq in self.seqs:
            sim = env.clone(deterministic=True)  # no slip; rival modelled as always moving
            ret, disc = 0.0, 1.0
            for a in seq:
                _, r, term, trunc, _ = sim.step(a)
                ret += disc * r
                disc *= self.gamma
                if term or trunc:
                    break
            score = ret
            dist = 0.0
            if self.goal_aware:
                dist = float(remaining_distance(sim.x, sim.y, sim.has_key, sim.door_open, lm))
                score -= self.lam * dist
            cands.append({"seq": tuple(seq), "ret": float(ret), "dist": dist, "score": float(score), "chosen": False})
            if score > best_score + 1e-9:
                best_score, best_seqs = score, [seq]
            elif abs(score - best_score) <= 1e-9:
                best_seqs.append(seq)
        pick = best_seqs[int(self.rng.integers(len(best_seqs)))]
        top = sorted(cands, key=lambda c: -c["score"])[:3]
        for c in top:
            c["chosen"] = c["seq"] == tuple(pick)
        if not any(c["chosen"] for c in top):
            top[0]["chosen"] = True
        self.last_candidates = top
        # imagined positions of the chosen sequence (for the demo overlay)
        sim, path = env.clone(deterministic=True), []
        for a in pick:
            sim.step(a)
            path.append((float(sim.x), float(sim.y)))
        self.last_imagined = path
        return int(pick[0])
