"""Stage 1 ablation: fix what the diagnosis showed (the agent walks into walls the model thinks are open, then repeats the move).

All variants start from the BASELINE world model (M1, HarmonyDream-style loss) and are tested on identical episodes.

    V0  baseline            plain M1 planner (reference)
    V1  + bump memory       do not repeat an action that just failed to move the agent in the same cell (planner only)
    V2  + wall-aware dist   shortest-path distance on the known map replaces Manhattan distance in the score (planner only)
    V12 + bump + wall-aware both planner changes
    V3  + oversampling      M1 retrained with blocked-move and rare-event transitions sampled 4x as often (5 training layouts, same data)
    V4  all three           V3 model + bump memory + wall-aware distance

Notes for the report (state them as they are):
  * V1 uses only observed outcomes. V2 gives the planner the known map for the distance heuristic (like A*); dynamics stay learned.
  * No hyper-parameter was tuned: expiry 6 steps (= gate period), distance cap 50 cells, oversampling weight 4, set before any run.
  * Reference rows: A*, known-model planner (3-step), Q-learning, M0 (fixed-weight model).

    python -m storm_lite.run_generalization_ablation --preset quick     # smoke test
    python -m storm_lite.run_generalization_ablation --preset full      # about 90 minutes on a laptop
    python -m storm_lite.run_generalization_ablation --summarize-only   # rebuild tables from results/ablation_m4/episodes.csv
"""
from __future__ import annotations

import argparse
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .astar import AStarAgent
from .data import collect_episodes
from .env import SIZE, GridKeyEnv, _dist_map
from .planner import TrueModelPlanner, WMPlanner
from .qlearning import QLearningAgent
from .run_experiments import CONDITIONS, TRAIN_LAYOUTS, UNSEEN_LAYOUTS
from .worldmodel import DELTA_SCALE, REWARD_SCALE, TransformerWM, _task_losses, episodes_to_windows, prediction_errors

DEFAULT_ENV = {"slip_prob": 0.1, "gate_period": 6, "rival_speed": 0.8, "rival_noise": 0.1}
PRESETS = {
    "quick": dict(seeds=[0], epochs=3, n_trans=3000, pred_eps=10,
                  eps={"train_layouts": 1, "unseen_layouts": 1, "high_slip": 1, "fast_gates": 1, "fast_rival": 1}),
    "full": dict(seeds=[0, 1, 2], epochs=60, n_trans=20000, pred_eps=60,
                 eps={"train_layouts": 20, "unseen_layouts": 20, "high_slip": 10, "fast_gates": 10, "fast_rival": 10}),
}
BUMP_EXPIRY, DIST_CAP, W_EVENT = 6, 50.0, 4.0
VARIANTS = {  # name -> (model kind, bump, wall-aware distance)
    "V0 baseline": ("base", False, False),
    "V1 +bump memory": ("base", True, False),
    "V2 +wall-aware dist": ("base", False, True),
    "V12 +bump +wall-aware": ("base", True, True),
    "V3 +oversampling": ("over", False, False),
    "V4 all three": ("over", True, True),
}
OUT = os.path.join("results", "ablation_m4")


# ----------------------------------------------------------------------------- planner variants
class AblationPlanner(WMPlanner):
    """WMPlanner with optional bump memory and wall-aware distance (through the planner's score hook)."""

    def __init__(self, model, horizon, bump=False, bfs=False, seed=0):
        super().__init__(model, horizon, True, seed=seed)
        self.bump, self.bfs = bump, bfs
        self.score_hook = self._hook
        self._blocked, self._prev, self._tabs = {}, None, {}

    def reset(self, env, obs):
        super().reset(env, obs)
        self._blocked, self._prev = {}, None

    @staticmethod
    def _pos(obs):
        return int(round(float(obs[0]) * (SIZE - 1))), int(round(float(obs[1]) * (SIZE - 1)))

    def _tables(self, env):
        key = env.layout_seed
        if key not in self._tabs:
            L = env.layout
            cap = lambda a: torch.tensor(np.minimum(a, DIST_CAP), dtype=torch.float32)
            d_key = _dist_map(key, L.key, False)
            d_goal = _dist_map(key, L.goal, True)
            self._tabs[key] = (cap(d_key), cap(d_goal), float(min(d_goal[L.key[1], L.key[0]], DIST_CAP)))
        return self._tabs[key]

    def _wall_aware(self, env, fin):
        d_key, d_goal, leg_kg = self._tables(env)
        x = torch.clamp(torch.round(fin[:, 0] * (SIZE - 1)), 0, SIZE - 1).long()
        y = torch.clamp(torch.round(fin[:, 1] * (SIZE - 1)), 0, SIZE - 1).long()
        have = (fin[:, 2] > 0.5) | (fin[:, 3] > 0.5)  # with the key or an open door the door is passable
        return torch.where(have, d_goal[y, x], torch.clamp(d_key[y, x] + leg_kg, max=DIST_CAP * 2))

    def _hook(self, pl, env, obs, fin, ret, rem, score):
        if self.bump and self._prev is not None:
            ppos, pa, _ = self._prev
            if self._pos(obs) == ppos:  # the last action did not move the agent
                self._blocked[(ppos, pa)] = env.t
        if self.bfs:
            score = ret - self.lam * self._wall_aware(env, fin)
        if self.bump:
            pos, S = self._pos(obs), len(self.seqs)
            mask = torch.zeros(S, dtype=torch.bool)
            for a in range(4):
                tb = self._blocked.get((pos, a))
                if tb is not None and env.t - tb < BUMP_EXPIRY:
                    mask |= self.seqs[:, 0] == a
            if mask.any() and not mask.all():
                score = score - 1000.0 * mask.float()
        return score

    def act(self, env, obs):
        a = super().act(env, obs)
        self._prev = (self._pos(obs), a, env.t)
        return a


# ----------------------------------------------------------------------------- oversampled training (V3)
def train_oversampled(episodes, seed, epochs, batch=256, lr=1e-3):
    """Same model, loss (M1 HarmonyDream-style) and data as the baseline; only the sampling differs:
    transitions with a rare reward / done flag or a blocked move are drawn W_EVENT times as often."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = episodes_to_windows(episodes)
    n = len(data["rew"])
    last = data["obs"][:, -1]
    blocked = (data["next"][:, :2] - last[:, :2]).abs().sum(-1) < 1e-6
    event = ((data["rew"] + 0.1).abs() > 1e-6) | (data["done"] > 0.5)
    w = torch.ones(n)
    w[blocked | event] = W_EVENT
    model = TransformerWM()
    log_sigma = nn.Parameter(torch.zeros(2))
    opt = torch.optim.Adam([{"params": list(model.parameters()), "lr": lr}, {"params": [log_sigma], "lr": 10 * lr}])
    for _ in range(epochs):
        idx = torch.multinomial(w, n, replacement=True)
        for i in range(0, n, batch):
            b = idx[i:i + batch]
            d, r, dl = model(data["obs"][b], data["act"][b])
            tgt = (data["next"][b] - data["obs"][b][:, -1]) * DELTA_SCALE
            tasks = _task_losses("harmony2", d, tgt, r, data["rew"][b] / REWARD_SCALE, dl, data["done"][b])
            sigma = torch.exp(log_sigma)
            loss = sum(t / s + torch.log1p(s) for t, s in zip(tasks, sigma))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model, float(blocked.float().mean()), float(event.float().mean())


# ----------------------------------------------------------------------------- evaluation
def run_ep(env, agent, layout, seed, opts):
    obs, _ = env.reset(seed=seed, options=dict(DEFAULT_ENV, **opts, layout_seed=layout))
    agent.reset(env, obs)
    n = same = 0
    ret = pt = 0.0
    while True:
        px, py = env.x, env.y
        t0 = time.perf_counter()
        a = agent.act(env, obs)
        pt += time.perf_counter() - t0
        obs, r, term, trunc, info = env.step(a)
        ret += r
        n += 1
        same += (env.x, env.y) == (px, py)
        if term or trunc:
            return {"success": float(info["success"]), "rival": float(info["rival_won"]), "reward": ret, "steps": n,
                    "stuck": same / n, "plan_s": pt}


def eval_agent(name, H, agent, seed, cfg, rows):
    for cond, n_eps in cfg["eps"].items():
        layouts, opts = CONDITIONS[cond]
        env = GridKeyEnv()
        i = 0
        for li, lay in enumerate(layouts):
            for e in range(n_eps):
                r = run_ep(env, agent, lay, 12345 + 1000 * li + e, opts)
                rows.append({"method": name, "H": H, "seed": seed, "cond": cond, "ep": i, **r})
                i += 1


def load(mode, seed):
    m = TransformerWM()
    m.load_state_dict(torch.load(os.path.join("results", "full", "models", f"wm_{mode}_seed{seed}.pt"), map_location="cpu"))
    m.eval()
    return m


def run_all(cfg):
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    pred_train = collect_episodes(TRAIN_LAYOUTS, 6000, seed=778)[:cfg["pred_eps"]]
    pred_unseen = collect_episodes(UNSEEN_LAYOUTS, 6000, seed=779)[:cfg["pred_eps"]]
    rows, pred_rows, t0 = [], [], time.time()
    for s in cfg["seeds"]:
        print(f"== seed {s}: training oversampled model ==", flush=True)
        eps = collect_episodes(TRAIN_LAYOUTS, cfg["n_trans"], seed=100 + s)  # same data as the baseline models
        over, blk, evt = train_oversampled(eps, s, cfg["epochs"])
        torch.save(over.state_dict(), os.path.join(OUT, "models", f"wm_oversampled_seed{s}.pt"))
        print(f"   {time.time() - t0:.0f}s; blocked transitions {100 * blk:.1f}%, rare-event transitions {100 * evt:.1f}% of the data", flush=True)
        models = {"base": load("harmony2", s), "over": over}
        for kind, mdl in (("M1 baseline model", models["base"]), ("V3 oversampled model", over), ("M0 fixed model", load("fixed", s))):
            for cond, pe in (("train_layouts", pred_train), ("unseen_layouts", pred_unseen)):
                res, rew_mae = prediction_errors(mdl, pe)
                for k, d in res.items():
                    pred_rows.append({"model": kind, "seed": s, "cond": cond, "k": k, "reward_mae": rew_mae, **d})
        torch.manual_seed(s)
        for H in (1, 3):
            for name, (kind, bump, bfs) in VARIANTS.items():
                eval_agent(name, H, AblationPlanner(models[kind], H, bump, bfs, seed=s), s, cfg, rows)
                print(f"   seed {s} H={H} {name:<24} done ({time.time() - t0:.0f}s)", flush=True)
            eval_agent("M0 fixed (old baseline)", H, WMPlanner(load("fixed", s), H, True, seed=s), s, cfg, rows)
        q = QLearningAgent()
        q.load(os.path.join("results", "full", "models", f"q_seed{s}.pkl"))
        eval_agent("Q-learning", 0, q, s, cfg, rows)
        if s == cfg["seeds"][0]:
            eval_agent("A*", 0, AStarAgent(), s, cfg, rows)
            eval_agent("Known model (3-step)", 3, TrueModelPlanner(3, True), s, cfg, rows)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "episodes.csv"), index=False)
        pd.DataFrame(pred_rows).to_csv(os.path.join(OUT, "pred_error.csv"), index=False)
    print(f"Done in {(time.time() - t0) / 60:.1f} min", flush=True)


# ----------------------------------------------------------------------------- summary
def boot_ci(x, n=2000):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(0)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize():
    df = pd.read_csv(os.path.join(OUT, "episodes.csv"))
    pe = pd.read_csv(os.path.join(OUT, "pred_error.csv"))
    conds = ["train_layouts", "unseen_layouts", "high_slip", "fast_gates", "fast_rival"]
    order = list(VARIANTS) + ["M0 fixed (old baseline)", "Q-learning", "A*", "Known model (3-step)"]
    L = ["# Stage 1 ablation: fixing wall bumps (results/ablation_m4)\n",
         "Base model: M1 (HarmonyDream-style). Identical episodes for every row. Success = reached the goal first. "
         "Seeds: " + str(sorted(int(x) for x in df.seed.unique())) + ". Episodes per condition and seed: "
         + ", ".join(f"{c}: {int(df[(df.cond == c)].groupby(['method', 'H', 'seed']).size().max())}" for c in conds) + ".\n",
         "V0 = baseline; V1 = +bump memory (planner); V2 = +wall-aware distance on the known map (planner); V12 = both; "
         "V3 = +oversampling of blocked/rare-event transitions (retrained); V4 = V3 + V1 + V2. "
         "Reference rows: M0, Q-learning, A*, known-model planner.\n"]
    rows_csv = []
    for H in (1, 3):
        sub = df[(df.H == H) | (df.H == 0) | (df.method == "Known model (3-step)")]
        L += [f"\n## Success rate / average reward, H = {H} for learned planners\n",
              "| Method | " + " | ".join(c.replace("_", " ") for c in conds) + " | gap (unseen - train) | wasted steps (train) | rival wins (train) | ms/step |",
              "|---|" + "---|" * (len(conds) + 4)]
        for m in order:
            d = sub[sub.method == m]
            if d.empty:
                continue
            cells, vals = [], {}
            for c in conds:
                x = d[d.cond == c]
                vals[c] = x.success.mean()
                cells.append(f"{x.success.mean():.3f} / {x.reward.mean():+.2f}")
            tr = d[d.cond == "train_layouts"]
            ms = 1000 * d.plan_s.sum() / d.steps.sum()
            L.append(f"| {m} | " + " | ".join(cells) + f" | {vals['unseen_layouts'] - vals['train_layouts']:+.3f} | "
                     f"{100 * tr.stuck.mean():.0f}% | {tr.rival.mean():.2f} | {ms:.1f} |")
            rows_csv.append({"H": H, "method": m, **{c: vals[c] for c in conds}, "gap": vals["unseen_layouts"] - vals["train_layouts"],
                             "stuck_train": tr.stuck.mean(), "rival_train": tr.rival.mean(), "ms_per_step": ms})
        L += [f"\n### Paired change vs V0 baseline, H = {H} (success rate, 95% bootstrap CI over episodes; * = interval excludes 0)\n",
              "| Variant | " + " | ".join(c.replace("_", " ") for c in conds) + " |", "|---|" + "---|" * len(conds)]
        base = df[(df.method == "V0 baseline") & (df.H == H)]
        for m in list(VARIANTS)[1:] + ["M0 fixed (old baseline)"]:
            d = df[(df.method == m) & (df.H == H)]
            cells = []
            for c in conds:
                a = d[d.cond == c].set_index(["seed", "ep"]).success
                b = base[base.cond == c].set_index(["seed", "ep"]).success
                diff = (a - b.reindex(a.index)).dropna().values
                lo, hi = boot_ci(diff)
                cells.append(f"{diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" *" if lo > 0 or hi < 0 else ""))
            L.append(f"| {m} | " + " | ".join(cells) + " |")
    pe2 = pe.groupby(["model", "cond", "k"]).agg(pos=("pos", "mean"), rpos=("rpos", "mean"), rew=("reward_mae", "mean")).reset_index()
    L += ["\n## World-model prediction error (cells; reward MAE in reward units; teacher-forced true actions)\n",
          "| Model | Condition | k | own position | rival position | reward MAE (1-step) |", "|---|---|---|---|---|---|"]
    for _, r in pe2.iterrows():
        L.append(f"| {r['model']} | {r.cond.replace('_', ' ')} | {int(r.k)} | {r.pos:.3f} | {r.rpos:.3f} | {r.rew:.3f} |")
    L.append("\nPlanner-only variants (V1, V2, V12) share the M1 baseline model, so their prediction error equals the baseline's.\n")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    pd.DataFrame(rows_csv).to_csv(os.path.join(OUT, "summary_table.csv"), index=False)
    # figure: success by variant on train / unseen
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, H in zip(axes, (1, 3)):
        names = list(VARIANTS) + ["M0 fixed (old baseline)"]
        w = 0.38
        for j, c in enumerate(("train_layouts", "unseen_layouts")):
            vals = [df[(df.method == m) & (df.H == H) & (df.cond == c)].success.mean() for m in names]
            ax.bar(np.arange(len(names)) + (j - 0.5) * w, vals, w, label=c.replace("_", " "), color=["#4C72B0", "#C44E52"][j])
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels([n.split(" ")[0] if n.startswith("V") else "M0" for n in names])
        ax.set_title(f"{H}-step imagination")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("success rate")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "ablation_success.png"), dpi=150)
    plt.close()
    print("summary written to", OUT)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="quick")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if args.preset == "quick" and not args.summarize_only:
        OUT = os.path.join("results", "ablation_m4_quick")
    torch.set_num_threads(max(1, os.cpu_count() or 2))
    if not args.summarize_only:
        os.makedirs(OUT, exist_ok=True)
        run_all(PRESETS[args.preset])
    summarize()


if __name__ == "__main__":
    main()
