"""Experiment 2: race-aware planning score.

Question: does adding the rival to the planner's score help, and does it help the rival-aware model (M2) most?

    score_plain = sum_t gamma^(t-1) r_t - lam * d_self(s_H)
    score_race  = score_plain + mu * ( d_rival(s_H) - d_self(s_H) )            (d_rival from the model's predicted rival position)

Because the AI's actions barely change where the model predicts the rival to be, the race term mostly acts like a larger
distance weight. So there is a CONTROL: 'lamctl' = plain score with lam' = lam + mu and no rival term. Any benefit of the
rival term itself is race minus lamctl.

Protocol (fixed before looking at test results):
  * mu is tuned on the BASELINE model (M1) only, on training layouts with episode seeds different from the test seeds,
    then the same mu is used for every model (so nothing is tuned in favour of M2).
  * test: M0, M1, M2 x 3 seeds x horizons {1, 3} x conditions {train, unseen, fast_rival}, identical episodes for every config.
  * paired bootstrap confidence intervals over episodes.

    python -m storm_lite.run_race_aware --preset quick     # smoke test
    python -m storm_lite.run_race_aware --preset full      # about 50 minutes on a laptop
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from .env import GridKeyEnv
from .planner import WMPlanner
from .run_experiments import CONDITIONS
from .worldmodel import TransformerWM

DEFAULT_ENV = {"slip_prob": 0.1, "gate_period": 6, "rival_speed": 0.8, "rival_noise": 0.1}
MODELS = {"M0": "fixed", "M1": "harmony2", "M2": "harmony3"}
MU_GRID = [0.0, 0.1, 0.2, 0.4]
PRESETS = {
    "quick": dict(seeds=[0], tune_eps=1, test_eps={"train_layouts": 2, "unseen_layouts": 1, "fast_rival": 1}),
    "full": dict(seeds=[0, 1, 2], tune_eps=8, test_eps={"train_layouts": 20, "unseen_layouts": 10, "fast_rival": 10}),
}


def load(mode, seed, root):
    m = TransformerWM()
    m.load_state_dict(torch.load(os.path.join(root, "full", "models", f"wm_{mode}_seed{seed}.pt"), map_location="cpu"))
    m.eval()
    return m


def run_ep(env, agent, layout, seed, opts):
    obs, _ = env.reset(seed=seed, options=dict(DEFAULT_ENV, **opts, layout_seed=layout))
    agent.reset(env, obs)
    same = n = 0
    while True:
        px, py = env.x, env.y
        obs, r, term, trunc, info = env.step(agent.act(env, obs))
        n += 1
        same += (env.x, env.y) == (px, py)
        if term or trunc:
            return {"success": float(info["success"]), "rival": float(info["rival_won"]), "steps": n, "stuck": same / n}


def run_set(model, H, lam, mu, cond, eps_per_layout, base_seed, agent_seed):
    layouts, opts = CONDITIONS[cond]
    env = GridKeyEnv()
    agent = WMPlanner(model, H, True, lam=lam, mu=mu, seed=agent_seed)
    rows = []
    for li, lay in enumerate(layouts):
        for e in range(eps_per_layout):
            rows.append(run_ep(env, agent, lay, base_seed + 1000 * li + e, opts))
    return rows


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="quick")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    cfg = PRESETS[args.preset]
    out = os.path.join(args.results, "race_aware" if args.preset == "full" else "race_aware_quick")
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 2))
    t0 = time.time()
    lam = 0.2

    # ------------------------------------------------ tuning of mu on the baseline model (M1) only
    print("== Tuning mu on M1 (training layouts, episode seeds 777+) ==", flush=True)
    tune_rows = []
    for H in (1, 3):
        for mu in MU_GRID:
            succ = []
            for s in cfg["seeds"]:
                rows = run_set(load("harmony2", s, args.results), H, lam, mu, "train_layouts", cfg["tune_eps"], 777, s)
                succ += [r["success"] for r in rows]
            tune_rows.append({"H": H, "mu": mu, "success": float(np.mean(succ)), "n": len(succ)})
            print(f"  H={H} mu={mu:.1f}: success {np.mean(succ):.3f} (n={len(succ)})", flush=True)
    tune = pd.DataFrame(tune_rows)
    tune.to_csv(os.path.join(out, "tuning.csv"), index=False)
    mu_star, note = {}, {}
    for H in (1, 3):
        t = tune[tune.H == H]
        best_any = t.loc[t.success.idxmax()]
        pos = t[t.mu > 0]
        pick = pos.loc[pos.success.idxmax()]  # best NON-ZERO mu, so the comparison is never degenerate
        mu_star[H] = float(pick.mu)
        note[H] = "tuning preferred mu = 0 (race term not helpful on M1)" if best_any.mu == 0 and best_any.success > pick.success else "tuning picked this mu"
    print("mu* =", mu_star, note, flush=True)

    # ------------------------------------------------ test
    print("== Test ==", flush=True)
    all_rows = []
    for name, mode in MODELS.items():
        for s in cfg["seeds"]:
            model = load(mode, s, args.results)
            for H in (1, 3):
                mu = mu_star[H]
                confs = {"plain": (lam, 0.0), "race": (lam, mu), "lamctl": (lam + mu, 0.0)}
                for cond, n_eps in cfg["test_eps"].items():
                    for cname, (l, m) in confs.items():
                        rows = run_set(model, H, l, m, cond, n_eps, 12345, s)
                        for i, r in enumerate(rows):
                            all_rows.append({"model": name, "seed": s, "H": H, "cond": cond, "config": cname, "ep": i, **r})
                    d = pd.DataFrame([r for r in all_rows if (r["model"], r["seed"], r["H"], r["cond"]) == (name, s, H, cond)])
                    g = d.groupby("config").success.mean()
                    print(f"  {name} seed {s} H={H} {cond:15s} plain {g['plain']:.2f}  race {g['race']:.2f}  lamctl {g['lamctl']:.2f}", flush=True)
        pd.DataFrame(all_rows).to_csv(os.path.join(out, "episodes.csv"), index=False)
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(out, "episodes.csv"), index=False)

    # ------------------------------------------------ summary with paired bootstrap CIs
    L = ["# Race-aware score experiment\n",
         f"lambda = {lam}; mu tuned on M1 only: mu*(H=1) = {mu_star[1]} ({note[1]}); mu*(H=3) = {mu_star[3]} ({note[3]}).\n",
         f"Seeds {cfg['seeds']}; episodes per layout: {cfg['test_eps']}. Identical episodes for plain / race / lamctl.\n",
         "plain = original score; race = + mu (d_rival - d_self); lamctl = lambda raised by mu, NO rival term (control).\n",
         "## Tuning on M1 (success, training layouts)\n", "| H | " + " | ".join(f"mu={m}" for m in MU_GRID) + " |", "|---|" + "---|" * len(MU_GRID)]
    for H in (1, 3):
        L.append(f"| {H} | " + " | ".join(f"{tune[(tune.H == H) & (tune.mu == m)].success.iloc[0]:.3f}" for m in MU_GRID) + " |")
    L += ["\n## Test results (pooled over seeds; 95% bootstrap CI of the paired difference)\n",
          "| Model | H | Condition | plain | race | lamctl | race - plain [CI] | race - lamctl [CI] | wasted steps plain / race |",
          "|---|---|---|---|---|---|---|---|---|"]

    def paired(a, b, key):
        pa = a.set_index(key).success
        pb = b.set_index(key).success
        d = (pa - pb.reindex(pa.index)).dropna().values
        lo, hi = boot_ci(d)
        flag = " *" if (lo > 0 or hi < 0) else ""
        return d.mean(), lo, hi, flag

    for name in MODELS:
        for H in (1, 3):
            for cond in cfg["test_eps"]:
                sub = df[(df.model == name) & (df.H == H) & (df.cond == cond)]
                p, r, c = (sub[sub.config == k] for k in ("plain", "race", "lamctl"))
                key = ["seed", "ep"]
                d1 = paired(r, p, key)
                d2 = paired(r, c, key)
                L.append(f"| {name} | {H} | {cond} | {p.success.mean():.2f} | {r.success.mean():.2f} | {c.success.mean():.2f} | "
                         f"{d1[0]:+.3f} [{d1[1]:+.3f}, {d1[2]:+.3f}]{d1[3]} | {d2[0]:+.3f} [{d2[1]:+.3f}, {d2[2]:+.3f}]{d2[3]} | "
                         f"{100 * p.stuck.mean():.0f}% / {100 * r.stuck.mean():.0f}% |")
    L.append("\n`*` = the 95% interval excludes 0. Rival-win rates are in episodes.csv.\n")
    L += ["## Pooled over all models (train layouts)\n", "| H | plain | race | lamctl | race - plain | race - lamctl |", "|---|---|---|---|---|---|"]
    for H in (1, 3):
        sub = df[(df.H == H) & (df.cond == "train_layouts")]
        p, r, c = (sub[sub.config == k] for k in ("plain", "race", "lamctl"))
        d1, d2 = paired(r, p, ["model", "seed", "ep"]), paired(r, c, ["model", "seed", "ep"])
        L.append(f"| {H} | {p.success.mean():.3f} | {r.success.mean():.3f} | {c.success.mean():.3f} | {d1[0]:+.3f} [{d1[1]:+.3f}, {d1[2]:+.3f}]{d1[3]} | "
                 f"{d2[0]:+.3f} [{d2[1]:+.3f}, {d2[2]:+.3f}]{d2[3]} |")
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Results in {out}/", flush=True)


if __name__ == "__main__":
    main()
