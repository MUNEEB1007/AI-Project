"""Multi-step (rollout) training study: does training the world model on its own K-step
rollouts reduce compounding error and make deeper planning work?

    python -m storm_lite.run_multistep --preset full

Compares M0 (fixed, 1-step loss; loaded from results/full/models if present, else retrained)
with M3 (multistep, K-step rollout loss) on the same data, seeds and evaluation episodes.
Outputs: results/multistep/{pred_error.csv, eval_results.csv, summary.md}
"""
from __future__ import annotations

import argparse
import os
import time

import pandas as pd
import torch

from .data import collect_episodes
from .evaluate import evaluate
from .planner import WMPlanner
from .run_experiments import CONDITIONS, TRAIN_LAYOUTS, UNSEEN_LAYOUTS
from .worldmodel import TransformerWM, prediction_errors, train_world_model

PRESETS = {"quick": dict(n_trans=3000, epochs=3, seeds=[0], eval_eps=1, pred_eps=10),
           "full": dict(n_trans=20000, epochs=60, seeds=[0, 1, 2], eval_eps=6, pred_eps=60)}
EVAL_CONDS = ["train_layouts", "unseen_layouts", "fast_rival"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="quick")
    ap.add_argument("--k", type=int, default=3, help="rollout length used in the training loss")
    ap.add_argument("--baseline_dir", default=os.path.join("results", "full", "models"))
    args = ap.parse_args()
    cfg = PRESETS[args.preset]
    out = os.path.join("results", "multistep" if args.preset == "full" else "multistep_quick")
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 2))
    t0 = time.time()
    val = collect_episodes(TRAIN_LAYOUTS, 2000, seed=777)
    pred_sets = {"train_layouts": collect_episodes(TRAIN_LAYOUTS, 6000, seed=778)[:cfg["pred_eps"]],
                 "unseen_layouts": collect_episodes(UNSEEN_LAYOUTS, 6000, seed=779)[:cfg["pred_eps"]]}
    pred_rows, rows = [], []
    for s in cfg["seeds"]:
        eps = collect_episodes(TRAIN_LAYOUTS, cfg["n_trans"], seed=100 + s)
        models = {}
        path = os.path.join(args.baseline_dir, f"wm_fixed_seed{s}.pt")
        if args.preset == "full" and os.path.exists(path):
            m = TransformerWM(); m.load_state_dict(torch.load(path)); m.eval(); models["fixed"] = m
            print(f"seed {s}: loaded baseline {path}", flush=True)
        else:
            models["fixed"], _ = train_world_model(eps, cfg["epochs"], seed=s, loss_mode="fixed",
                                                   val_episodes=val, verbose=False)
        print(f"seed {s}: training multistep K={args.k}", flush=True)
        models["multistep"], log = train_world_model(eps, cfg["epochs"], seed=s, loss_mode="multistep",
                                                     val_episodes=val, rollout_k=args.k)
        torch.save(models["multistep"].state_dict(), os.path.join(out, "models", f"wm_multistep_seed{s}.pt"))
        print(f"  trained in {log['train_seconds']:.0f}s", flush=True)
        for mode, model in models.items():
            for cond, pe in pred_sets.items():
                res, rew_mae = prediction_errors(model, pe)
                for k, d in res.items():
                    pred_rows.append({"mode": mode, "seed": s, "condition": cond, "k": k,
                                      "reward_mae_1step": rew_mae, **d})
            for cond in EVAL_CONDS:
                layouts, opts = CONDITIONS[cond]
                for H in (1, 3):
                    r = evaluate(WMPlanner(model, H, True, seed=s), layouts, cfg["eval_eps"], opts)
                    rows.append({"mode": mode, "method": f"WM-{H}step-goal", "condition": cond, "seed": s, **r})
                    print(f"  {mode:9s} {cond:15s} H={H} success {r['success_rate']:.2f} "
                          f"rival-wins {r['rival_win_rate']:.2f}", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(out, "eval_results.csv"), index=False)
            pd.DataFrame(pred_rows).to_csv(os.path.join(out, "pred_error.csv"), index=False)

    pe = pd.DataFrame(pred_rows)
    ev = pd.DataFrame(rows)
    L = ["# Multi-step loss study\n", f"Rollout length K={args.k}, {len(cfg['seeds'])} seeds, "
         f"{cfg['eval_eps']} episodes per layout.\n", "## Success rate (mean ± sd over seeds)\n",
         "| Condition | Horizon | M0 fixed (1-step loss) | M3 multi-step loss |", "|---|---|---|---|"]
    for cond in EVAL_CONDS:
        for H in (1, 3):
            cells = []
            for mode in ("fixed", "multistep"):
                v = ev[(ev["mode"] == mode) & (ev.condition == cond) & (ev.method == f"WM-{H}step-goal")]
                cells.append(f"{v.success_rate.mean():.2f} ± {v.success_rate.std(ddof=0):.2f} "
                             f"(rival wins {v.rival_win_rate.mean():.2f})")
            L.append(f"| {cond} | {H}-step | " + " | ".join(cells) + " |")
    L += ["\n## Prediction error (cells; teacher-forced true actions)\n",
          "| Mode | Condition | k | Own pos | Rival pos | Obs MSE | Reward MAE |", "|---|---|---|---|---|---|---|"]
    g = pe.groupby(["mode", "condition", "k"]).mean(numeric_only=True).reset_index()
    for _, r in g.iterrows():
        L.append(f"| {r['mode']} | {r.condition} | {int(r.k)} | {r.pos:.3f} | {r.rpos:.3f} | "
                 f"{r.mse:.4f} | {r.reward_mae_1step:.3f} |")
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Results in {out}/", flush=True)


if __name__ == "__main__":
    main()
