"""Runs every experiment end-to-end and writes CSVs, models and a summary.

    python -m storm_lite.run_experiments --preset quick   # ~5 min smoke test
    python -m storm_lite.run_experiments --preset full    # the real results

Outputs go to results/<preset>/ :
    q_curves.csv        Q-learning learning curves            (Exp 2)
    wm_training.csv     world-model training loss             (compute cost)
    pred_error.csv      one-step / k-step prediction error    (Exp 3)
    eval_results.csv    every method x condition x seed       (Exp 1,2,4,5,6)
    summary.md          tables used in the report
    models/             saved Q-tables and world models
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from .astar import AStarAgent
from .data import collect_episodes
from .env import GridKeyEnv
from .evaluate import evaluate
from .planner import TrueModelPlanner, WMPlanner
from .qlearning import QLearningAgent
from .worldmodel import prediction_errors, train_world_model

TRAIN_LAYOUTS = [0, 1, 2, 3, 4]
UNSEEN_LAYOUTS = [100, 101, 102, 103, 104]

PRESETS = {
    "quick": dict(q_eps=400, n_trans=4000, epochs=8, seeds=[0], eval_eps=2, pred_eps=30,
                  size_study=[1000, 4000]),
    "full": dict(q_eps=8000, n_trans=20000, epochs=60, seeds=[0, 1, 2], eval_eps=6, pred_eps=60,
                 size_study=[1000, 5000, 20000]),
}

# loss mode -> name suffix.  M0 = fixed weights, M1 = HarmonyDream-style (obs, reward),
# M2 = our variant (obs, reward, rival).
MODES = {"fixed": "", "harmony2": "-H2", "harmony3": "-H3"}

# condition name -> (layouts, env options)
CONDITIONS = {
    "train_layouts": (TRAIN_LAYOUTS, {}),
    "unseen_layouts": (UNSEEN_LAYOUTS, {}),
    "high_slip": (TRAIN_LAYOUTS, {"slip_prob": 0.3}),
    "fast_gates": (TRAIN_LAYOUTS, {"gate_period": 4}),
    "fast_rival": (TRAIN_LAYOUTS, {"rival_speed": 1.0, "rival_noise": 0.0}),  # new rival behaviour
}
SLOW_METHODS = {"WM-5step-goal"}  # only evaluated once, on two conditions (compute cost)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="quick")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = PRESETS[args.preset]
    out = args.out or os.path.join("results", args.preset)
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    t_start = time.time()

    # ------------------------------------------------ Q-learning (Exp 2)
    print("== Training Q-learning ==", flush=True)
    q_agents, q_rows = {}, []
    for s in cfg["seeds"]:
        t0 = time.time()
        q = QLearningAgent(seed=s)
        log = q.train(GridKeyEnv(), TRAIN_LAYOUTS, cfg["q_eps"], seed=s)
        q.save(os.path.join(out, "models", f"q_seed{s}.pkl"))
        q_agents[s] = q
        secs = time.time() - t0
        for i in range(len(log["episode"])):
            q_rows.append({"seed": s, "episode": log["episode"][i], "reward": log["reward"][i],
                           "success": log["success"][i], "env_steps": log["env_steps"][i]})
        print(f"  seed {s}: {secs:.0f}s, final success {np.mean(log['success'][-200:]):.2f}", flush=True)
    pd.DataFrame(q_rows).to_csv(os.path.join(out, "q_curves.csv"), index=False)

    # ------------------------------------- world models (Exp 4) + accuracy (Exp 3)
    print("== Training world models ==", flush=True)
    models, wm_rows, pred_rows = {}, [], []
    val_train = collect_episodes(TRAIN_LAYOUTS, 2000, seed=777)
    pred_train = collect_episodes(TRAIN_LAYOUTS, 6000, seed=778)[:cfg["pred_eps"]]
    pred_unseen = collect_episodes(UNSEEN_LAYOUTS, 6000, seed=779)[:cfg["pred_eps"]]
    for s in cfg["seeds"]:
        eps = collect_episodes(TRAIN_LAYOUTS, cfg["n_trans"], seed=100 + s)  # same data for every loss mode
        for mode in MODES:
            print(f"  seed {s}, loss mode '{mode}'", flush=True)
            model, log = train_world_model(eps, epochs=cfg["epochs"], seed=s, loss_mode=mode,
                                           val_episodes=val_train)
            tag = f"wm_{mode}_seed{s}"
            torch.save(model.state_dict(), os.path.join(out, "models", tag + ".pt"))
            models[(mode, s)] = model
            wm_rows.append({"mode": mode, "seed": s, "n_transitions": cfg["n_trans"],
                            "train_seconds": log["train_seconds"], "final_loss": log["train_loss"][-1],
                            "final_val_obs_mse": log["val_obs_mse"][-1],
                            "task_weights": " ".join(f"{w:.3f}" for w in log["task_weights"])})
            for cond, pe in (("train_layouts", pred_train), ("unseen_layouts", pred_unseen)):
                res, rew_mae = prediction_errors(model, pe)
                for k, d in res.items():
                    pred_rows.append({"mode": mode, "seed": s, "condition": cond, "k": k,
                                      "reward_mae_1step": rew_mae, **d})
    pd.DataFrame(wm_rows).to_csv(os.path.join(out, "wm_training.csv"), index=False)
    pd.DataFrame(pred_rows).to_csv(os.path.join(out, "pred_error.csv"), index=False)

    # -------------------------------------------- benchmark evaluation
    print("== Evaluating methods ==", flush=True)
    rows = []

    def record(method, cond, seed, res):
        rows.append({"method": method, "condition": cond, "seed": seed, **res})
        print(f"  {cond:15s} {method:20s} seed {seed}: success {res['success_rate']:.2f} "
              f"rival-wins {res['rival_win_rate']:.2f} reward {res['avg_reward']:6.2f} steps {res['avg_steps']:5.1f} "
              f"{res['ms_per_step']:.1f} ms/step", flush=True)

    for cond, (layouts, opts) in CONDITIONS.items():
        record("A*", cond, 0, evaluate(AStarAgent(), layouts, cfg["eval_eps"], opts))
        record("TrueModel-3step", cond, 0, evaluate(TrueModelPlanner(3, True), layouts, cfg["eval_eps"], opts))
        for s in cfg["seeds"]:
            record("Q-learning", cond, s, evaluate(q_agents[s], layouts, cfg["eval_eps"], opts))
            for mode, suffix in MODES.items():
                if mode == "fixed":   # baseline gets the full planning ablation
                    variants = [(1, False), (1, True), (3, False), (3, True), (5, True)]
                else:                 # harmony variants: the two goal-aware planners are enough
                    variants = [(1, True), (3, True)]
                for H, goal in variants:
                    base = f"WM-{H}step-" + ("goal" if goal else "reward")
                    if base in SLOW_METHODS and (cond not in ("train_layouts", "unseen_layouts")
                                                 or s != cfg["seeds"][0]):
                        continue  # 5-step planning costs ~100-200 ms/step: evaluate it once, on 2 conditions
                    planner = WMPlanner(models[(mode, s)], H, goal, seed=s)
                    record(base + suffix, cond, s, evaluate(planner, layouts, cfg["eval_eps"], opts))
        pd.DataFrame(rows).to_csv(os.path.join(out, "eval_results.csv"), index=False)

    # ------------------- data-size study: does a more accurate model plan better?
    print("== Data-size study ==", flush=True)
    size_rows = []
    for n in cfg["size_study"]:
        eps = collect_episodes(TRAIN_LAYOUTS, n, seed=900 + n)
        accs = []
        for s in cfg["seeds"][:2]:  # 2 seeds per size to reduce noise
            model, _ = train_world_model(eps, epochs=cfg["epochs"], seed=s, val_episodes=val_train, verbose=False)
            res, rew_mae = prediction_errors(model, pred_train)
            ev = evaluate(WMPlanner(model, 3, True), TRAIN_LAYOUTS, cfg["eval_eps"])
            accs.append((res[1]["pos"], res[3]["pos"], rew_mae, ev["success_rate"], ev["avg_reward"]))
        a = np.mean(accs, axis=0)
        size_rows.append({"n_transitions": n, "pos_err_1": a[0], "pos_err_3": a[1],
                          "reward_mae": a[2], "success_rate": a[3], "avg_reward": a[4]})
        print(f"  n={n}: 3-step pos err {a[1]:.2f}, success {a[3]:.2f}", flush=True)
    pd.DataFrame(size_rows).to_csv(os.path.join(out, "size_study.csv"), index=False)

    from .plots import make_all
    make_all(out)
    print(f"Done in {(time.time() - t_start) / 60:.1f} min. Results in {out}/", flush=True)


if __name__ == "__main__":
    main()
