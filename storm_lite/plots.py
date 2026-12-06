"""Figures and the markdown summary tables for the report."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORDER = ["A*", "Q-learning", "TrueModel-3step", "WM-1step-reward", "WM-1step-goal",
         "WM-3step-reward", "WM-3step-goal", "WM-5step-goal",
         "WM-1step-goal-H2", "WM-3step-goal-H2", "WM-1step-goal-H3", "WM-3step-goal-H3"]
MODE_LABEL = {"fixed": "M0 fixed weights", "harmony2": "M1 HarmonyDream (obs, reward)",
              "harmony3": "M2 ours (obs, reward, rival)"}


def _agg(df, cond):
    d = df[df.condition == cond]
    g = d.groupby("method").agg(success=("success_rate", "mean"), success_sd=("success_rate", "std"),
                                rival=("rival_win_rate", "mean"),
                                reward=("avg_reward", "mean"), steps=("avg_steps", "mean"),
                                steps_succ=("avg_steps_success", "mean"), ms=("ms_per_step", "mean"))
    return g.reindex([m for m in ORDER if m in g.index]).fillna({"success_sd": 0})


def make_all(out):
    figs = os.path.join(out, "figures")
    os.makedirs(figs, exist_ok=True)
    lines = ["# Results summary\n"]

    # 1. Q-learning learning curve
    p = os.path.join(out, "q_curves.csv")
    if os.path.exists(p):
        q = pd.read_csv(p)
        plt.figure(figsize=(6, 3.6))
        for s, d in q.groupby("seed"):
            plt.plot(d["episode"], d["success"].rolling(200, min_periods=20).mean(), label=f"seed {s}")
        plt.xlabel("training episode"); plt.ylabel("success rate (moving avg 200)")
        plt.title("Q-learning learning curve"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(os.path.join(figs, "q_learning_curve.png"), dpi=150); plt.close()
        # sample efficiency: env steps until moving-average success >= 0.5
        eff = []
        for s, d in q.groupby("seed"):
            ma = d["success"].rolling(200, min_periods=20).mean()
            hit = d.loc[ma >= 0.5, "env_steps"]
            eff.append(int(hit.iloc[0]) if len(hit) else None)
        lines.append(f"Q-learning sample efficiency (env steps to reach 50% training success): {eff}\n")

    # 2. benchmark tables + bar chart
    p = os.path.join(out, "eval_results.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        for cond in df.condition.unique():
            g = _agg(df, cond)
            lines.append(f"\n## Condition: {cond}\n")
            lines.append("| Method | Success rate | Rival-win rate | Avg reward | Avg steps | Avg steps (successes) | ms/step |")
            lines.append("|---|---|---|---|---|---|---|")
            for m, r in g.iterrows():
                lines.append(f"| {m} | {r.success:.2f} ± {r.success_sd:.2f} | {r.rival:.2f} | {r.reward:.2f} | "
                             f"{r.steps:.1f} | {r.steps_succ:.1f} | {r.ms:.1f} |")
        conds = list(df.condition.unique())
        fig, axes = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.8), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, cond in zip(axes, conds):
            g = _agg(df, cond)
            ax.bar(range(len(g)), g.success, yerr=g.success_sd, color="#4C72B0", capsize=2)
            ax.set_xticks(range(len(g))); ax.set_xticklabels(g.index, rotation=60, ha="right", fontsize=7)
            ax.set_title(cond, fontsize=9); ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=.3)
        axes[0].set_ylabel("success rate")
        plt.tight_layout(); plt.savefig(os.path.join(figs, "success_by_method.png"), dpi=150); plt.close()

        # loss-mode study: M0 vs M1 vs M2, each with 1-step and 3-step planning
        lm = [("train_layouts", "train"), ("unseen_layouts", "unseen"), ("fast_rival", "fast rival")]
        lm = [(c, t) for c, t in lm if c in conds]
        if lm and "WM-1step-goal-H3" in set(df.method):
            fig, axes = plt.subplots(1, len(lm), figsize=(3.8 * len(lm), 3.6), sharey=True)
            axes = np.atleast_1d(axes)
            lines.append("\n## Loss-mode study (success rate, mean over seeds)\n")
            lines.append("| Condition | Horizon | M0 fixed | M1 HarmonyDream | M2 ours (3 tasks) |")
            lines.append("|---|---|---|---|---|")
            for ax, (cond, title) in zip(axes, lm):
                g = _agg(df, cond)
                for j, (suffix, col) in enumerate((("", "#8C8C8C"), ("-H2", "#4C72B0"), ("-H3", "#C44E52"))):
                    vals = [g.success.get(f"WM-{H}step-goal{suffix}", np.nan) for H in (1, 3)]
                    ax.bar(np.arange(2) + 0.26 * (j - 1), vals, 0.26, color=col,
                           label=["M0", "M1", "M2"][j])
                ax.set_xticks([0, 1]); ax.set_xticklabels(["1-step", "3-step"])
                ax.set_title(title, fontsize=9); ax.set_ylim(0, 1.0); ax.grid(axis="y", alpha=.3)
                for H in (1, 3):
                    v = [g.success.get(f"WM-{H}step-goal{s}", np.nan) for s in ("", "-H2", "-H3")]
                    lines.append(f"| {cond} | {H}-step | " + " | ".join(f"{x:.2f}" for x in v) + " |")
            axes[0].set_ylabel("success rate"); axes[0].legend(fontsize=7)
            plt.tight_layout(); plt.savefig(os.path.join(figs, "loss_mode_comparison.png"), dpi=150); plt.close()

        # horizon study (Exp 2): 1 vs 3 vs 5 step, goal-aware vs reward-only
        g = _agg(df, "train_layouts")
        plt.figure(figsize=(5.5, 3.6))
        for kind, col in (("goal", "#C44E52"), ("reward", "#8172B2")):
            xs, ys = [], []
            for H in (1, 3, 5):
                m = f"WM-{H}step-{kind}"
                if m in g.index:
                    xs.append(H); ys.append(g.loc[m, "success"])
            plt.plot(xs, ys, "o-", color=col, label=f"{kind}-scored")
        plt.xlabel("imagination horizon H"); plt.ylabel("success rate (train layouts)")
        plt.xticks([1, 3, 5]); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(os.path.join(figs, "horizon_study.png"), dpi=150); plt.close()

    # 3. prediction error
    p = os.path.join(out, "pred_error.csv")
    if os.path.exists(p):
        pe = pd.read_csv(p)
        if "mode" not in pe.columns:
            pe["mode"] = "fixed"
        g = pe.groupby(["mode", "condition", "k"]).agg(pos=("pos", "mean"), rpos=("rpos", "mean"),
                                                        flag=("flag", "mean"), mse=("mse", "mean"),
                                                        rew=("reward_mae_1step", "mean")).reset_index()
        lines.append("\n## World-model prediction error (teacher-forced true actions)\n")
        lines.append("| Loss mode | Condition | k | Own position error (cells) | Rival position error (cells) | Key/door flag acc. | Obs MSE | Reward MAE (1-step) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for _, r in g.iterrows():
            lines.append(f"| {MODE_LABEL.get(r['mode'], r['mode'])} | {r.condition} | {int(r.k)} | {r.pos:.3f} | "
                         f"{r.rpos:.3f} | {r.flag:.3f} | {r.mse:.4f} | {r.rew:.3f} |")
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
        for (mode, cond), d in g.groupby(["mode", "condition"]):
            if cond != "train_layouts":
                continue
            axes[0].plot(d["k"], d["pos"], "o-", label=MODE_LABEL.get(mode, mode))
            axes[1].plot(d["k"], d["rpos"], "o-", label=MODE_LABEL.get(mode, mode))
        axes[0].set_title("Own position error", fontsize=9); axes[1].set_title("Rival position error", fontsize=9)
        for ax in axes:
            ax.set_xlabel("prediction horizon k (steps)"); ax.set_ylabel("error (cells)"); ax.grid(alpha=.3)
        axes[0].legend(fontsize=7); plt.tight_layout()
        plt.savefig(os.path.join(figs, "multistep_error.png"), dpi=150); plt.close()

    p = os.path.join(out, "wm_training.csv")
    if os.path.exists(p):
        w = pd.read_csv(p)
        lines.append(f"\nWorld-model training: mean {w.train_seconds.mean():.0f} s per model, "
                     f"{int(w.n_transitions.iloc[0])} transitions.\n")
        if "task_weights" in w.columns:
            lines.append("Learned task weights 1/sigma (harmony2: obs, reward+done; harmony3: own obs, reward+done, rival):\n")
            for _, r in w.iterrows():
                if isinstance(r.task_weights, str) and r.task_weights:
                    lines.append(f"- {r['mode']}, seed {int(r.seed)}: {r.task_weights}")
            lines.append("")

    # 4. data-size study
    p = os.path.join(out, "size_study.csv")
    if os.path.exists(p):
        s = pd.read_csv(p)
        lines.append("\n## Does a more accurate model plan better? (data-size study, 3-step goal-aware)\n")
        lines.append("| Transitions | 1-step pos. err | 3-step pos. err | Reward MAE | Success rate |")
        lines.append("|---|---|---|---|---|")
        for _, r in s.iterrows():
            lines.append(f"| {int(r.n_transitions)} | {r.pos_err_1:.3f} | {r.pos_err_3:.3f} | "
                         f"{r.reward_mae:.3f} | {r.success_rate:.2f} |")
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.plot(s["pos_err_3"], s["success_rate"], "o-")
        for _, r in s.iterrows():
            ax.annotate(f"{int(r.n_transitions)}", (r.pos_err_3, r.success_rate), fontsize=7)
        ax.set_xlabel("3-step position error (cells)"); ax.set_ylabel("planning success rate")
        ax.grid(alpha=.3); plt.tight_layout()
        plt.savefig(os.path.join(figs, "error_vs_success.png"), dpi=150); plt.close()

    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys
    make_all(sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "full"))
