"""Figures and equation images for the report (docs/report/figures/).

Run from the project root:  .\\.venv\\Scripts\\python.exe docs\\report\\make_figures.py
Torch-free on purpose. Every number below is copied from the result tables in
results/full, results/multistep, results/ablation_m4 and results/auto_improve (summary.md files).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

OUT = os.path.join("docs", "report", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "cm",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "figure.dpi": 100, "savefig.dpi": 300, "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})
GREY, RED, BLUE, GREEN, GOLD, PURPLE = "#8c8c8c", "#c44e52", "#2f6f8f", "#4c8c4a", "#d9a441", "#7a5aa6"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


def label_bars(ax, bars, fmt="{:.2f}", fs=7.5):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.012, fmt.format(h), ha="center", va="bottom", fontsize=fs)


def panel(ax, tag):
    ax.text(-0.02, 1.08, tag, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")


# ---------------------------------------------------------------- Fig 2: architecture (crop of the slide drawing)
im = Image.open(os.path.join("docs", "slides", "preview", "slide10.png")).convert("RGB")
im.crop((40, 150, 1560, 880)).save(os.path.join(OUT, "fig_architecture.png"), dpi=(300, 300))
Image.open(os.path.join("docs", "slides", "assets", "game.png")).convert("RGB").save(os.path.join(OUT, "fig_game.png"))

# ---------------------------------------------------------------- Fig 3: initial benchmark + Q-learning curve
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"width_ratios": [1.5, 1]})
names = ["A*", "Q-learning", "Known model\n(3-step)", "Learned model\n(1-step)"]
tr, un = [0.57, 0.38, 0.60, 0.29], [0.43, 0.00, 0.33, 0.02]
x = np.arange(4)
b1 = a.bar(x - 0.19, tr, 0.36, color=BLUE, label="train layouts")
b2 = a.bar(x + 0.19, un, 0.36, color=RED, label="unseen layouts")
label_bars(a, b1)
label_bars(a, b2)
a.set_xticks(x)
a.set_xticklabels(names)
a.set_ylim(0, 0.78)
a.set_ylabel("success rate")
a.legend(frameon=False, loc="upper right", ncol=2)
panel(a, "(a)")
q = pd.read_csv(os.path.join("results", "full", "q_curves.csv"))
curves = [d["success"].rolling(500, min_periods=100).mean().reset_index(drop=True) for _, d in q.groupby("seed")]
n = min(len(c) for c in curves)
mc = np.mean([c.iloc[:n].fillna(0).values for c in curves], axis=0)
b.plot(np.arange(n)[::200], mc[::200], color=GOLD, lw=1.8)
b.set_xlabel("training episode")
b.set_ylabel("training success (moving avg.)")
b.set_ylim(0, 1)
panel(b, "(b)")
save(fig, "fig_benchmark.png")

# ---------------------------------------------------------------- Fig 4: horizon / score type and loss variants
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5))
a.plot([1, 3, 5], [0.29, 0.10, 0.03], "-o", color=RED, lw=1.8, ms=5, label="learned, goal-aware")
a.plot([1, 3], [0.0, 0.0], "-s", color=GREY, lw=1.8, ms=5, label="learned, reward-only")
a.plot([3], [0.60], "D", color=GREEN, ms=6, label="known model, goal-aware")
a.set_xticks([1, 3, 5])
a.set_xlabel("imagination horizon H (steps)")
a.set_ylabel("success rate (train layouts)")
a.set_ylim(-0.03, 0.7)
a.legend(frameon=False, loc="upper right")
panel(a, "(a)")
loss = ["M0\nfixed", "M1\nHarmony", "M2\n+ rival", "M3\nmulti-step"]
s1, s3 = [0.29, 0.19, 0.16, 0.09], [0.10, 0.04, 0.04, 0.01]
x = np.arange(4)
b1 = b.bar(x - 0.19, s1, 0.36, color=BLUE, label="1-step")
b2 = b.bar(x + 0.19, s3, 0.36, color=GOLD, label="3-step")
label_bars(b, b1)
label_bars(b, b2)
b.set_xticks(x)
b.set_xticklabels(loss)
b.set_ylim(0, 0.38)
b.set_ylabel("success rate (train layouts)")
b.legend(frameon=False, loc="upper right")
panel(b, "(b)")
save(fig, "fig_horizon_loss.png")

# ---------------------------------------------------------------- Fig 5: rival error + data size
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5))
k = [1, 3, 5]
for nm, v, c, m in [("M0 fixed", [0.792, 1.401, 1.807], GREY, "o"), ("M1 HarmonyDream-style", [0.785, 1.388, 1.810], BLUE, "s"),
                    ("M2 + rival task", [0.733, 1.280, 1.671], RED, "^"), ("M3 multi-step", [0.799, 1.329, 1.700], GOLD, "D")]:
    a.plot(k, v, "-" + m, color=c, lw=1.5, ms=4.5, label=nm)
a.set_xticks(k)
a.set_xlabel("prediction horizon k (steps)")
a.set_ylabel("rival position error (cells)")
a.legend(frameon=False, loc="upper left")
panel(a, "(a)")
sz = ["1k", "5k", "20k"]
b.plot(sz, [1.08, 0.96, 0.94], "-o", color=BLUE, lw=1.6, ms=5)
b.set_ylabel("3-step position error (cells)", color=BLUE)
b.set_ylim(0.8, 1.2)
b.set_xlabel("training transitions")
b2 = b.twinx()
b2.plot(sz, [0.00, 0.13, 0.02], "-s", color=RED, lw=1.6, ms=5)
b2.set_ylabel("planning success", color=RED)
b2.set_ylim(0, 0.2)
b2.grid(False)
b2.spines["right"].set_visible(True)
panel(b, "(b)")
save(fig, "fig_error.png")

# ---------------------------------------------------------------- Fig 6: diagnosis (wall errors, wasted steps)
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
names = ["Baseline", "+ over-\nsampling", "50 layouts\n+ oversamp.", "one-hot\ninput", "one-hot\n+ oversamp.", "one-hot + over.\n+ 50 layouts"]
vals = [55.5, 31.6, 14.0, 9.0, 4.9, 1.0]
bars = a.bar(range(6), vals, 0.62, color=[RED] + [BLUE] * 5)
for i, v in enumerate(vals):
    a.text(i, v + 1.2, f"{v:.1f}", ha="center", fontsize=7.5)
a.set_xticks(range(6))
a.set_xticklabels(names, fontsize=6.8)
a.set_ylabel("wall-facing moves predicted as moves (%)")
a.set_ylim(0, 65)
panel(a, "(a)")
names = ["V0", "V1", "V2", "V12", "V3", "V4", "Improved"]
vals = [28, 15, 14, 10, 24, 10, 7]
bars = b.bar(range(7), vals, 0.62, color=[RED] + [BLUE] * 5 + [GREEN])
for i, v in enumerate(vals):
    b.text(i, v + 0.6, f"{v}", ha="center", fontsize=7.5)
b.set_xticks(range(7))
b.set_xticklabels(names, fontsize=7.5)
b.set_ylabel("wasted steps, train layouts (%)")
b.set_ylim(0, 33)
panel(b, "(b)")
save(fig, "fig_diagnosis.png")

# ---------------------------------------------------------------- Fig 7: forest plot of paired changes
rows = [("V1  + bump memory", (0.073, 0.023, 0.120), (0.007, -0.017, 0.030)),
        ("V2  + wall-aware distance", (0.167, 0.110, 0.223), (0.117, 0.077, 0.160)),
        ("V12  V1 + V2", (0.133, 0.080, 0.187), (0.090, 0.053, 0.130)),
        ("V3  + oversampling", (0.090, 0.037, 0.143), (0.013, -0.013, 0.040)),
        ("V4  V3 + V1 + V2", (0.120, 0.063, 0.177), (0.060, 0.027, 0.093)),
        ("Improved (final test)", (0.390, 0.333, 0.443), (0.407, 0.350, 0.467))]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
for ax, idx, ttl in [(axs[0], 1, "train layouts"), (axs[1], 2, "unseen layouts")]:
    for i, r in enumerate(rows):
        m, lo, hi = r[idx]
        col = GREEN if i == len(rows) - 1 else BLUE
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=4.5, capsize=2.5, lw=1.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(ttl)
    ax.set_xlabel("change in success rate vs. baseline")
    ax.set_xlim(-0.05, 0.5)
axs[0].set_yticks(range(len(rows)))
axs[0].set_yticklabels([r[0] for r in rows])
axs[0].invert_yaxis()
axs[0].text(-0.02, 1.08, "(a)", transform=axs[0].transAxes, fontsize=10, fontweight="bold", ha="right")
axs[1].text(-0.02, 1.08, "(b)", transform=axs[1].transAxes, fontsize=10, fontweight="bold", ha="right")
save(fig, "fig_forest.png")

# ---------------------------------------------------------------- Fig 8: final test, five conditions
cond = ["Train", "Unseen", "High slip", "Fast gates", "Fast rival"]
data = [("Baseline (M1)", [0.190, 0.020, 0.140, 0.167, 0.127], GREY),
        ("Q-learning", [0.350, 0.000, 0.220, 0.307, 0.320], GOLD),
        ("Improved (ours)", [0.580, 0.427, 0.353, 0.580, 0.313], RED),
        ("Known model (3-step)", [0.570, 0.440, 0.420, 0.600, 0.480], GREEN),
        ("A*", [0.600, 0.480, 0.380, 0.580, 0.420], BLUE)]
fig, ax = plt.subplots(figsize=(6.6, 2.7))
w = 0.16
x = np.arange(5)
for j, (nm, v, c) in enumerate(data):
    bars = ax.bar(x + (j - 2) * w, v, w * 0.92, color=c, label=nm)
    for bb, vv in zip(bars, v):
        ax.text(bb.get_x() + bb.get_width() / 2, vv + 0.01, f"{vv:.2f}".lstrip("0") if vv < 1 else f"{vv:.2f}", ha="center",
                fontsize=5.8)
ax.set_xticks(x)
ax.set_xticklabels(cond)
ax.set_ylabel("success rate")
ax.set_ylim(0, 0.72)
ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=7.5, columnspacing=1.0, handlelength=1.2)
save(fig, "fig_final.png")

# ---------------------------------------------------------------- equation images (LaTeX style, black on white)
EQ = {
    "eq_pred": r"$\hat{s}_{t+1}=s_t+\frac{\Delta_\theta}{5},\qquad \hat{r}_t=10\,r_\theta,\qquad \hat{d}_t=\sigma(d_\theta)$",
    "eq_m1": r"$\mathcal{L}_{\mathrm{M1}}=\sum_{i}\left[\frac{\mathcal{L}_i}{\sigma_i}+\log\,(1+\sigma_i)\right],\qquad w_i=\frac{1}{\sigma_i}$",
    "eq_opt": (r"$\nabla_{\sigma}\,\mathbb{E}\left[\hat{\mathcal{H}}(\mathcal{L},\sigma)\right]=\nabla_{\sigma}\left(\frac{1}{\sigma}\mathbb{E}[\mathcal{L}]"
               r"+\log\,(1+\sigma)\right)=-\frac{1}{\sigma^{2}}\mathbb{E}[\mathcal{L}]+\frac{1}{1+\sigma}=0$"),
    "eq_sigma": r"$\sigma^{*}=\dfrac{\mathbb{E}[\mathcal{L}]+\sqrt{\mathbb{E}[\mathcal{L}]^{2}+4\,\mathbb{E}[\mathcal{L}]}}{2}$",
    "eq_score": r"$S(a_{1:H})=\sum_{t=1}^{H}\gamma^{\,t-1}\,\hat{r}_t\;-\;\lambda\,d(\hat{s}_H),\qquad \gamma=0.95,\ \lambda=0.2$",
    "eq_ms": r"$\mathcal{L}_{\mathrm{M3}}=\mathcal{L}_{\mathrm{M1}}+\sum_{k=1}^{3}\left\|\hat{s}^{\,\mathrm{roll}}_{t+k}-s_{t+k}\right\|^{2}$",
    "eq_ci": r"$\Delta=\bar{y}_{B}-\bar{y}_{A},\qquad y_{m,e}\in\{0,1\}\ \ \mathrm{(success\ of\ method\ }m\ \mathrm{in\ episode\ }e)$",
}
for name, tex in EQ.items():
    fig = plt.figure(figsize=(6.0, 0.8))
    fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=13)
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
print("figures written to", OUT, sorted(os.listdir(OUT)))
