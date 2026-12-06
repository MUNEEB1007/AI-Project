"""Step 1 of 2: writes docs/slides/deck_spec.json (+ chart PNGs) from results/*.
Step 2 (build_deck.ps1) turns the spec into a .pptx through PowerPoint (COM).

    $env:PYTHONPATH="."; .\\.venv\\Scripts\\python.exe -W ignore docs\\slides\\build_spec.py
    powershell -File docs\\slides\\build_deck.ps1

Torch-free and lxml-free on purpose (an application-control policy blocks those binaries here).
Diagrams are drawn with native shapes; charts are matplotlib images.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ASSETS = os.path.abspath(os.path.join("docs", "slides", "assets"))
SPEC = os.path.join("docs", "slides", "deck_spec.json")
NAVY, TEAL, CORAL, GOLD = "1B2A41", "0E7C86", "E4572E", "F2A541"
LIGHT, MUTED, WHITE, GRAY, PALE = "F4F7FA", "5B6B7F", "FFFFFF", "9AA5B1", "DCE6EE"
HEAD, BODY = "Cambria", "Calibri"
plt.rcParams["font.family"] = ["Calibri", "DejaVu Sans"]

slides = []
LEFT, CENTER = 1, 2


def new_slide(color=WHITE):
    slides.append({"bg": color, "ops": [], "notes": ""})
    return len(slides) - 1


def _paras(text, size, bold, color, font, italic):
    lines = text if isinstance(text, list) else [text]
    out = []
    for ln in lines:
        runs = ln if isinstance(ln, list) else [(ln, {})]
        out.append([{"t": t, "size": o.get("size", size), "bold": o.get("bold", bold), "italic": o.get("italic", italic),
                     "font": o.get("font", font), "color": o.get("color", color)} for t, o in runs])
    return out


def tb(s, x, y, w, h, text, size=16, bold=False, color=NAVY, font=BODY, align=LEFT, anchor=1, italic=False, name=None):
    slides[s]["ops"].append({"k": "text", "x": x, "y": y, "w": w, "h": h, "align": align, "anchor": anchor,
                             "paras": _paras(text, size, bold, color, font, italic), "name": name or "Text"})


def bullets(s, x, y, w, h, items, size=16, color=NAVY, gap=6):
    slides[s]["ops"].append({"k": "text", "x": x, "y": y, "w": w, "h": h, "align": LEFT, "anchor": 1, "bullet": True,
                             "gap": gap, "paras": _paras(items, size, False, color, BODY, False), "name": "Bullets"})


def box(s, x, y, w, h, fill=LIGHT, line=None, text=None, size=14, bold=False, color=NAVY, shape="rrect", align=CENTER,
        font=BODY, name=None, radius=0.12):
    slides[s]["ops"].append({"k": "shape", "shape": shape, "x": x, "y": y, "w": w, "h": h, "fill": fill, "line": line,
                             "radius": radius, "align": align, "name": name or "Shape",
                             "paras": _paras(text, size, bold, color, font, False) if text is not None else []})


def arrow(s, x1, y1, x2, y2, color=NAVY, width=2.0, both=False, dash=False):
    slides[s]["ops"].append({"k": "line", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "color": color, "width": width,
                             "both": both, "dash": dash})


def title(s, text, dark=False):
    tb(s, 0.6, 0.38, 12.1, 0.8, text, size=30, bold=True, color=WHITE if dark else NAVY, font=HEAD, anchor=3, name="Title")


def notes(s, text):
    slides[s]["notes"] = text


def footer(s, text):
    tb(s, 0.6, 7.02, 12.1, 0.3, text, size=10, color=MUTED, name="Footer")


def pic(s, name_or_path, x, y, w=None, h=None):
    path = name_or_path if os.path.isabs(name_or_path) else os.path.join(ASSETS, name_or_path)
    slides[s]["ops"].append({"k": "pic", "path": path, "x": x, "y": y, "w": w, "h": h})


def table(s, x, y, w, rows, colw, fills, size=14):
    slides[s]["ops"].append({"k": "table", "x": x, "y": y, "w": w, "h": 0.45 * len(rows), "rows": rows, "colw": colw,
                             "fills": fills, "size": size})


# ------------------------------------------------------------------ charts (matplotlib, transparent PNGs)
def _style(ax, fs):
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#" + GRAY)
    ax.tick_params(axis="both", labelsize=fs, colors="#" + NAVY, length=0)
    ax.yaxis.grid(True, color="#" + PALE, lw=1)
    ax.set_axisbelow(True)


def mpl_bar(fname, cats, series, colors, w, h, ylim, fmt="{:.2f}", fs=12, legend=True, ylabel=None):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    n = len(series)
    bw = 0.8 / n
    for j, (name, vals) in enumerate(series):
        xs = np.arange(len(cats)) + (j - (n - 1) / 2) * bw
        bars = ax.bar(xs, vals, bw * 0.92, color="#" + colors[j], label=name)
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + (ylim[1] * 0.015), fmt.format(v), ha="center", va="bottom",
                    fontsize=fs - 1, color="#" + NAVY)
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels(cats)
    ax.set_ylim(*ylim)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=fs, color="#" + MUTED)
    _style(ax, fs)
    if legend:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12 if len(cats) > 2 else -0.1), ncol=min(n, 2 if n > 3 else n),
                  frameon=False, fontsize=fs)
    fig.tight_layout()
    path = os.path.join(ASSETS, fname)
    fig.savefig(path, dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return path


def mpl_line(fname, cats, series, colors, w, h, ylim, fs=12, legend=True, marker=True):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    for j, (name, vals) in enumerate(series):
        ax.plot(cats, vals, "-o" if marker else "-", color="#" + colors[j], lw=2.5, ms=6, label=name)
    ax.set_ylim(*ylim)
    _style(ax, fs)
    if legend:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=fs - 1)
    fig.tight_layout()
    path = os.path.join(ASSETS, fname)
    fig.savefig(path, dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ data (from results/full/summary.md)
SUCC = [("A*", 0.57), ("Q-learning", 0.38), ("True model\n3-step", 0.60), ("Learned\n1-step", 0.29),
        ("Learned\n3-step", 0.10), ("Learned\n5-step", 0.03)]
COND = ["train", "unseen", "high slip", "fast gates", "fast rival"]
COND_DATA = [("A*", [0.57, 0.43, 0.37, 0.57, 0.37]), ("Q-learning", [0.38, 0.00, 0.17, 0.29, 0.31]),
             ("True model 3-step", [0.60, 0.33, 0.43, 0.60, 0.57]), ("Learned 1-step", [0.29, 0.02, 0.19, 0.23, 0.21])]
RIVAL_ERR = [("M0 fixed", [0.792, 1.401, 1.807]), ("M1 HarmonyDream-style", [0.785, 1.388, 1.810]),
             ("M2 ours (+rival task)", [0.733, 1.280, 1.671]), ("M3 multi-step loss", [0.799, 1.329, 1.700])]
CN = "→"

# ================================================================== 1. title
s = new_slide(NAVY)
tb(s, 0.8, 1.6, 11.7, 1.9, "Goal-Aware Imagination: Does Looking Further Ahead Help a Learned World Model?",
   size=40, bold=True, color=WHITE, font=HEAD, name="Title")
tb(s, 0.8, 3.9, 11.7, 0.5, "STORM-Lite · a two-agent key–door game · loss balancing inspired by HarmonyDream (ICML 2024)",
   size=20, color="CADCFC")
tb(s, 0.8, 5.6, 11.7, 0.9, "Team: <names>      Course: <course name>      Date: <date>", size=16, color="CADCFC")
notes(s, "Introduce the project in one sentence: we built a game in which an AI learns an internal model of the world, imagines "
         "futures and plans, and we tested whether looking further ahead and balancing the world-model loss helps. "
         "Fill in the team names, course and date on this slide.")

# ================================================================== 2. problem
s = new_slide()
title(s, "Three ways to decide, one research question")
cards = [("A*", "Classical search", "What can an agent do with perfect search?", TEAL),
         ("Q-learning", "Learns from experience", "What can an agent learn by trial and error?", GOLD),
         ("World model + planning", "Learns how the world works", "What can an agent do by imagining futures?", CORAL)]
for i, (h, sub, q, c) in enumerate(cards):
    x = 0.6 + i * 4.1
    box(s, x, 1.6, 3.85, 2.4, fill=LIGHT, name=f"Card {h}")
    box(s, x + 0.25, 1.85, 0.5, 0.5, fill=c, shape="oval", text=str(i + 1), size=18, bold=True, color=WHITE)
    tb(s, x + 0.25, 2.5, 3.4, 0.4, h, size=22, bold=True, font=HEAD)
    tb(s, x + 0.25, 2.95, 3.4, 0.35, sub, size=15, color=MUTED)
    tb(s, x + 0.25, 3.35, 3.4, 0.6, q, size=15)
box(s, 0.6, 4.4, 12.1, 1.3, fill=NAVY, name="Research question")
tb(s, 0.9, 4.55, 11.5, 1.0, [[("Central question: ", {"bold": True, "color": GOLD}),
                              ("can an agent learn an internal model of a game world, imagine possible futures, and use them to "
                               "make better decisions than conventional agents?", {"color": WHITE})]], size=20, anchor=3)
tb(s, 0.6, 6.0, 12.1, 0.8, "Our sub-questions: does a goal-aware score help the planner? does looking further ahead help? "
                           "does balancing the world-model loss help? does a more accurate model plan better?", size=16, color=MUTED)
notes(s, "These are the three approaches the course asks us to compare. The research question is the course's central one. "
         "Our sub-questions are what we actually tested; the results will answer each honestly, including the negative ones.")

# ================================================================== 3. game
s = new_slide()
title(s, "The game: a key–door race against a rival")
pic(s, "game.png", 0.6, 1.5, w=6.2)
tb(s, 0.6, 5.85, 6.9, 0.6, "10×10 grid, seeded layouts (train seeds 0–4, unseen 100–104). Blue = AI, orange = rival.", size=13, color=MUTED)
items = [[("Goal: ", {"bold": True}), ("get the key, open the door, reach the goal before the rival", {})],
         [("Object types: ", {"bold": True}), ("wall, key, locked door, trap, gate, goal (+ rival)", {})],
         [("Dynamic events: ", {"bold": True}), ("gates open/close on a timer · slip (wind, 10%) · the rival moves on its own", {})],
         [("Rewards: ", {"bold": True}), ("goal +10, key/door +2, step −0.1, trap −5, rival wins −10", {})],
         [("Multi-agent: ", {"bold": True}), ("competition, blocking, shared key and door. The rival is scripted, not learned.", {})]]
bullets(s, 7.9, 1.6, 4.8, 4.8, items, size=16, gap=10)
notes(s, "Walk through the screenshot: blue is the AI, orange the rival, red cells are traps, olive cells are gates, grey cells are walls, "
         "yellow circle is the key, green square is the goal. The state the model sees is 13 numbers, not an image. "
         "Be clear that the rival is scripted, so this is modelling and planning against another agent, not multi-agent learning.")

# ================================================================== 4. system flow
s = new_slide()
title(s, "System overview: real game vs. learned model")
steps = [("Real game engine", "env.py", NAVY), ("Collect transitions", "random + noisy A*", TEAL),
         ("World model f_θ", "transformer", TEAL), ("Imagine futures", "4^H action sequences", TEAL),
         ("Score futures", "reward − λ·distance", TEAL), ("Act + re-plan", "first action only", NAVY)]
bw, gap = 1.75, 0.32
for i, (a, b_, c) in enumerate(steps):
    x = 0.6 + i * (bw + gap)
    box(s, x, 2.15, bw, 1.3, fill=c, text=[[(a, {"bold": True, "size": 15, "color": WHITE})], [(b_, {"size": 12, "color": "CADCFC"})]],
        name=f"Step {i + 1}")
    if i < len(steps) - 1:
        arrow(s, x + bw + 0.03, 2.8, x + bw + gap - 0.03, 2.8)
tb(s, 0.6, 1.6, 1.75, 0.4, "REAL", size=14, bold=True)
tb(s, 2.67, 1.6, 7.5, 0.4, "THE AGENT'S INTERNAL MODEL (learned from interaction only)", size=14, bold=True, color=TEAL)
tb(s, 10.9, 1.6, 1.8, 0.4, "REAL", size=14, bold=True)
arrow(s, 11.7, 3.5, 11.7, 4.0)
arrow(s, 11.7, 4.0, 1.5, 4.0, dash=True)
arrow(s, 1.5, 4.0, 1.5, 3.5)
tb(s, 3.2, 4.1, 6.5, 0.35, "the executed action changes the real game, then we observe and imagine again", size=13, color=MUTED)
tb(s, 0.6, 4.85, 12.1, 0.4, "Baselines compared under identical conditions", size=18, bold=True, font=HEAD)
base = [("A*", "classical search with the true rules (ignores the rival)"),
        ("Q-learning", "tabular, learns a policy by trial and error, no model"),
        ("True-model planner", "same planner, but imagination = the real simulator")]
for i, (h, t) in enumerate(base):
    box(s, 0.6 + i * 4.1, 5.4, 3.85, 1.25, fill=LIGHT, text=[[(h, {"bold": True, "size": 16})], [(t, {"size": 13, "color": MUTED})]])
notes(s, "The actual game engine is the real world; the world model is the agent's internal approximation, learned only from "
         "(state, action, next state, reward) tuples. The agent imagines every action sequence of length H with the model, scores the imagined "
         "end states, executes the first action in the real game and repeats. The true-model planner uses the same planner but with the real simulator "
         "for imagination, so it shows how much model error costs.")


FIG = os.path.abspath(os.path.join("docs", "slides", "paper_figs"))


def fig(s, name, x, y, w=None, h=None):
    pic(s, os.path.join(FIG, name + ".png"), x, y, w, h)


# ================================================================== 5. literature map
s = new_slide()
title(s, "How the four papers connect")
table(s, 0.6, 1.5, 12.1, [
    ["Paper", "Venue", "Role in the HarmonyDream paper", "Role in our project"],
    ["DreamerV2", "ICLR 2021", "Base world model and agent for most experiments", "Explains the world model and imagination (next slide)"],
    ["DreamerV3", "Nature 2025", "Second base: Atari 100K 136.5% with HarmonyDream", "Background; results comparison"],
    ["STORM", "NeurIPS 2023", "Related transformer-based world model", "Inspires our transformer world model"],
    ["HarmonyDream", "ICML 2024", "Learnable harmonizers for observation, reward, dynamics", "Main paper: loss-balancing baseline (M1) and our variant (M2)"]],
      [1.9, 1.7, 4.3, 4.2], [NAVY, LIGHT, WHITE, LIGHT, WHITE], size=15)
tb(s, 0.6, 5.7, 12.1, 0.8, "Each result in this talk is ours unless a figure is credited. Paper figures are reproduced from the authors' PDFs, with citation, for this presentation.",
   size=14, color=MUTED)
notes(s, "One slide to place the four papers. HarmonyDream is the main paper and is built on Dreamer. STORM inspires our model architecture. "
         "DreamerV3 is background. All figures later in the talk are taken from the authors' PDFs and cited on each slide.")

# ================================================================== 6. DreamerV2 (real figures)
s = new_slide()
title(s, "DreamerV2: learn a world model, then act in imagination")
fig(s, "dreamerv2_fig2_world_model", 0.6, 1.6, w=5.9)
fig(s, "dreamerv2_fig3_actor_critic", 6.8, 1.6, w=5.9)
tb(s, 0.6, 1.3, 5.9, 0.3, "World-model learning", size=15, bold=True, color=TEAL)
tb(s, 6.8, 1.3, 5.9, 0.3, "Actor-critic learning in imagination", size=15, bold=True, color=TEAL)
bullets(s, 0.6, 5.15, 5.9, 1.7, ["CNN encodes the image x_t into a discrete latent z_t (32 categoricals, 32 classes each).",
                                  "A recurrent state h_t carries history; a prior \u1e91_t predicts z_t without the image (min KL).",
                                  "Heads decode the image and predict the reward."], size=13, gap=4)
bullets(s, 6.8, 5.15, 5.9, 1.7, ["Starts from one real state, then rolls the world model forward with no environment.",
                                  "Heads predict reward r\u0302, value v\u0302 and the action a\u0302 for each imagined step.",
                                  "The policy improves from these imagined trajectories."], size=13, gap=4)
footer(s, "Figures 2 and 3 from Hafner et al., \u201cMastering Atari with Discrete World Models\u201d (DreamerV2), ICLR 2021, reproduced with citation.")
notes(s, "Left: the world model. The encoder (blue) turns each image into a latent z_t. The recurrent state h_t (purple) carries history and the action a_t. "
         "The prior predicts z_t from h_t alone and a KL term pulls it toward the posterior. Heads decode the image (brown) and predict reward (orange). "
         "Right: the agent. Starting from one real latent, the model is unrolled without the environment; reward, value and action heads are read at every step. "
         "HarmonyDream is built on this model, which is why we explain DreamerV2 first.")

# ================================================================== 7. HarmonyDream problem
s = new_slide()
title(s, "HarmonyDream: the world model's tasks are out of balance")
fig(s, "harmony_fig2_analysis", 0.6, 1.4, w=12.1)
bullets(s, 0.6, 5.2, 12.1, 1.7, [
    [("(b) Loss scales: ", {"bold": True}), ("the reward loss is about two orders of magnitude smaller than the observation loss, so the observation task dominates.", {})],
    [("(a) Weights matter: ", {"bold": True}), ("raising the reward weight (e.g. 100) greatly improves Lever Pull, but dropping the observation loss (w_o = 0) does much worse.", {})],
    [("(c) Balanced weights ", {"bold": True}), ("also lower the state-regression error.", {})]], size=15, gap=6)
footer(s, "Figure 2 from Ma et al., \u201cHarmonyDream: Task Harmonization Inside World Models\u201d, ICML 2024, reproduced with citation.")
notes(s, "Panel (b) is the key motivation: the reward loss is a single scalar, the observation loss sums over every pixel, so the reward is about 100 times smaller and gets ignored. "
         "Panel (a) shows that simply changing the weights changes learning dramatically. The authors also report that a reward-only model (observation weight zero) is worse: "
         "their quoted prediction loss was 0.416 versus 0.379 with both tasks, so the observation task still helps.")

# ================================================================== 8. HarmonyDream method
s = new_slide()
title(s, "HarmonyDream: learnable harmonizers balance the losses")
fig(s, "harmony_fig4_overview", 0.6, 1.4, w=12.1)
bullets(s, 0.6, 4.85, 12.1, 2.0, [
    [("Left: ", {"bold": True}), ("on top of Dreamer, each loss (observation, reward, dynamics) passes through its own harmonizer \u03c3 before the sum.", {})],
    [("Right: ", {"bold": True}), ("the original weight 1/\u03c3 can reach 3162 for tiny losses; the rectified version caps it near 56 (inset values in the figure).", {})],
    [("No extra tuning: ", {"bold": True}), ("each harmonizer is one learnable scalar, trained with the world model.", {})]], size=15, gap=6)
footer(s, "Figure 4 from Ma et al., HarmonyDream, ICML 2024, reproduced with citation.")
notes(s, "Left of the figure: the Dreamer world model with its three losses. In the middle, the harmonizers: one learnable scalar per loss. "
         "Right: why the paper rectifies the loss: with the original formulation a very small loss would get an extremely large weight (3162 at the smallest loss value shown), "
         "which can destabilise training; the rectified version keeps it around 56. Next slide: the formulas.")

# ================================================================== 7. loss function
s = new_slide()
title(s, "The loss function and how the weights are calculated")
tb(s, 0.6, 1.4, 5.5, 0.35, "1. Dreamer world-model loss, fixed weights", size=15, bold=True, color=MUTED)
pic(s, "eq_wm.png", 0.6, 1.7, w=5.4)
tb(s, 6.6, 1.4, 6.1, 0.35, "2. Terms (Gaussian heads reduce to squared error)", size=15, bold=True, color=MUTED)
pic(s, "eq_obs_rew_dyn.png", 6.5, 1.75, w=6.3)  # two-line terms image
tb(s, 0.6, 2.95, 5.5, 0.35, "3. HarmonyDream (rectified, learnable σ_i > 0)", size=15, bold=True, color=CORAL)
pic(s, "eq_harmony.png", 0.6, 3.25, w=5.6)
tb(s, 6.6, 2.95, 6.1, 0.35, "4. Optimum σ* and learned weight", size=15, bold=True, color=CORAL)
pic(s, "eq_opt.png", 6.5, 3.3, w=6.3)
tb(s, 0.6, 4.95, 12.1, 0.35, "Worked example (illustrative expected losses)", size=16, bold=True, font=HEAD)
table(s, 0.6, 5.4, 7.4, [["Task", "E[L]", "σ*", "weight 1/σ*"], ["Observation-like, large loss", "1.00", "1.618", "0.62"],
                         ["Reward-like, small loss", "0.02", "0.152", "6.59"]], [3.4, 1.333, 1.333, 1.334],
      [NAVY, LIGHT, "FBE9E3"], size=14)
bullets(s, 8.4, 5.3, 4.3, 1.6, ["Small loss → large weight, so reward is no longer ignored.",
                                 "log(1+σ) stops the weight from exploding (the unrectified log σ can).",
                                 "The closed form is the optimum for the expected loss, not for every batch."], size=13, gap=4)
footer(s, "Equations: Ma et al., HarmonyDream, ICML 2024, Eqs. 3–5 and Appendix B (rectified optimum). Worked numbers computed from the rectified optimum.")
notes(s, "Top row: the standard Dreamer loss and its three terms. Bottom row: HarmonyDream replaces fixed weights by learnable scalars. "
         "Each loss term is divided by sigma_i and a log(1+sigma_i) penalty keeps sigma from growing without bound. At the optimum sigma* = (E[L] + sqrt(E[L]^2 + 4E[L]))/2 "
         "(derivative -E[L]/sigma^2 + 1/(1+sigma) = 0). Worked example: E[L]=1 gives sigma* = 1.618 and weight 0.62; E[L]=0.02 gives sigma* = 0.152 and weight 6.59, "
         "so small losses get large weights. In our own tiny model the learned reward weight ended near 7 to 9, consistent with this. "
         "The last bullet is a caution: the closed form is the optimum for the expected loss, not a guarantee for every batch.")


# ================================================================== 7b. HarmonyDream results (real figures)
s = new_slide()
title(s, "What HarmonyDream reports")
fig(s, "harmony_fig9_atari", 0.6, 1.4, w=6.2)
bullets(s, 7.2, 1.5, 5.5, 2.6, [
    [("Atari 100K: ", {"bold": True}), ("136.5% mean human-normalised score vs 112% for DreamerV3.", {})],
    [("Minecraft Hunt Cow: ", {"bold": True}), ("DreamerV3 stays near 10% success, with HarmonyDream about 60%.", {})],
    [("Robotics: ", {"bold": True}), ("+10% to +69% on visual manipulation tasks (Meta-world, RLBench).", {})]], size=15, gap=8)
fig(s, "harmony_fig8_dreamerv3", 0.6, 4.2, w=11.0)
footer(s, "Figures 8 and 9 from Ma et al., HarmonyDream, ICML 2024, reproduced with citation. Numbers read from the paper and its figures.")
notes(s, "Top left: Atari 100K, where Harmony DreamerV3 reaches 136.5% against 112% for DreamerV3. Top right: Minecraft Hunt Cow. "
         "Bottom: HarmonyDream on DreamerV3 and DreamerPro across Meta-world, RLBench and DMC Remastered. These are the authors' results, not ours; "
         "our own, much smaller, results come later.")

# ================================================================== 8. our adaptation (real STORM figure)
s = new_slide()
title(s, "Our adaptation: STORM-Lite and four loss variants")
tb(s, 0.6, 1.3, 6.6, 0.35, "STORM (paper): transformer world model + imagination", size=15, bold=True, color=TEAL)
fig(s, "storm_fig2_structure", 0.6, 1.7, w=6.6)
tb(s, 0.6, 5.5, 6.6, 0.35, "STORM-Lite (ours): the same idea, much smaller", size=15, bold=True, color=CORAL)
for i, t in enumerate(["last 5 (state, action)", "embed + position", "transformer, 2 layers", "\u0394state, reward, done"]):
    box(s, 0.6 + i * 1.7, 5.95, 1.55, 0.7, fill=LIGHT if i != 2 else TEAL, text=t, size=12, color=NAVY if i != 2 else WHITE)
    if i < 3:
        arrow(s, 0.6 + i * 1.7 + 1.57, 6.3, 0.6 + (i + 1) * 1.7 - 0.02, 6.3, width=1.5)
tb(s, 7.7, 1.3, 5.0, 0.4, "Loss variants (same data, seeds)", size=17, bold=True, font=HEAD)
for i, (a, b_, c, col) in enumerate([("M0", "fixed weights", "baseline", GRAY), ("M1", "HarmonyDream-style loss", "paper's idea: 2 tasks (obs, reward)", TEAL),
                                     ("M2", "adds the rival as a 3rd task", "our variant", CORAL), ("M3", "3-step rollout loss", "our extension", GOLD)]):
    yy = 1.85 + i * 0.95
    box(s, 7.7, yy, 0.7, 0.75, fill=col, shape="oval", text=a, size=15, bold=True, color=WHITE)
    tb(s, 8.6, yy + 0.02, 4.1, 0.4, b_, size=14, bold=True)
    tb(s, 8.6, yy + 0.42, 4.1, 0.3, c, size=12, color=MUTED)
bullets(s, 7.7, 5.75, 5.0, 1.2, ["Deterministic, 13-number vector state, no images", "CPU only; planning replaces actor-critic"], size=13, gap=3)
footer(s, "Figure 2 from Zhang et al., STORM, NeurIPS 2023, reproduced with citation. Ours is a simplified, research-inspired adaptation, not a reproduction.")
notes(s, "Top left is STORM's own structure figure: observations are encoded, combined with actions, passed through transformer blocks, and the agent acts inside the imagined sequence. "
         "Below it is our much smaller version: the last five states and actions go through a two-layer transformer and predict the next-state change, reward and done flag. "
         "Right: the four loss variants we compare on identical data. M1 applies the HarmonyDream idea; M2 is our change: the rival gets its own task and weight; M3 is a multi-step rollout loss. "
         "Our harmonizer weights start at sigma=1 and use 10x the network's learning rate, which are our choices, not the paper's.")

# ================================================================== 8b. our transformer flow (STORM-style, unrolled over time)
s = new_slide()
title(s, "Our transformer world model, unrolled over time")
PURF, PURL, BLUF, BLUL = "D9CCF3", "7B4FB5", "C4DDF6", "2F6FB5"
CX = [1.95, 4.95, 7.95, 10.95]
STEP = ["step t\u22121", "step t (now)", "imagined t+1", "imagined t+2"]
box(s, 0.6, 1.3, 6.15, 5.05, fill="F7F9FC", radius=0.03)
box(s, 6.75, 1.3, 6.0, 5.05, fill="FFF4E8", radius=0.03)
tb(s, 0.7, 1.32, 6.0, 0.3, "REAL: history and now (from the game)", size=12, bold=True, color=MUTED)
tb(s, 6.85, 1.32, 5.8, 0.3, "IMAGINED: the planner rolls the model forward", size=12, bold=True, color=CORAL)
# transformer bar
for i, cx in enumerate(CX):
    real = i < 2
    # outputs: r, d, delta-state (orange = predictions of the game), from h
    for j, (lab, dx) in enumerate([("r\u0302", -0.98), ("d\u0302", -0.0), ("\u0394\u015d", 0.98)]):
        box(s, cx + dx - 0.4, 1.78, 0.8, 0.5, fill=GOLD, line="C77F10", shape="rrect", text=lab, size=14, bold=True)
        arrow(s, cx + dx * 0.35, 2.42, cx + dx * 0.95, 2.3, width=1.2)
    box(s, cx - 0.28, 2.45, 0.56, 0.5, fill=PURF, line=PURL, shape="rect", text="h", size=14, bold=True)
    arrow(s, cx, 3.43, cx, 2.97, width=1.5)
    # concatenate circle
    box(s, cx - 0.2, 4.4, 0.4, 0.4, fill=WHITE, line=NAVY, shape="oval", text="c", size=12, bold=True)
    arrow(s, cx, 4.38, cx, 4.07, width=1.5)
    # state box (bottom): real = environment data (orange), imagined = predicted (blue)
    lab = ["s\u209c\u208b\u2081", "s\u209c", "\u015d\u209c\u208a\u2081", "\u015d\u209c\u208a\u2082"][i]
    box(s, cx - 0.45, 5.45, 0.9, 0.6, fill=GOLD if real else BLUF, line="C77F10" if real else BLUL, shape="rect", text=lab, size=15, bold=True)
    arrow(s, cx, 5.43, cx, 4.82, width=1.5)
    # action
    alab = ["a\u209c\u208b\u2081", "a\u209c", "a\u209c\u208a\u2081", "a\u209c\u208a\u2082"][i]
    if real:
        box(s, cx - 1.35, 4.38, 0.8, 0.44, fill=GOLD, line="C77F10", shape="rect", text=alab, size=14, bold=True)
    else:
        box(s, cx - 1.45, 4.3, 1.0, 0.6, fill=CORAL, line="A83A1C", text=[[("Planner", {"bold": True, "size": 12, "color": WHITE})],
                                                                          [(alab, {"size": 11, "color": WHITE})]])
    arrow(s, cx - (0.55 if real else 0.45), 4.6, cx - 0.22, 4.6, width=1.5)
    tb(s, cx - 0.9, 6.07, 1.8, 0.28, STEP[i], size=11, color=MUTED, align=CENTER)
# feedback arrows: predicted next state becomes the next input (purple)
for i in (1, 2):
    cx = CX[i]
    xm = cx + 1.5
    arrow(s, cx + 1.4, 2.03, xm, 2.03, color=PURL, width=1.8)
    arrow(s, xm, 2.03, xm, 5.75, color=PURL, width=1.8)
    arrow(s, xm, 5.75, CX[i + 1] - 0.47, 5.75, color=PURL, width=1.8)
box(s, 0.75, 3.45, 11.85, 0.6, fill=TEAL, text="Transformer layers × 2 (4 heads): reads the last 5 steps of (state, action)", size=14, bold=True, color=WHITE)
tb(s, 5.35, 6.35, 7.5, 0.3, "purple: \u015d(t+1) = s(t) + \u0394\u015d is fed back as the next input", size=11, color=PURL)
# legend
lg = [(GOLD, "C77F10", "game data / predicted values"), (PURF, PURL, "model output h"), (BLUF, BLUL, "predicted state fed back"),
      (CORAL, "A83A1C", "planner picks the action"), (TEAL, TEAL, "neural network")]
x = 0.6
for fillc, linec, text in lg:
    box(s, x, 6.67, 0.22, 0.22, fill=fillc, line=linec, shape="rect")
    tb(s, x + 0.27, 6.63, 2.3, 0.3, text, size=10.5, color=MUTED)
    x += 0.4 + len(text) * 0.082
footer(s, "Drawn in the style of Fig. 2 of STORM (Zhang et al., NeurIPS 2023). Ours is a small, deterministic, state-based version: r\u0302 reward, d\u0302 done flag, \u0394\u015d next-state change.")
notes(s, "Read it bottom to top, like STORM's figure. Real steps: the game gives us the state s and the action a of each step; they are concatenated (the circle) and go into the transformer, "
         "which reads the last five steps. At the top, the hidden output h feeds three heads: the reward, the done flag and the state change. "
         "Imagined steps (right): the predicted next state (state plus the predicted change) is fed back as the next input, the planner picks the next action, and we repeat for H steps; "
         "the planner then scores every imagined future and executes only the first action in the real game. "
         "Why a window of five steps: one state does not show motion, for example which way the rival is heading. Five is a default we chose and did not tune. "
         "Early in a game the missing steps are filled with a copy of the first state and a zero 'no action' vector. "
         "Compared with STORM: no images or encoder-decoder, no stochastic latent, and a planner instead of an actor-critic. The transformer is stacked, not looped; the loop is the planner calling it repeatedly. "
         "The improved model only changes how neighbour cells enter the input (one-hot).")
# ================================================================== 9. planning + demo
s = new_slide()
title(s, "Planning with imagined futures (live demo)")
pic(s, "eq_score.png", 0.6, 1.4, w=6.4)
for i, t in enumerate(["Take the current state", "Try every action sequence of length H (4^H)", "Predict each future with the world model",
                       "Score: discounted predicted reward minus remaining distance", "Run the first action in the real game; compare predicted vs actual"]):
    yy = 2.75 + i * 0.78
    box(s, 0.6, yy, 0.5, 0.5, fill=CORAL, shape="oval", text=str(i + 1), size=14, bold=True, color=WHITE)
    tb(s, 1.3, yy - 0.05, 5.8, 0.6, t, size=15, anchor=3)
pic(s, "game.png", 7.5, 1.5, w=5.2)
tb(s, 7.5, 5.1, 5.2, 0.3, "Demo shows cyan rings = imagined positions (screenshot above has none).", size=12, color=MUTED)
tb(s, 7.5, 5.55, 5.2, 0.4, "Demo checklist", size=15, bold=True, font=HEAD)
bullets(s, 7.5, 5.95, 5.2, 1.0, ["python -m storm_lite.arena", "RUN BASELINE, then RUN IMPROVED", "Test on unseen layouts, 30 episodes"], size=13, gap=3)
notes(s, "Run the live demo here with the arena: python -m storm_lite.arena. Press RUN BASELINE, then RUN IMPROVED, and show the cyan rings and the results table. "
         "d(s_H) is the remaining Manhattan distance through the key, door and goal. gamma=0.95, lambda=0.2. "
         "The demo currently shows predicted vs actual reward; predicted vs actual next position is not implemented yet, so say reward only, or add it before presenting. "
         "If PyTorch cannot load on the demo machine, the wm mode will not run.")

# ================================================================== 10. benchmark results
s = new_slide()
title(s, "Benchmark: success rate on training layouts")
p = mpl_bar("chart_success.png", [c for c, _ in SUCC], [("Success rate", [v for _, v in SUCC])], [TEAL], 7.4, 4.8, (0, 0.8), legend=False, fs=12)
pic(s, p, 0.6, 1.4, w=7.4)
q = pd.read_csv(os.path.join("results", "full", "q_curves.csv"))
curves = [d["success"].rolling(500, min_periods=100).mean().reset_index(drop=True) for _, d in q.groupby("seed")]
n = min(len(c) for c in curves)
mean_curve = np.mean([c.iloc[:n].fillna(0).values for c in curves], axis=0)
xs = np.arange(n)
fig, ax = plt.subplots(figsize=(4.5, 3.2))
fig.patch.set_alpha(0)
ax.set_facecolor("none")
ax.plot(xs[::200], mean_curve[::200], color="#" + CORAL, lw=2.5)
ax.set_ylim(0, 1)
_style(ax, 11)
ax.set_xlabel("training episode", fontsize=11, color="#" + MUTED)
fig.tight_layout()
qp = os.path.join(ASSETS, "chart_qcurve.png")
fig.savefig(qp, dpi=200, transparent=True)
plt.close(fig)
tb(s, 8.3, 1.4, 4.5, 0.5, "Q-learning learning curve (training success, moving average)", size=14, bold=True, font=HEAD)
pic(s, qp, 8.3, 2.0, w=4.5)
tb(s, 8.3, 5.3, 4.5, 0.8, "Mean of 3 seeds, all 5 layouts pooled. Q-learning learns, but reaches only 0.38 on evaluation.", size=12, color=MUTED)
bullets(s, 0.6, 6.35, 12.1, 0.7, ["The true-model planner (0.60) is best; the learned model (0.29) loses a lot to prediction error."], size=14)
footer(s, "Mean over 3 seeds, 6 episodes per layout × 5 layouts; same layouts and episode seeds for every method. Compute: A* 1.7 ms/step, learned 1-step 5 ms, 3-step 18 ms, 5-step 141 ms.")
notes(s, "Exp 1 to 4 in one chart. The race is hard: even A* wins only 57% because it ignores the rival. The true-model planner reaches 60%. "
         "The learned-model planner with 1-step lookahead reaches 29%, so the gap between 0.60 and 0.29 is the cost of learned-model error. "
         "Q-learning's learning curve shows measurable improvement through training, as the brief requires. Q-learning did not reach 50% training success, so its sample-efficiency number is undefined.")

# ================================================================== 11. improvement that worked
s = new_slide()
title(s, "Improvement that worked: goal-aware scoring")
p = mpl_bar("chart_goal.png", ["1-step", "3-step"], [("Reward-only score", [0.0, 0.0]), ("Goal-aware score (ours)", [0.29, 0.10])],
            [GRAY, CORAL], 6.3, 4.5, (0, 0.4), fs=13)
pic(s, p, 0.6, 1.5, w=6.3)
tb(s, 0.6, 6.15, 6.3, 0.5, "Learned model, training layouts. Reward-only never reaches the goal because predicted rewards are almost all −0.1.", size=12, color=MUTED)
box(s, 7.4, 1.5, 5.3, 1.7, fill=CORAL, text=[[("0.00 → 0.29", {"size": 40, "bold": True, "color": WHITE, "font": HEAD})],
                                              [("success at 1-step", {"size": 14, "color": WHITE})]])
bullets(s, 7.4, 3.5, 5.3, 3.3, ["Scoring imagined futures by reward alone gives the planner no direction: step costs dominate.",
                                 "Subtracting the remaining distance (key → door → goal) gives it a goal to move toward.",
                                 [("But looking further ahead did not help the learned model: ", {"bold": True}),
                                  ("1-step 0.29 > 3-step 0.10 > 5-step 0.03", {})]], size=15, gap=10)
notes(s, "This is our one clear positive result. With reward-only scoring the learned planner scores 0.00. Adding the remaining-distance term gives 0.29. "
         "The original hypothesis, that imagining 3 or 5 steps ahead beats 1 step, was not supported for the learned model. With the true model, 3-step does reach 0.60, "
         "so the planner is fine and the learned model's compounding error is the bottleneck.")

# ================================================================== 12. loss changes
s = new_slide()
title(s, "Loss changes: tested against the baseline")
tb(s, 0.6, 1.4, 6.2, 0.4, "Planning success (train layouts)", size=16, bold=True, font=HEAD)
p = mpl_bar("chart_loss.png", ["1-step", "3-step"], [("M0 fixed", [0.29, 0.10]), ("M1 HarmonyDream-style", [0.19, 0.04]),
                                                     ("M2 ours (+rival)", [0.16, 0.04]), ("M3 multi-step", [0.09, 0.01])],
            [GRAY, TEAL, CORAL, GOLD], 6.2, 4.1, (0, 0.4), fs=12)
pic(s, p, 0.6, 1.8, w=6.2)
tb(s, 7.1, 1.4, 5.6, 0.4, "Rival position error (cells), lower is better", size=16, bold=True, font=HEAD)
p = mpl_line("chart_rival.png", ["k=1", "k=3", "k=5"], RIVAL_ERR, [GRAY, TEAL, CORAL, GOLD], 5.6, 4.1, (0.6, 1.95), fs=12)
pic(s, p, 7.1, 1.8, w=5.6)
bullets(s, 0.6, 6.0, 12.1, 1.0, ["M2 lowers rival error a little (1.81 → 1.67 cells at k=5) but none of M1, M2, M3 beat the fixed baseline in planning.",
                                  "Learned weights (M2): reward+done ≈ 7–8, rival ≈ 2.5–3, own observation ≈ 1.5."], size=14, gap=3)
notes(s, "Honest negative result. Three controlled changes (HarmonyDream-style weighting, our rival task, a multi-step rollout loss) none beat the fixed baseline in planning. "
         "Differences between M0, M1 and M2 are within seed noise (3 seeds, 30 episodes each). M2's one measurable positive is lower rival-position error at every horizon. "
         "M3 improved observation error at k=3 and 5 slightly, but planning got worse. The learned weights show the harmonizer did shift attention to reward and the rival.")

# ================================================================== 13. generalization
s = new_slide()
title(s, "Baseline generalization: the learned planner does not transfer")
p = mpl_bar("chart_general.png", COND, COND_DATA, [TEAL, GOLD, NAVY, CORAL], 8.0, 4.7, (0, 0.8), fs=11)
pic(s, p, 0.6, 1.4, w=8.0)
tb(s, 8.9, 1.4, 3.8, 0.4, "Does accuracy mean better decisions?", size=16, bold=True, font=HEAD)
fig, axs = plt.subplots(1, 2, figsize=(3.8, 2.9))
fig.patch.set_alpha(0)
for ax, (lab, vals, col, yl) in zip(axs, [("3-step error\n(cells)", [1.08, 0.96, 0.94], GRAY, (0, 1.4)),
                                         ("planning\nsuccess", [0.00, 0.13, 0.02], CORAL, (0, 0.3))]):
    ax.set_facecolor("none")
    bars = ax.bar(["1k", "5k", "20k"], vals, 0.7, color="#" + col)
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + yl[1] * 0.02, f"{v:.2f}", ha="center", fontsize=10, color="#" + NAVY)
    ax.set_ylim(*yl)
    ax.set_title(lab, fontsize=11, color="#" + NAVY)
    _style(ax, 10)
fig.tight_layout()
dp = os.path.join(ASSETS, "chart_datasize.png")
fig.savefig(dp, dpi=200, transparent=True)
plt.close(fig)
pic(s, dp, 8.9, 1.85, w=3.8)
tb(s, 8.9, 4.8, 3.8, 0.5, "Training transitions: error barely moves, success is erratic.", size=12, color=MUTED)
bullets(s, 0.6, 6.2, 12.1, 0.85, ["Every learned planner collapses on unseen layouts (≈0.02); A* keeps 0.43. Q-learning is 0.00 there by construction.",
                                   "A more accurate model did not reliably plan better: the answer to the brief's research question is “not here”."], size=14, gap=3)
notes(s, "Exp 6. Conditions: unseen layouts, higher slip, faster gates, and a rival with new behaviour. The learned planners do not generalise to new maps: this is the main limitation, "
         "and our loss changes did not fix it. On the data-size study (right), 3-step error improves from 1.08 to 0.94 cells but success is 0.00, 0.13, 0.02, "
         "so lower state error alone does not predict better decisions. The size study used 2 seeds per size.")

# ================================================================== 13a. generalization (simple, points only)
s = new_slide()
title(s, "Generalization: how our improved model handles new maps")
tb(s, 0.6, 1.3, 7.6, 0.4, "Why it works on maps it has never seen", size=18, bold=True, color=TEAL, font=HEAD)
pts = [("1", "Many layouts", "Trained on 50 different maps (not 5), so it sees many wall arrangements."),
       ("2", "Local view of walls", "Neighbour cells are one-hot: \u201cwall ahead\u201d is a rule that holds on any map."),
       ("3", "Learns that walls block", "Blocked moves are oversampled 4\u00d7, so it predicts \u201cstay\u201d when a wall is ahead."),
       ("4", "Map-independent distance", "The score uses the shortest path on the current map, so it adapts to every layout.")]
for i, (n, h, t) in enumerate(pts):
    y = 1.8 + i * 1.18
    box(s, 0.6, y, 7.6, 1.02, fill=LIGHT)
    box(s, 0.8, y + 0.26, 0.5, 0.5, fill=TEAL, shape="oval", text=n, size=16, bold=True, color=WHITE)
    tb(s, 1.5, y + 0.06, 6.6, 0.35, h, size=16, bold=True, font=HEAD)
    tb(s, 1.5, y + 0.43, 6.6, 0.55, t, size=13.5, color=MUTED)
box(s, 8.6, 1.8, 4.1, 2.2, fill=NAVY, text=[[("How we test it", {"bold": True, "size": 17, "color": GOLD})],
                                              [("Unseen maps (never in training), plus more slip, faster gates and a faster rival.", {"size": 14, "color": WHITE})]])
box(s, 8.6, 4.2, 4.1, 1.7, fill="FBE9E3", text=[[("Result on unseen maps", {"bold": True, "size": 15, "color": CORAL})],
                                                 [("0.43 success (test, 3 seeds)", {"size": 22, "bold": True, "font": HEAD})]])
tb(s, 8.6, 6.05, 4.1, 0.85, "Honest note: the shortest-path distance uses the known map, so this part is planner knowledge, not learning.", size=12, color=MUTED)
notes(s, "Generalization means working on maps never seen in training. Our improved model does this in four ways. One: trained on 50 layouts instead of 5. "
         "Two: the neighbour cells are one-hot, so the model reads wall ahead locally, which is true on any map. Three: blocked moves are oversampled, so it learns that walls stop movement. "
         "Four: the planner's distance uses the shortest path on the current map. Test: unseen maps, plus more slip, faster gates and a faster rival. "
         "Result: 0.43 success on unseen maps. Be upfront that the shortest-path distance uses the known map.")
# ================================================================== 13b. diagnosis
s = new_slide()
title(s, "Why the baseline fails: it walks into walls")
p = mpl_bar("chart_wallbump.png", ["Baseline model", "Improved model"], [("Wall moves wrongly predicted as moves (%)", [55.5, 1.0])],
            [CORAL], 5.6, 4.3, (0, 70), fmt="{:.1f}", legend=False, fs=13)
pic(s, p, 0.6, 1.5, w=5.6)
tb(s, 0.6, 5.9, 5.6, 0.6, "Offline check on training-layout transitions: how often the model predicts a move when the real game blocks it.", size=12, color=MUTED)
bullets(s, 6.7, 1.6, 6.0, 5.0, [
    [("Symptom: ", {"bold": True}), ("the baseline wastes 28% of its steps without moving, then repeats the same blocked move (66% of blocked steps).", {})],
    [("Cause: ", {"bold": True}), ("the model predicts movement through a wall in 55.5% of wall-facing transitions, so imagined futures pass through walls.", {})],
    [("Why: ", {"bold": True}), ("blocked moves are rare in the data and the wall is only a code number in the input.", {})],
    [("This motivates our changes: ", {"bold": True}), ("make walls easy to see (one-hot input), show the model more blocked moves (oversampling), and more layouts.", {})]],
        size=16, gap=12)
notes(s, "Diagnosis before fixing. We measured how the baseline spends its steps and how its world model treats walls offline. "
         "The model predicts a move through the wall more than half the time. That is why planning with it is poor, and it is a cause we could test directly.")

# ================================================================== 13c. our improvements (ablation)
s = new_slide()
title(s, "Our improvements, one change at a time")
labs = ["Baseline", "+ bump\nmemory", "+ wall-aware\ndistance", "+ oversampling", "Improved model\n(one-hot, 50 layouts,\noversampled, wall dist.)"]
trainv = [0.190, 0.263, 0.357, 0.280, 0.580]
unseenv = [0.020, 0.027, 0.137, 0.033, 0.427]
p = mpl_bar("chart_improve.png", labs, [("Train layouts", trainv), ("Unseen layouts", unseenv)], [TEAL, CORAL], 8.6, 4.8, (0, 0.75), fs=11)
pic(s, p, 0.6, 1.4, w=8.6)
bullets(s, 9.5, 1.5, 3.3, 4.6, [
    "Same episodes for every bar, 3 seeds, paired bootstrap CIs.",
    "Wall-aware distance: the biggest single change, but it uses the known map.",
    "Combined model: every difference vs baseline is significant (CI excludes 0).",
    "Choices were made on validation layouts; the test ran once."], size=14, gap=10)
bullets(s, 0.6, 6.25, 8.6, 0.7, ["Single-change bars: Stage 1 ablation. Last bar: overnight search winner (selected on validation among 54 configurations)."], size=12, color=MUTED)
notes(s, "Each bar changes one thing relative to the baseline: bump memory (do not repeat a just-failed move), wall-aware distance (use the known map in the distance part of the score), "
         "oversampling blocked transitions. The last bar combines a better model input (one-hot neighbour cells), oversampling, and training on 50 layouts instead of 5, plus wall-aware distance. "
         "Be explicit that wall-aware distance uses the known map, so part of the gain is planner-side knowledge, not learning.")

# ================================================================== 13d. final results
s = new_slide()
title(s, "Final result: baseline vs improved vs references")
cats = ["Train", "Unseen", "High slip", "Fast gates", "Fast rival"]
p = mpl_bar("chart_final.png", cats, [("Baseline (HarmonyDream-style)", [0.190, 0.020, 0.140, 0.167, 0.127]),
                                      ("Improved model", [0.580, 0.427, 0.353, 0.580, 0.313]),
                                      ("A* (reference)", [0.600, 0.480, 0.380, 0.580, 0.420])],
            [GRAY, CORAL, TEAL], 8.4, 4.7, (0, 0.8), fs=11)
pic(s, p, 0.6, 1.4, w=8.4)
box(s, 9.3, 1.5, 3.4, 1.5, fill=CORAL, text=[[("0.19 → 0.58", {"size": 32, "bold": True, "color": WHITE, "font": HEAD})],
                                              [("train layouts", {"size": 13, "color": WHITE})]])
box(s, 9.3, 3.15, 3.4, 1.5, fill=NAVY, text=[[("0.02 → 0.43", {"size": 32, "bold": True, "color": WHITE, "font": HEAD})],
                                              [("unseen layouts", {"size": 13, "color": WHITE})]])
bullets(s, 9.3, 4.85, 3.4, 2.0, ["1-step planning, 3 seeds, same test episodes.", "Wasted steps 28% → 7%."], size=13, gap=6)
bullets(s, 0.6, 6.2, 8.6, 0.8, ["The improved agent matches A* on training layouts and is close on unseen layouts (0.43 vs 0.48)."], size=14)
notes(s, "Headline result. The improved model reaches about 0.58 success on training layouts and 0.43 on unseen layouts, against 0.19 and 0.02 for the baseline, "
         "and is close to A*. These are test episodes that were run once after choosing the configuration on validation episodes.")

# ================================================================== 13e. honesty
s = new_slide()
title(s, "What this result does and does not show")
cols2 = [("Holds", ["Large, significant gains in all five test conditions.",
                    "Mechanism confirmed: wall errors 55.5% → 1.0%.",
                    "Test run once after selection on validation layouts."]),
         ("Caveats", ["Wall-aware distance uses the known map. Without it, the best purely learned config reached only 0.26 (train) and 0.03 (unseen).",
                      "Winner chosen from 54 configurations, so it is optimistic.",
                      "Effect of each component (input, oversampling, 50 layouts) not fully separated."]),
         ("Did not help", ["3-step planning (still worse than 1-step).",
                           "3-model ensemble with uncertainty penalty.",
                           "Rule filter on unseen layouts.",
                           "HarmonyDream-style loss, rival task, multi-step loss."])]
for i, (h, items) in enumerate(cols2):
    x = 0.6 + i * 4.1
    box(s, x, 1.5, 3.85, 5.0, fill=LIGHT, radius=0.06)
    tb(s, x + 0.25, 1.7, 3.4, 0.4, h, size=22, bold=True, color=[TEAL, CORAL, MUTED][i], font=HEAD)
    bullets(s, x + 0.25, 2.3, 3.4, 4.1, items, size=15, gap=10)
notes(s, "Be upfront about each caveat. The loss-balancing ideas from HarmonyDream did not help in our tiny setting; the gains came from fixing how the model handles walls and "
         "from planner knowledge of the map. We report both honestly.")

# ================================================================== 14. conclusions
s = new_slide(NAVY)
title(s, "Conclusions, limitations and next steps", dark=True)
cols = [("What we found", ["Goal-aware scoring makes imagination planning work (0.00 → 0.29).",
                           "The baseline's real failure: wall errors. Fixing inputs and data gives 0.19 → 0.58 (train), 0.02 → 0.43 (unseen).",
                           "Loss rebalancing (M1, M2, M3) did not help here.",
                           "Looking further ahead still hurts a learned model."]),
        ("Limitations", ["Small scale: 10×10 grid, 5 train layouts, 3 seeds.", "Largest gain uses the known map in the distance term.",
                         "Scripted rival, not a learning agent.", "Selection among 54 configurations is optimistic."]),
        ("Next steps", ["Learn the wall structure without the known map.", "A stochastic world-model head.",
                        "Learned rival model; more event data.", "More layouts and randomised starts."])]
for i, (h, items) in enumerate(cols):
    x = 0.6 + i * 4.1
    box(s, x, 1.5, 3.85, 5.2, fill="243752", radius=0.06)
    tb(s, x + 0.25, 1.7, 3.4, 0.4, h, size=22, bold=True, color=GOLD, font=HEAD)
    bullets(s, x + 0.25, 2.35, 3.4, 4.2, items, size=17, color=WHITE, gap=12)
notes(s, "Summarise in 30 seconds. The strongest claim is the goal-aware score and the compounding-error explanation. The weakest is anything about M1 versus M2, "
         "which is within noise. Offer the next steps as untested ideas, not promises.")

# ================================================================== 15. references
s = new_slide()
title(s, "References and AI-use disclosure")
bullets(s, 0.6, 1.5, 12.1, 3.6, [
    "Ma, H., et al. HarmonyDream: Task Harmonization Inside World Models. ICML 2024 (PMLR 235), arXiv:2310.00344.",
    "Hafner, D., Lillicrap, T., Norouzi, M., Ba, J. Mastering Atari with Discrete World Models (DreamerV2). ICLR 2021, arXiv:2010.02193.",
    "Zhang, W., Wang, G., Sun, J., Yuan, Y., Huang, G. STORM: Efficient Stochastic Transformer based World Models for Reinforcement Learning. NeurIPS 2023.",
    "Hafner, D., Pasukonis, J., Ba, J., Lillicrap, T. Mastering Diverse Domains through World Models (DreamerV3). Nature, 2025 (arXiv version supplied).",
    "Hart, Nilsson, Raphael (1968) A*;  Watkins & Dayan (1992) Q-learning;  PyTorch, Gymnasium, Pygame, Matplotlib."], size=16, gap=14)
box(s, 0.6, 5.0, 12.1, 1.5, fill=LIGHT)
tb(s, 0.9, 5.2, 11.5, 1.2, [[("Generative-AI disclosure: ", {"bold": True}),
                              ("AI assistance (Claude) was used for code, experiments and slide drafting. Disclosure follows course policy; "
                               "see docs/AI_DISCLOSURE.md. All results come from code we ran.", {})]], size=16, anchor=3)
notes(s, "Entries marked [verify] come from memory and must be checked against the original papers before submission. The first two were checked against the arXiv pages.")

# ---- short deck: paper first, then results, then our improvements (drop the secondary slides)
DROP = {"How the four papers connect", "System overview: real game vs. learned model", "Planning with imagined futures (live demo)",
        "Improvement that worked: goal-aware scoring", "Loss changes: tested against the baseline",
        "What this result does and does not show", "Benchmark: success rate on training layouts",
        "Baseline generalization: the learned planner does not transfer"}


def _title_of(sl):
    for op in sl["ops"]:
        if op.get("name") == "Title":
            return op["paras"][0][0]["t"]
    return ""


slides = [sl for sl in slides if _title_of(sl) not in DROP]
_g = next(sl for sl in slides if _title_of(sl).startswith("The game"))
slides.remove(_g)  # paper first: the game slide moves to just before our own adaptation
slides.insert(next(i for i, sl in enumerate(slides) if _title_of(sl).startswith("Our adaptation")), _g)
for sl in slides:
    if _title_of(sl).startswith("Final result"):
        sl["notes"] += (" LIVE DEMO: run python -m storm_lite.arena, press RUN BASELINE then RUN IMPROVED on unseen layouts with 30 episodes, "
                        "and show the score math and loss math tabs.")

with open(SPEC, "w", encoding="utf-8") as f:
    json.dump({"slides": slides}, f)
print("spec written:", SPEC, "slides:", len(slides))
