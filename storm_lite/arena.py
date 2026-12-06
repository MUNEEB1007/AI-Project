"""World-Model Arena: pick any model or technique we tried, run it, and compare it with the baseline.

    .\\.venv\\Scripts\\python.exe -m storm_lite.arena

* BASELINE = HarmonyDream-style world model (M1), 1-step imagination, goal-aware score.
  It runs automatically on start-up so you always have something to compare with.
* Choose a method / world-model variant / horizon / score / test condition / number of episodes with the mouse,
  press RUN, and watch the game. Every finished run is added to the results table with its change (delta)
  against the baseline run that used the SAME episodes (same layouts, same seeds).
* Tabs show the maths behind the numbers: the planner score with live values, the loss function of the
  selected model with its learned weights, and the model's prediction accuracy.
* Every run is appended to results/arena_runs.csv and results/arena_report.md.

Keys: Space = run, B = baseline, P = pause, N = next episode, C = clear runs, 1-4 = tabs, Esc = quit.
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import pandas as pd
import pygame
import torch

from .astar import AStarAgent, astar_plan
from .auto_improve import AutoPlanner, CLS as MODEL_CLS
from .env import ACTION_NAMES, DOOR, GATE, SIZE, TRAP, WALL, GridKeyEnv
from .planner import TrueModelPlanner, WMPlanner
from .qlearning import QLearningAgent, _idx
from .run_experiments import CONDITIONS
from .worldmodel import TransformerWM

W, H = 1280, 760
BX, BY, CELL = 16, 60, 50
RX = 536
ARROWS = {0: "↑", 1: "↓", 2: "←", 3: "→"}
DEFAULT_ENV = {"slip_prob": 0.1, "gate_period": 6, "rival_speed": 0.8, "rival_noise": 0.1}

BG, PANEL, PANEL2 = (20, 22, 29), (30, 34, 44), (40, 45, 59)
TEXT, MUTED, LINE = (228, 231, 238), (140, 148, 165), (62, 68, 86)
ACCENT, GOOD, BAD, WARN, CYAN = (70, 150, 240), (60, 190, 120), (228, 87, 46), (242, 165, 65), (60, 220, 230)
CELLC = {"free": (44, 48, 60), "wall": (90, 94, 110), "door": (176, 112, 48), "trap": (190, 55, 55),
         "gate_c": (210, 160, 40), "gate_o": (80, 90, 50), "agent": (70, 150, 240), "key": (240, 215, 60),
         "rival": (240, 130, 40), "goal": (70, 200, 110)}

VARIANTS = {  # key -> (tag, short name, model file, subfolder)
    "fixed": ("M0", "fixed weights", "wm_fixed_seed0.pt", "full"),
    "harmony2": ("M1", "HarmonyDream-style", "wm_harmony2_seed0.pt", "full"),
    "harmony3": ("M2", "+ rival task", "wm_harmony3_seed0.pt", "full"),
    "multistep": ("M3", "multi-step loss", "wm_multistep_seed0.pt", "multistep"),
}
COND_KEY = {"train": "train_layouts", "unseen": "unseen_layouts", "slip": "high_slip",
            "gates": "fast_gates", "rival": "fast_rival"}
COND_LABEL = {"train": "train layouts", "unseen": "unseen layouts", "slip": "high slip",
              "gates": "fast gates", "rival": "fast rival"}
BASELINE = {"method": "wm", "variant": "harmony2", "horizon": 1, "goal": True, "bump": False, "bfs": False, "mask": False}
SPEEDS = {"slow": 0.25, "normal": 0.08, "fast": 0.02, "max": 0.0}
CORE = ["fixed", "harmony2", "harmony3", "multistep"]
# improved models produced by Stage 1 / the overnight search (shown only if their files exist):
# key -> (tag, short name, model file, subfolder, class key, description)
EXTRAS = {
    "over4": ("M1+", "oversampled", "wm_oversampled_seed0.pt", "ablation_m4", "plain",
              "M1 retrained with blocked-move and rare-event transitions drawn 4x as often"),
    "oh": ("OH", "one-hot input", "oh_seed0.pt", "auto_improve", "oh",
           "M1 with the neighbour cells given as one-hot vectors (same information, easier to use for walls)"),
    "oh_over4": ("OH+", "one-hot + oversampled", "oh_over4_seed0.pt", "auto_improve", "oh", "one-hot input and 4x oversampling of blocked/rare transitions"),
    "div_over4": ("DIV", "50 layouts + oversampled", "div_over4_seed0.pt", "auto_improve", "plain", "trained on 50 layouts (not 5) and 4x oversampling"),
    "oh_over4_div": ("OH+DIV", "one-hot + 50 layouts", "oh_over4_div_seed0.pt", "auto_improve", "oh", "one-hot input, 50 layouts and 4x oversampling"),
}
EXTRA_CLS, ENSEMBLE = {}, {}
_OFF = dict(bump=False, bfs=False, mask=False)
# one-click demos, in the order of the slides: key -> (button label, settings)
PRESETS = {
    "astar": ("A*", dict(method="astar")),
    "q": ("Q-learning", dict(method="q")),
    "true": ("Known model", dict(method="true")),
    "base": ("Baseline", dict(method="wm", variant="harmony2", **_OFF)),
    "bump": ("+ bump", dict(method="wm", variant="harmony2", **dict(_OFF, bump=True))),
    "wall": ("+ wall dist", dict(method="wm", variant="harmony2", **dict(_OFF, bfs=True))),
    "over": ("+ oversample", dict(method="wm", variant="over4", **_OFF)),
    "improved": ("IMPROVED",dict(method="wm", variant="oh_over4_div", **dict(_OFF, bfs=True))),
}


def cfg_name(c, baseline=False):
    if c["method"] == "astar":
        n = "A* (classical search)"
    elif c["method"] == "q":
        n = "Q-learning (tabular)"
    else:
        sc = "goal-aware" if c["goal"] else "reward-only"
        if c["method"] == "true":
            n = f"Known model · {c['horizon']}-step · {sc}"
        else:
            tag, short = VARIANTS[c["variant"]][:2]
            n = f"{tag} {short} · {c['horizon']}-step · {sc}"
            fixes = [t for k, t in (("bump", "bump"), ("bfs", "wall-dist"), ("mask", "filter")) if c.get(k)]
            if fixes:
                n += " + " + ",".join(fixes)
    return n


class Btn:
    def __init__(self, group, value, label, x, y, w, h=26):
        self.group, self.value, self.label = group, value, label
        self.rect = pygame.Rect(x, y, w, h)


class App:
    def __init__(self, root="results", autorun=True):
        self.root = root
        pygame.init()
        pygame.display.set_caption("World-Model Arena")
        self.screen = pygame.display.set_mode((W, H))
        self.clock = pygame.time.Clock()
        mk = lambda names, size, bold=False: pygame.font.SysFont(names, size, bold=bold)
        self.F = {"title": mk("segoeui,arial", 24, True), "h": mk("segoeui,arial", 17, True),
                  "m": mk("segoeui,arial", 15), "b": mk("segoeui,arial", 15, True),
                  "s": mk("segoeui,arial", 13), "xs": mk("segoeui,arial", 11, True),
                  "math": mk("cambriamath,segoeui,arial", 18), "math_s": mk("cambriamath,segoeui,arial", 16)}
        self.sel = dict(BASELINE, cond="train", episodes=10, speed="normal")
        self.tab = 0
        self.runs, self.queue, self.run = [], [], None
        self.sel_run, self.scroll = None, 0
        self.paused, self.acc, self.hold, self.banner = False, 0.0, 0.0, ""
        self.begin_episode_later = False
        self.live = {}
        self.models, self.qagent = {}, None
        self.tables = self.load_tables()
        self.discover_extras()
        self.build_ui()
        self.log_path = os.path.join(root, "arena_runs.csv")
        if autorun:
            self.queue.append((self.baseline_cfg(), True))

    # ------------------------------------------------------------------ data
    def load_tables(self):
        r = self.root
        t = {"weights": {}, "val": {}, "acc": {}, "succ": {}}
        p = os.path.join(r, "full", "wm_training.csv")
        if os.path.exists(p):
            w = pd.read_csv(p)
            for mode, g in w.groupby("mode"):
                arr = [[float(v) for v in str(s).split()] for s in g.task_weights if str(s).strip() not in ("", "nan")]
                if arr:
                    t["weights"][mode] = np.mean(arr, axis=0).tolist()
                t["val"][mode] = float(g.final_val_obs_mse.mean())
        pe = []
        for sub in ("full", "multistep"):
            p = os.path.join(r, sub, "pred_error.csv")
            if os.path.exists(p):
                d = pd.read_csv(p)
                if "mode" not in d.columns:
                    d["mode"] = "fixed"
                pe.append(d if sub == "full" else d[d["mode"] == "multistep"])
        if pe:
            d = pd.concat(pe)
            d = d[d.condition == "train_layouts"]
            for mode, g in d.groupby("mode"):
                t["acc"][mode] = {int(k): (float(gg.pos.mean()), float(gg.rpos.mean())) for k, gg in g.groupby("k")}
                t["acc"][mode]["rew"] = float(g.reward_mae_1step.mean())
        suf = {"fixed": "", "harmony2": "-H2", "harmony3": "-H3"}
        p = os.path.join(r, "full", "eval_results.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            for mode, s in suf.items():
                t["succ"][mode] = {(h, c): float(d[(d.method == f"WM-{h}step-goal{s}") & (d.condition == c)].success_rate.mean())
                                   for h in (1, 3) for c in ("train_layouts", "unseen_layouts")}
        p = os.path.join(r, "multistep", "eval_results.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d = d[d["mode"] == "multistep"]
            t["succ"]["multistep"] = {(h, c): float(d[(d.method == f"WM-{h}step-goal") & (d.condition == c)].success_rate.mean())
                                      for h in (1, 3) for c in ("train_layouts", "unseen_layouts")}
        return t

    def discover_extras(self):
        """Add the improved models whose files exist (so the app also works before the overnight search has finished)."""
        r = self.root
        for key, (tag, short, fname, sub, cls, desc) in EXTRAS.items():
            if os.path.exists(os.path.join(r, sub, "models", fname)):
                VARIANTS[key] = (tag, short, fname, sub)
                EXTRA_CLS[key] = cls
        mdir = os.path.join(r, "auto_improve", "models")
        if os.path.isdir(mdir):
            for f in sorted(os.listdir(mdir)):
                if f.endswith("_m1_seed0.pt") and os.path.exists(os.path.join(mdir, f.replace("_m1_", "_m2_"))):
                    base = f[:-len("_m1_seed0.pt")]
                    cls_file = os.path.join(mdir, base + ".cls")
                    cls = open(cls_file).read().strip() if os.path.exists(cls_file) else "plain"
                    ENSEMBLE.update(base=base, cls=cls)
                    VARIANTS["ens"] = ("ENS", f"ensemble K=3 of {base}", "", "")
                    EXTRA_CLS["ens"] = cls
                    break

    def model(self, variant):
        if variant not in self.models:
            if variant == "ens":
                base, cls = ENSEMBLE["base"], ENSEMBLE["cls"]
                first = {"base": ("full", "wm_harmony2_seed0.pt"), "over4": ("ablation_m4", "wm_oversampled_seed0.pt")}.get(
                    base, ("auto_improve", f"{base}_seed0.pt"))
                paths = [os.path.join(self.root, first[0], "models", first[1])] + [
                    os.path.join(self.root, "auto_improve", "models", f"{base}_m{j}_seed0.pt") for j in (1, 2)]
                ms = []
                for p in paths:
                    m = MODEL_CLS[cls]()
                    m.load_state_dict(torch.load(p, map_location="cpu"))
                    m.eval()
                    ms.append(m)
                self.models[variant] = ms
            else:
                tag, short, fname, sub = VARIANTS[variant]
                m = MODEL_CLS[EXTRA_CLS.get(variant, "plain")]()
                m.load_state_dict(torch.load(os.path.join(self.root, sub, "models", fname), map_location="cpu"))
                m.eval()
                self.models[variant] = m
        return self.models[variant]

    def make_agent(self, c):
        if c["method"] == "astar":
            return AStarAgent()
        if c["method"] == "q":
            if self.qagent is None:
                self.qagent = QLearningAgent()
                self.qagent.load(os.path.join(self.root, "full", "models", "q_seed0.pkl"))
            return self.qagent
        if c["method"] == "true":
            return TrueModelPlanner(c["horizon"], c["goal"])
        v = c["variant"]
        if v in CORE and not (c.get("bump") or c.get("bfs") or c.get("mask")):
            return WMPlanner(self.model(v), c["horizon"], c["goal"])  # the original planner, unchanged
        lu = 1.0 if v == "ens" else 0.0
        sel_path = os.path.join(self.root, "auto_improve", "selection.json")
        if v == "ens" and os.path.exists(sel_path):
            import json
            for info in json.load(open(sel_path)).values():
                if str(info["cfg"]["model"]).startswith("ens:"):
                    lu = float(info["cfg"].get("lu", lu))
        return AutoPlanner(self.model(v), c["horizon"], lam=0.2 if c["goal"] else 0.0, bump=bool(c.get("bump")),
                           bfs=bool(c.get("bfs")), mask=bool(c.get("mask")), lu=lu)

    # -------------------------------------------------------------------- UI
    def build_ui(self):
        self.btns, self.labels = [], []
        f = self.F["m"]

        def row(label, group, items, y, x0=RX + 104):
            self.labels.append((label, RX, y + 4))
            x = x0
            for value, text in items:
                w = f.size(text)[0] + 22
                self.btns.append(Btn(group, value, text, x, y, w))
                x += w + 6
            return x

        P = 30  # row pitch
        y = 60
        # one-click demos that mirror the slides; click = run with the settings chosen below
        row("Compare to", "preset", [(k, PRESETS[k][0]) for k in ("astar", "q", "true")], y)
        y += P
        steps = [(k, PRESETS[k][0]) for k in ("base", "bump", "wall", "over", "improved") if k in ("base", "bump", "wall") or PRESETS[k][1].get("variant") in VARIANTS]
        row("Our steps", "preset", steps, y)
        y += P
        x = row("Imagination", "horizon", [(1, "1-step"), (3, "3-step"), (5, "5-step")], y)
        self.labels.append(("Score", x + 14, y + 4))
        row("", "goal", [(True, "goal-aware"), (False, "reward-only")], y, x0=x + 14 + 52)
        y += P
        row("Test on", "cond", [(k, v) for k, v in COND_LABEL.items()], y)
        y += P
        x = row("Episodes", "episodes", [(10, "10"), (20, "20"), (30, "30")], y)
        self.labels.append(("Speed", x + 14, y + 4))
        row("", "speed", [("slow", "slow"), ("normal", "normal"), ("fast", "fast"), ("max", "max")], y, x0=x + 14 + 50)
        y += P
        x = RX
        for value, text, w in [("run", "RUN SELECTED", 150), ("pause", "PAUSE", 84), ("next", "NEXT", 70), ("clear", "CLEAR", 84)]:
            self.btns.append(Btn("action", value, text, x, y, w, 32))
            x += w + 8
        ty = y + 42
        self.tab_ty = ty
        self.tab_rects = [pygame.Rect(RX + i * 154, ty, 148, 30) for i in range(4)]
        self.tab_names = ["Results", "Score math", "Loss math", "Accuracy"]
        self.content = pygame.Rect(RX, ty + 38, W - RX - 16, H - 16 - (ty + 38))
        self.rows_visible = max(5, (self.content.height - 150) // 28)

    def enabled(self, b):
        m = self.sel["method"]
        if b.group in ("variant", "bump", "bfs", "mask"):
            return m == "wm"
        if b.group in ("horizon", "goal"):
            return m in ("wm", "true")
        return True

    def baseline_cfg(self):
        return dict(BASELINE, cond=self.sel["cond"], episodes=self.sel["episodes"])

    # ----------------------------------------------------------------- runs
    def request_run(self, cfg=None):
        cfg = dict(cfg or self.sel)
        cfg = {k: cfg.get(k, False) for k in ("method", "variant", "horizon", "goal", "cond", "episodes", "bump", "bfs", "mask")}
        b = self.baseline_cfg()
        b["cond"], b["episodes"] = cfg["cond"], cfg["episodes"]
        have = any(r["baseline"] and r["cond"] == cfg["cond"] and r["n"] == cfg["episodes"] for r in self.runs)
        queued = any(bq and q["cond"] == cfg["cond"] and q["episodes"] == cfg["episodes"] for q, bq in self.queue)
        running = self.run and self.run["baseline"] and self.run["cfg"]["cond"] == cfg["cond"] and self.run["n"] == cfg["episodes"]
        if all(cfg.get(k, False) == v for k, v in b.items()):  # the baseline itself: run it once, as the baseline
            if not (have or queued or running):
                self.queue.append((b, True))
            return
        if not (have or queued or running):
            self.queue.append((b, True))
        self.queue.append((cfg, False))

    def start_run(self, cfg, baseline):
        layouts, opts = CONDITIONS[COND_KEY[cfg["cond"]]]
        self.run = {"cfg": cfg, "baseline": baseline, "name": cfg_name(cfg, baseline), "cond": cfg["cond"], "n": cfg["episodes"],
                    "layouts": layouts, "opts": opts, "agent": self.make_agent(cfg), "env": GridKeyEnv(), "ep": 0,
                    "rows": [], "dots": [], "pos_err": [], "rew_err": [], "plan_time": 0.0, "steps": 0}
        self.live = {"name": self.run["name"], "cfg": cfg}
        self.begin_episode()

    def begin_episode(self):
        r = self.run
        li, e = r["ep"] % len(r["layouts"]), r["ep"] // len(r["layouts"])
        opts = dict(DEFAULT_ENV, **r["opts"], layout_seed=r["layouts"][li])
        obs, _ = r["env"].reset(seed=12345 + 1000 * li + e, options=opts)
        r["agent"].reset(r["env"], obs)
        r["obs"] = obs
        r["cur"] = {"ret": 0.0, "steps": 0, "ok": False, "lost": False, "plan": 0.0}
        self.live.update(pred_xy=None, pred_r=None, true_r=None, cands=[], qvals=None, plan=None)
        self.banner = ""

    def step_once(self):
        r = self.run
        env, ag, c = r["env"], r["agent"], r["cfg"]
        if c["method"] == "q":
            self.live["qvals"] = ag._table(env.layout_seed)[_idx(env)].copy()
        if c["method"] == "astar":
            self.live["plan"] = astar_plan(env)
        t0 = time.perf_counter()
        a = ag.act(env, r["obs"])
        dt = time.perf_counter() - t0
        pred = getattr(ag, "last_pred_obs", None) if c["method"] == "wm" else None
        pred_r = getattr(ag, "last_pred_reward", None) if c["method"] == "wm" else None
        obs, rew, term, trunc, info = env.step(a)
        cur = r["cur"]
        cur["ret"] += rew
        cur["steps"] += 1
        cur["plan"] += dt
        cur["ok"] = cur["ok"] or info["success"]
        cur["lost"] = cur["lost"] or info["rival_won"]
        self.live.update(action=a, cands=list(getattr(ag, "last_candidates", []) or []), true_r=rew, pred_r=pred_r,
                         pred_xy=None if pred is None else (float(pred[0]) * (SIZE - 1), float(pred[1]) * (SIZE - 1)),
                         ret=cur["ret"], step=cur["steps"], ep=r["ep"] + 1)
        if pred is not None:
            r["pos_err"].append((abs(float(pred[0]) - float(obs[0])) + abs(float(pred[1]) - float(obs[1]))) * (SIZE - 1))
            r["rew_err"].append(abs(pred_r - rew))
        r["obs"] = obs
        if term or trunc:
            self.finish_episode(term, info)

    def finish_episode(self, term, info):
        r = self.run
        cur = r["cur"]
        r["rows"].append(cur)
        r["steps"] += cur["steps"]
        r["plan_time"] += cur["plan"]
        r["dots"].append(1 if cur["ok"] else 0)
        self.banner = ("REACHED THE GOAL" if cur["ok"] else "RIVAL WON" if cur["lost"] else "HIT A TRAP" if term else "TIME OUT")
        self.hold = 0.0 if self.sel["speed"] in ("fast", "max") else 0.45
        r["ep"] += 1
        if r["ep"] >= r["n"]:
            self.finish_run()
        else:
            self.begin_episode_later = True

    def metrics(self, r):
        rows = r["rows"]
        n = max(len(rows), 1)
        return {"success": sum(x["ok"] for x in rows) / n, "rival": sum(x["lost"] for x in rows) / n,
                "reward": sum(x["ret"] for x in rows) / n, "steps": sum(x["steps"] for x in rows) / n,
                "ms": 1000 * r["plan_time"] / max(r["steps"], 1),
                "pos_err": float(np.mean(r["pos_err"])) if r["pos_err"] else None,
                "rew_err": float(np.mean(r["rew_err"])) if r["rew_err"] else None,
                "k": sum(x["ok"] for x in rows), "episodes": len(rows)}

    def finish_run(self):
        r = self.run
        m = self.metrics(r)
        rec = {"name": r["name"], "baseline": r["baseline"], "cfg": r["cfg"], "cond": r["cond"], "n": r["n"], **m,
               "dots": list(r["dots"])}
        self.runs.append(rec)
        self.sel_run = len(self.runs) - 1
        self.save(rec)
        self.run = None
        self.banner = ""

    def ref(self, rec):
        for x in self.runs:
            if x["baseline"] and x["cond"] == rec["cond"] and x["n"] == rec["n"]:
                return x
        return None

    def save(self, rec):
        os.makedirs(self.root, exist_ok=True)
        ref = self.ref(rec)
        d = (rec["success"] - ref["success"]) * 100 if ref else None
        new = not os.path.exists(self.log_path)
        c = rec["cfg"]
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "name", "is_baseline", "method", "variant", "horizon", "goal_aware", "condition", "episodes",
                            "success_rate", "rival_win_rate", "avg_reward", "avg_steps", "ms_per_step", "pos_err_cells",
                            "reward_mae", "delta_success_pp_vs_baseline", "bump_memory", "wall_aware_dist", "rule_filter"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), rec["name"], rec["baseline"], c["method"], c["variant"] if c["method"] == "wm" else "",
                        c["horizon"] if c["method"] in ("wm", "true") else "", c["goal"] if c["method"] in ("wm", "true") else "",
                        c["cond"], rec["n"], f"{rec['success']:.3f}", f"{rec['rival']:.3f}", f"{rec['reward']:.2f}", f"{rec['steps']:.1f}",
                        f"{rec['ms']:.1f}", "" if rec["pos_err"] is None else f"{rec['pos_err']:.3f}",
                        "" if rec["rew_err"] is None else f"{rec['rew_err']:.3f}", "" if d is None else f"{d:+.1f}",
                        bool(c.get("bump")), bool(c.get("bfs")), bool(c.get("mask"))])
        lines = ["# Arena runs\n", "| # | Run | Test on | Episodes | Success | Rival wins | Avg reward | Steps | ms/step | Delta success vs baseline |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for i, x in enumerate(self.runs, 1):
            rf = self.ref(x)
            dd = "baseline" if x["baseline"] else ("n/a" if rf is None else f"{(x['success'] - rf['success']) * 100:+.1f} pp")
            lines.append(f"| {i} | {x['name']} | {COND_LABEL[x['cond']]} | {x['n']} | {x['success']:.2f} | {x['rival']:.2f} | "
                         f"{x['reward']:.2f} | {x['steps']:.1f} | {x['ms']:.1f} | {dd} |")
        with open(os.path.join(self.root, "arena_report.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n\nDelta = success rate of the run minus the baseline run with the same test condition and episodes.\n")

    # --------------------------------------------------------------- update
    def update(self, dt):
        if self.run is None and self.queue and not self.paused:
            cfg, b = self.queue.pop(0)
            self.start_run(cfg, b)
        if self.run is None or self.paused:
            return
        if getattr(self, "begin_episode_later", False):
            self.hold -= dt
            if self.hold <= 0:
                self.begin_episode_later = False
                self.begin_episode()
            return
        interval = SPEEDS[self.sel["speed"]]
        if interval == 0:
            t0 = time.perf_counter()
            while self.run is not None and not getattr(self, "begin_episode_later", False) and time.perf_counter() - t0 < 0.012:
                self.step_once()
        else:
            self.acc += dt
            while self.acc >= interval and self.run is not None and not getattr(self, "begin_episode_later", False):
                self.acc -= interval
                self.step_once()

    def skip_episode(self):
        r = self.run
        if r is None:
            return
        self.begin_episode_later = False
        while self.run is r and not getattr(self, "begin_episode_later", False):
            self.step_once()
        self.begin_episode_later = False
        if self.run is not None:
            self.begin_episode()

    # --------------------------------------------------------------- events
    def handle(self, ev):
        if ev.type == pygame.KEYDOWN:
            k = ev.key
            if k == pygame.K_ESCAPE:
                return False
            if k == pygame.K_SPACE:
                self.request_run()
            elif k == pygame.K_b:
                self.request_run(self.baseline_cfg())
            elif k == pygame.K_p:
                self.paused = not self.paused
            elif k == pygame.K_n:
                self.skip_episode()
            elif k == pygame.K_c:
                self.runs, self.queue, self.sel_run = [], [], None
            elif k in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                self.tab = k - pygame.K_1
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for b in self.btns:
                if b.rect.collidepoint(ev.pos) and self.enabled(b):
                    if b.group == "action":
                        {"run": self.request_run, "pause": lambda: setattr(self, "paused", not self.paused), "next": self.skip_episode,
                         "clear": lambda: (setattr(self, "runs", []), setattr(self, "queue", []), setattr(self, "sel_run", None))}[b.value]()
                    elif b.group == "preset":
                        self.sel.update(PRESETS[b.value][1])
                        self.request_run()
                    elif b.value == "toggle":
                        self.sel[b.group] = not self.sel.get(b.group, False)
                    else:
                        self.sel[b.group] = b.value
                    return True
            for i, rc in enumerate(self.tab_rects):
                if rc.collidepoint(ev.pos):
                    self.tab = i
            if self.tab == 0 and self.content.collidepoint(ev.pos):
                i = (ev.pos[1] - (self.content.y + 38)) // 28 + self.scroll
                if 0 <= i < len(self.runs):
                    self.sel_run = int(i)
        elif ev.type == pygame.MOUSEWHEEL and self.tab == 0:
            self.scroll = int(max(0, min(max(0, len(self.runs) - self.rows_visible), self.scroll - ev.y)))
        return True

    # ----------------------------------------------------------------- draw
    def text(self, s, x, y, font="m", color=TEXT, right=False, center=False):
        img = self.F[font].render(str(s), True, color)
        if right:
            x -= img.get_width()
        elif center:
            x -= img.get_width() // 2
        self.screen.blit(img, (x, y))
        return img.get_width()

    def para(self, s, x, y, width, font="s", color=MUTED, bullet=True, gap=4):
        """Word-wrapped text; returns the y below it."""
        f = self.F[font]
        words, lines, cur = (("• " if bullet else "") + s).split(" "), [], ""
        for w in words:
            t = (cur + " " + w).strip()
            if f.size(t)[0] > width and cur:
                lines.append(cur)
                cur = w
            else:
                cur = t
        lines.append(cur)
        for i, ln in enumerate(lines):
            self.text(("   " if bullet and i else "") + ln, x, y, font, color)
            y += f.get_linesize()
        return y + gap

    def draw(self):
        S = self.screen
        S.fill(BG)
        self.text("World-Model Arena", 16, 14, "title")
        b = self.baseline_cfg()
        self.text("BASELINE: HarmonyDream-style world model (M1) · 1-step imagination · goal-aware score", W - 16, 22, "b", ACCENT, right=True)
        self.draw_board()
        self.draw_live()
        self.draw_config()
        self.draw_tabs()
        pygame.display.flip()

    def draw_board(self):
        S = self.screen
        pygame.draw.rect(S, PANEL, (BX - 6, BY - 6, SIZE * CELL + 12, SIZE * CELL + 12), border_radius=8)
        r = self.run
        env = r["env"] if r else (self.last_env if hasattr(self, "last_env") else None)
        if r:
            self.last_env = env
        if env is None:
            env = GridKeyEnv()
            env.reset(seed=0, options={"layout_seed": 0})
        L = env.layout
        for y in range(SIZE):
            for x in range(SIZE):
                c = int(L.grid[y, x])
                col = CELLC["free"]
                if c == WALL: col = CELLC["wall"]
                elif c == DOOR: col = CELLC["door"] if not env.door_open else CELLC["free"]
                elif c == TRAP: col = CELLC["trap"]
                elif c == GATE: col = CELLC["gate_c"] if env.gate_closed() else CELLC["gate_o"]
                pygame.draw.rect(S, col, (BX + x * CELL + 1, BY + y * CELL + 1, CELL - 2, CELL - 2), border_radius=6)
        if not env.has_key:
            kx, ky = L.key
            pygame.draw.circle(S, CELLC["key"], (BX + kx * CELL + CELL // 2, BY + ky * CELL + CELL // 2), 10)
        gx, gy = L.goal
        pygame.draw.rect(S, CELLC["goal"], (BX + gx * CELL + 9, BY + gy * CELL + 9, CELL - 18, CELL - 18), border_radius=4)
        imagined = getattr(r["agent"], "last_imagined", []) if r else []
        for i, (px, py) in enumerate(imagined):
            cx, cy = int(BX + px * CELL + CELL / 2), int(BY + py * CELL + CELL / 2)
            pygame.draw.circle(S, CYAN, (cx, cy), 9, 2)
            self.text(str(i + 1), cx, cy - 7, "xs", CYAN, center=True)
        pxy = self.live.get("pred_xy")
        if pxy:
            rc = pygame.Rect(int(BX + pxy[0] * CELL + 6), int(BY + pxy[1] * CELL + 6), CELL - 12, CELL - 12)
            pygame.draw.rect(S, (255, 255, 255), rc, 2, border_radius=5)
        pygame.draw.circle(S, CELLC["rival"], (BX + env.bx * CELL + CELL // 2, BY + env.by * CELL + CELL // 2), 14)
        pygame.draw.circle(S, CELLC["agent"], (BX + env.x * CELL + CELL // 2, BY + env.y * CELL + CELL // 2), 16)
        if self.banner:
            col = GOOD if self.banner.startswith("REACHED") else BAD
            img = self.F["h"].render(self.banner, True, (255, 255, 255))
            rc = pygame.Rect(BX + SIZE * CELL // 2 - img.get_width() // 2 - 16, BY + SIZE * CELL // 2 - 20, img.get_width() + 32, 40)
            pygame.draw.rect(S, col, rc, border_radius=10)
            S.blit(img, (rc.x + 16, rc.y + 9))
        yl = BY + SIZE * CELL + 12
        for i, (col, txt) in enumerate([(CELLC["agent"], "AI"), (CELLC["rival"], "rival"), (CYAN, "imagined"),
                                        (CELLC["key"], "key"), (CELLC["goal"], "goal"), ((255, 255, 255), "predicted")]):
            x = BX + i * 80
            if txt == "predicted":
                pygame.draw.rect(S, col, (x, yl + 2, 12, 12), 2, border_radius=3)
                self.text("predicted cell", x + 16, yl, "s", MUTED)
            else:
                pygame.draw.circle(S, col, (x + 6, yl + 8), 6, 0 if txt != "imagined" else 2)
                self.text(txt, x + 16, yl, "s", MUTED)

    def draw_live(self):
        S = self.screen
        y0 = BY + SIZE * CELL + 40
        card = pygame.Rect(BX - 6, y0, SIZE * CELL + 12, H - y0 - 12)
        pygame.draw.rect(S, PANEL, card, border_radius=8)
        r, lv = self.run, self.live
        x, y = card.x + 12, card.y + 8
        if r is None and not lv:
            self.text("Starting baseline…", x, y, "b", MUTED)
            return
        name = r["name"] if r else lv.get("name", "")
        self.text(name, x, y, "b", ACCENT if (r and r["baseline"]) else TEXT)
        if self.paused:
            self.text("PAUSED", card.right - 12, y, "b", WARN, right=True)
        y += 24
        if r:
            self.text(f"Episode {min(r['ep'] + 1, r['n'])}/{r['n']}  ·  step {lv.get('step', 0)}  ·  return {lv.get('ret', 0):+.1f}"
                      f"  ·  {COND_LABEL[r['cond']]}", x, y, "m")
        else:
            self.text("Idle – choose options and press RUN", x, y, "m", MUTED)
        y += 24
        # live predicted-vs-actual (learned model only)
        if lv.get("cfg", {}).get("method") == "wm" and lv.get("pred_xy") is not None and r:
            env = r["env"]
            e = abs(lv["pred_xy"][0] - env.x) + abs(lv["pred_xy"][1] - env.y)
            self.text(f"predicted next cell ({lv['pred_xy'][0]:.1f}, {lv['pred_xy'][1]:.1f})  actual ({env.x}, {env.y})  error {e:.2f} cells",
                      x, y, "s", GOOD if e < 0.6 else BAD)
            y += 18
            pr, tr = lv.get("pred_r"), lv.get("true_r")
            self.text(f"predicted reward {pr:+.2f}  actual reward {tr:+.2f}  |error| {abs(pr - tr):.2f}", x, y, "s",
                      GOOD if abs(pr - tr) < 0.5 else BAD)
        elif lv.get("cfg", {}).get("method") in ("astar", "q", "true"):
            self.text("no learned world model: nothing to predict (see the Score math tab)", x, y, "s", MUTED)
        y = card.bottom - 46
        n = (r["n"] if r else (self.runs[self.sel_run]["n"] if self.sel_run is not None else 10))
        dots = r["dots"] if r else (self.runs[self.sel_run]["dots"] if self.sel_run is not None else [])
        self.text("episodes:", x, y + 2, "s", MUTED)
        for i in range(n):
            col = PANEL2 if i >= len(dots) else (GOOD if dots[i] else BAD)
            pygame.draw.circle(S, col, (x + 70 + i * 15, y + 10), 6)
        if r:
            w = card.width - 24
            pygame.draw.rect(S, PANEL2, (x, card.bottom - 18, w, 6), border_radius=3)
            pygame.draw.rect(S, ACCENT, (x, card.bottom - 18, int(w * r["ep"] / max(r["n"], 1)), 6), border_radius=3)

    def draw_config(self):
        S = self.screen
        for text, x, y in self.labels:
            self.text(text, x, y, "s", MUTED)
        for b in self.btns:
            en = self.enabled(b)
            if b.group == "action":
                col = {"run": GOOD, "pause": WARN, "next": PANEL2, "clear": PANEL2}[b.value]
                if b.value == "pause" and self.paused:
                    b.label = "RESUME"
                elif b.value == "pause":
                    b.label = "PAUSE"
                pygame.draw.rect(S, col, b.rect, border_radius=7)
                self.text(b.label, b.rect.centerx, b.rect.y + 7, "b", (255, 255, 255), center=True)
                continue
            if b.group == "preset":
                on = all(self.sel.get(k, False) == v for k, v in PRESETS[b.value][1].items())
                pygame.draw.rect(S, CYAN if on else PANEL2, b.rect, border_radius=6)
                self.text(b.label, b.rect.centerx, b.rect.y + 4, "m", (20, 24, 32) if on else TEXT, center=True)
                continue
            on = bool(self.sel.get(b.group)) if b.value == "toggle" else self.sel[b.group] == b.value
            fill = ACCENT if (on and en) else PANEL2 if en else PANEL
            pygame.draw.rect(S, fill, b.rect, border_radius=6)
            if on and not en:
                pygame.draw.rect(S, LINE, b.rect, 1, border_radius=6)
            self.text(b.label, b.rect.centerx, b.rect.y + 4, "m", (255, 255, 255) if (on and en) else TEXT if en else (95, 102, 118), center=True)
        for i, rc in enumerate(self.tab_rects):
            pygame.draw.rect(S, PANEL if i == self.tab else BG, rc, border_top_left_radius=8, border_top_right_radius=8)
            pygame.draw.rect(S, LINE, rc, 1, border_top_left_radius=8, border_top_right_radius=8)
            self.text(self.tab_names[i], rc.centerx, rc.y + 6, "b", TEXT if i == self.tab else MUTED, center=True)
        pygame.draw.rect(S, PANEL, self.content, border_radius=8)
        if self.queue:
            self.text(f"queued: {len(self.queue)}", W - 24, self.tab_ty + 8, "s", MUTED, right=True)

    def draw_tabs(self):
        [self.tab_results, self.tab_score, self.tab_loss, self.tab_acc][self.tab]()

    # ---- tab 1: results
    def tab_results(self):
        S, c = self.screen, self.content
        x0, y0 = c.x + 10, c.y + 8
        cols = [("#", 0), ("Run", 24), ("N", 262), ("Success", 296), ("Rival", 424), ("Reward", 478), ("Steps", 540), ("ms", 590), ("Δ success", 640)]
        for t, dx in cols:
            self.text(t, x0 + dx, y0, "s", MUTED)
        pygame.draw.line(S, LINE, (c.x + 8, y0 + 22), (c.right - 8, y0 + 22))
        rows = list(self.runs)
        if self.run:
            m = self.metrics(self.run)
            rows.append({"name": self.run["name"] + f"  ({self.run['ep']}/{self.run['n']})", "baseline": self.run["baseline"], "cond": self.run["cond"],
                         "n": self.run["n"], "live": True, **m})
        best = max((i for i, x in enumerate(self.runs) if not x["baseline"]), key=lambda i: self.runs[i]["success"], default=None)
        start = max(0, min(self.scroll, max(0, len(rows) - self.rows_visible)))
        for j, x in enumerate(rows[start:start + self.rows_visible]):
            i = start + j
            y = y0 + 30 + j * 28
            if self.sel_run == i and not x.get("live"):
                pygame.draw.rect(S, PANEL2, (c.x + 6, y - 3, c.width - 12, 26), border_radius=5)
            ref = self.ref(x)
            self.text(str(i + 1), x0, y, "s", MUTED)
            nm = x["name"]
            while self.F["s"].size(nm)[0] > 232 and len(nm) > 8:
                nm = nm[:-2]
            self.text(nm + ("…" if nm != x["name"] else ""), x0 + 24, y, "s", ACCENT if x["baseline"] else TEXT)
            self.text(x["n"], x0 + 262, y, "s", MUTED)
            pygame.draw.rect(S, PANEL2, (x0 + 296, y + 3, 80, 12), border_radius=4)
            pygame.draw.rect(S, ACCENT if x["baseline"] else GOOD, (x0 + 296, y + 3, int(80 * x["success"]), 12), border_radius=4)
            self.text(f"{x['success']:.2f}", x0 + 382, y, "s")
            self.text(f"{x['rival']:.2f}", x0 + 424, y, "s")
            self.text(f"{x['reward']:+.1f}", x0 + 478, y, "s")
            self.text(f"{x['steps']:.0f}", x0 + 540, y, "s")
            self.text(f"{x['ms']:.0f}", x0 + 590, y, "s")
            if x["baseline"]:
                self.text("baseline", x0 + 640, y, "s", ACCENT)
            elif ref is None:
                self.text("n/a", x0 + 640, y, "s", MUTED)
            else:
                d = (x["success"] - ref["success"]) * 100
                col = GOOD if d > 0.5 else BAD if d < -0.5 else MUTED
                arrow = "▲" if d > 0.5 else "▼" if d < -0.5 else "="
                self.text(f"{arrow} {d:+.0f} pp", x0 + 640, y, "b", col)
            if i == best and not x.get("live") and (ref and x["success"] > ref["success"]):
                pygame.draw.rect(S, GOOD, (c.x + 6, y - 3, c.width - 12, 26), 1, border_radius=5)
        if not rows:
            self.text("No runs yet – the baseline starts automatically.", x0, y0 + 40, "m", MUTED)
        # delta calculation for the selected run
        yb = c.bottom - 108
        pygame.draw.line(S, LINE, (c.x + 8, yb - 8), (c.right - 8, yb - 8))
        sr = self.runs[self.sel_run] if self.sel_run is not None and self.sel_run < len(self.runs) else None
        if sr is None:
            self.text("Click a run to see how its numbers are calculated.", x0, yb, "s", MUTED)
            return
        ref = self.ref(sr)
        f = "math_s"
        self.text(f"Selected: {sr['name']}  ·  {COND_LABEL[sr['cond']]}", x0, yb, "b")
        self.text(f"Success rate  =  successes / episodes  =  {sr['k']} / {sr['episodes']}  =  {sr['success']:.2f}", x0, yb + 24, f)
        if ref and not sr["baseline"]:
            d = sr["success"] - ref["success"]
            self.text(f"Δ success  =  {sr['success']:.2f}  −  {ref['success']:.2f} (baseline)  =  {d:+.2f}   ({d * 100:+.0f} percentage points)", x0, yb + 46, f,
                      GOOD if d > 0.005 else BAD if d < -0.005 else MUTED)
            self.text(f"Rival wins {ref['rival']:.2f} → {sr['rival']:.2f}   ·   avg reward {ref['reward']:+.2f} → {sr['reward']:+.2f}"
                      f"   ·   planning time {ref['ms']:.0f} → {sr['ms']:.0f} ms/step", x0, yb + 70, "s", MUTED)
        elif sr["baseline"]:
            self.text("This is the baseline: every Δ is measured against it (same layouts, same episode seeds).", x0, yb + 46, "s", MUTED)
        if sr["pos_err"] is not None:
            self.text(f"Live 1-step position error {sr['pos_err']:.2f} cells  ·  reward error {sr['rew_err']:.2f}", x0, yb + 88, "s", MUTED)
        elif sr["n"] < 20:
            self.text("Tip: few episodes are noisy (about ±15 percentage points). Use 20–30 episodes for a fair comparison.", x0, yb + 88, "s", WARN)

    # ---- tab 2: score math
    def tab_score(self):
        c = self.content
        x0, y = c.x + 14, c.y + 10
        lv = self.live
        cfg = lv.get("cfg") or self.sel
        m = cfg["method"]
        self.text("How the agent decides, with the numbers from the latest step", x0, y, "h")
        y += 32
        if m in ("wm", "true"):
            lam, gam = 0.2, 0.95
            goal = cfg["goal"]
            ens = cfg.get("variant") == "ens" and m == "wm"
            self.text("score(a₁ … a_H)  =  Σ  γ^(t−1) · r̂_t   −   λ · d(ŝ_H)" + ("   −   λᵤ · Σ γ^(t−1) uₜ" if ens else "") + "      (t = 1 … H)", x0, y, "math")
            y += 30
            self.text(f"γ = {gam} (discount)     λ = {lam if goal else 0} ({'distance weight' if goal else 'reward-only: distance term off'})     "
                      f"H = {cfg['horizon']} step{'s' if cfg['horizon'] > 1 else ''}", x0, y, "m", MUTED)
            y += 28
            cands = lv.get("cands") or []
            heads = [("rank", 0), ("action sequence", 50), ("Σ γ^(t−1) r̂_t", 250), ("d(ŝ_H)", 380), ("score", 490)]
            for t, dx in heads:
                self.text(t, x0 + dx, y, "s", MUTED)
            y += 22
            if not cands:
                self.text("Run an episode to see the candidates.", x0, y, "m", MUTED)
                y += 26
            for i, cd in enumerate(cands):
                col = GOOD if cd["chosen"] else TEXT
                if cd["chosen"]:
                    pygame.draw.circle(self.screen, GOOD, (x0 - 8, y + 10), 4)
                self.text(str(i + 1), x0, y, "m", col)
                self.text(" ".join(ARROWS[a] for a in cd["seq"]), x0 + 50, y, "m", col)
                self.text(f"{cd['ret']:+.2f}", x0 + 250, y, "m", col)
                self.text(f"{cd['dist']:.2f}", x0 + 380, y, "m", col)
                self.text(f"{cd['score']:+.2f}", x0 + 490, y, "m", col)
                y += 26
            ch = next((cd for cd in cands if cd["chosen"]), None)
            if ch:
                y += 6
                lm = lam if goal else 0
                self.text("Chosen:", x0, y, "b", GOOD)
                if ens and ch.get("unc"):
                    self.text(f"score  =  {ch['ret']:+.2f}  −  {lm} × {ch['dist']:.2f}  −  λᵤ × {ch['unc']:.2f}  =  {ch['score']:+.2f}   (final value after the filters below)",
                              x0 + 70, y - 1, "math_s")
                else:
                    self.text(f"score  =  {ch['ret']:+.2f}  −  {lm} × {ch['dist']:.2f}  =  {ch['ret'] - lm * ch['dist']:+.2f}", x0 + 70, y - 1, "math_s")
                y += 32
            notes = ["d = " + ("shortest-path length on the KNOWN map (key → goal) at the imagined final state (cells)." if cfg.get("bfs") and m == "wm" else
                               "remaining Manhattan distance through key → door → goal (cells), measured at the imagined final state."),
                     "Only the FIRST action of the best sequence is executed, then the agent plans again.",
                     ("Known model: futures come from the real simulator, so r and s are exact." if m == "true" else
                      "Learned model: r̂ and ŝ are the transformer's predictions, so errors can compound with H.")]
            if m == "wm" and cfg.get("bump"):
                notes.append("Bump memory: a move that did not change the agent's cell is not repeated from that cell for 6 steps.")
            if m == "wm" and cfg.get("mask"):
                notes.append("Rule filter: the first action may not walk into a wall, locked door, closed gate or the rival (read from the neighbour cells in the observation). Not learned.")
            if ens:
                notes.append("Ensemble: u = disagreement of 3 world models about the imagined position and reward; futures they disagree about are penalised.")
            for t in notes:
                y = self.para(t, x0, y, c.width - 40)
        elif m == "q":
            self.text("Q(s,a) ← Q(s,a) + α [ r + γ · maxₐ' Q(s',a') − Q(s,a) ]        action = argmaxₐ Q(s,a)", x0, y, "math")
            y += 30
            self.text("α = 0.1 (learning rate)     γ = 0.99 (discount)     trained 8,000 episodes per layout (no world model, no planning)", x0, y, "m", MUTED)
            y += 32
            q = lv.get("qvals")
            if q is None:
                self.text("Run an episode to see the Q-values of the current state.", x0, y, "m", MUTED)
            else:
                self.text("Q-values of the state the agent was in:", x0, y, "b")
                y += 28
                top = int(np.argmax(q))
                for a in range(4):
                    col = GOOD if a == top and q.max() != q.min() else TEXT
                    self.text(f"Q(s, {ACTION_NAMES[a]:<5}) = {q[a]:+.3f}" + ("   ◀ greedy choice" if a == top and q.max() != q.min() else ""), x0 + 20, y, "math_s", col)
                    y += 26
                if float(np.abs(q).max()) == 0.0:
                    self.text("All Q-values are 0: this layout was never trained, so the choice is random (this is why it fails on unseen layouts).",
                              x0, y + 6, "s", WARN)
        else:
            self.text("f(n)  =  g(n)  +  h(n)", x0, y, "math")
            y += 30
            self.text("g = steps taken so far     h = Manhattan distance still to go (key → door → goal)     uses the TRUE rules, ignores the rival", x0, y, "m", MUTED)
            y += 32
            plan = lv.get("plan")
            if plan:
                self.text(f"Plan from the current state: {len(plan)} moves   next: " + " ".join(ARROWS[a] for a in plan[:8]) + (" …" if len(plan) > 8 else ""), x0, y, "m")
            else:
                self.text("Run an episode to see the plan.", x0, y, "m", MUTED)

    # ---- tab 3: loss math
    def tab_loss(self):
        c = self.content
        x0, y = c.x + 14, c.y + 10
        vsel = self.sel["variant"]
        tag, short = VARIANTS[vsel][:2]
        v = vsel if vsel in CORE else "harmony2"  # the improved models use the M1 loss; only data / input encoding differ
        wts = self.tables["weights"].get(v)
        val = self.tables["val"].get(v, 0.3)
        self.text(f"Loss used to train {tag} – {short}", x0, y, "h")
        if self.sel["method"] != "wm":
            self.text("(select 'Learned world model' to use it)", c.right - 14, y + 3, "s", MUTED, right=True)
        y += 34
        if vsel not in CORE:
            desc = EXTRAS[vsel][5] if vsel in EXTRAS else "K=3 models trained on different resamplings of the data; the planner penalises their disagreement"
            y = self.para("Same M1 loss as below. What changed: " + desc + ".", x0, y, c.width - 40, "m", WARN, bullet=False, gap=8)
        L_obs, L_rew = round(val, 2), 0.02
        if v == "fixed":
            self.text("L  =  L_obs  +  20 · L_reward  +  L_done", x0, y, "math")
            y += 34
            self.text("Hand-set weights, no learning of the balance.", x0, y, "m", MUTED)
            y += 30
            self.text("Worked example (illustrative L values):", x0, y, "b")
            y += 28
            self.text(f"L  =  {L_obs:.2f}  +  20 × {L_rew:.2f}  +  0.00  =  {L_obs + 20 * L_rew:.2f}", x0 + 14, y, "math_s")
        elif v == "multistep":
            self.text("L  =  (1/K) Σₖ ℓₖ        ℓₖ = fixed loss at rollout step k,  K = 3", x0, y, "math")
            y += 34
            self.text("The model is unrolled K steps on its OWN predictions, so it is trained on the errors it will make while planning.", x0, y, "m", MUTED)
            y += 30
            self.text("Worked example (illustrative ℓ values):", x0, y, "b")
            y += 28
            ls = [0.30, 0.40, 0.50]
            self.text(f"L  =  ({ls[0]:.2f} + {ls[1]:.2f} + {ls[2]:.2f}) / 3  =  {sum(ls) / 3:.2f}", x0 + 14, y, "math_s")
        else:
            tasks = ["observation", "reward+done"] if v == "harmony2" else ["own observation", "reward+done", "rival"]
            self.text("L  =  Σᵢ [ Lᵢ / σᵢ  +  log(1 + σᵢ) ]        σᵢ > 0 learnable, weight wᵢ = 1/σᵢ", x0, y, "math")
            y += 34
            self.text(f"Tasks: {', '.join(tasks)}" + ("   (the rival is OUR extra task)" if v == "harmony3" else "   (HarmonyDream-style, 2 tasks)"), x0, y, "m", MUTED)
            y += 30
            if wts:
                self.text("Learned weights (mean of 3 seeds):  " + "   ".join(f"{t} = {w:.2f}" for t, w in zip(tasks, wts)), x0, y, "m")
                y += 30
                ill = [L_obs, L_rew] if v == "harmony2" else [L_obs * 0.8, L_rew, L_obs * 1.3]
                self.text("Worked example (illustrative L values, real weights):", x0, y, "b")
                y += 28
                tot = 0.0
                for t, w, Li in zip(tasks, wts, ill):
                    sg = 1.0 / w
                    term = Li / sg + float(np.log1p(sg))
                    tot += term
                    self.text(f"{t:<16} σ = 1/{w:.2f} = {sg:.3f}    {Li:.2f} / {sg:.3f} + log(1 + {sg:.3f})  =  {term:.3f}", x0 + 14, y, "math_s")
                    y += 24
                self.text(f"L  =  {tot:.3f}", x0 + 14, y, "math_s", GOOD)
                y += 28
        y += 8
        pygame.draw.line(self.screen, LINE, (c.x + 8, y), (c.right - 8, y))
        y += 10
        self.text("Why the weights matter", x0, y, "b")
        y += 24
        for t in ["Observation loss sums many numbers, the reward is one: a fixed sum lets the big task dominate (HarmonyDream paper: about 100x gap).",
                  "Small loss gives a large weight 1/sigma: with L = 0.02 the rectified optimum is sigma* = 0.152, weight 6.6; with L = 1.0 it is 0.62.",
                  "In our small model the reward+done weight became about 7-9 and the rival about 2.5-3, but planning did not improve (see Results)."]:
            y = self.para(t, x0, y, c.width - 40)

    # ---- tab 4: accuracy
    def tab_acc(self):
        c, S = self.content, self.screen
        x0, y = c.x + 14, c.y + 10
        self.text("How accurate is each world model? And does accuracy mean better play?", x0, y, "h")
        y += 32
        self.text("err_k  =  mean ( | x̂ − x | + | ŷ − y | ) × 9   cells,   k-step: the model is fed its own predictions", x0, y, "math_s")
        y += 30
        heads = [("model", 0), ("own err k=1/3/5", 196), ("rival err k=1/3/5", 330), ("rew MAE", 470), ("plan success 1 / 3-step", 540)]
        for t, dx in heads:
            self.text(t, x0 + dx, y, "s", MUTED)
        y += 22
        sel = self.sel["variant"]
        for key, (tag, short, _, _) in ((k, VARIANTS[k]) for k in CORE):
            a = self.tables["acc"].get(key)
            s = self.tables["succ"].get(key)
            if key == sel:
                pygame.draw.rect(S, PANEL2, (c.x + 6, y - 4, c.width - 12, 28), border_radius=6)
            self.text(f"{tag} {short}", x0, y, "m", ACCENT if key == "harmony2" else TEXT)
            if a:
                self.text(" / ".join(f"{a[k][0]:.2f}" for k in (1, 3, 5)), x0 + 196, y, "m")
                self.text(" / ".join(f"{a[k][1]:.2f}" for k in (1, 3, 5)), x0 + 330, y, "m")
                self.text(f"{a['rew']:.2f}", x0 + 470, y, "m")
            if s:
                self.text(f"{s[(1, 'train_layouts')]:.2f} / {s[(3, 'train_layouts')]:.2f}", x0 + 540, y, "m")
            y += 32
        y += 6
        pygame.draw.line(S, LINE, (c.x + 8, y), (c.right - 8, y))
        y += 12
        self.text("Read it like this", x0, y, "b")
        y += 24
        for t in ["Errors grow with k: every imagined step feeds the model its own mistake (compounding error).",
                  "M3 has the lowest own-position error at k=5 but plans WORSE; M2 has the lowest rival error but does not plan better.",
                  "So a more accurate model did not reliably play better: our answer to the course's research question.",
                  "Table = offline benchmark (3 seeds, train layouts, errors in cells). The live position error is measured while you play."]:
            y = self.para(t, x0, y, c.width - 40)
        runs = [x for x in self.runs if x["pos_err"] is not None]
        if runs:
            y += 6
            parts = [f"{VARIANTS[x['cfg']['variant']][0]} {x['cfg']['horizon']}-step: {x['pos_err']:.2f}" for x in runs[-4:]]
            self.text("Measured in this session (1-step position error, cells):   " + "   ".join(parts), x0, y, "s", GOOD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--no-autorun", action="store_true", help="do not run the baseline on start-up")
    args = ap.parse_args()
    app = App(args.results, autorun=not args.no_autorun)
    last = time.perf_counter()
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or app.handle(ev) is False:
                running = False
        now = time.perf_counter()
        app.update(now - last)
        last = now
        app.draw()
        app.clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    main()

