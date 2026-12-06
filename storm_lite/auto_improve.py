"""Autonomous improvement search (designed to run unattended overnight).

Goal: find, honestly, the best learned-model planner we can build, and measure it against the baseline.

PROTOCOL (fixed before any run; do not change after seeing results)
  * Everything is tuned/selected on VALIDATION episodes only:
      val-train  : training layouts 0-4 with episode seeds 777+ (different from the test seeds)
      val-unseen : held-out layouts 50-54 (never used for training or for the test)
    objective = mean of the two success rates; ties broken by fewer wasted steps.
  * The final TEST uses the standard conditions (train layouts 0-4, unseen 100-104, high slip, fast gates, fast rival), episode
    seeds 12345+ (exactly the episodes of Stage 1, so results are paired), 3 seeds. It is run once, for the selected configs.
  * EVERY configuration tried is logged in validation.csv, and the number tried is stated in summary.md (selection bias is disclosed).
  * Components that are NOT pure learning are flagged: bfs = known-map shortest-path distance, mask = rule filter that forbids a first
    action the observation shows to be blocked (wall / locked door / closed gate / rival).

STAGES
  S1  planner options on the baseline model (M1): bump memory, wall-aware distance, rule filter, combinations; H = 1, 3
  S2  model candidates: one-hot neighbour encoding (OH), oversampling of blocked/rare transitions, 50 training layouts
  S3  ensemble (K = 3) with an uncertainty penalty lambda_u on the best model type
  FINAL  test of the best overall / best without rule filter / best purely learned configuration

    python -m storm_lite.auto_improve --preset quick     # smoke test (minutes)
    python -m storm_lite.auto_improve --preset full      # about 4 hours; waits for Stage 1 to finish first
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import time
import traceback

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import collect_episodes
from .env import SIZE, GridKeyEnv, _dist_map
from .planner import WMPlanner, _seqs, remaining_distance
from .run_experiments import CONDITIONS, TRAIN_LAYOUTS
from .run_generalization_ablation import DEFAULT_ENV, boot_ci, load as load_baseline, run_ep
from .worldmodel import (DELTA_SCALE, REWARD_SCALE, SEQ_LEN, TransformerWM, _task_losses, episodes_to_windows,
                         prediction_errors)

OUT = os.path.join("results", "auto_improve")
VAL_UNSEEN = [50, 51, 52, 53, 54]
DIV_LAYOUTS = list(range(50))  # 0-49: includes the 5 training layouts; excludes validation (50-54) and test (100-104)
PRESETS = {
    "quick": dict(seeds=[0], epochs=2, n_small=2000, n_div=4000, val_eps=1, test_eps={"train_layouts": 1, "unseen_layouts": 1, "high_slip": 1, "fast_gates": 1, "fast_rival": 1},
                  top_planners=1, horizons=(1,), budget_h=1.0, wait=False),
    "full": dict(seeds=[0, 1, 2], epochs=60, n_small=20000, n_div=40000, val_eps=10, test_eps={"train_layouts": 20, "unseen_layouts": 20, "high_slip": 10, "fast_gates": 10, "fast_rival": 10},
                 top_planners=3, horizons=(1, 3), budget_h=7.0, wait=True),
}
BUMP_EXPIRY, DIST_CAP = 6, 50.0
T0 = time.time()


def log(*a):
    s = f"[{(time.time() - T0) / 60:6.1f} min] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8") as f:
        f.write(s + "\n")


def keep_awake():
    """Ask Windows not to idle-sleep while this process runs (released automatically when it exits)."""
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


# ----------------------------------------------------------------------------------------- models
class TransformerWMOH(TransformerWM):
    """Same transformer, but the four neighbour cell codes are also given as one-hot vectors, plus a one-hot of the cell the candidate
    action walks into. This is only a different input encoding of information already in the observation."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.embed = nn.Linear(self.obs_dim + 32 + 8 + self.n_act, self.embed.out_features)

    def forward(self, obs, act):
        codes = torch.clamp(torch.round(obs[..., 9:13] * 7), 0, 7).long()
        oh = F.one_hot(codes, 8).float().flatten(-2)
        a = act.clamp(min=0)
        dir_code = codes.gather(-1, a.unsqueeze(-1)).squeeze(-1)
        valid = (act >= 0).unsqueeze(-1).float()
        dir_oh = F.one_hot(dir_code, 8).float() * valid
        a_oh = F.one_hot(a, self.n_act).float() * valid
        h = self.encoder(self.embed(torch.cat([obs, oh, dir_oh, a_oh], -1)) + self.pos)
        last = h[:, -1]
        return self.head_obs(last), self.head_rew(last).squeeze(-1), self.head_done(last).squeeze(-1)


CLS = {"plain": TransformerWM, "oh": TransformerWMOH}


def train_model(cls, episodes, seed, epochs, w_event=1.0, bootstrap=False, batch=256, lr=1e-3):
    """M1 (HarmonyDream-style, 2 learned task weights) training. w_event > 1 oversamples blocked-move / rare-event transitions."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if bootstrap:
        rng = np.random.default_rng(seed + 999)
        episodes = [episodes[i] for i in rng.integers(0, len(episodes), len(episodes))]
    data = episodes_to_windows(episodes)
    n = len(data["rew"])
    last = data["obs"][:, -1]
    blocked = (data["next"][:, :2] - last[:, :2]).abs().sum(-1) < 1e-6
    event = ((data["rew"] + 0.1).abs() > 1e-6) | (data["done"] > 0.5)
    w = torch.ones(n)
    w[blocked | event] = w_event
    model = cls()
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
    return model


def collision_stats(model, windows):
    """% of wall-facing transitions where the model wrongly predicts a move, and % of free transitions where it predicts a move."""
    obs, act, nxt = windows["obs"], windows["act"], windows["next"]
    last = obs[:, -1]
    code = torch.round(last[:, 9:13].gather(1, act[:, -1].unsqueeze(1)).squeeze(1) * 7).long()
    moved = ((nxt[:, :2] - last[:, :2]).abs().sum(-1) * (SIZE - 1)) > 0.5
    with torch.no_grad():
        p, _, _ = model.predict(obs, act)
    pm = ((p[:, :2] - last[:, :2]).abs().sum(-1) * (SIZE - 1)) > 0.5
    wall, free = code == 1, code == 0
    return {"wall_false_move_pct": 100 * float((pm[wall] & ~moved[wall]).float().mean()),
            "free_move_acc_pct": 100 * float((pm[free] == moved[free]).float().mean())}


# ----------------------------------------------------------------------------------------- planner
class AutoPlanner:
    """Learned-model imagination planner with optional: ensemble uncertainty penalty, bump memory, wall-aware distance, rule filter.
    With every option off and one model it reproduces storm_lite.planner.WMPlanner exactly (checked at start-up)."""

    def __init__(self, models, horizon, lam=0.2, gamma=0.95, bump=False, bfs=False, mask=False, lu=0.0, seed=0):
        self.models = list(models) if isinstance(models, (list, tuple)) else [models]
        self.horizon, self.lam, self.gamma = horizon, lam, gamma
        self.bump, self.bfs, self.mask, self.lu = bump, bfs, mask, lu
        self.seqs = _seqs(horizon)
        self._tabs = {}
        self.h_obs, self.h_act, self._blocked, self._prev = [], [], {}, None

    def reset(self, env, obs):
        self.h_obs, self.h_act, self._blocked, self._prev = [], [], {}, None

    @staticmethod
    def _pos(obs):
        return int(round(float(obs[0]) * (SIZE - 1))), int(round(float(obs[1]) * (SIZE - 1)))

    def _tables(self, env):
        key = env.layout_seed
        if key not in self._tabs:
            L = env.layout
            cap = lambda a: torch.tensor(np.minimum(a, DIST_CAP), dtype=torch.float32)
            d_key, d_goal = _dist_map(key, L.key, False), _dist_map(key, L.goal, True)
            self._tabs[key] = (cap(d_key), cap(d_goal), float(min(d_goal[L.key[1], L.key[0]], DIST_CAP)))
        return self._tabs[key]

    def _wall_aware(self, env, fin):
        d_key, d_goal, leg = self._tables(env)
        x = torch.clamp(torch.round(fin[:, 0] * (SIZE - 1)), 0, SIZE - 1).long()
        y = torch.clamp(torch.round(fin[:, 1] * (SIZE - 1)), 0, SIZE - 1).long()
        have = (fin[:, 2] > 0.5) | (fin[:, 3] > 0.5)
        return torch.where(have, d_goal[y, x], torch.clamp(d_key[y, x] + leg, max=DIST_CAP * 2))

    @staticmethod
    def _invalid_first_actions(obs):
        """Actions the CURRENT observation shows to be blocked (only uses the observation)."""
        s, c = float(obs[4]), float(obs[5])
        gate_closed = s > 1e-4 or (abs(s) <= 1e-4 and c > 0)
        has = float(obs[2]) > 0.5 or float(obs[3]) > 0.5
        bad = []
        for a in range(4):
            code = int(round(float(obs[9 + a]) * 7))
            if code in (1, 7) or (code == 2 and not has) or (code == 4 and gate_closed):
                bad.append(a)
        return bad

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
        ret, alive, unc, disc = torch.zeros(S), torch.ones(S), torch.zeros(S), 1.0
        fin = None
        first_nxt = first_rew = None
        path = []
        for k in range(H):
            A[:, -1] = self.seqs[:, k]
            if len(self.models) == 1:
                nxt, rew, pdone = self.models[0].predict(O, A)
                u = None
            else:
                outs = [m.predict(O, A) for m in self.models]
                nx, rw, pdn = (torch.stack([o[i] for o in outs]) for i in range(3))
                nxt, rew, pdone = nx.mean(0), rw.mean(0), pdn.mean(0)
                var = ((nx[..., 0] * (SIZE - 1)).var(0, unbiased=False) + (nx[..., 1] * (SIZE - 1)).var(0, unbiased=False) + rw.var(0, unbiased=False)) / 3
                u = torch.sqrt(var)
            if k == 0:
                first_nxt, first_rew = nxt, rew
            ret += disc * alive * rew
            if u is not None and self.lu:
                unc += disc * alive * u
            alive = alive * (pdone < 0.5).float()
            disc *= self.gamma
            fin = nxt
            path.append(nxt)
            O = torch.cat([O[:, 1:], nxt.unsqueeze(1)], 1)
            A = torch.cat([A[:, 1:], torch.full((S, 1), -1, dtype=torch.long)], 1)
        if self.bfs:
            rem = self._wall_aware(env, fin)
        else:
            rem = remaining_distance(fin[:, 0] * (SIZE - 1), fin[:, 1] * (SIZE - 1), fin[:, 2] > 0.5, fin[:, 3] > 0.5, env.landmarks())
        score = ret - self.lam * rem - self.lu * unc
        pos = self._pos(obs)
        if self.bump and self._prev is not None:
            ppos, pa, _ = self._prev
            if pos == ppos:
                self._blocked[(ppos, pa)] = env.t
        pen = torch.zeros(S, dtype=torch.bool)
        if self.bump:
            for a in range(4):
                tb = self._blocked.get((pos, a))
                if tb is not None and env.t - tb < BUMP_EXPIRY:
                    pen |= self.seqs[:, 0] == a
        if self.mask:
            for a in self._invalid_first_actions(obs):
                pen |= self.seqs[:, 0] == a
        if pen.any() and not pen.all():
            score = score - 1000.0 * pen.float()
        score = score + 1e-6 * torch.rand(S)
        best = int(torch.argmax(score))
        a = int(self.seqs[best, 0])
        self.h_act.append(a)
        self._prev = (pos, a, env.t)
        # details for the arena UI (no effect on behaviour)
        self.last_pred_obs = first_nxt[best].numpy().copy()
        self.last_pred_reward = float(first_rew[best])
        self.last_imagined = [(float(p[best, 0]) * (SIZE - 1), float(p[best, 1]) * (SIZE - 1)) for p in path]
        top = torch.topk(score, min(3, S)).indices.tolist()
        self.last_candidates = [{"seq": tuple(self.seqs[i].tolist()), "ret": float(ret[i]), "dist": float(rem[i]), "unc": float(unc[i]),
                                 "score": float(score[i]), "chosen": i == best} for i in top]
        return a


def equivalence_check(model):
    """AutoPlanner (options off) must choose the same actions as the original WMPlanner."""
    env = GridKeyEnv()
    obs, _ = env.reset(seed=5, options=dict(DEFAULT_ENV, layout_seed=1))
    ref, new = WMPlanner(model, 3, True), AutoPlanner(model, 3)
    ref.reset(env, obs)
    new.reset(env, obs)
    same = 0
    for _ in range(25):
        torch.manual_seed(len(ref.h_act))
        a1 = ref.act(env, obs)
        torch.manual_seed(len(new.h_act))
        a2 = new.act(env, obs)
        same += a1 == a2
        obs, _, term, trunc, _ = env.step(a1)
        new.h_act[-1] = a1
        if term or trunc:
            break
    log(f"equivalence check AutoPlanner vs WMPlanner: {same}/{len(ref.h_act)} identical actions")
    return same == len(ref.h_act)


# ----------------------------------------------------------------------------------------- evaluation
class Registry:
    """Models by (name, seed); name -> class key; ensembles by name 'ens:<base>' -> members."""

    def __init__(self, cfg):
        self.cfg, self.models, self.cls = cfg, {}, {}
        self.cache = {}

    def data(self, kind, s):
        key = (kind, s)
        if key not in self.cache:
            if kind == "small":
                self.cache[key] = collect_episodes(TRAIN_LAYOUTS, self.cfg["n_small"], seed=100 + s)  # same data as the baseline models
            else:
                self.cache[key] = collect_episodes(DIV_LAYOUTS, self.cfg["n_div"], seed=200 + s)
        return self.cache[key]

    def get(self, name, s):
        return self.models[(name, s)]

    def add(self, name, s, model, clsname):
        self.models[(name, s)] = model
        self.cls[name] = clsname
        os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
        torch.save(model.state_dict(), os.path.join(OUT, "models", f"{name}_seed{s}.pt"))
        with open(os.path.join(OUT, "models", f"{name}.cls"), "w") as f:
            f.write(clsname)

    def train(self, name, clsname, data_kind, w_event, seeds, epochs, bootstrap=False, seed_offset=0):
        for s in seeds:
            path = os.path.join(OUT, "models", f"{name}_seed{s}.pt")
            if os.path.exists(path):
                m = CLS[clsname]()
                m.load_state_dict(torch.load(path, map_location="cpu"))
                m.eval()
                self.models[(name, s)] = m
                self.cls[name] = clsname
                continue
            t = time.time()
            m = train_model(CLS[clsname], self.data(data_kind, s), s + seed_offset, epochs, w_event, bootstrap)
            self.add(name, s, m, clsname)
            log(f"trained {name} seed {s} in {time.time() - t:.0f}s")


def make_planner(reg, cfg, s, seed_for_agent):
    name, H = cfg["model"], cfg["H"]
    if name.startswith("ens:"):
        members = [reg.get(f"{name[4:]}_m{j}", s) if j else reg.get(name[4:], s) for j in range(3)]
        models = members
    else:
        models = reg.get(name, s)
    return AutoPlanner(models, H, bump=cfg["bump"], bfs=cfg["bfs"], mask=cfg["mask"], lu=cfg.get("lu", 0.0), seed=seed_for_agent)


def cfg_id(c):
    return f"{c['model']}/H{c['H']}/b{int(c['bump'])}f{int(c['bfs'])}m{int(c['mask'])}/lu{c.get('lu', 0.0)}"


class Val:
    def __init__(self, reg, cfg):
        self.reg, self.cfg, self.rows, self.done = reg, cfg, [], {}

    def run(self, c, stage):
        cid = cfg_id(c)
        if cid in self.done:
            return self.done[cid]
        t = time.time()
        rows = []
        for s in self.cfg["seeds"]:
            torch.manual_seed(s)
            agent = make_planner(self.reg, c, s, s)
            for cond, layouts in (("val_train", TRAIN_LAYOUTS), ("val_unseen", VAL_UNSEEN)):
                env = GridKeyEnv()
                i = 0
                for li, lay in enumerate(layouts):
                    for e in range(self.cfg["val_eps"]):
                        r = run_ep(env, agent, lay, 777 + 1000 * li + e, {})
                        rows.append({"stage": stage, "config": cid, **{k: c.get(k) for k in ("model", "H", "bump", "bfs", "mask", "lu")},
                                     "seed": s, "cond": cond, "ep": i, **r})
                        i += 1
        df = pd.DataFrame(rows)
        by = df.groupby("cond").success.mean()
        obj = float(by.mean())
        res = {"config": cid, "obj": obj, "train": float(by["val_train"]), "unseen": float(by["val_unseen"]),
               "stuck": float(df.stuck.mean()), "rival": float(df.rival.mean()), "ms": 1000 * df.plan_s.sum() / df.steps.sum(), **c}
        self.rows += rows
        self.done[cid] = res
        pd.DataFrame(self.rows).to_csv(os.path.join(OUT, "validation_episodes.csv"), index=False)
        pd.DataFrame(list(self.done.values())).sort_values("obj", ascending=False).to_csv(os.path.join(OUT, "validation.csv"), index=False)
        log(f"[{stage}] {cid:<52} val {obj:.3f} (train {res['train']:.2f}, unseen {res['unseen']:.2f}) wasted {100 * res['stuck']:.0f}% [{time.time() - t:.0f}s]")
        return res

    def ranked(self, filt=lambda r: True):
        return sorted([r for r in self.done.values() if filt(r)], key=lambda r: (-r["obj"], r["stuck"]))


def over_budget(cfg):
    return (time.time() - T0) / 3600 > cfg["budget_h"]


def wait_for_stage1(cfg):
    if not cfg["wait"]:
        return
    p = os.path.join("results", "ablation_m4", "summary.md")
    log("waiting for Stage 1 (results/ablation_m4/summary.md) so the two jobs do not compete for the CPU ...")
    while not os.path.exists(p) and (time.time() - T0) < 4 * 3600:
        time.sleep(60)
    log("Stage 1 finished" if os.path.exists(p) else "Stage 1 not finished after 4 h; starting anyway")


# ----------------------------------------------------------------------------------------- main search
def search(cfg):
    seeds = cfg["seeds"]
    reg = Registry(cfg)
    for s in seeds:
        reg.models[("base", s)] = load_baseline("harmony2", s)
        reg.cls["base"] = "plain"
        p = os.path.join("results", "ablation_m4", "models", f"wm_oversampled_seed{s}.pt")
        if os.path.exists(p):
            m = TransformerWM()
            m.load_state_dict(torch.load(p, map_location="cpu"))
            m.eval()
            reg.models[("over4", s)] = m
            reg.cls["over4"] = "plain"
    equivalence_check(reg.get("base", seeds[0]))
    val = Val(reg, cfg)
    H_list = cfg["horizons"]
    flags = [(False, False, False), (True, False, False), (False, True, False), (False, False, True), (True, True, False),
             (True, False, True), (False, True, True), (True, True, True)]
    if cfg["top_planners"] == 1:  # quick preset
        flags = flags[:3]

    def C(model, H, bump=False, bfs=False, mask=False, lu=0.0):
        return {"model": model, "H": H, "bump": bump, "bfs": bfs, "mask": mask, "lu": lu}

    # ---- S1: planner options on the baseline model
    log("== S1: planner options on the baseline model ==")
    for H in H_list:
        for b, f, m in flags:
            if over_budget(cfg):
                break
            val.run(C("base", H, b, f, m), "S1")
    top = val.ranked(lambda r: r["model"] == "base")[:cfg["top_planners"]]
    top_flags = [(r["bump"], r["bfs"], r["mask"]) for r in top]
    log("S1 best planner options:", [(r["config"], round(r["obj"], 3)) for r in top])

    # ---- S2: model candidates
    log("== S2: model candidates ==")
    cands = [("oh", "oh", "small", 1.0), ("oh_over4", "oh", "small", 4.0), ("div_over4", "plain", "div", 4.0), ("oh_over4_div", "oh", "div", 4.0)]
    if cfg["top_planners"] == 1:
        cands = cands[:2]
    names = ["over4"] if ("over4", seeds[0]) in reg.models else []
    for name, clsname, data_kind, w in cands:
        if over_budget(cfg):
            break
        try:
            reg.train(name, clsname, data_kind, w, seeds, cfg["epochs"])
            names.append(name)
            st = collision_stats(reg.get(name, seeds[0]), episodes_to_windows(collect_episodes(TRAIN_LAYOUTS, 6000, seed=778)))
            log(f"   {name}: collision stats (train layouts) {st}")
        except Exception:
            log("TRAINING FAILED for", name, traceback.format_exc())
    for name in names:
        for H in H_list:
            for b, f, m in top_flags:
                if over_budget(cfg):
                    break
                try:
                    val.run(C(name, H, b, f, m), "S2")
                except Exception:
                    log("EVAL FAILED", name, traceback.format_exc())
    single = val.ranked(lambda r: not r["model"].startswith("ens:"))
    best_model = single[0]["model"]
    log("S2 best:", single[0]["config"], round(single[0]["obj"], 3), "-> ensemble base model:", best_model)

    # ---- S3: ensemble with uncertainty penalty
    if not over_budget(cfg):
        log("== S3: ensemble (K=3) with uncertainty penalty ==")
        try:
            data_kind = {"over4": "small", "oh": "small", "oh_over4": "small", "div_over4": "div", "oh_over4_div": "div"}.get(best_model, "small")
            w = {"over4": 4.0, "oh": 1.0, "oh_over4": 4.0, "div_over4": 4.0, "oh_over4_div": 4.0}.get(best_model, 1.0)
            clsname = reg.cls[best_model]
            for j in (1, 2):
                reg.train(f"{best_model}_m{j}", clsname, data_kind, w, seeds, cfg["epochs"], bootstrap=True, seed_offset=10 * j)
            bb, bf, bm = (single[0]["bump"], single[0]["bfs"], single[0]["mask"])
            for H in H_list:
                for lu in (0.0, 0.5, 1.0, 2.0):
                    if over_budget(cfg):
                        break
                    val.run(C("ens:" + best_model, H, bb, bf, bm, lu), "S3")
        except Exception:
            log("S3 FAILED", traceback.format_exc())
    return reg, val


# ----------------------------------------------------------------------------------------- final test + summary
def final_test(cfg, reg, val):
    log("== FINAL TEST (selected on validation only) ==")
    ranked = val.ranked()
    picks = {}
    if ranked:
        picks["best overall"] = ranked[0]
        r = val.ranked(lambda r: not r["mask"])
        if r:
            picks["best without rule filter"] = r[0]
        r = val.ranked(lambda r: not r["mask"] and not r["bfs"])
        if r:
            picks["best purely learned (no rule filter, no known-map distance)"] = r[0]
    uniq = {}
    for label, r in picks.items():
        uniq.setdefault(r["config"], []).append(label)
    sel = {cid: {"labels": labels, "cfg": {k: val.done[cid][k] for k in ("model", "H", "bump", "bfs", "mask", "lu")}, "val_obj": val.done[cid]["obj"]}
           for cid, labels in uniq.items()}
    with open(os.path.join(OUT, "selection.json"), "w") as f:
        json.dump(sel, f, indent=1)
    rows = []
    for cid, info in sel.items():
        c = info["cfg"]
        t = time.time()
        for s in cfg["seeds"]:
            torch.manual_seed(s)
            agent = make_planner(reg, c, s, s)
            for cond, n_eps in cfg["test_eps"].items():
                layouts, opts = CONDITIONS[cond]
                env = GridKeyEnv()
                i = 0
                for li, lay in enumerate(layouts):
                    for e in range(n_eps):
                        r = run_ep(env, agent, lay, 12345 + 1000 * li + e, opts)
                        rows.append({"method": "SELECTED " + cid, "labels": "; ".join(info["labels"]), "H": c["H"], "seed": s, "cond": cond, "ep": i, **r})
                        i += 1
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "test_episodes.csv"), index=False)
        log(f"tested {cid} ({time.time() - t:.0f}s)")
    return sel


def summarize(cfg, sel, reg=None):
    conds = ["train_layouts", "unseen_layouts", "high_slip", "fast_gates", "fast_rival"]
    te = pd.read_csv(os.path.join(OUT, "test_episodes.csv"))
    s1p = os.path.join("results", "ablation_m4", "episodes.csv")
    s1 = pd.read_csv(s1p) if os.path.exists(s1p) else pd.DataFrame()
    va = pd.read_csv(os.path.join(OUT, "validation.csv"))
    L = ["# Autonomous improvement search (results/auto_improve)\n",
         "Protocol: all choices were made on validation episodes (layouts 0-4 with other episode seeds, and held-out layouts 50-54). "
         "The test below (standard conditions, episode seeds 12345+, the same episodes as Stage 1) was run once for the selected configurations. "
         f"**{len(va)} configurations were evaluated on validation** (all listed in validation.csv), so the selected configuration benefits from selection on validation; "
         "the test numbers are on different episodes. `bfs` = known-map shortest-path distance in the score; `mask` = rule filter that forbids a first action the "
         "observation shows to be blocked; `bump` = do not repeat a just-failed move; `lu` = ensemble uncertainty weight; model `oh` = one-hot neighbour input encoding; "
         "`over4` = blocked/rare transitions oversampled 4x; `div` = trained on 50 layouts; `ens:` = K=3 ensemble.\n",
         "## Top validation configurations\n", "| rank | config | validation objective | val-train | val-unseen | wasted steps | ms/step |", "|---|---|---|---|---|---|---|"]
    for i, r in va.head(12).iterrows():
        L.append(f"| {i + 1} | {r['config']} | {r['obj']:.3f} | {r['train']:.3f} | {r['unseen']:.3f} | {100 * r['stuck']:.0f}% | {r['ms']:.1f} |")
    L += ["\n## Selected configurations\n"] + [f"- **{'; '.join(v['labels'])}**: `{k}` (validation objective {v['val_obj']:.3f})" for k, v in sel.items()]
    ref_rows = []
    if not s1.empty:
        for H in sorted({v["cfg"]["H"] for v in sel.values()}):
            ref_rows += [("V0 baseline", H), ("V1 +bump memory", H), ("V2 +wall-aware dist", H), ("V12 +bump +wall-aware", H), ("V3 +oversampling", H),
                         ("V4 all three", H), ("M0 fixed (old baseline)", H)]
        ref_rows += [("Q-learning", 0), ("A*", 0), ("Known model (3-step)", 3)]
    L += ["\n## Test results: success / average reward\n",
          "| Method | H | " + " | ".join(c.replace("_", " ") for c in conds) + " | gap (unseen - train) | wasted steps (train) | rival wins (train) | ms/step |", "|---|---|" + "---|" * (len(conds) + 4)]

    def row(name, H, d):
        cells, vals = [], {}
        for c in conds:
            x = d[d.cond == c]
            vals[c] = x.success.mean()
            cells.append(f"{x.success.mean():.3f} / {x.reward.mean():+.2f}")
        tr = d[d.cond == "train_layouts"]
        return (f"| {name} | {H if H else '-'} | " + " | ".join(cells) + f" | {vals['unseen_layouts'] - vals['train_layouts']:+.3f} | "
                f"{100 * tr.stuck.mean():.0f}% | {tr.rival.mean():.2f} | {1000 * d.plan_s.sum() / d.steps.sum():.1f} |")

    for name, H in ref_rows:
        d = s1[(s1.method == name) & ((s1.H == H) if H else True)]
        if not d.empty:
            L.append(row(name, H, d))
    for cid, g in te.groupby("method"):
        L.append(row(f"**{cid}** ({g.labels.iloc[0]})", int(g.H.iloc[0]), g))
    L += ["\n## Paired change vs V0 baseline (success rate, 95% bootstrap CI; * = interval excludes 0)\n",
          "| Selected config | H | " + " | ".join(c.replace("_", " ") for c in conds) + " |", "|---|---|" + "---|" * len(conds)]
    for cid, g in te.groupby("method"):
        H = int(g.H.iloc[0])
        base = s1[(s1.method == "V0 baseline") & (s1.H == H)] if not s1.empty else pd.DataFrame()
        cells = []
        for c in conds:
            if base.empty:
                cells.append("n/a")
                continue
            a = g[g.cond == c].set_index(["seed", "ep"]).success
            b = base[base.cond == c].set_index(["seed", "ep"]).success
            diff = (a - b.reindex(a.index)).dropna().values
            lo, hi = boot_ci(diff)
            cells.append(f"{diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" *" if lo > 0 or hi < 0 else ""))
        L.append(f"| {cid} | {H} | " + " | ".join(cells) + " |")
    if reg is not None:
        wins = episodes_to_windows(collect_episodes(TRAIN_LAYOUTS, 6000, seed=778))
        L += ["\n## Collision physics of each trained model (train-layout data)\n", "| model | wall-facing transitions wrongly predicted as a move | free transitions with correct move/stay |", "|---|---|---|"]
        for name in sorted({k[0] for k in reg.models if "_m" not in k[0]}):
            try:
                st = collision_stats(reg.get(name, cfg["seeds"][0]), wins)
                L.append(f"| {name} (seed {cfg['seeds'][0]}) | {st['wall_false_move_pct']:.1f}% | {st['free_move_acc_pct']:.1f}% |")
            except Exception:
                pass
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    log("summary written to", os.path.join(OUT, "summary.md"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="quick")
    args = ap.parse_args()
    global OUT
    if args.preset == "quick":
        OUT = os.path.join("results", "auto_improve_quick")
        torch.set_num_threads(2)
    else:
        torch.set_num_threads(max(1, os.cpu_count() or 2))
    cfg = PRESETS[args.preset]
    os.makedirs(OUT, exist_ok=True)
    keep_awake()
    log("started; preset", args.preset)
    wait_for_stage1(cfg)
    reg, val = search(cfg)
    sel = final_test(cfg, reg, val)
    summarize(cfg, sel, reg)
    log("ALL DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FATAL", traceback.format_exc())
        raise
