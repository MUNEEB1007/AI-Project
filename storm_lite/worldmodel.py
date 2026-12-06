"""Tiny transformer world model (STORM-inspired, deterministic, CPU friendly).

Input : window of the last L=5 (observation, action) pairs; the last action is the
        one being considered.
Output: next observation (as a delta), reward, and a "done" logit.
        f_theta(s_{t-L+1..t}, a_{t-L+1..t}) -> (s_{t+1}, r_t, done_t)

Simplifications vs STORM (documented in docs/DESIGN.md): no stochastic latent
(categorical VAE), no image encoder, 2 layers / d_model 64, vector states.

Training loss modes (the learning-side study, see docs/DESIGN.md):
    fixed    - hand-set weights (baseline, "M0")
    harmony2 - HarmonyDream-style learned weights over {observation, reward}  ("M1", paper's idea)
    harmony3 - our variant: learned weights over {own observation, reward, rival}  ("M2")
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import N_ACTIONS, OBS_DIM

SEQ_LEN = 5
DELTA_SCALE = 5.0   # model predicts delta*5 so one grid step is ~0.55
REWARD_SCALE = 10.0  # model predicts reward/10


class TransformerWM(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_act=N_ACTIONS, d_model=64, nhead=4,
                 num_layers=2, seq_len=SEQ_LEN):
        super().__init__()
        self.obs_dim, self.n_act, self.seq_len = obs_dim, n_act, seq_len
        self.embed = nn.Linear(obs_dim + n_act, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=128,
                                           dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.head_obs = nn.Linear(d_model, obs_dim)
        self.head_rew = nn.Linear(d_model, 1)
        self.head_done = nn.Linear(d_model, 1)

    def forward(self, obs, act):
        """obs: (B, L, D) float; act: (B, L) long, -1 = padding."""
        onehot = F.one_hot(act.clamp(min=0), self.n_act).float() * (act >= 0).unsqueeze(-1).float()
        h = self.encoder(self.embed(torch.cat([obs, onehot], -1)) + self.pos)
        last = h[:, -1]
        return self.head_obs(last), self.head_rew(last).squeeze(-1), self.head_done(last).squeeze(-1)

    @torch.no_grad()
    def predict(self, obs, act):
        """Returns next_obs, reward (raw units), done_prob."""
        d, r, dl = self(obs, act)
        return obs[:, -1] + d / DELTA_SCALE, r * REWARD_SCALE, torch.sigmoid(dl)


# ---------------------------------------------------------------- data
def episodes_to_windows(episodes, L=SEQ_LEN):
    """episodes: list of dicts(obs (T+1,D), act (T,), rew (T,), done (T,)).
    Returns tensors of training windows.  Padding: repeat first obs, action -1."""
    O, A, N, R, D = [], [], [], [], []
    for ep in episodes:
        T = len(ep["act"])
        for t in range(T):
            idx = list(range(t - L + 1, t + 1))
            O.append(np.stack([ep["obs"][max(i, 0)] for i in idx]))
            A.append([ep["act"][i] if i >= 0 else -1 for i in idx])
            N.append(ep["obs"][t + 1])
            R.append(ep["rew"][t])
            D.append(ep["done"][t])
    return {
        "obs": torch.tensor(np.array(O), dtype=torch.float32),
        "act": torch.tensor(np.array(A), dtype=torch.long),
        "next": torch.tensor(np.array(N), dtype=torch.float32),
        "rew": torch.tensor(np.array(R), dtype=torch.float32),
        "done": torch.tensor(np.array(D), dtype=torch.float32),
    }


def episodes_to_windows_ms(episodes, K=3, L=SEQ_LEN):
    """Windows plus the next K true steps, for multi-step (rollout) training.
    Returns obs (N,L,D), act (N,L), fut_act (N,K-1) [actions at t+1..t+K-1, -1 if none],
    next (N,K,D), rew (N,K), done (N,K), mask (N,K) [1 where step t+k exists]."""
    O, A, FA, N, R, D, M = [], [], [], [], [], [], []
    D_ = OBS_DIM
    for ep in episodes:
        T = len(ep["act"])
        for t in range(T):
            idx = list(range(t - L + 1, t + 1))
            O.append(np.stack([ep["obs"][max(i, 0)] for i in idx]))
            A.append([ep["act"][i] if i >= 0 else -1 for i in idx])
            FA.append([ep["act"][t + k] if t + k < T else -1 for k in range(1, K)])
            nx, rw, dn, mk = [], [], [], []
            for k in range(1, K + 1):
                if t + k <= T:
                    nx.append(ep["obs"][t + k]); rw.append(ep["rew"][t + k - 1])
                    dn.append(ep["done"][t + k - 1]); mk.append(1.0)
                else:
                    nx.append(np.zeros(D_)); rw.append(0.0); dn.append(0.0); mk.append(0.0)
            N.append(np.stack(nx)); R.append(rw); D.append(dn); M.append(mk)
    f = lambda x, dt=torch.float32: torch.tensor(np.array(x), dtype=dt)
    return {"obs": f(O), "act": f(A, torch.long), "fut_act": f(FA, torch.long), "next": f(N),
            "rew": f(R), "done": f(D), "mask": f(M)}


def _multistep_loss(model, b, K):
    """Unroll the model K steps with the TRUE actions, feeding its own predictions back
    (as the planner does), and average the fixed-weight loss over the steps."""
    O, A = b["obs"], b["act"]
    total, count = 0.0, 0.0
    for k in range(K):
        d, r, dl = model(O, A)
        tgt_d = (b["next"][:, k] - O[:, -1]) * DELTA_SCALE
        m = b["mask"][:, k]
        se = ((d - tgt_d) ** 2).mean(-1)
        l = se + 20.0 * (r - b["rew"][:, k] / REWARD_SCALE) ** 2 + \
            F.binary_cross_entropy_with_logits(dl, b["done"][:, k], reduction="none")
        total = total + (l * m).sum()
        count = count + m.sum()
        if k < K - 1:
            nxt = O[:, -1] + d / DELTA_SCALE
            O = torch.cat([O[:, 1:], nxt.unsqueeze(1)], 1)
            A = torch.cat([A[:, 1:], b["fut_act"][:, k:k + 1]], 1)
    return total / count.clamp(min=1)


RIVAL_DIMS = [6, 7, 8]  # rival x, rival y, rival_has_key inside the observation vector
OTHER_DIMS = [i for i in range(OBS_DIM) if i not in RIVAL_DIMS]
LOSS_MODES = ("fixed", "harmony2", "harmony3", "multistep")


def _task_losses(mode, d, tgt_d, r, r_tgt, dl, done):
    """Per-task losses. Tasks per mode:
       fixed    : one hand-weighted sum (obs + 20*reward + done)        -> returns [total]
       harmony2 : [observation (all dims), reward+done]                 (HarmonyDream's two tasks)
       harmony3 : [observation (own dims), reward+done, rival dims]     (OUR variant: adds the rival task)
    """
    se = (d - tgt_d) ** 2
    l_rew = F.mse_loss(r, r_tgt) + F.binary_cross_entropy_with_logits(dl, done)
    if mode == "fixed":
        return [se.mean() + 20.0 * F.mse_loss(r, r_tgt) + F.binary_cross_entropy_with_logits(dl, done)]
    if mode == "harmony2":
        return [se.mean(), l_rew]
    return [se[:, OTHER_DIMS].mean(), l_rew, se[:, RIVAL_DIMS].mean()]


def train_world_model(episodes, epochs=30, lr=1e-3, batch=256, seed=0, loss_mode="fixed",
                      val_episodes=None, verbose=True, rollout_k=3):
    """Supervised training on (window, action) -> (next obs, reward, done).

    loss_mode: 'fixed' (baseline), 'harmony2' (HarmonyDream-style learned task weights over
    observation and reward) or 'harmony3' (our variant: a third task for the rival).

    Harmonizer (as we recall the paper, VERIFY against it):  L = sum_i L_i / sigma_i + log(1 + sigma_i)
    with learnable sigma_i > 0 per task; the second term stops sigma from growing without bound.
    """
    assert loss_mode in LOSS_MODES
    torch.manual_seed(seed)
    np.random.seed(seed)
    ms = loss_mode == "multistep"
    data = episodes_to_windows_ms(episodes, rollout_k) if ms else episodes_to_windows(episodes)
    n = len(data["obs"])
    model = TransformerWM()
    n_tasks = {"fixed": 1, "harmony2": 2, "harmony3": 3, "multistep": 1}[loss_mode]
    log_sigma = torch.nn.Parameter(torch.zeros(n_tasks))
    groups = [{"params": list(model.parameters()), "lr": lr}]
    if loss_mode in ("harmony2", "harmony3"):
        groups.append({"params": [log_sigma], "lr": 10 * lr})  # weights adapt faster than the network
    opt = torch.optim.Adam(groups)
    val = episodes_to_windows(val_episodes) if val_episodes else None
    log = {"epoch": [], "train_loss": [], "val_obs_mse": [], "loss_mode": loss_mode}
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot, cnt = 0.0, 0
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            if ms:
                loss = _multistep_loss(model, {k: v[b] for k, v in data.items()}, rollout_k)
            else:
                d, r, dl = model(data["obs"][b], data["act"][b])
                tgt_d = (data["next"][b] - data["obs"][b][:, -1]) * DELTA_SCALE
                tasks = _task_losses("fixed" if ms else loss_mode, d, tgt_d, r,
                                     data["rew"][b] / REWARD_SCALE, dl, data["done"][b])
            if ms:
                pass
            elif loss_mode == "fixed":
                loss = tasks[0]
            else:
                sigma = torch.exp(log_sigma)
                loss = sum(t / s + torch.log1p(s) for t, s in zip(tasks, sigma))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
            cnt += len(b)
        vmse = float("nan")
        if val is not None:
            with torch.no_grad():
                d, _, _ = model(val["obs"], val["act"])
                vmse = F.mse_loss(d, (val["next"] - val["obs"][:, -1]) * DELTA_SCALE).item()
        log["epoch"].append(ep)
        log["train_loss"].append(tot / cnt)
        log["val_obs_mse"].append(vmse)
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f"  epoch {ep:3d}  loss {tot / cnt:.4f}  val_obs_mse {vmse:.4f}", flush=True)
    log["train_seconds"] = time.time() - t0
    # learned task weights 1/sigma (for harmony modes); empty list for the fixed baseline
    log["task_weights"] = ([float(1.0 / torch.exp(s)) for s in log_sigma.detach()]
                           if loss_mode in ("harmony2", "harmony3") else [])
    if verbose and log["task_weights"]:
        print("  learned task weights (1/sigma):", [round(w, 3) for w in log["task_weights"]], flush=True)
    model.eval()
    return model, log


# ------------------------------------------------------- evaluation of accuracy
@torch.no_grad()
def prediction_errors(model, episodes, ks=(1, 3, 5), L=SEQ_LEN):
    """One-step and open-loop k-step errors (teacher-forced with the TRUE actions).

    Returns {k: {"pos_err": mean |dx|+|dy| in cells, "flag_acc": key/door accuracy,
                 "obs_mse": mean squared error over all dims}} and the reward MAE
    of the one-step prediction.
    """
    out = {k: {"pos": [], "rpos": [], "flag": [], "mse": []} for k in ks}
    rew_err = []
    kmax = max(ks)
    for ep in episodes:
        T = len(ep["act"])
        for t in range(T):
            idx = list(range(t - L + 1, t + 1))
            O = torch.tensor(np.stack([ep["obs"][max(i, 0)] for i in idx]),
                             dtype=torch.float32).unsqueeze(0)
            A = torch.tensor([[ep["act"][i] if i >= 0 else -1 for i in idx]], dtype=torch.long)
            for k in range(1, kmax + 1):
                if t + k > T:
                    break
                A[0, -1] = int(ep["act"][t + k - 1])
                nxt, rew, _ = model.predict(O, A)
                if k == 1:
                    rew_err.append(abs(rew.item() - ep["rew"][t]))
                if k in out:
                    true = torch.tensor(ep["obs"][t + k], dtype=torch.float32)
                    p = nxt[0]
                    out[k]["pos"].append(((p[:2] - true[:2]).abs().sum() * 9).item())
                    out[k]["rpos"].append(((p[6:8] - true[6:8]).abs().sum() * 9).item())  # rival position
                    out[k]["flag"].append(float(((p[2:4] > 0.5).float() == true[2:4]).float().mean()))
                    out[k]["mse"].append(((p - true) ** 2).mean().item())
                O = torch.cat([O[:, 1:], nxt.unsqueeze(1)], 1)
                A = torch.cat([A[:, 1:], torch.full((1, 1), -1, dtype=torch.long)], 1)
    res = {k: {m: float(np.mean(v)) if v else float("nan") for m, v in d.items()}
           for k, d in out.items()}
    return res, float(np.mean(rew_err)) if rew_err else float("nan")
