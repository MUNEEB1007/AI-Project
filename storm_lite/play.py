"""Playable / watchable game (Pygame).

    python -m storm_lite.play --mode human --layout 0
    python -m storm_lite.play --mode astar --layout 3
    python -m storm_lite.play --mode q  --layout 2 --results results/full
    python -m storm_lite.play --mode wm --horizon 3 --layout 2 --results results/full

In `wm` mode the screen shows the planner's imagination: the cyan dots are the
positions the learned world model PREDICTS for the next H steps, the panel shows
the predicted vs. actual reward of the last step.  Keys: arrows (human mode),
R = new episode, N = next layout, ESC = quit.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pygame
import torch

from .astar import AStarAgent
from .env import DOOR, GATE, SIZE, TRAP, WALL, GridKeyEnv
from .planner import WMPlanner
from .qlearning import QLearningAgent
from .worldmodel import TransformerWM

CELL = 56
PANEL = 260
COL = {"bg": (24, 26, 33), "free": (44, 48, 60), "wall": (90, 94, 110), "door": (176, 112, 48),
       "trap": (190, 55, 55), "gate_c": (210, 160, 40), "gate_o": (80, 90, 50), "agent": (70, 150, 240),
       "key": (240, 215, 60), "rival": (240, 130, 40), "goal": (70, 200, 110), "imag": (60, 220, 230), "text": (225, 228, 235)}


def load_agent(args):
    if args.mode == "astar":
        return AStarAgent()
    if args.mode == "q":
        q = QLearningAgent()
        q.load(os.path.join(args.results, "models", "q_seed0.pkl"))
        return q
    if args.mode == "wm":
        m = TransformerWM()
        m.load_state_dict(torch.load(os.path.join(args.results, "models", f"wm_{args.loss}_seed0.pt")))
        m.eval()
        return WMPlanner(m, args.horizon, True)
    return None


def draw(screen, font, env, agent, info):
    screen.fill(COL["bg"])
    L = env.layout
    for y in range(SIZE):
        for x in range(SIZE):
            c = int(L.grid[y, x])
            color = COL["free"]
            if c == WALL: color = COL["wall"]
            elif c == DOOR: color = COL["door"] if not env.door_open else COL["free"]
            elif c == TRAP: color = COL["trap"]
            elif c == GATE: color = COL["gate_c"] if env.gate_closed() else COL["gate_o"]
            pygame.draw.rect(screen, color, (x * CELL + 1, y * CELL + 1, CELL - 2, CELL - 2), border_radius=6)
    if not env.has_key:
        kx, ky = L.key
        pygame.draw.circle(screen, COL["key"], (kx * CELL + CELL // 2, ky * CELL + CELL // 2), 11)
    gx, gy = L.goal
    pygame.draw.rect(screen, COL["goal"], (gx * CELL + 10, gy * CELL + 10, CELL - 20, CELL - 20), border_radius=4)
    for (px, py) in getattr(agent, "last_imagined", []):
        pygame.draw.circle(screen, COL["imag"], (int(px * CELL + CELL / 2), int(py * CELL + CELL / 2)), 7, 2)
    pygame.draw.circle(screen, COL["rival"], (env.bx * CELL + CELL // 2, env.by * CELL + CELL // 2), 15)
    pygame.draw.circle(screen, COL["agent"], (env.x * CELL + CELL // 2, env.y * CELL + CELL // 2), 17)
    x0 = SIZE * CELL + 14
    lines = [f"Layout seed: {env.layout_seed}", f"Step: {env.t}", f"Key: {bool(env.has_key)}",
             f"Door open: {bool(env.door_open)}", f"Rival has key: {bool(env.b_key)}",
             f"Return: {info['ret']:.1f}", "Blue = AI, orange = rival", ""]
    if info.get("pred") is not None:
        lines += ["World model", f"pred reward: {info['pred']:.2f}", f"true reward: {info['true']:.2f}"]
    lines += ["", info.get("msg", "")]
    for i, t in enumerate(lines):
        screen.blit(font.render(t, True, COL["text"]), (x0, 14 + 24 * i))
    pygame.display.flip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["human", "astar", "q", "wm"], default="human")
    ap.add_argument("--layout", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--loss", choices=["fixed", "harmony2", "harmony3"], default="fixed",
                    help="which trained world model to use in wm mode")
    ap.add_argument("--results", default=os.path.join("results", "full"))
    ap.add_argument("--fps", type=int, default=6)
    args = ap.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((SIZE * CELL + PANEL, SIZE * CELL))
    pygame.display.set_caption("Key-Door Grid World")
    font = pygame.font.SysFont("consolas", 18)
    clock = pygame.time.Clock()
    env = GridKeyEnv(layout_seed=args.layout)
    agent = load_agent(args)
    keymap = {pygame.K_UP: 0, pygame.K_DOWN: 1, pygame.K_LEFT: 2, pygame.K_RIGHT: 3}

    def new_episode(layout):
        obs, _ = env.reset(options={"layout_seed": layout})
        if agent:
            agent.reset(env, obs)
        return obs, {"ret": 0.0, "msg": "", "pred": None, "true": 0.0}, False

    layout = args.layout
    obs, info, over = new_episode(layout)
    running = True
    while running:
        action = None
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_r:
                    obs, info, over = new_episode(layout)
                elif ev.key == pygame.K_n:
                    layout += 1
                    obs, info, over = new_episode(layout)
                elif args.mode == "human" and ev.key in keymap:
                    action = keymap[ev.key]
        if args.mode != "human" and not over:
            action = agent.act(env, obs)
        if action is not None and not over:
            obs, r, term, trunc, i = env.step(action)
            info["ret"] += r
            info["true"] = r
            if args.mode == "wm":
                info["pred"] = agent.last_pred_reward
            if term or trunc:
                over = True
                info["msg"] = ("YOU WIN!" if i["success"] else
                               "RIVAL WON (R = new)" if i["rival_won"] else "Episode over (R = new)")
        draw(screen, font, env, agent, info)
        clock.tick(args.fps if args.mode != "human" else 30)
    pygame.quit()


if __name__ == "__main__":
    main()
