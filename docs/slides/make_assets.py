"""Generates image assets for the slides: game screenshot (with imagined path) and equation images.
Run from the project root:  .\.venv\Scripts\python.exe docs\slides\make_assets.py
"""
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pygame

# NOTE: torch-free on purpose (an application-control policy blocked torch on this machine).
# The drawing code mirrors storm_lite/play.py:draw, without the imagined-path rings.
from storm_lite.astar import AStarAgent
from storm_lite.env import DOOR, GATE, SIZE, TRAP, WALL, GridKeyEnv

OUT = os.path.join("docs", "slides", "assets")
os.makedirs(OUT, exist_ok=True)
CELL, PANEL = 56, 260
COL = {"bg": (24, 26, 33), "free": (44, 48, 60), "wall": (90, 94, 110), "door": (176, 112, 48),
       "trap": (190, 55, 55), "gate_c": (210, 160, 40), "gate_o": (80, 90, 50), "agent": (70, 150, 240),
       "key": (240, 215, 60), "rival": (240, 130, 40), "goal": (70, 200, 110), "text": (225, 228, 235)}


def draw(screen, font, env, ret):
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
    pygame.draw.circle(screen, COL["rival"], (env.bx * CELL + CELL // 2, env.by * CELL + CELL // 2), 15)
    pygame.draw.circle(screen, COL["agent"], (env.x * CELL + CELL // 2, env.y * CELL + CELL // 2), 17)
    x0 = SIZE * CELL + 14
    for i, t in enumerate([f"Layout seed: {env.layout_seed}", f"Step: {env.t}", f"Key: {bool(env.has_key)}",
                           f"Door open: {bool(env.door_open)}", f"Return: {ret:.1f}",
                           "Blue = AI, orange = rival"]):
        screen.blit(font.render(t, True, COL["text"]), (x0, 14 + 24 * i))


# ---------------------------------------------------------------- game screenshot
pygame.init()
screen = pygame.display.set_mode((SIZE * CELL + PANEL, SIZE * CELL))
font = pygame.font.SysFont("arial", 18)
agent = AStarAgent()
env = GridKeyEnv()
obs, _ = env.reset(seed=3, options={"layout_seed": 2})
agent.reset(env, obs)
ret = 0.0
for step in range(9):
    obs, r, term, trunc, i = env.step(agent.act(env, obs))
    ret += r
    if term or trunc:
        break
draw(screen, font, env, ret)
pygame.image.save(screen, os.path.join(OUT, "game.png"))


# ---------------------------------------------------------------- equations
def eq(name, tex, size=26, w=9.0, h=1.0):
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_alpha(0)
    texs = tex if isinstance(tex, list) else [tex]
    for i, t in enumerate(texs):
        fig.text(0.5, (len(texs) - i - 0.5) / len(texs), t, ha="center", va="center", fontsize=size, color="#1B2A41")
    fig.savefig(os.path.join(OUT, name), dpi=220, transparent=True)
    plt.close(fig)


eq("eq_wm.png", r"$\mathcal{L}(\theta)=w_o\,\mathcal{L}_o+w_r\,\mathcal{L}_r+w_d\,\mathcal{L}_d$")
eq("eq_obs_rew_dyn.png",
   [r"$\mathcal{L}_o=-\log p_\theta(o_t|z_t)\qquad\mathcal{L}_r=-\log p_\theta(r_t|z_t)$",
    r"$\mathcal{L}_d=\mathrm{KL}[\,q_\theta(z_t|z_{t-1},a_{t-1},o_t)\,\|\,p_\theta(\hat z_t|z_{t-1},a_{t-1})\,]$"],
   size=19, w=7.2, h=1.6)
eq("eq_harmony.png", r"$\mathcal{L}(\theta,\sigma)=\sum_{i\in\{o,r,d\}}\left[\frac{1}{\sigma_i}\,\mathcal{L}_i(\theta)+\log(1+\sigma_i)\right]$",
   size=30, w=9.5, h=1.5)
eq("eq_opt.png", r"$\sigma^{*}=\frac{\mathbb{E}[\mathcal{L}]+\sqrt{\mathbb{E}[\mathcal{L}]^{2}+4\,\mathbb{E}[\mathcal{L}]}}{2}\;\;\Rightarrow\;\; w_i=\frac{1}{\sigma_i^{*}}$",
   size=24, w=7.8, h=1.4)
eq("eq_ours.png", r"$\mathcal{L}=\sum_{i\in\{\mathrm{own\ obs},\ \mathrm{reward+done},\ \mathrm{rival}\}}\left[\frac{\mathcal{L}_i}{\sigma_i}+\log(1+\sigma_i)\right]$",
   size=24, w=10, h=1.4)
eq("eq_score.png",
   r"$\mathrm{score}(a_{1:H})=\sum_{t=1}^{H}\gamma^{\,t-1}\,\hat r_t\;-\;\lambda\cdot d\,(\hat s_H)$", size=26, w=9.5, h=1.2)
eq("eq_wm_step.png", r"$\hat s_{t+1},\ \hat r_t,\ \widehat{\mathrm{done}}_t\;=\;f_\theta\,(s_{t-4:t},\,a_{t-4:t})$", size=24, w=6.0, h=1.0)
print("assets written to", OUT)
