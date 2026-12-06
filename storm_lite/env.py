"""Multi-agent Key-Door grid world (the game environment).

Two agents share a 10x10 maze:
    * Agent A  - the learner / planner (the AI we study).
    * Agent B  - a scripted RIVAL that races A to the goal.
The game is a race: each agent needs the KEY, then the locked DOOR, then the GOAL.
Whoever reaches the goal first wins; if B wins, A loses the episode.

Interaction between the agents
    * Competition : first to the goal wins (A: +10, rival win: -10 for A).
    * Blocking    : two agents cannot stand on the same cell.
    * Sharing     : the key stays on the map for both (each agent picks it up for itself);
                    once either agent opens the door it stays open for both, so a clever agent
                    can free-ride on the rival opening the door.

Object types : wall, key, locked door, goal, trap, gate, (rival)
Dynamic events:
    1. GATES  - two cells that open/close on a timer.
    2. SLIP   - with probability `slip_prob` A's action is replaced by a random one ("wind").
    3. RIVAL  - moves by itself (BFS toward key -> goal, random moves, random pauses).

The real game engine is this file.  Everything the agent "imagines" comes from a learned
model (worldmodel.py) that only sees observations - never this code.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import gymnasium as gym
import numpy as np
from gymnasium import spaces

SIZE = 10
FREE, WALL, DOOR, TRAP, GATE, KEY, GOAL, RIVAL = range(8)
CODE_SCALE = 7.0
MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0))  # (dx, dy): Up, Down, Left, Right
ACTION_NAMES = ("Up", "Down", "Left", "Right")
N_ACTIONS = 4
# x, y, has_key, door_open, sin(phase), cos(phase), rival x, rival y, rival_has_key, 4 neighbour codes
OBS_DIM = 13

# Reward design (identical for every method)
R_STEP = -0.1
R_KEY = 2.0
R_DOOR = 2.0
R_GOAL = 10.0
R_TRAP = -5.0
R_RIVAL_WINS = -10.0


@dataclass(frozen=True)
class Layout:
    grid: np.ndarray  # [y, x] static codes: FREE, WALL, DOOR, TRAP, GATE
    start: tuple
    key: tuple
    goal: tuple
    door: tuple
    rival_start: tuple


def _path_exists(grid, a, b, door_passable, size=SIZE):
    """BFS on the static map. Traps are blocked, gates are passable (they open)."""
    seen = {a}
    q = deque([a])
    while q:
        x, y = q.popleft()
        if (x, y) == b:
            return True
        for dx, dy in MOVES:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < size and 0 <= ny < size) or (nx, ny) in seen:
                continue
            c = grid[ny, nx]
            if c in (WALL, TRAP) or (c == DOOR and not door_passable):
                continue
            seen.add((nx, ny))
            q.append((nx, ny))
    return False


@lru_cache(maxsize=None)
def generate_layout(seed: int, size: int = SIZE, wall_density: float = 0.10,
                    n_traps: int = 3, n_gates: int = 2) -> Layout:
    rng = np.random.default_rng(seed)
    for _ in range(500):
        g = np.zeros((size, size), dtype=np.int64)
        cx = int(rng.integers(4, 7))
        g[:, cx] = WALL
        dy = int(rng.integers(1, size - 1))
        g[dy, cx] = DOOR
        protected = {(cx - 1, dy), (cx + 1, dy)}
        for y in range(size):
            for x in range(size):
                if g[y, x] == FREE and (x, y) not in protected and rng.random() < wall_density:
                    g[y, x] = WALL
        left = [(x, y) for y in range(size) for x in range(cx) if g[y, x] == FREE]
        right = [(x, y) for y in range(size) for x in range(cx + 1, size) if g[y, x] == FREE]
        l_start = [c for c in left if c[0] <= 1]
        r_goal = [c for c in right if c[0] >= size - 2]
        if not l_start or not r_goal or len(left) < 8:
            continue
        start = l_start[int(rng.integers(len(l_start)))]
        key = left[int(rng.integers(len(left)))]
        if key == start:
            continue
        goal = r_goal[int(rng.integers(len(r_goal)))]
        special = {start, key, goal}

        def near_special(c):
            return any(abs(c[0] - s[0]) + abs(c[1] - s[1]) <= 1 for s in special)

        cand = [(x, y) for y in range(size) for x in range(size)
                if g[y, x] == FREE and (x, y) not in special and not near_special((x, y))]
        if len(cand) < n_traps + n_gates:
            continue
        pick = rng.choice(len(cand), size=n_traps + n_gates, replace=False)
        for i, p in enumerate(pick):
            x, y = cand[int(p)]
            g[y, x] = TRAP if i < n_traps else GATE
        if not (_path_exists(g, start, key, False) and _path_exists(g, key, goal, True)):
            continue
        # rival starts in the left half, as far from A as possible (no rng: layouts unchanged)
        rcand = [(x, y) for (x, y) in left
                 if g[y, x] == FREE and (x, y) not in special and _path_exists(g, (x, y), key, False)]
        if not rcand:
            continue
        rival = max(rcand, key=lambda c: (abs(c[0] - start[0]) + abs(c[1] - start[1]), c))
        g.setflags(write=False)
        return Layout(g, start, key, goal, (cx, dy), rival)
    raise RuntimeError(f"could not generate a solvable layout for seed {seed}")


@lru_cache(maxsize=None)
def _dist_map(layout_seed, target, door_passable):
    """Distance from every cell to `target` on the static map (used by the scripted rival)."""
    grid = generate_layout(layout_seed).grid
    dist = np.full((SIZE, SIZE), 10 ** 6, dtype=np.int64)
    dist[target[1], target[0]] = 0
    q = deque([target])
    while q:
        x, y = q.popleft()
        for dx, dy in MOVES:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < SIZE and 0 <= ny < SIZE) or dist[ny, nx] < 10 ** 6:
                continue
            c = grid[ny, nx]
            if c in (WALL, TRAP) or (c == DOOR and not door_passable):
                continue
            dist[ny, nx] = dist[y, x] + 1
            q.append((nx, ny))
    return dist


class GridKeyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, layout_seed=0, slip_prob=0.1, gate_period=6, max_steps=100,
                 rival_speed=0.8, rival_noise=0.1, seed=None):
        super().__init__()
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(-1.0, 1.0, (OBS_DIM,), np.float32)
        self.slip_prob = slip_prob
        self.gate_period = gate_period
        self.max_steps = max_steps
        self.rival_speed = rival_speed   # probability the rival moves in a given step
        self.rival_noise = rival_noise   # probability a rival move is random
        self._rng = np.random.default_rng(seed)
        self.set_layout(layout_seed)
        self.x = self.y = self.t = 0
        self.has_key = self.door_open = 0
        self.bx = self.by = self.b_key = 0

    # ----------------------------------------------------------- helpers
    def set_layout(self, layout_seed):
        self.layout_seed = int(layout_seed)
        self.layout = generate_layout(int(layout_seed))

    def gate_closed(self, t=None):
        t = self.t if t is None else t
        return (t % self.gate_period) < self.gate_period // 2

    def _code(self, x, y):
        if not (0 <= x < SIZE and 0 <= y < SIZE):
            return WALL
        if (x, y) == (self.bx, self.by):
            return RIVAL
        if (x, y) == self.layout.goal:
            return GOAL
        if (x, y) == self.layout.key and not self.has_key:
            return KEY
        return int(self.layout.grid[y, x])

    def _blocked(self, nx, ny):
        """Can agent A enter (nx, ny)?"""
        c = self._code(nx, ny)
        return (c == WALL or c == RIVAL
                or (c == DOOR and not (self.has_key or self.door_open))
                or (c == GATE and self.gate_closed()))

    def _rival_blocked(self, nx, ny):
        if not (0 <= nx < SIZE and 0 <= ny < SIZE) or (nx, ny) == (self.x, self.y):
            return True
        c = int(self.layout.grid[ny, nx])
        return (c in (WALL, TRAP)
                or (c == DOOR and not (self.b_key or self.door_open))
                or (c == GATE and self.gate_closed()))

    def observation(self):
        ang = 2 * np.pi * (self.t % self.gate_period) / self.gate_period
        nb = [self._code(self.x + dx, self.y + dy) / CODE_SCALE for dx, dy in MOVES]
        return np.array([self.x / (SIZE - 1), self.y / (SIZE - 1), self.has_key,
                         self.door_open, np.sin(ang), np.cos(ang),
                         self.bx / (SIZE - 1), self.by / (SIZE - 1), self.b_key, *nb],
                        dtype=np.float32)

    def tabular_state(self):
        """Discrete state for Q-learning, incl. a coarse view of the rival."""
        rstage = 2 if self.door_open else (1 if self.b_key else 0)
        rnear = int(abs(self.x - self.bx) + abs(self.y - self.by) <= 2)
        return (self.x, self.y, self.has_key, self.door_open, self.t % self.gate_period,
                rstage, rnear)

    def landmarks(self):
        L = self.layout
        return {"key": L.key, "door": L.door, "goal": L.goal}

    def clone(self, deterministic=False):
        """Cheap copy of the live state - used by the known-dynamics planner.
        deterministic=True: no slip, rival always moves and never acts randomly."""
        c = object.__new__(GridKeyEnv)
        c.__dict__.update(self.__dict__)
        c._rng = np.random.default_rng(0)
        if deterministic:
            c.slip_prob, c.rival_speed, c.rival_noise = 0.0, 1.0, 0.0
        return c

    # --------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options:
            if "layout_seed" in options:
                self.set_layout(options["layout_seed"])
            for k in ("slip_prob", "gate_period", "rival_speed", "rival_noise"):
                if k in options:
                    setattr(self, k, options[k])
        self.x, self.y = self.layout.start
        self.bx, self.by = self.layout.rival_start
        self.has_key = self.door_open = self.b_key = 0
        self.t = 0
        return self.observation(), {}

    def _rival_move(self):
        """Returns True if the rival reached the goal this step."""
        if self._rng.random() >= self.rival_speed:
            return False
        if self._rng.random() < self.rival_noise:
            dx, dy = MOVES[int(self._rng.integers(N_ACTIONS))]
            if self._rival_blocked(self.bx + dx, self.by + dy):
                return False
        else:
            door_ok = bool(self.b_key or self.door_open)
            target = self.layout.goal if door_ok else self.layout.key
            dist = _dist_map(self.layout_seed, target, door_ok)
            best, bd = None, dist[self.by, self.bx]
            for dx, dy in MOVES:
                nx, ny = self.bx + dx, self.by + dy
                if self._rival_blocked(nx, ny):
                    continue
                if dist[ny, nx] < bd:
                    best, bd = (dx, dy), dist[ny, nx]
            if best is None:
                return False
            dx, dy = best
        self.bx, self.by = self.bx + dx, self.by + dy
        if (self.bx, self.by) == self.layout.key:
            self.b_key = 1
        if (self.bx, self.by) == self.layout.door and self.b_key:
            self.door_open = 1
        return (self.bx, self.by) == self.layout.goal

    def step(self, action):
        slipped = bool(self._rng.random() < self.slip_prob)
        if slipped:
            action = int(self._rng.integers(N_ACTIONS))
        dx, dy = MOVES[int(action)]
        nx, ny = self.x + dx, self.y + dy
        reward = R_STEP
        terminated = False
        success = False
        rival_won = False
        if not self._blocked(nx, ny):
            self.x, self.y = nx, ny
            c = self._code(nx, ny)
            if c == DOOR and self.has_key and not self.door_open:
                self.door_open = 1
                reward += R_DOOR
            if c == KEY:
                self.has_key = 1
                reward += R_KEY
            if c == TRAP:
                reward += R_TRAP
                terminated = True
            if c == GOAL:
                reward += R_GOAL
                terminated = True
                success = True
        if not terminated and self._rival_move():
            reward += R_RIVAL_WINS
            terminated = True
            rival_won = True
        self.t += 1
        truncated = (not terminated) and self.t >= self.max_steps
        info = {"success": success, "slipped": slipped, "rival_won": rival_won}
        return self.observation(), reward, terminated, truncated, info

    def render_ascii(self):
        sym = {FREE: ".", WALL: "#", DOOR: "D", TRAP: "^", GATE: "G"}
        rows = []
        for y in range(SIZE):
            row = ""
            for x in range(SIZE):
                if (x, y) == (self.x, self.y):
                    row += "A"
                elif (x, y) == (self.bx, self.by):
                    row += "B"
                elif (x, y) == self.layout.goal:
                    row += "$"
                elif (x, y) == self.layout.key and not self.has_key:
                    row += "k"
                else:
                    row += sym[int(self.layout.grid[y, x])]
            rows.append(row)
        return "\n".join(rows)
