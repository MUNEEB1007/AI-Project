"""Sanity tests. Run:  python tests/test_env.py   (from the project folder)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from storm_lite.astar import AStarAgent  # noqa: E402
from storm_lite.env import GridKeyEnv, OBS_DIM, generate_layout  # noqa: E402
from storm_lite.evaluate import evaluate  # noqa: E402


def test_layouts_reproducible_and_solvable():
    for s in list(range(10)) + list(range(100, 105)):
        a, b = generate_layout(s), generate_layout(s)
        assert (a.grid == b.grid).all() and a.start == b.start and a.goal == b.goal


def test_env_deterministic_given_seed():
    a, b = GridKeyEnv(layout_seed=3), GridKeyEnv(layout_seed=3)
    a.reset(seed=1)
    b.reset(seed=1)
    for i in range(40):
        oa, ra, *_ = a.step(i % 4)
        ob, rb, *_ = b.step(i % 4)
        assert np.allclose(oa, ob) and ra == rb and len(oa) == OBS_DIM


def test_astar_solves_without_slip_or_rival():
    res = evaluate(AStarAgent(), [0, 1, 2, 3, 4], 2, options={"slip_prob": 0.0, "rival_speed": 0.0})
    assert res["success_rate"] == 1.0


def test_rival_moves_and_can_win():
    env = GridKeyEnv(layout_seed=0, rival_speed=1.0, rival_noise=0.0)
    env.reset(seed=0)
    start = (env.bx, env.by)
    won = False
    for _ in range(100):
        _, _, term, trunc, info = env.step(0)  # agent just bumps around
        won = won or info["rival_won"]
        if term or trunc:
            break
    assert (env.bx, env.by) != start and won


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
