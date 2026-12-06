"""Headless self-test of the arena: runs the baseline and two other configurations at max speed,
saves a screenshot of every tab to docs/arena_shots/ and prints the results table.

    $env:PYTHONPATH="."; .\\.venv\\Scripts\\python.exe -W ignore docs\\arena_selftest.py
"""
import os
import sys
import tempfile

os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

from storm_lite.arena import App

OUT = os.path.join("docs", "arena_shots")
os.makedirs(OUT, exist_ok=True)
tmp = tempfile.mkdtemp()  # keep the test log out of results/
app = App("results", autorun=False)
app.root = "results"
app.log_path = os.path.join(tmp, "arena_runs.csv")
app.sel.update(speed="max", episodes=5)


def finish(max_s=240):
    import time
    t0 = time.time()
    while (app.run is not None or app.queue) and time.time() - t0 < max_s:
        app.update(0.05)
    app.update(0.05)


def shot(name):
    app.draw()
    pygame.image.save(app.screen, os.path.join(OUT, name))


# baseline first (the request_run adds it automatically), then two more configurations
app.sel.update(method="wm", variant="harmony3", horizon=3, goal=True)
app.request_run()
for _ in range(40):  # let the first episode animate a little for a mid-run screenshot
    app.update(0.05)
    if app.run and app.live.get("cands"):
        break
shot("live.png")
finish()
app.sel.update(method="astar")
app.request_run()
finish()
app.sel.update(method="q", cond="unseen")
app.request_run()
finish()
for i, name in enumerate(["results", "score", "loss", "accuracy"]):
    app.tab = i
    if i == 1:
        app.sel.update(method="wm", variant="harmony3", horizon=3)
        app.request_run()
        for _ in range(60):
            app.update(0.05)
            if app.live.get("cands") and app.live.get("cfg", {}).get("method") == "wm":
                break
    if i == 2:
        finish()
        app.sel.update(variant="harmony2", method="wm")
    shot(f"{name}.png")
finish()
for r in app.runs:
    print(f"{r['name']:<55} {COND if False else r['cond']:<7} success {r['success']:.2f} rival {r['rival']:.2f} reward {r['reward']:+.1f} ms {r['ms']:.0f}")
print("screenshots in", OUT)
