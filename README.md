# STORM-Lite: planning with a transformer world model in a two-agent key-door game

A CPU-only research project for a university AI course. An AI agent races a scripted rival through a
10x10 grid (key -> locked door -> goal) while gates open and close and moves sometimes slip. The agent
learns a small transformer world model, imagines futures with it, and plans.

**Main paper:** HarmonyDream (ICML 2024). **Also used:** DreamerV2 (base mechanics), STORM (transformer
world model idea), DreamerV3 (background). Our baseline applies HarmonyDream's rectified loss weighting to
our own small model; we reimplement the loss idea, not the paper's Dreamer agent.

## Main result

The baseline planner reaches the goal first in 19.0% of games on training layouts and 2.0% on unseen layouts.
Its world model predicts a move through a wall in 55.5% of wall-facing transitions. Fixes that make walls easy
to see (one-hot neighbour cells), more frequent in training (4x oversampling of blocked moves), more varied
(50 layouts instead of 5), plus a shortest-path distance in the planner score, raise success to 58.0% (train) and
42.7% (unseen) and cut the wall error to 1.0%. A* scores 60.0% and 48.0%.

| Test condition | Baseline | Improved | A* |
|---|---|---|---|
| Train layouts | 0.190 | 0.580 | 0.600 |
| Unseen layouts | 0.020 | 0.427 | 0.480 |
| High slip | 0.140 | 0.353 | 0.380 |
| Fast gates | 0.167 | 0.580 | 0.580 |
| Fast rival | 0.127 | 0.313 | 0.420 |

Honest notes: the shortest-path distance uses the known map; the configuration was chosen from 54 candidates
on validation episodes and tested once; the HarmonyDream-style loss, a rival task, a multi-step loss, deeper
lookahead and ensembles did not help in this setting. Full tables: `results/auto_improve/summary.md` and
`results/ablation_m4/summary.md`. The write-up is the project report.

## Setup (Windows)

Python 3.12 (PyTorch has no wheels for the newest Python). Run every command from this folder.

```powershell
winget install -e --id Python.Python.3.12 --scope user          # once
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas matplotlib gymnasium pygame tensorboard
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Run

**Comparison app (use this for the demo)**

```powershell
.\.venv\Scripts\python.exe -m storm_lite.arena
```

Click a preset to run it: reference agents (A*, Q-learning, known model) and our steps (Baseline, + bump,
+ wall dist, + oversample, IMPROVED). Choose imagination horizon, score type, test condition, episodes and speed
first. The baseline runs automatically and every later row shows its change against it. Tabs show the score
formula with live numbers, the loss formulas with learned weights, and prediction accuracy. Keys: Space run,
P pause, N next episode, C clear, 1-4 tabs, Esc quit. Use 20-30 episodes for fair comparisons.

**Play the game**

```powershell
.\.venv\Scripts\python.exe -m storm_lite.play --mode human --layout 0
.\.venv\Scripts\python.exe -m storm_lite.play --mode wm --horizon 1 --layout 2 --results results/full
```

**Reproduce the experiments** (each writes its own folder under `results/`)

```powershell
.\.venv\Scripts\python.exe -m storm_lite.run_experiments --preset full         # initial benchmark and loss variants, ~1 h
.\.venv\Scripts\python.exe -m storm_lite.run_multistep                         # multi-step loss study
.\.venv\Scripts\python.exe -m storm_lite.run_generalization_ablation           # single-change ablation
.\.venv\Scripts\python.exe -m storm_lite.auto_improve                          # validation search and final test, ~3 h
```

**Tests**

```powershell
.\.venv\Scripts\python.exe tests\test_env.py
```

## Project layout

```
storm_lite/
  env.py                          game: layouts, gates, slip, rival, rewards
  astar.py, qlearning.py          reference agents
  data.py                         experience collection
  worldmodel.py                   transformer world model, losses (M0-M3), accuracy metrics
  planner.py                      imagination planners (learned and known model)
  evaluate.py                     shared evaluation loop
  run_experiments.py              initial benchmark and loss variants
  run_multistep.py                multi-step loss study
  run_generalization_ablation.py  single-change ablation (wall errors)
  auto_improve.py                 validation search, ensembles, final test
  run_race_aware.py               race-aware score experiment (stopped early, kept for reference)
  arena.py                        comparison app
  play.py, plots.py               demo and figures
tests/                            sanity tests
results/                          outputs of the runs above (see results/README.md)
docs/                             design notes, progress log, AI disclosure, slide build pipeline
  report/                         final research report (PDF), figures, build scripts
Research Papers/                  the course papers (PDFs)
Presentation/                     the presentation file
```

## Course brief mapping

| Brief | Here |
|---|---|
| Playable game, 3+ object types, 2+ dynamic events | `env.py` (7 cell/entity kinds; gates, slip, rival) |
| Classical planning (A*) | `astar.py` |
| Learning agent with a learning curve | `qlearning.py`, `results/full/figures/q_learning_curve.png` |
| Known-dynamics planner | `planner.py` (`TrueModelPlanner`) |
| Learned world model and imagination planning | `worldmodel.py`, `planner.py` |
| Research-inspired improvement over a baseline | `auto_improve.py`, `run_generalization_ablation.py` |
| Generalization / robustness | conditions: unseen layouts, high slip, fast gates, fast rival |
| Multi-step prediction error | `pred_error.csv` in each results folder |
| Generative-AI disclosure | `docs/AI_DISCLOSURE.md` |

