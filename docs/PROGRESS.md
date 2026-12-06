# Progress log

## Day 1 (2026-11-15)
- Installed Python 3.12.10 (user scope) and created `.venv` with numpy, pandas, matplotlib,
  gymnasium, pygame, tensorboard, torch 2.x (CPU build). Python 3.15 on the machine was
  too new for PyTorch, hence 3.12.
- Built: environment (`env.py`), A* (`astar.py`), Q-learning (`qlearning.py`), data collection,
  transformer world model, imagination planners, evaluation loop, experiment runner, plots, Pygame demo.
- Sanity checks passed: layouts reproducible, environment deterministic given a seed, A* solves
  100% of layouts without slip (90% with slip 0.1).

### Early observations (preliminary, small samples, will be superseded by the full run)
| Check | Result |
|---|---|
| Q-learning, 7,500 training episodes, training layouts | ~94% success; 0% on unseen layouts |
| World model, 20k transitions, 40 epochs | 1-step position error ~0.39 cells, 3-step ~0.87, 5-step ~1.19 |
| WM planner, 20 episodes, goal-aware | H=1: 45%, H=3: 70%, H=5: 35% success |
| True-model planner H=3 | ~95% success |
| Planning cost | H=1 ~7 ms, H=3 ~23 ms, H=5 ~220 ms per step |

These are single runs with 20 episodes; do not quote them in the report. H=5 being worse than H=3
is plausible: compounding model error (see multi-step error) outweighs the benefit of deeper lookahead.

- Quick preset ran end to end (about 10 min): all CSVs, 5 figures and summary.md were produced; headless
  Pygame draw and `tests/test_env.py` pass. Quick-preset numbers are tiny-data smoke-test values, ignore them.
- Started `--preset full` (log: `results/logs/full_log.txt`, outputs: `results/full/`).

## Day 1, later: made the game multi-agent
- Added a scripted rival agent B (race to the goal, blocking, shared key/door, random pauses and moves).
  Observation grew from 10 to 13 numbers (rival position and key). Q-learning state got a coarse rival view,
  A* ignores the rival, the true-model planner simulates a deterministic rival. Added the "fast_rival"
  generalisation condition, the rival-win rate metric and rival-position prediction error.
- Sanity check (30 episodes): A* 0.57 success / 0.37 rival wins; true-model 3-step 0.60 / 0.20; with slip
  and rival off both solve 100%. The race is competitive.
- Old single-agent results were deleted; everything below this line up to the next heading is the
  SINGLE-AGENT history, kept only as notes (numbers will differ now). Re-run `--preset full` for current results.

## Multi-agent full run finished (results/full/summary.md; 3 seeds, 6 episodes per layout, 60 epochs)
Train layouts, success / rival-win: A* 0.57 / 0.37, Q-learning 0.21 / 0.76, True-model 3-step 0.60 / 0.20,
WM 1-step goal-aware 0.29 / 0.58, WM 3-step goal-aware 0.10 / 0.74, WM 5-step goal-aware 0.03 / 0.90,
reward-only variants ~0.00. Unseen layouts: A* 0.43, True-model 0.33, WM 1-step 0.02, Q-learning 0.00.
Findings:
- The race is hard: even A* (ignores rival) wins 57%; the true-model planner (which simulates the rival) is best at 0.60.
- Goal-aware scoring is still essential (reward-only ~0.00).
- Deeper lookahead did NOT help the learned model (1-step 0.29 > 3-step 0.10 > 5-step 0.03). Hypothesis not supported yet.
  With the true model, deeper lookahead works, so the cause is the learned model, not the planner.
- Prediction error grows with horizon (own position 0.45 / 0.94 / 1.28 cells at k = 1 / 3 / 5; rival 0.79 / 1.40 / 1.81).
  The rival is harder to predict than the agent itself, and error is worse on unseen layouts.
- One-step reward MAE is large (0.49) because the "rival wins" -10 event is hard to predict from observations.
- Q-learning (0.21) is probably under-trained: only 2,000 episodes per layout (12 s per seed); its state is 6x larger than before.
  Fix is cheap: train longer.
- Data-size study is noisy and non-monotone (success 0.00 / 0.13 / 0.03 for 1k / 5k / 20k); state error alone does not
  predict decision quality. Needs more episodes per setting to be trustworthy.
- "Q-learning sample efficiency" shows None because Q-learning never reached 50% training success.

## Built the loss-balancing study (M0 / M1 / M2)
- `worldmodel.train_world_model(loss_mode=...)`: `fixed`, `harmony2` (HarmonyDream-style, 2 tasks), `harmony3` (ours, adds a rival task).
  Smoke test: all three train; with a tiny run both harmony modes had lower 1-step and 3-step error than fixed (not a result, 4 epochs).
- `run_experiments` now trains all three modes per seed on the same data, evaluates 1-step and 3-step goal-aware planners for each
  (names end in -H2 / -H3 for M1 / M2), and writes `loss_mode_comparison.png` plus a loss-mode table in `summary.md`.
- Q-learning now trains 8,000 episodes per layout (was 2,000) for a fairer baseline.
- Full run started; the previous multi-agent results (single loss mode) are summarised above and were overwritten.

## Loss-mode full run finished (81 min; results/full/summary.md; 3 seeds, 60 epochs)
Success, train layouts (1-step / 3-step): M0 fixed 0.29 / 0.10, M1 HarmonyDream-style 0.19 / 0.04, M2 ours 0.16 / 0.04.
Q-learning with 8,000 episodes per layout: 0.38 (was 0.21). A* 0.57, true-model 0.60.
- Prediction error is nearly identical across modes. M2 lowers rival position error a little
  (k=1: 0.79 -> 0.73; k=3: 1.40 -> 1.28; k=5: 1.81 -> 1.67 cells) but own-position error is slightly worse (0.451 -> 0.464),
  and reward MAE is worse for M1/M2 (0.49 -> 0.55 / 0.59). On unseen layouts M2 is not better.
- Planning: neither M1 nor M2 beat the fixed baseline (differences are within seed noise, 3 seeds x 30 episodes). Hypothesis NOT supported.
- Learned weights: reward+done gets the largest weight (~7-9), rival task ~2.5-3.1, obs ~1.4-1.6. The harmonizer does shift weight
  toward reward and rival, which is a descriptive finding, but it did not translate into better planning.
- Data-size study (2 seeds): 3-step error 1.08 / 0.96 / 0.94 cells, success 0.00 / 0.13 / 0.02: accuracy gains are small and success is non-monotone.
- 3-step planning is still worse than 1-step for every learned model; true-model 3-step is best, so the learned model is the bottleneck.

## Multi-step rollout loss (M3, K=3) finished (results/multistep/summary.md; 3 seeds, same data as M0)
- Prediction: obs MSE improves at k=3/5 (0.0238 -> 0.0208, 0.0342 -> 0.0279) and rival error a little (1.40 -> 1.33, 1.81 -> 1.70),
  but own-position error is essentially unchanged (0.94 -> 0.95; 1.28 -> 1.25) and 1-step error / reward MAE are worse.
- Planning got WORSE: train layouts 1-step 0.29 -> 0.09, 3-step 0.10 -> 0.01; fast_rival 0.21 -> 0.04. Unseen layouts unchanged (~0.02).
- Hypothesis (multi-step loss makes deeper planning work) NOT supported. Slightly better multi-step MSE did not translate into better decisions.
- Three variants (M1, M2, M3) have now failed to beat the fixed baseline; the bottleneck looks like data/coverage and the rival's
  randomness, not the loss weighting. Untested: ensemble/uncertainty penalty, stochastic head, more or more targeted data.

## Stage 1 ablation finished: fixing wall bumps (results/ablation_m4/summary.md; 3 seeds, identical episodes, paired bootstrap CIs)
Diagnosis that motivated it: the baseline (M1) wastes 28-38% of its steps without moving, mostly walking into walls; the model predicts a move through a
wall in 55.5% of wall-facing transitions (offline check), and 66% of blocked steps repeat the previous blocked choice.
H = 1, success on train layouts / unseen layouts (baseline V0: 0.190 / 0.020):
- V1 + bump memory: 0.263 / 0.027 (train +0.073 *, unseen n.s.); wasted steps 28% -> 15%.
- V2 + wall-aware distance (uses the KNOWN map for the distance heuristic): 0.357 / 0.137 (train +0.167 *, unseen +0.117 *; significant in all 5 conditions).
- V12 (V1 + V2): 0.323 / 0.110. V3 (oversampled training data): 0.280 / 0.033. V4 (V3 + V1 + V2): 0.310 / 0.080.
- References: M0 0.283 / 0.027, Q-learning 0.350 / 0.000, A* 0.600 / 0.480, known-model 3-step 0.570 / 0.440.
- H = 3 stays poor (V0 0.047; best V12 0.130 train). The learned agent still does not reach A* or the known-model planner; unseen layouts remain weak.
Interpretation: most of the gain comes from a planner-side change that gives the planner the known map for the distance (not learning), so it must be
reported as such. Bump memory and oversampling help a little on training layouts. The overnight search (results/auto_improve/) tests better model inputs,
more layouts and an ensemble on top of this.

## World-Model Arena (comparison app)
- `storm_lite/arena.py`: mouse-driven Pygame app. The baseline (M1 HarmonyDream-style, 1-step, goal-aware) runs first; any method, loss variant,
  horizon, score type, test condition and episode count can then be chosen and run. Results table shows the delta vs the baseline run with the same
  condition and episodes (same layouts and seeds as the offline benchmark). Tabs show the planner score with live numbers, the loss formulas with the
  learned weights and a worked example, and the prediction-accuracy table. Also fills the demo gap: predicted vs actual next cell and reward are shown live.
- `planner.py`: planners now record their top-3 candidate sequences (`last_candidates`) for the math view; behaviour is unchanged.
- Headless self-test `docs/arena_selftest.py` (runs the baseline plus other configurations and saves screenshots to `docs/arena_shots/`). Small
  self-test runs (5 episodes) are noisy and are not results.

## Single-agent full run (superseded)
Train layouts, success rate: A* 0.90, Q-learning 0.93, True-model 3-step 0.93, WM 1-step reward-only 0.01,
WM 1-step goal-aware 0.59, WM 3-step reward-only 0.02, WM 3-step goal-aware 0.43 (sd 0.32 over seeds), WM 5-step goal-aware 0.10.
Unseen layouts: A* 0.93, Q-learning 0.00, WM 1-step goal 0.18, WM 3-step goal 0.18.
Findings so far:
- The goal-aware score is what makes the learned-model planner work (0.01 -> 0.59 at H=1).
- Deeper lookahead did NOT help in this run: 3-step <= 1-step, 5-step worst. The hypothesis is not
  supported yet; model error compounds with horizon (position error 0.39 / 0.86 / 1.19 cells at k = 1 / 3 / 5).
- With the true model, 3-step reaches 0.93, so the planner is fine and the learned model is the bottleneck.
- Q-learning matches A* on training layouts but fails (0.00) on unseen layouts; the WM planners transfer partially (0.18).
- Data-size study: 3-step position error is almost the same at 5k and 20k transitions (0.94 vs 0.91)
  but success jumps 0.10 -> 0.63, so state-prediction error alone does not predict decision quality.

## TODO
- [ ] Run `--preset full` (about 1 hour) and read `results/full/summary.md`.
- [ ] Write the report from `docs/REPORT_OUTLINE.md`; verify all citations.
- [ ] Prepare slides and rehearse the demo.

## Overnight autonomous search finished (results/auto_improve/summary.md; 54 configs on validation, test run once)
Selection used validation episodes only (train layouts 0-4 with other seeds, held-out layouts 50-54); test = same episodes as Stage 1. Selection bias disclosed.
Best learned model: `oh_over4_div` = one-hot neighbour-cell input + blocked/rare transitions oversampled 4x + trained on 50 layouts (3 seeds). With H=1, goal-aware score, known-map BFS distance:
- No rule filter: train 0.580 / unseen 0.427 / high slip 0.353 / fast gates 0.580 / fast rival 0.313 (baseline V0: 0.190 / 0.020 / 0.140 / 0.167 / 0.127). All paired CIs vs V0 exclude 0.
- With rule filter (forbid action the observation shows is blocked): train 0.577 / unseen 0.367 (not better on unseen; wasted steps 2%).
- References: A* 0.600 / 0.480, known-model 3-step 0.570 / 0.440. The learned agent now matches them on train layouts and is close on unseen.
- Collision physics: wall-facing moves wrongly predicted as moves 55.5% (base) -> 1.0% (oh_over4_div). This is the mechanism.
- Ensembles (K=3) and uncertainty penalty did not beat the single model on validation. 3-step planning still worse than 1-step (val 0.38).
- Caveats to report: (1) bfs distance uses the KNOWN map; (2) purely learned config (no bfs, no mask) selected on validation was only base + bump (0.263 / 0.027), so the big gain needs the known-map distance;
  (3) the validation winner is optimistically biased; (4) component attribution (input encoding vs oversampling vs 50 layouts) is not separated beyond the validation table.

