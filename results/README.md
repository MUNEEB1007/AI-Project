# Results folders

Every folder was written by the script named below. Each has a `summary.md` with the tables used in the report.

| Folder | Produced by | What it holds |
|---|---|---|
| `full/` | `python -m storm_lite.run_experiments --preset full` | Initial benchmark (A*, Q-learning, known-model planner, learned planner at 1/3/5 steps), loss variants M0 / M1 / M2, prediction error, data-size study, trained models |
| `multistep/` | `python -m storm_lite.run_multistep` | Multi-step rollout loss (M3) against the fixed-weight model |
| `multistep_quick/` | same script, quick preset | Smoke-test output only. Do not quote these numbers |
| `ablation_m4/` | `python -m storm_lite.run_generalization_ablation` | Single-change ablation: bump memory, wall-aware distance, oversampling (paired bootstrap CIs) |
| `auto_improve/` | `python -m storm_lite.auto_improve` | Validation search (54 configurations), final test of the selected configurations, trained models, `selection.json` |
| `logs/` | console output of the runs above | Plain-text logs |
| `arena_runs.csv`, `arena_report.md` | `python -m storm_lite.arena` | Log of every run made in the comparison app |

Conventions

- Success = the agent reaches the goal before the rival.
- Test episodes use identical seeds for every method, so comparisons are paired.
- `full/` used 6 episodes per layout; `ablation_m4/` and `auto_improve/` used 100 episodes (train, unseen) or 50 (other conditions) per seed. Compare numbers only within the same folder group.
- The final test in `auto_improve/` was run once after selection on validation episodes.
