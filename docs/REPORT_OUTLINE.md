# Report outline (6-10 pages, research-paper format)

Fill each section from `docs/DESIGN.md` and `results/full/summary.md`.

1. **Abstract** - problem, STORM-Lite model, our contribution (multi-horizon goal-aware imagination), 2-3 headline numbers.
2. **Introduction** - why world models; research question; contributions.
3. **Related work** - STORM (main), DreamerV3, HarmonyDream, DIAMOND (one paragraph each: problem, idea, limitation).
4. **Game environment and problem formulation** - states, actions, observations, rewards, dynamics, the two dynamic events.
5. **State representation and world-model architecture** - the 10-d vector, transformer, loss, simplifications vs STORM (table in DESIGN.md section 2).
6. **Learning agent and planning methodology** - Q-learning; imagination planner; goal-aware score; 1-step vs 3/5-step.
7. **Benchmarks and research adaptation** - A*, Q-learning, true-model planner; clearly say *simplified research-inspired adaptation, not a full reproduction*.
8. **Experimental setup** - layouts, seeds, episodes, conditions, metrics.
9. **Results** - tables from `summary.md`; figures: `q_learning_curve`, `success_by_method`, `horizon_study`, `multistep_error`, `error_vs_success`.
10. **Discussion and limitations** - did depth help? did the goal term help? did accuracy predict success? generalisation; cost.
11. **Proposed improvement and future work** - ensembles / uncertainty (PETS-style), HarmonyDream-style loss balancing, stochastic latents, larger maps.
12. **Conclusion**
13. **References** - STORM, DreamerV3, HarmonyDream, DIAMOND, Q-learning (Watkins), A* (Hart et al.), PyTorch, Gymnasium, Pygame (verify each).

## Presentation (10-15 min)
Problem (1) - game (1) - architecture diagram (1) - agents (1) - contribution (1) - results (3) - generalisation (1) - limitations (1) - live demo (3 min).

## Demo script
1. `play --mode human` for 20 s: explain key, door, gates, traps.
2. Show `q_learning_curve.png` rising; run `--mode q` on a training layout, then an unseen layout (fails).
3. `--mode wm --horizon 3`: point at the cyan imagined path and predicted vs true reward.
4. Show the results table and the horizon study.
