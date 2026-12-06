# Arena runs

| # | Run | Test on | Episodes | Success | Rival wins | Avg reward | Steps | ms/step | Delta success vs baseline |
|---|---|---|---|---|---|---|---|---|---|
| 1 | M1 HarmonyDream-style · 1-step · goal-aware | train layouts | 10 | 0.30 | 0.70 | -4.40 | 26.0 | 3.4 | baseline |
| 2 | OH+DIV one-hot + 50 layouts · 1-step · goal-aware + wall-dist | train layouts | 10 | 0.50 | 0.50 | 0.79 | 20.1 | 3.6 | +20.0 pp |
| 3 | OH+DIV one-hot + 50 layouts · 1-step · goal-aware + wall-dist | train layouts | 10 | 0.50 | 0.50 | 0.79 | 20.1 | 3.5 | +20.0 pp |

Delta = success rate of the run minus the baseline run with the same test condition and episodes.
