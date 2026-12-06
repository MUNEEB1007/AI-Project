# Multi-step loss study

Rollout length K=3, 3 seeds, 6 episodes per layout.

## Success rate (mean ± sd over seeds)

| Condition | Horizon | M0 fixed (1-step loss) | M3 multi-step loss |
|---|---|---|---|
| train_layouts | 1-step | 0.29 ± 0.03 (rival wins 0.58) | 0.09 ± 0.06 (rival wins 0.83) |
| train_layouts | 3-step | 0.10 ± 0.00 (rival wins 0.74) | 0.01 ± 0.02 (rival wins 0.93) |
| unseen_layouts | 1-step | 0.02 ± 0.02 (rival wins 0.60) | 0.02 ± 0.02 (rival wins 0.56) |
| unseen_layouts | 3-step | 0.02 ± 0.02 (rival wins 0.67) | 0.00 ± 0.00 (rival wins 0.67) |
| fast_rival | 1-step | 0.21 ± 0.04 (rival wins 0.70) | 0.04 ± 0.03 (rival wins 0.87) |
| fast_rival | 3-step | 0.02 ± 0.03 (rival wins 0.89) | 0.02 ± 0.03 (rival wins 0.98) |

## Prediction error (cells; teacher-forced true actions)

| Mode | Condition | k | Own pos | Rival pos | Obs MSE | Reward MAE |
|---|---|---|---|---|---|---|
| fixed | train_layouts | 1 | 0.451 | 0.792 | 0.0117 | 0.485 |
| fixed | train_layouts | 3 | 0.937 | 1.401 | 0.0238 | 0.485 |
| fixed | train_layouts | 5 | 1.275 | 1.807 | 0.0342 | 0.485 |
| fixed | unseen_layouts | 1 | 0.486 | 0.993 | 0.0185 | 0.607 |
| fixed | unseen_layouts | 3 | 0.991 | 2.038 | 0.0345 | 0.607 |
| fixed | unseen_layouts | 5 | 1.346 | 2.838 | 0.0464 | 0.607 |
| multistep | train_layouts | 1 | 0.486 | 0.799 | 0.0124 | 0.531 |
| multistep | train_layouts | 3 | 0.953 | 1.329 | 0.0208 | 0.531 |
| multistep | train_layouts | 5 | 1.248 | 1.700 | 0.0279 | 0.531 |
| multistep | unseen_layouts | 1 | 0.505 | 1.049 | 0.0199 | 0.658 |
| multistep | unseen_layouts | 3 | 0.987 | 2.143 | 0.0380 | 0.658 |
| multistep | unseen_layouts | 5 | 1.308 | 2.939 | 0.0496 | 0.658 |
