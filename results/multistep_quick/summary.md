# Multi-step loss study

Rollout length K=3, 1 seeds, 1 episodes per layout.

## Success rate (mean ± sd over seeds)

| Condition | Horizon | M0 fixed (1-step loss) | M3 multi-step loss |
|---|---|---|---|
| train_layouts | 1-step | 0.00 ± 0.00 (rival wins 1.00) | 0.00 ± 0.00 (rival wins 1.00) |
| train_layouts | 3-step | 0.00 ± 0.00 (rival wins 0.80) | 0.00 ± 0.00 (rival wins 0.80) |
| unseen_layouts | 1-step | 0.00 ± 0.00 (rival wins 1.00) | 0.00 ± 0.00 (rival wins 1.00) |
| unseen_layouts | 3-step | 0.00 ± 0.00 (rival wins 1.00) | 0.00 ± 0.00 (rival wins 1.00) |
| fast_rival | 1-step | 0.00 ± 0.00 (rival wins 1.00) | 0.00 ± 0.00 (rival wins 1.00) |
| fast_rival | 3-step | 0.00 ± 0.00 (rival wins 0.80) | 0.00 ± 0.00 (rival wins 0.80) |

## Prediction error (cells; teacher-forced true actions)

| Mode | Condition | k | Own pos | Rival pos | Obs MSE | Reward MAE |
|---|---|---|---|---|---|---|
| fixed | train_layouts | 1 | 0.946 | 0.984 | 0.0839 | 1.058 |
| fixed | train_layouts | 3 | 1.986 | 2.162 | 0.3034 | 1.058 |
| fixed | train_layouts | 5 | 2.802 | 3.022 | 0.1883 | 1.058 |
| fixed | unseen_layouts | 1 | 1.067 | 0.963 | 0.0823 | 0.873 |
| fixed | unseen_layouts | 3 | 2.124 | 2.134 | 0.2986 | 0.873 |
| fixed | unseen_layouts | 5 | 2.879 | 3.172 | 0.1928 | 0.873 |
| multistep | train_layouts | 1 | 1.026 | 1.129 | 0.0778 | 0.909 |
| multistep | train_layouts | 3 | 2.123 | 2.461 | 0.1847 | 0.909 |
| multistep | train_layouts | 5 | 2.899 | 3.323 | 0.1581 | 0.909 |
| multistep | unseen_layouts | 1 | 1.203 | 1.144 | 0.0757 | 0.845 |
| multistep | unseen_layouts | 3 | 2.380 | 2.542 | 0.1771 | 0.845 |
| multistep | unseen_layouts | 5 | 3.266 | 3.556 | 0.1619 | 0.845 |
