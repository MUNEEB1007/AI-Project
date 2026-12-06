# Results summary

Q-learning sample efficiency (env steps to reach 50% training success): [None, None, None]


## Condition: train_layouts

| Method | Success rate | Rival-win rate | Avg reward | Avg steps | Avg steps (successes) | ms/step |
|---|---|---|---|---|---|---|
| A* | 0.57 ± 0.00 | 0.37 | 2.49 | 19.1 | 20.7 | 1.7 |
| Q-learning | 0.38 ± 0.02 | 0.60 | -2.24 | 22.6 | 24.5 | 0.1 |
| TrueModel-3step | 0.60 ± 0.00 | 0.20 | 3.87 | 18.7 | 19.9 | 16.9 |
| WM-1step-reward | 0.00 ± 0.00 | 0.92 | -11.76 | 26.1 | nan | 4.3 |
| WM-1step-goal | 0.29 ± 0.04 | 0.58 | -3.59 | 23.3 | 25.1 | 5.2 |
| WM-3step-reward | 0.00 ± 0.00 | 0.94 | -11.74 | 26.4 | nan | 17.0 |
| WM-3step-goal | 0.10 ± 0.00 | 0.74 | -8.06 | 25.1 | 25.1 | 17.7 |
| WM-5step-goal | 0.03 ± 0.00 | 0.90 | -10.40 | 26.0 | 36.0 | 141.1 |
| WM-1step-goal-H2 | 0.19 ± 0.04 | 0.69 | -6.06 | 25.2 | 29.0 | 5.1 |
| WM-3step-goal-H2 | 0.04 ± 0.08 | 0.78 | -8.96 | 26.3 | 30.5 | 17.7 |
| WM-1step-goal-H3 | 0.16 ± 0.10 | 0.74 | -6.94 | 25.8 | 22.8 | 5.2 |
| WM-3step-goal-H3 | 0.04 ± 0.08 | 0.89 | -10.10 | 26.8 | 32.2 | 17.7 |

## Condition: unseen_layouts

| Method | Success rate | Rival-win rate | Avg reward | Avg steps | Avg steps (successes) | ms/step |
|---|---|---|---|---|---|---|
| A* | 0.43 ± 0.00 | 0.30 | -0.42 | 30.5 | 33.2 | 2.1 |
| Q-learning | 0.00 ± 0.00 | 0.83 | -11.40 | 23.7 | nan | 0.1 |
| TrueModel-3step | 0.33 ± 0.00 | 0.30 | -1.20 | 23.0 | 21.9 | 16.1 |
| WM-1step-reward | 0.00 ± 0.00 | 0.94 | -12.01 | 25.3 | nan | 4.3 |
| WM-1step-goal | 0.02 ± 0.02 | 0.60 | -9.27 | 32.3 | 35.5 | 5.1 |
| WM-3step-reward | 0.00 ± 0.00 | 0.91 | -11.77 | 25.3 | nan | 16.8 |
| WM-3step-goal | 0.02 ± 0.02 | 0.67 | -9.69 | 28.9 | 37.5 | 17.5 |
| WM-5step-goal | 0.00 ± 0.00 | 0.73 | -10.65 | 26.5 | nan | 140.5 |
| WM-1step-goal-H2 | 0.03 ± 0.03 | 0.59 | -8.94 | 27.8 | 62.2 | 5.2 |
| WM-3step-goal-H2 | 0.00 ± 0.00 | 0.67 | -9.80 | 26.2 | nan | 17.8 |
| WM-1step-goal-H3 | 0.01 ± 0.02 | 0.60 | -9.80 | 34.1 | 23.0 | 5.1 |
| WM-3step-goal-H3 | 0.01 ± 0.02 | 0.60 | -9.67 | 27.0 | 55.0 | 17.7 |

## Condition: high_slip

| Method | Success rate | Rival-win rate | Avg reward | Avg steps | Avg steps (successes) | ms/step |
|---|---|---|---|---|---|---|
| A* | 0.37 ± 0.00 | 0.57 | -2.08 | 21.5 | 22.4 | 1.1 |
| Q-learning | 0.17 ± 0.03 | 0.69 | -6.18 | 22.5 | 27.1 | 0.1 |
| TrueModel-3step | 0.43 ± 0.00 | 0.43 | -0.31 | 21.1 | 24.0 | 13.4 |
| WM-1step-reward | 0.00 ± 0.00 | 0.84 | -11.19 | 25.0 | nan | 4.3 |
| WM-1step-goal | 0.19 ± 0.08 | 0.64 | -5.82 | 23.8 | 30.6 | 5.1 |
| WM-3step-reward | 0.00 ± 0.00 | 0.91 | -11.46 | 25.7 | nan | 17.1 |
| WM-3step-goal | 0.03 ± 0.03 | 0.80 | -9.33 | 24.3 | 42.8 | 17.6 |
| WM-1step-goal-H2 | 0.16 ± 0.05 | 0.64 | -6.31 | 23.4 | 27.4 | 5.3 |
| WM-3step-goal-H2 | 0.04 ± 0.02 | 0.82 | -9.33 | 24.0 | 34.0 | 17.6 |
| WM-1step-goal-H3 | 0.08 ± 0.05 | 0.78 | -8.44 | 24.5 | 33.6 | 5.2 |
| WM-3step-goal-H3 | 0.00 ± 0.00 | 0.87 | -10.71 | 26.0 | nan | 17.6 |

## Condition: fast_gates

| Method | Success rate | Rival-win rate | Avg reward | Avg steps | Avg steps (successes) | ms/step |
|---|---|---|---|---|---|---|
| A* | 0.57 ± 0.00 | 0.37 | 2.50 | 19.0 | 20.5 | 1.0 |
| Q-learning | 0.29 ± 0.13 | 0.61 | -3.81 | 23.3 | 27.7 | 0.1 |
| TrueModel-3step | 0.60 ± 0.00 | 0.23 | 3.68 | 18.8 | 19.8 | 13.9 |
| WM-1step-reward | 0.00 ± 0.00 | 0.77 | -10.90 | 25.9 | nan | 4.3 |
| WM-1step-goal | 0.23 ± 0.06 | 0.71 | -5.16 | 23.0 | 25.2 | 5.2 |
| WM-3step-reward | 0.00 ± 0.00 | 0.94 | -11.77 | 26.0 | nan | 16.9 |
| WM-3step-goal | 0.10 ± 0.07 | 0.81 | -8.28 | 25.1 | 27.3 | 18.2 |
| WM-1step-goal-H2 | 0.16 ± 0.04 | 0.68 | -6.52 | 24.6 | 22.4 | 5.2 |
| WM-3step-goal-H2 | 0.04 ± 0.08 | 0.80 | -9.20 | 25.9 | 31.2 | 17.8 |
| WM-1step-goal-H3 | 0.17 ± 0.07 | 0.71 | -6.71 | 26.6 | 24.9 | 5.4 |
| WM-3step-goal-H3 | 0.00 ± 0.00 | 0.87 | -10.70 | 25.2 | nan | 17.8 |

## Condition: fast_rival

| Method | Success rate | Rival-win rate | Avg reward | Avg steps | Avg steps (successes) | ms/step |
|---|---|---|---|---|---|---|
| A* | 0.37 ± 0.00 | 0.57 | -1.94 | 23.1 | 20.5 | 1.2 |
| Q-learning | 0.31 ± 0.02 | 0.67 | -3.43 | 16.9 | 21.0 | 0.1 |
| TrueModel-3step | 0.57 ± 0.00 | 0.33 | 2.98 | 15.9 | 18.5 | 13.2 |
| WM-1step-reward | 0.00 ± 0.00 | 0.93 | -11.16 | 18.9 | nan | 4.3 |
| WM-1step-goal | 0.21 ± 0.05 | 0.70 | -5.25 | 20.8 | 25.4 | 5.2 |
| WM-3step-reward | 0.00 ± 0.00 | 0.99 | -11.36 | 18.3 | nan | 16.7 |
| WM-3step-goal | 0.02 ± 0.04 | 0.89 | -9.30 | 17.9 | 26.0 | 17.6 |
| WM-1step-goal-H2 | 0.10 ± 0.03 | 0.84 | -7.65 | 19.5 | 29.3 | 5.2 |
| WM-3step-goal-H2 | 0.06 ± 0.10 | 0.84 | -8.59 | 20.3 | 28.4 | 18.8 |
| WM-1step-goal-H3 | 0.07 ± 0.06 | 0.87 | -8.25 | 17.7 | 21.5 | 5.2 |
| WM-3step-goal-H3 | 0.02 ± 0.04 | 0.91 | -9.74 | 17.9 | 25.0 | 17.9 |

## Loss-mode study (success rate, mean over seeds)

| Condition | Horizon | M0 fixed | M1 HarmonyDream | M2 ours (3 tasks) |
|---|---|---|---|---|
| train_layouts | 1-step | 0.29 | 0.19 | 0.16 |
| train_layouts | 3-step | 0.10 | 0.04 | 0.04 |
| unseen_layouts | 1-step | 0.02 | 0.03 | 0.01 |
| unseen_layouts | 3-step | 0.02 | 0.00 | 0.01 |
| fast_rival | 1-step | 0.21 | 0.10 | 0.07 |
| fast_rival | 3-step | 0.02 | 0.06 | 0.02 |

## World-model prediction error (teacher-forced true actions)

| Loss mode | Condition | k | Own position error (cells) | Rival position error (cells) | Key/door flag acc. | Obs MSE | Reward MAE (1-step) |
|---|---|---|---|---|---|---|---|
| M0 fixed weights | train_layouts | 1 | 0.451 | 0.792 | 0.986 | 0.0117 | 0.485 |
| M0 fixed weights | train_layouts | 3 | 0.937 | 1.401 | 0.942 | 0.0238 | 0.485 |
| M0 fixed weights | train_layouts | 5 | 1.275 | 1.807 | 0.900 | 0.0342 | 0.485 |
| M0 fixed weights | unseen_layouts | 1 | 0.486 | 0.993 | 0.969 | 0.0185 | 0.607 |
| M0 fixed weights | unseen_layouts | 3 | 0.991 | 2.038 | 0.913 | 0.0345 | 0.607 |
| M0 fixed weights | unseen_layouts | 5 | 1.346 | 2.838 | 0.878 | 0.0464 | 0.607 |
| M1 HarmonyDream (obs, reward) | train_layouts | 1 | 0.453 | 0.785 | 0.988 | 0.0115 | 0.546 |
| M1 HarmonyDream (obs, reward) | train_layouts | 3 | 0.940 | 1.388 | 0.945 | 0.0237 | 0.546 |
| M1 HarmonyDream (obs, reward) | train_layouts | 5 | 1.269 | 1.810 | 0.901 | 0.0342 | 0.546 |
| M1 HarmonyDream (obs, reward) | unseen_layouts | 1 | 0.484 | 1.005 | 0.956 | 0.0203 | 0.669 |
| M1 HarmonyDream (obs, reward) | unseen_layouts | 3 | 0.981 | 2.094 | 0.903 | 0.0367 | 0.669 |
| M1 HarmonyDream (obs, reward) | unseen_layouts | 5 | 1.323 | 2.960 | 0.868 | 0.0495 | 0.669 |
| M2 ours (obs, reward, rival) | train_layouts | 1 | 0.464 | 0.733 | 0.986 | 0.0118 | 0.589 |
| M2 ours (obs, reward, rival) | train_layouts | 3 | 0.962 | 1.280 | 0.940 | 0.0239 | 0.589 |
| M2 ours (obs, reward, rival) | train_layouts | 5 | 1.314 | 1.671 | 0.900 | 0.0346 | 0.589 |
| M2 ours (obs, reward, rival) | unseen_layouts | 1 | 0.501 | 1.031 | 0.963 | 0.0204 | 0.718 |
| M2 ours (obs, reward, rival) | unseen_layouts | 3 | 1.013 | 2.142 | 0.904 | 0.0392 | 0.718 |
| M2 ours (obs, reward, rival) | unseen_layouts | 5 | 1.395 | 3.007 | 0.860 | 0.0543 | 0.718 |

World-model training: mean 241 s per model, 20000 transitions.

Learned task weights 1/sigma (harmony2: obs, reward+done; harmony3: own obs, reward+done, rival):

- harmony2, seed 0: 1.571 8.737
- harmony3, seed 0: 1.474 8.006 2.553
- harmony2, seed 1: 1.607 9.211
- harmony3, seed 1: 1.423 7.165 3.145
- harmony2, seed 2: 1.607 8.434
- harmony3, seed 2: 1.502 6.677 2.762


## Does a more accurate model plan better? (data-size study, 3-step goal-aware)

| Transitions | 1-step pos. err | 3-step pos. err | Reward MAE | Success rate |
|---|---|---|---|---|
| 1000 | 0.544 | 1.083 | 1.067 | 0.00 |
| 5000 | 0.468 | 0.957 | 0.703 | 0.13 |
| 20000 | 0.454 | 0.937 | 0.507 | 0.02 |
