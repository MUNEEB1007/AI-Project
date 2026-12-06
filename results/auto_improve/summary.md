# Autonomous improvement search (results/auto_improve)

Protocol: all choices were made on validation episodes (layouts 0-4 with other episode seeds, and held-out layouts 50-54). The test below (standard conditions, episode seeds 12345+, the same episodes as Stage 1) was run once for the selected configurations. **54 configurations were evaluated on validation** (all listed in validation.csv), so the selected configuration benefits from selection on validation; the test numbers are on different episodes. `bfs` = known-map shortest-path distance in the score; `mask` = rule filter that forbids a first action the observation shows to be blocked; `bump` = do not repeat a just-failed move; `lu` = ensemble uncertainty weight; model `oh` = one-hot neighbour input encoding; `over4` = blocked/rare transitions oversampled 4x; `div` = trained on 50 layouts; `ens:` = K=3 ensemble.

## Top validation configurations

| rank | config | validation objective | val-train | val-unseen | wasted steps | ms/step |
|---|---|---|---|---|---|---|
| 1 | oh_over4_div/H1/b0f1m1/lu0.0 | 0.717 | 0.587 | 0.847 | 2% | 3.1 |
| 2 | ens:oh_over4_div/H1/b0f1m1/lu1.0 | 0.710 | 0.573 | 0.847 | 2% | 7.4 |
| 3 | ens:oh_over4_div/H1/b0f1m1/lu0.0 | 0.707 | 0.567 | 0.847 | 2% | 7.3 |
| 4 | ens:oh_over4_div/H1/b0f1m1/lu0.5 | 0.707 | 0.573 | 0.840 | 2% | 7.4 |
| 5 | oh_over4_div/H1/b0f1m0/lu0.0 | 0.687 | 0.553 | 0.820 | 10% | 3.0 |
| 6 | oh/H1/b0f1m1/lu0.0 | 0.680 | 0.580 | 0.780 | 2% | 3.4 |
| 7 | ens:oh_over4_div/H1/b0f1m1/lu2.0 | 0.677 | 0.553 | 0.800 | 2% | 7.1 |
| 8 | oh_over4_div/H1/b1f1m1/lu0.0 | 0.673 | 0.560 | 0.787 | 2% | 3.1 |
| 9 | oh/H1/b0f1m0/lu0.0 | 0.657 | 0.587 | 0.727 | 14% | 3.3 |
| 10 | oh/H1/b1f1m1/lu0.0 | 0.640 | 0.547 | 0.733 | 2% | 3.5 |
| 11 | oh_over4/H1/b0f1m1/lu0.0 | 0.620 | 0.567 | 0.673 | 2% | 3.1 |
| 12 | oh_over4/H1/b1f1m1/lu0.0 | 0.583 | 0.527 | 0.640 | 2% | 3.1 |

## Selected configurations

- **best overall**: `oh_over4_div/H1/b0f1m1/lu0.0` (validation objective 0.717)
- **best without rule filter**: `oh_over4_div/H1/b0f1m0/lu0.0` (validation objective 0.687)
- **best purely learned (no rule filter, no known-map distance)**: `base/H1/b1f0m0/lu0.0` (validation objective 0.250)

## Test results: success / average reward

| Method | H | train layouts | unseen layouts | high slip | fast gates | fast rival | gap (unseen - train) | wasted steps (train) | rival wins (train) | ms/step |
|---|---|---|---|---|---|---|---|---|---|---|
| V0 baseline | 1 | 0.190 / -5.97 | 0.020 / -9.11 | 0.140 / -6.53 | 0.167 / -6.43 | 0.127 / -6.95 | -0.170 | 28% | 0.70 | 3.2 |
| V1 +bump memory | 1 | 0.263 / -4.14 | 0.027 / -8.59 | 0.180 / -5.77 | 0.253 / -4.36 | 0.073 / -8.28 | -0.237 | 15% | 0.60 | 3.2 |
| V2 +wall-aware dist | 1 | 0.357 / -2.17 | 0.137 / -6.74 | 0.220 / -5.11 | 0.413 / -0.85 | 0.193 / -5.01 | -0.220 | 14% | 0.57 | 3.6 |
| V12 +bump +wall-aware | 1 | 0.323 / -3.01 | 0.110 / -7.53 | 0.167 / -6.50 | 0.387 / -1.50 | 0.140 / -6.40 | -0.213 | 10% | 0.59 | 3.5 |
| V3 +oversampling | 1 | 0.280 / -3.65 | 0.033 / -9.19 | 0.193 / -5.62 | 0.240 / -4.37 | 0.153 / -6.42 | -0.247 | 24% | 0.56 | 3.1 |
| V4 all three | 1 | 0.310 / -3.27 | 0.080 / -7.52 | 0.200 / -5.78 | 0.273 / -3.99 | 0.173 / -6.14 | -0.230 | 10% | 0.59 | 3.6 |
| M0 fixed (old baseline) | 1 | 0.283 / -3.79 | 0.027 / -9.07 | 0.207 / -5.41 | 0.260 / -4.51 | 0.207 / -5.34 | -0.257 | 25% | 0.60 | 3.2 |
| Q-learning | - | 0.350 / -2.61 | 0.000 / -11.33 | 0.220 / -5.11 | 0.307 / -3.61 | 0.320 / -3.25 | -0.350 | 15% | 0.60 | 0.0 |
| A* | - | 0.600 / +2.89 | 0.480 / +0.42 | 0.380 / -2.02 | 0.580 / +2.67 | 0.420 / -0.88 | -0.120 | 11% | 0.36 | 0.5 |
| Known model (3-step) | 3 | 0.570 / +3.42 | 0.440 / +0.75 | 0.420 / +0.07 | 0.600 / +4.18 | 0.480 / +1.40 | -0.130 | 8% | 0.20 | 5.5 |
| **SELECTED base/H1/b1f0m0/lu0.0** (best purely learned (no rule filter, no known-map distance)) | 1 | 0.263 / -4.14 | 0.027 / -8.59 | 0.180 / -5.77 | 0.253 / -4.36 | 0.073 / -8.28 | -0.237 | 15% | 0.60 | 2.9 |
| **SELECTED oh_over4_div/H1/b0f1m0/lu0.0** (best without rule filter) | 1 | 0.580 / +2.53 | 0.427 / -0.76 | 0.353 / -2.28 | 0.580 / +2.60 | 0.313 / -2.92 | -0.153 | 7% | 0.40 | 2.9 |
| **SELECTED oh_over4_div/H1/b0f1m1/lu0.0** (best overall) | 1 | 0.577 / +2.45 | 0.367 / -1.59 | 0.353 / -2.04 | 0.580 / +2.66 | 0.427 / -0.54 | -0.210 | 2% | 0.40 | 3.1 |

## Paired change vs V0 baseline (success rate, 95% bootstrap CI; * = interval excludes 0)

| Selected config | H | train layouts | unseen layouts | high slip | fast gates | fast rival |
|---|---|---|---|---|---|---|
| SELECTED base/H1/b1f0m0/lu0.0 | 1 | +0.073 [+0.023, +0.120] * | +0.007 [-0.017, +0.030] | +0.040 [-0.020, +0.100] | +0.087 [+0.020, +0.160] * | -0.053 [-0.107, +0.000] |
| SELECTED oh_over4_div/H1/b0f1m0/lu0.0 | 1 | +0.390 [+0.333, +0.443] * | +0.407 [+0.350, +0.467] * | +0.213 [+0.140, +0.293] * | +0.413 [+0.333, +0.493] * | +0.187 [+0.120, +0.260] * |
| SELECTED oh_over4_div/H1/b0f1m1/lu0.0 | 1 | +0.387 [+0.330, +0.440] * | +0.347 [+0.293, +0.403] * | +0.213 [+0.140, +0.293] * | +0.413 [+0.333, +0.493] * | +0.300 [+0.220, +0.380] * |

## Collision physics of each trained model (train-layout data)

| model | wall-facing transitions wrongly predicted as a move | free transitions with correct move/stay |
|---|---|---|
| base (seed 0) | 55.5% | 96.3% |
| div_over4 (seed 0) | 14.0% | 91.2% |
| oh (seed 0) | 9.0% | 98.1% |
| oh_over4 (seed 0) | 4.9% | 95.6% |
| oh_over4_div (seed 0) | 1.0% | 97.6% |
| over4 (seed 0) | 31.6% | 90.2% |
