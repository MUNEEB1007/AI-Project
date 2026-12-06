# Stage 1 ablation: fixing wall bumps (results/ablation_m4)

Base model: M1 (HarmonyDream-style). Identical episodes for every row. Success = reached the goal first. Seeds: [0, 1, 2]. Episodes per condition and seed: train_layouts: 100, unseen_layouts: 100, high_slip: 50, fast_gates: 50, fast_rival: 50.

V0 = baseline; V1 = +bump memory (planner); V2 = +wall-aware distance on the known map (planner); V12 = both; V3 = +oversampling of blocked/rare-event transitions (retrained); V4 = V3 + V1 + V2. Reference rows: M0, Q-learning, A*, known-model planner.


## Success rate / average reward, H = 1 for learned planners

| Method | train layouts | unseen layouts | high slip | fast gates | fast rival | gap (unseen - train) | wasted steps (train) | rival wins (train) | ms/step |
|---|---|---|---|---|---|---|---|---|---|
| V0 baseline | 0.190 / -5.97 | 0.020 / -9.11 | 0.140 / -6.53 | 0.167 / -6.43 | 0.127 / -6.95 | -0.170 | 28% | 0.70 | 3.2 |
| V1 +bump memory | 0.263 / -4.14 | 0.027 / -8.59 | 0.180 / -5.77 | 0.253 / -4.36 | 0.073 / -8.28 | -0.237 | 15% | 0.60 | 3.2 |
| V2 +wall-aware dist | 0.357 / -2.17 | 0.137 / -6.74 | 0.220 / -5.11 | 0.413 / -0.85 | 0.193 / -5.01 | -0.220 | 14% | 0.57 | 3.6 |
| V12 +bump +wall-aware | 0.323 / -3.01 | 0.110 / -7.53 | 0.167 / -6.50 | 0.387 / -1.50 | 0.140 / -6.40 | -0.213 | 10% | 0.59 | 3.5 |
| V3 +oversampling | 0.280 / -3.65 | 0.033 / -9.19 | 0.193 / -5.62 | 0.240 / -4.37 | 0.153 / -6.42 | -0.247 | 24% | 0.56 | 3.1 |
| V4 all three | 0.310 / -3.27 | 0.080 / -7.52 | 0.200 / -5.78 | 0.273 / -3.99 | 0.173 / -6.14 | -0.230 | 10% | 0.59 | 3.6 |
| M0 fixed (old baseline) | 0.283 / -3.79 | 0.027 / -9.07 | 0.207 / -5.41 | 0.260 / -4.51 | 0.207 / -5.34 | -0.257 | 25% | 0.60 | 3.2 |
| Q-learning | 0.350 / -2.61 | 0.000 / -11.33 | 0.220 / -5.11 | 0.307 / -3.61 | 0.320 / -3.25 | -0.350 | 15% | 0.60 | 0.0 |
| A* | 0.600 / +2.89 | 0.480 / +0.42 | 0.380 / -2.02 | 0.580 / +2.67 | 0.420 / -0.88 | -0.120 | 11% | 0.36 | 0.5 |
| Known model (3-step) | 0.570 / +3.42 | 0.440 / +0.75 | 0.420 / +0.07 | 0.600 / +4.18 | 0.480 / +1.40 | -0.130 | 8% | 0.20 | 5.5 |

### Paired change vs V0 baseline, H = 1 (success rate, 95% bootstrap CI over episodes; * = interval excludes 0)

| Variant | train layouts | unseen layouts | high slip | fast gates | fast rival |
|---|---|---|---|---|---|
| V1 +bump memory | +0.073 [+0.023, +0.120] * | +0.007 [-0.017, +0.030] | +0.040 [-0.020, +0.100] | +0.087 [+0.020, +0.160] * | -0.053 [-0.107, +0.000] |
| V2 +wall-aware dist | +0.167 [+0.110, +0.223] * | +0.117 [+0.077, +0.160] * | +0.080 [+0.013, +0.140] * | +0.247 [+0.180, +0.327] * | +0.067 [+0.007, +0.127] * |
| V12 +bump +wall-aware | +0.133 [+0.080, +0.187] * | +0.090 [+0.053, +0.130] * | +0.027 [-0.033, +0.087] | +0.220 [+0.140, +0.307] * | +0.013 [-0.053, +0.080] |
| V3 +oversampling | +0.090 [+0.037, +0.143] * | +0.013 [-0.013, +0.040] | +0.053 [-0.020, +0.127] | +0.073 [-0.007, +0.160] | +0.027 [-0.040, +0.093] |
| V4 all three | +0.120 [+0.063, +0.177] * | +0.060 [+0.027, +0.093] * | +0.060 [-0.007, +0.133] | +0.107 [+0.020, +0.193] * | +0.047 [-0.027, +0.113] |
| M0 fixed (old baseline) | +0.093 [+0.040, +0.147] * | +0.007 [-0.017, +0.030] | +0.067 [-0.007, +0.140] | +0.093 [+0.020, +0.173] * | +0.080 [+0.013, +0.147] * |

## Success rate / average reward, H = 3 for learned planners

| Method | train layouts | unseen layouts | high slip | fast gates | fast rival | gap (unseen - train) | wasted steps (train) | rival wins (train) | ms/step |
|---|---|---|---|---|---|---|---|---|---|
| V0 baseline | 0.047 / -8.95 | 0.000 / -9.72 | 0.060 / -9.08 | 0.047 / -9.16 | 0.053 / -8.58 | -0.047 | 29% | 0.81 | 12.1 |
| V1 +bump memory | 0.077 / -8.10 | 0.007 / -9.12 | 0.033 / -9.42 | 0.080 / -8.25 | 0.060 / -8.36 | -0.070 | 18% | 0.75 | 11.8 |
| V2 +wall-aware dist | 0.080 / -8.43 | 0.010 / -9.55 | 0.040 / -9.16 | 0.027 / -9.62 | 0.013 / -9.35 | -0.070 | 28% | 0.80 | 12.2 |
| V12 +bump +wall-aware | 0.130 / -7.41 | 0.013 / -9.32 | 0.067 / -8.73 | 0.067 / -8.67 | 0.060 / -8.59 | -0.117 | 17% | 0.74 | 11.8 |
| V3 +oversampling | 0.067 / -8.91 | 0.000 / -10.26 | 0.020 / -9.89 | 0.053 / -9.04 | 0.007 / -10.30 | -0.067 | 22% | 0.78 | 11.5 |
| V4 all three | 0.077 / -8.84 | 0.017 / -9.36 | 0.013 / -10.41 | 0.080 / -8.32 | 0.027 / -10.07 | -0.060 | 15% | 0.79 | 9.3 |
| M0 fixed (old baseline) | 0.117 / -7.59 | 0.007 / -9.94 | 0.060 / -8.73 | 0.093 / -8.41 | 0.033 / -9.21 | -0.110 | 27% | 0.74 | 8.8 |
| Q-learning | 0.350 / -2.61 | 0.000 / -11.33 | 0.220 / -5.11 | 0.307 / -3.61 | 0.320 / -3.25 | -0.350 | 15% | 0.60 | 0.0 |
| A* | 0.600 / +2.89 | 0.480 / +0.42 | 0.380 / -2.02 | 0.580 / +2.67 | 0.420 / -0.88 | -0.120 | 11% | 0.36 | 0.5 |
| Known model (3-step) | 0.570 / +3.42 | 0.440 / +0.75 | 0.420 / +0.07 | 0.600 / +4.18 | 0.480 / +1.40 | -0.130 | 8% | 0.20 | 5.5 |

### Paired change vs V0 baseline, H = 3 (success rate, 95% bootstrap CI over episodes; * = interval excludes 0)

| Variant | train layouts | unseen layouts | high slip | fast gates | fast rival |
|---|---|---|---|---|---|
| V1 +bump memory | +0.030 [+0.003, +0.060] * | +0.007 [+0.000, +0.017] | -0.027 [-0.067, +0.013] | +0.033 [-0.013, +0.087] | +0.007 [-0.020, +0.033] |
| V2 +wall-aware dist | +0.033 [+0.010, +0.060] * | +0.010 [+0.000, +0.023] | -0.020 [-0.053, +0.007] | -0.020 [-0.053, +0.007] | -0.040 [-0.080, +0.000] |
| V12 +bump +wall-aware | +0.083 [+0.047, +0.123] * | +0.013 [+0.003, +0.027] * | +0.007 [-0.040, +0.060] | +0.020 [-0.027, +0.067] | +0.007 [-0.047, +0.060] |
| V3 +oversampling | +0.020 [-0.007, +0.050] | +0.000 [+0.000, +0.000] | -0.040 [-0.087, +0.007] | +0.007 [-0.040, +0.053] | -0.047 [-0.080, -0.020] * |
| V4 all three | +0.030 [+0.000, +0.063] | +0.017 [+0.003, +0.033] * | -0.047 [-0.080, -0.013] * | +0.033 [-0.020, +0.087] | -0.027 [-0.060, +0.007] |
| M0 fixed (old baseline) | +0.070 [+0.033, +0.113] * | +0.007 [+0.000, +0.017] | +0.000 [-0.047, +0.047] | +0.047 [+0.000, +0.100] | -0.020 [-0.067, +0.027] |

## World-model prediction error (cells; reward MAE in reward units; teacher-forced true actions)

| Model | Condition | k | own position | rival position | reward MAE (1-step) |
|---|---|---|---|---|---|
| M0 fixed model | train layouts | 1 | 0.451 | 0.792 | 0.485 |
| M0 fixed model | train layouts | 3 | 0.937 | 1.401 | 0.485 |
| M0 fixed model | train layouts | 5 | 1.275 | 1.807 | 0.485 |
| M0 fixed model | unseen layouts | 1 | 0.486 | 0.993 | 0.607 |
| M0 fixed model | unseen layouts | 3 | 0.991 | 2.038 | 0.607 |
| M0 fixed model | unseen layouts | 5 | 1.346 | 2.838 | 0.607 |
| M1 baseline model | train layouts | 1 | 0.453 | 0.785 | 0.546 |
| M1 baseline model | train layouts | 3 | 0.940 | 1.388 | 0.546 |
| M1 baseline model | train layouts | 5 | 1.269 | 1.810 | 0.546 |
| M1 baseline model | unseen layouts | 1 | 0.484 | 1.005 | 0.669 |
| M1 baseline model | unseen layouts | 3 | 0.981 | 2.094 | 0.669 |
| M1 baseline model | unseen layouts | 5 | 1.323 | 2.960 | 0.669 |
| V3 oversampled model | train layouts | 1 | 0.517 | 0.797 | 0.494 |
| V3 oversampled model | train layouts | 3 | 1.044 | 1.421 | 0.494 |
| V3 oversampled model | train layouts | 5 | 1.396 | 1.853 | 0.494 |
| V3 oversampled model | unseen layouts | 1 | 0.556 | 0.996 | 0.610 |
| V3 oversampled model | unseen layouts | 3 | 1.076 | 2.046 | 0.610 |
| V3 oversampled model | unseen layouts | 5 | 1.403 | 2.832 | 0.610 |

Planner-only variants (V1, V2, V12) share the M1 baseline model, so their prediction error equals the baseline's.

