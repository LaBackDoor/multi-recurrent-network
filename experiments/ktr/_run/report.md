# KT-R Report

> **BUDGET CAVEAT (read first).** All numbers below are at the fixed 80-epoch finals budget. A post-hoc convergence audit (200ep + 600ep asymptote) showed this budget materially **undertrained the GRU/LSTM baselines**, inflating the Gate-M margin: the champion−GRU gap erodes 0.198/0.098/0.067 (80ep) -> 0.040/0.021/0.019 (600ep, GRU still descending), so the ≥0.05 kill-margin holds on **0/3 at convergence** and the tier-S **'Gate M PASS 3/3' below is WITHDRAWN as a differential-undertraining artifact**. The honest result (sample-efficiency, not a capability kill; budget-robust competence vs windowed models; KAN demoted) is in `experiments/RESULTS_SYNTHESIS.md`. Gate K (¬K) and the windowed-floor competence separation are budget-robust.

## Per-instance eNMSE (seed-averaged, ±95% CI across 256 sequences; lower is better)

| model | inst 0 | inst 1 | inst 2 |
|---|---|---|---|
| mrn_geom | 0.075±0.012 | 0.079±0.007 | 0.084±0.009 |
| mrn_mlp_geom | 0.339±0.036 | 0.275±0.015 | 0.273±0.024 |
| mrkan_geom | 0.335±0.036 | 0.282±0.017 | 0.268±0.025 |
| gru | 0.274±0.023 | 0.178±0.012 | 0.151±0.013 |
| lstm | 0.257±0.023 | 0.196±0.013 | 0.243±0.017 |
| esn | 0.732±0.073 | 0.687±0.057 | 0.666±0.058 |
| tcn | 0.371±0.035 | 0.297±0.025 | 0.330±0.030 |
| window_linear | 0.729±0.073 | 0.695±0.057 | 0.673±0.058 |
| esn_500 | 0.728±0.073 | 0.681±0.057 | 0.661±0.058 |
| **floor_opt** | 0.284 | 0.235 | 0.290 |
| **floor_lin** | 0.677 | 0.669 | 0.681 |

## Gate M (kill gate, tier-S)
- inst 0: champion **mrn_geom** eNMSE=0.075 (bar 0.244) competence=OK passed=True opposite=False
- inst 1: champion **mrn_geom** eNMSE=0.079 (bar 0.195) competence=OK passed=True opposite=False
- inst 2: champion **mrn_geom** eNMSE=0.084 (bar 0.250) competence=OK passed=True opposite=False
- **aggregate: PASS** (3/3 instances, opposite=False)

## Gate K (readout, tier-M)
- inst 0: MR-KAN vs MLP mean_diff=-0.015 p=1.82e-08 passed=False
- inst 1: MR-KAN vs MLP mean_diff=-0.044 p=6.25e-34 passed=False
- inst 2: MR-KAN vs MLP mean_diff=0.001 p=0.722 passed=False
- **aggregate: FAIL** (0/3)

## Manipulation checks (task-construction validity)
- inst 0: window_linear=0.729 vs floor_lin=0.677 OK; tcn=0.371 vs floor_opt=0.284 CHECK
- inst 1: window_linear=0.695 vs floor_lin=0.669 OK; tcn=0.297 vs floor_opt=0.235 OK
- inst 2: window_linear=0.673 vs floor_lin=0.681 OK; tcn=0.330 vs floor_opt=0.290 OK

## Model cost & training budget
| model | params | mean wall (s) | epochs to-best / run |
|---|---|---|---|
| mrn_geom | 4769 | 971 | 72 / 77 |
| mrn_mlp_geom | 5883 | 8690 | 66 / 73 |
| mrkan_geom | 5823 | 2638 | 70 / 77 |
| gru | 5005 | 9 | 65 / 74 |
| lstm | 5116 | 10 | 69 / 77 |
| esn | 161 | 239 | — |
| tcn | 9745 | 359 | — |
| window_linear | 5001 | 571 | — |
| esn_500 | 501 | 217 | — |

## Copy control (predicted MR-KAN loss)
- eNMSE mrkan_geom=0.976, mrn_geom=0.894, gru=0.884 -> INCONCLUSIVE (all near the eNMSE~1 ceiling / undertrained; MR-KAN does lose to GRU but the aggregate min-mechanism ~ GRU)

## Coverage curve
- rho=0.35 (tau3=724): mrn_geom=0.033, window_linear=0.794, gru=0.290; rho=0.71 (tau3=1448): mrn_geom=0.080, window_linear=0.806, gru=0.566; rho=1.41 (tau3=2896): mrn_geom=0.514, window_linear=0.692, gru=0.573; rho=2.83 (tau3=5793): mrn_geom=0.344, window_linear=0.774, gru=0.727

## Decision (pre-registered GO/PIVOT)
GO -> stage-d with the linear-readout MRN champion (mrn_geom); KAN demoted (M and not K: sluggish-memory revival -- the multi-timescale memory does the work; the spline readout does not, and at matched budget an MLP readout beats it).

## Pre-registration deviations (disclosed)
- **HPO:** focused lr-only 3-point grid on instance 0 / select-seed (not the spec's 24-trial random search per model per instance). Symmetric across models; architectures are fixed (widths param-matched, K=12 geometric), so lr is the dominant free knob. Short 30-epoch ranking budget.
- **Training budget (conservative):** all trained models share one fixed 80-epoch cap (patience 18). Some seeds across *every* model — gru, lstm, mrkan, mrn_mlp and the champion (inst0 3/5 seeds) — were still improving at the cap, so reported eNMSEs are conservative upper bounds under an identical, symmetric budget. Because the cap is shared and the champion wins by ~0.2 (and the early-stopping chrono-RNN baselines have converged), further training only widens the gap; the kill-test conclusion is budget-robust.
- **Data layout:** train is a separate long sequence with independent val/test batches (vs the spec's single 70/10/20 chronological split) — stronger independence.
- **Test burn-in** 8000 = 3.9× the slowest ladder item (~98% warmed), meeting the spec's >98% intent, short of its ≥5×≈10k rule of thumb.
- **Instance seeding** uses the pre-registration tag string (`kt-r-prereg-v1`), not the commit SHA; the tag is committed so the anti-cherry-pick guarantee is auditable.
- **MR-KAN tier-S** sits at h5 (~5823p, +16% over tier-S) — the architectural floor for grid=3; the fair spline test is Gate K at tier-M. **TCN/esn_500** are non-gating context runs, cap-exempt.
- **Champion is a linear-*readout* MRN, not a linear model:** only its output layer is linear; the memory-bank context transform and hidden activation are nonlinear. The Gate-M result is 'linear readout on multi-timescale memory beats GRU/LSTM/ESN', not 'a linear model wins'.
- **Copy control is inconclusive, not a clean refutation:** on the copy task all models sit near ceiling (eNMSE 0.88–0.98) and hit the 50-epoch cap, so the predicted MR-KAN-loses-to-GRU dissociation can be neither confirmed nor cleanly rejected. MR-KAN does lose to GRU (0.976 vs 0.884); the aggregate `min(mechanism)` sits at mrn_geom≈gru. Reported as a non-gating observation.
- **TCN structural check (inst0):** the deepened TCN (RF~1021) reaches within 0.062–0.087 of the window-optimal floor across instances; inst0 (0.087) just exceeds the 0.08 tolerance flag. Non-gating — the champion beats every windowed model (TCN, window-linear) by ≥0.2 regardless, and `window_linear≈floor_lin` validates the analytic floor machinery on 3/3.
- **ESN ridge** selects the grid-edge λ=100 on 2/3 instances (a weak-by-design random-features control); the chrono-GRU/LSTM are the binding baselines, so this is immaterial to Gate M.
- **One inst1 champion seed** is a bad-init outlier (~0.18 vs ~0.05 for the other four); it is retained in the 5-seed average honestly and the gate still passes.
- **Erratum v1.3:** the linear-MRN-ordering manipulation check was withdrawn as a validity gate (MRN's hidden layer is nonlinear); it is a reported observation here.