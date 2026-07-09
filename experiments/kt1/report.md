# KT-1 report — MR-KAN vs DLinear (C1) and same-locus MRN+MLP (C2)

Dataset ETTh1, L=336, H=96, channel-independent, z-scored; 5 finals seeds (42, 0, 1, 2, 3); DM max_lag=192; δ=0.02.

## Results (mean ± std over 5 seeds, standardized space)

| Model | Params | Test MSE | Test MAE | epochs→best | wall (s) |
|---|---|---|---|---|---|
| dlinear | 64,704 | 0.3808 ± 0.0023 | 0.4054 ± 0.0029 | 22 | 230 |
| nlinear | 32,352 | 0.3865 ± 0.0044 | 0.4039 ± 0.0032 | 22 | 179 |
| rlinear | 32,354 | 0.3760 ± 0.0030 | 0.3969 ± 0.0022 | 29 | 174 |
| mrn | 5,766 | 0.4502 ± 0.0119 | 0.4637 ± 0.0121 | 140 | 3186 |
| mrn_mlp_mem | 5,832 | 0.4601 ± 0.0069 | 0.4702 ± 0.0044 | 59 | 12897 |
| mrkan_v1 | 6,984 | 0.5038 ± 0.0254 | 0.4955 ± 0.0155 | 40 | 6482 |

**Headline (first-order):** every memory model trails every linear baseline by +0.064 to +0.128 MSE at tier-S. Readout ordering is **linear > MLP > KAN** (mrn 0.450 < control 0.460 < MR-KAN 0.504): the spline hypothesis is *inverted*, and the readout question is second-order to the backbone gap.


## DLinear validation gate
Our DLinear 5-seed mean MSE = 0.3808 vs published ≈0.386 (rel diff 1.3%): OK

## C1 — non-inferiority to DLinear

- MSE differential (MR-KAN − DLinear) mean = +0.1231; upper 95% CI = +0.1473 vs margin δ=0.02 → **FAIL**

## C2 — superiority over the same-locus MRN+MLP control

- Headline DM (seed-averaged): mean diff +0.0437, one-sided p=1.0000 → sig=False
- Per-seed: 0/5 significant same-direction, 5/5 significant opposite → dual rule **FAIL**

| seed | mean diff | one-sided p (MR-KAN better) | two-sided p | better-sig | opposite-sig |
|---|---|---|---|---|---|
| 42 | +0.0169 | 0.9972 | 0.0056 | False | True |
| 0 | +0.0386 | 1.0000 | 0.0000 | False | True |
| 1 | +0.0770 | 1.0000 | 0.0000 | False | True |
| 2 | +0.0289 | 0.9985 | 0.0031 | False | True |
| 3 | +0.0572 | 1.0000 | 0.0000 | False | True |

_(one-sided p→1 means the control is better; the two-sided p is the significance of that opposite-direction gap.)_

## Out-of-grid diagnostic (MR-KAN memory edges)
Fraction of real evolved memory states outside the spline knots (grid_range=(-3,3)): mean 0.24% — OK (<5%)


## GO / PIVOT decision
**PIVOT (weakest)** — MR-KAN neither reaches DLinear parity nor beats the control; retreat to interpretability/efficiency-first framing.

## Caveats & scope (supervisor audit)

- **Claim scope:** the verdict covers *this spline configuration under this recipe* — grid_range fixed (−3,3), grid calibration off, HPO over lr + grid_size only, batch-1024 — at tier-S on ETTh1-96 at the memory-readout locus. It is **not** "KAN readouts cannot work". The out-of-grid diagnostic rules out spline saturation but **not** poor knot utilization (open; a zero-retrain memory-state-occupancy vs knot-placement check would close it).
- **Broader headline:** the memory backbone trails every linear baseline regardless of readout; readout flexibility hurt monotonically (linear > MLP > KAN). The backbone gap is the first-order finding, the spline result second-order.
- **Protocol deviations disclosed:** MR-KAN's HPO chose grid_size=5 → 6,984 params, *above* the registered tier-S window [5000, 6000] — so MR-KAN lost with a ~20% parameter advantage and the controls ended param-starved (conservative for the verdict). The non-gate mrn used the throughput recipe (batch 8192, patience 160, max_epochs 500); every gate model (MR-KAN, control, linears) used the registered recipe (batch 1024, patience 20, sched 10, max_epochs 200).
- **Not tier-M:** tier-M is registered only for the C1-fail ∧ C2-*pass* cell; a mechanism beaten by its own batch-matched same-locus control is not a capacity question.

_(decision code: PIVOT-WEAKEST; supervisor audit: DECISION-SOUND-WITH-CAVEATS, gates independently reproduced from raw per-origin artifacts)_
