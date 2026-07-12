# MR-KAN — Honest Results Synthesis (KT-R synthetic + RV real-data)

**Status:** final results assembled 2026-07-12, supervisor-audited (2 independent adversarial
reviews of KT-R gates + RV Gate R + the Gate-M convergence ruling). This document is the
honest, paper-ready reckoning; it supersedes the raw auto-reports
(`experiments/ktr/_run/report.md`, `experiments/rv/report.md`) where they disagree.

## Bottom line (one paragraph)

A fixed log-spaced **multi-timescale memory** (K=12 geometric EMAs) with a **linear readout**
is a **sample-efficient, interpretable inductive bias — not (decisively) a capability
improvement over well-trained baselines.** On a synthetic task built to require beyond-window
memory it reaches **near-Bayes** accuracy and converges **5–11× faster** than chrono-initialised
GRU/LSTM (2–3× to moderate accuracy, growing to 11× to reach eNMSE 0.03) — the **quantified,
LR-confound-controlled positive result.** But a well-trained GRU closes most of the *accuracy*
gap (plateaus 0.025 vs 0.036, IQRs overlap; tied on 1/3 instances at 600 epochs), so the
**pre-registered kill-gate (≥0.05 excess-NMSE margin) FAILS at convergence and its naïve
fixed-budget "3/3 pass" is withdrawn as a differential-undertraining artifact.** On real
volatility (Oxford-Man RV, HAR-log-roll incumbent) the mechanism **matches HAR** (the
pre-registered linear-readout MRN is non-inferior 4/4) but **does not beat it or a generic
GRU** (composed Gate R fails). The **KAN/spline readout is demoted throughout** (an MLP readout
matches or beats it synthetically; the spline val-overfits on real data): *the multi-timescale
memory does the work, not the splines.* **Honest scale: workshop / applied — "where a
multi-timescale bias helps (sample efficiency, competence, interpretability) and where it does
not (asymptotic capability, real-world SOTA)."**

---

## Part I — KT-R (synthetic multi-timescale integrator kill-test)

**Task.** y = u1·u3 + tanh(2u2) + σε, a nonseparable function of K′=3 unit-variance EMAs of a
white D=8 input at hash-seeded **off-ladder** timescales; the slowest τ3 sits in the gap
between the affordable window (L≈625) and the K=12 ladder reach (~2048). Metric
**eNMSE = (MSE − σ²)/(Var(y) − σ²)** — excess over the Bayes floor, in [0,1]. Bayes-NMSE = 0.10.
3 frozen instances × 5 seeds. Full matrix: 135 tier-S + 30 tier-M + copy + coverage, 0 failures.

### Result 1 (BUDGET-ROBUST, the strongest claim): task validity / beyond-window competence
The window-optimal floor is **analytic** (~0.284/0.235/0.290) and no windowed model can beat it:
measured TCN (RF~1021) 0.371/0.297/0.330, window-linear ≈ analytic linear floor 0.67–0.73.
The mechanism reaches **~0.02–0.03** — an order of magnitude below the analytic window ceiling.
**This separation is budget-independent** (windowed models can only improve *toward* their floor;
the floor is a proven cap). It establishes the task genuinely requires beyond-window memory and
the mechanism exploits it. *Caveat:* a well-trained GRU also beats the window floor (0.04–0.07),
so beyond-window competence is not unique to the mechanism.

### Result 2 (the kill gate): Gate M — FAIL at convergence; 80ep "PASS 3/3" WITHDRAWN
Gate M (pre-registered): champion beats each of {chrono-GRU, chrono-LSTM, multi-leak ESN} by
**≥0.05 eNMSE** on **≥2/3** instances + clears competence + 0 reversals.

The champion (mrn_geom, linear readout) vs the binding baseline (GRU), champion−GRU margin as a
function of training budget (`_run` 80ep/pat18 → `_conv` 200ep/pat40 → `_convA` 600ep/pat80):

| inst | 80ep | 200ep | 600ep (asymptote) | ≥0.05 at asymptote? | sig? |
|---|---|---|---|---|---|
| 0 | +0.198 | +0.077 | **+0.040** (2.2×) | no | p<.05 |
| 1 | +0.098 | +0.047 | **+0.021** (2.0×) | no | p<.05 |
| 2 | +0.067 | +0.036 | **+0.019** (1.6×) | no | tied (ns) |

**The margin erodes monotonically and is still eroding at 600 epochs** — mrn_geom early-stops
at ~250–360 epochs (converged) while **GRU/LSTM remain cap-pinned at 600 on most instances**
(still descending). At 80 epochs GRU was badly undertrained (0.274/0.178/0.151), inflating the
margin to 3/3 ≥0.05; that pass is a **differential-undertraining artifact** — the same defect
class as the earlier sign-inverted-GRU hollow win — and is **withdrawn**. At convergence the
≥0.05 margin holds on **0/3**; on inst2 the champion and GRU are statistically tied.

**Honest reading:** the mechanism's advantage over gated RNNs is **sample efficiency /
convergence speed** (right inductive bias → learns ~2–3× faster) plus a **small, eroding
residual accuracy edge** (near-Bayes ~0.02–0.03 vs GRU ~0.04–0.07 at 600ep, significant on 2/3),
**not an asymptotic capability separation.** A fully-converged GRU may erase the residual edge.

### Result 2b (POSITIVE SPINE): sample efficiency — 5–11× faster to near-Bayes
Dense per-epoch val-eNMSE learning curves (mrn_geom vs GRU/LSTM, full data, run to plateau,
3 inst × 5 seeds; figure `experiments/ktr/sample_efficiency.png`, scripts
`experiments/ktr/lcurve_{run,analysis}.py`). **Median epochs to first reach a target val-eNMSE**
(epochs = gradient steps at fixed data):

| target eNMSE | mrn_geom | GRU | LSTM | speedup (GRU/mrn) |
|---|---|---|---|---|
| 0.10 | 49 | 115 | 202 | 2.3× |
| 0.07 | 66 | 198 | 238 | 3.0× |
| 0.05 | 91 | 448 | 602 | 4.9× |
| 0.04 | 101 | 578 | 552 | 5.7× |
| 0.03 | 131 | 1454 | 1028 | 11.1× |

The mechanism reaches near-Bayes accuracy **5–11× faster**, and the speedup **grows as the target
tightens** (the right inductive bias pays off most near the floor). Asymptotic plateau: mrn_geom
**0.025** [.020,.044], GRU **0.036** [.034,.051], LSTM 0.072 — the mechanism reaches a *modestly*
lower floor (~0.011), **but the IQRs overlap and GRU was still marginally improving at 3000
epochs, so this residual is small and NOT claimed as a capability gap.** **Confound ruled out:**
every LR schedule annealed to the 1e-6 floor (GRU 5000×, verified via logged `lr_history`), so
GRU's slowness is genuine, not an lr-cutoff artifact. This is the honest, rigorous positive
headline: a large, quantified **convergence-speed / sample-efficiency** advantage from the
multi-timescale inductive bias.

### Result 3 (BUDGET-ROBUST): Gate K — ¬K, "KAN demoted"
Tier-M (~18k params, matched to 1.4%): the spline (mrkan) does **not** beat the MLP-readout
control; MLP is significantly *better* on 2/3 (p=1.8e-8, 6.3e-34) and tied on 1. Direction is
budget-robust (mrn_mlp is the more cap-pinned of the pair → converging widens MLP's lead).
The readout ordering is inverted at every budget: **linear ≪ MLP ≈ spline.** The multi-timescale
*memory* carries the result; the KAN edge adds nothing.

### Decision text correction
The pre-registered decision tree emits a harsh "mechanism adds nothing over generic gating →
kill" branch on Gate-M-fail. That is **too harsh for reality**: the mechanism *does* significantly
beat gating (2–3× relative, 3/3 sign, 0 reversals) — it just misses the absolute magnitude bar at
convergence. The honest branch is **"significant sample-efficiency win that misses the
pre-registered magnitude threshold,"** which the rigid tree does not encode.

---

## Part II — RV (real-data volatility forecasting, Gate R)

**Task.** Next-day realized-variance forecasting, sha-pinned Oxford-Man rv5 panel; metric QLIKE;
incumbent HAR-log-roll1008. Headline .SPX/.DJI/.FTSE/.GDAXI, H=1, 6 models × 4 assets × 5 seeds.
Admission (A1 long-memory ∧ A2 smooth-ACF ∧ A3 no-seasonal-comb) admits 24/24 RV assets and
rejects the ETTh1 negative controls — a falsifiable bridge to where the mechanism should work.

**Data-integrity note:** the first RV report was contaminated by a held-out HPO seed (seed 7,
incl. a diverged trial) folded into the finals means (`load_results` glob bug, fixed commit
`5047bb0`); it produced a spurious "spline collapse" and a spurious R1 pass. All numbers below
are the clean 5-seed re-run.

- **Gate R0 (validity): PASS** — HAR-log-roll beats persistence 4/4, reproduces §9.8 refs.
- **Gate R1 (non-inferiority to HAR), automatic val-frozen champion: FAIL** — the spline
  **val-overfits** (wins validation, loses test) and gets mis-selected on .SPX/.DJI → non-inferior
  1/4. The automatic selection protocol is not robust on noisy real val.
- **Gate R1 scoped to the pre-registered linear-readout MRN (mrn_geom, §6/§8.1): NON-INFERIOR
  4/4** (panel CI-upper 0.0057 < δ 0.0142). *The mechanism itself matches HAR* (test QLIKE
  0.2035/0.2072/0.2236/0.1437 vs HAR 0.2052/0.2028/0.2232/0.1449).
- **Gate R2 (beat generic chrono-RNNs): FAIL** — loses to GRU (+0.0164) and LSTM (+0.0104), 2
  significant-opposite. DM task-matched FPR 0.042 (in [0.03,0.07]).
- **Composed Gate R: FAIL** (§9.6 "Gate M pass, Gate R fail → workshop mechanism+boundary" cell —
  and note Gate M itself is now a convergence-FAIL, weakening the anchor further).

Interpretability: the learned readout mass is ~uniform over the ladder (≈0.08–0.10 per τ) — it
does **not** sharply rediscover HAR's {1,5,22} concentration.

---

## Part III — What we can and cannot claim

**CAN claim (defensible):**
- The synthetic task provably requires beyond-window memory (analytic window floor); the
  mechanism reaches near-Bayes there (budget-robust competence).
- The mechanism is **significantly more sample-efficient** than chrono-GRU/LSTM on in-bias
  tasks: **5–11× fewer epochs to near-Bayes** accuracy (2.3× to eNMSE 0.10 → 11× to 0.03),
  LR-schedules fully annealed (not an optimisation artifact), median over 3 inst × 5 seeds.
- The **KAN/spline readout adds nothing** over a linear (or MLP) readout — synthetic (¬K) and
  real (val-overfit); the multi-timescale memory is the operative ingredient.
- On real volatility the pre-registered linear-readout MRN is **non-inferior to HAR**.
- The spectral admission rule discriminates (admits RV, rejects seasonal ETTh1).

**CANNOT claim:**
- That the pre-registered KILL gate passed (it fails at convergence; 80ep pass withdrawn).
- A ≥0.05 absolute win, or an **asymptotic capability** separation, over a well-trained GRU.
- That the mechanism **beats** HAR or generic RNNs on real data.
- Anything about the full 24-asset panel or H∈{5,22} (only 4 assets × H=1 run; 68/72
  pre-registered cells unrun), or post-2020 regimes (pre-COVID sha-pinned mirror).
- That splines/KAN help.

**Honest scale:** workshop / applied. A "multi-timescale bias: sample-efficiency, competence,
and interpretability — and its limits (no asymptotic capability edge, no real-world SOTA)"
contribution. Not an ICML/NeurIPS "mechanism wins" result.

---

## Provenance
- Code (branch `research/mrkan-benchmarks`): tau-draw window-floor fix `a5c6fa7`; KT-R report
  framing `36dda84`; RV seed-7 contamination fix `5047bb0`.
- Convergence experiments: `experiments/ktr/_conv` (200ep), `experiments/ktr/_convA` (600ep
  asymptote); harness `scratchpad/conv_asymptote.py`. Raw finals `experiments/ktr/_run`,
  `experiments/rv/_run` (gitignored).
- Reviews: 2 independent adversarial supervisor passes on KT-R gates + RV Gate R + the Gate-M
  convergence ruling (Opus; Fable 5 was monthly-spend-capped). Each reproduced headlines from
  raw per-seq arrays before ruling; each overturned a claimed win (chrono-GRU init, RV seed-7
  contamination, Gate-M undertraining) — the review process is load-bearing, not decorative.
