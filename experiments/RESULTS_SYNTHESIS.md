# MR-KAN — Honest Results Synthesis (KT-R synthetic + RV real-data)

**Status:** final results assembled 2026-07-12, supervisor-audited (4 independent adversarial
reviews: KT-R gates, RV Gate R, the Gate-M convergence ruling, and the final sample-efficiency
sign-off by Opus + Fable — both reproduced every headline from raw JSONs). This document is the
honest, paper-ready reckoning; it supersedes the raw auto-reports
(`experiments/ktr/_run/report.md`, `experiments/rv/report.md`) where they disagree.

## Bottom line (one paragraph)

A fixed log-spaced **multi-timescale memory** — geometric leaky-integrator ladders over the
input **and** the hidden layer, fed through plain linear projections into a single **learned
sigmoid** layer with a linear output (no learned timescales, no spline/MLP memory edges) — is a
**sample-efficient, interpretable inductive bias: not a capability improvement over well-trained
baselines, and not a wall-clock speedup.** (The learned hidden layer is load-bearing: a fixed
bank + *linear* readout alone — the ESN control — floors at eNMSE ~0.69, so the near-Bayes
accuracy is not a linear-projection artifact.) On a synthetic task built to require beyond-window
memory it reaches **near-Bayes** accuracy (eNMSE ≤ 0.05) in a median **116 gradient-update epochs
on all 3 instances (13/15 seed-runs)** versus **~448 (11/15)** for a param-matched chrono-GRU
tuned to its best-reaching learning rate — a **~4× gradient-update-efficiency** advantage
(per-instance 2.2–5.5×, direction uniform across all 3 instances; **≥2.1× under any baseline LR**,
so not an LR-selection artifact). The edge **widens at tighter tolerances** (4.5× at 0.04; the
mechanism reaches 0.03 in 8/15 runs vs GRU 1/15), partly a composition shift as the hard inst0
drops out. It is **NOT an asymptotic-capability advantage**: a best-tuned GRU plateaus at 0.036,
only **0.009–0.016 above** the mechanism's 0.025 (below the pre-registered 0.05 margin; the
capability gate FAILS at convergence). It is **NOT a wall-clock speedup**: the un-fused Python
recurrence is **~84× slower per epoch** than cuDNN GRU/LSTM, so at equal accuracy the mechanism
is **~22× slower in training time** — the efficiency is in gradient updates at fixed data, not
compute. On real volatility (Oxford-Man RV, HAR-log-roll incumbent) the mechanism **matches HAR**
(the pre-registered linear-readout MRN is non-inferior 4/4) but **does not beat it or a generic
GRU** (composed Gate R fails). The **KAN/spline readout is demoted throughout** (an MLP readout
matches or beats it synthetically; the spline val-overfits on real data): *the multi-timescale
memory does the work, not the splines.* **Honest scale: workshop — "where a multi-timescale bias
helps (gradient-update efficiency, competence, interpretability) and where it does not (asymptotic
capability, wall-clock, real-world SOTA)."**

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

### Result 2b (POSITIVE SPINE): sample efficiency — ~4× fewer gradient updates to near-Bayes
Dense per-epoch val-eNMSE learning curves (mrn_geom vs GRU/LSTM, full data, run to plateau,
3 inst × 5 seeds; figure `experiments/ktr/sample_efficiency.png`, scripts
`experiments/ktr/lcurve_{run,analysis}.py`, `experiments/ktr/lrsweep_run.py`). **Two confound
fixes vs the first pass** (supervisor-mandated): (C1) **LR handicap** — baselines swept over
lr∈{0.005,0.01,0.02} at full budget (3000ep/pat300 = ~4× mrn's budget; `_lrsweep`), and we report
each baseline's **best-reaching** lr (highest reach-rate at near-Bayes), which is *also* its
best-plateau lr — the most baseline-favorable choice. (C2) **noise-dip bias** — a run "reaches"
target T only via a **held-10** crossing (val stays ≤ T for 10 consecutive epochs), not a lucky
single-epoch dip. **1 epoch = 29 gradient updates on byte-identical data for every model** (single
trainer path, no architecture branch — verified), so "epochs" *are* gradient updates.

**Median gradient-update epochs to reach target (n = #runs of 15 that reach; GRU at best-reaching lr 0.005):**

| target eNMSE | mrn_geom (n) | GRU (n) | ratio | wall-clock @ equal acc. |
|---|---|---|---|---|
| 0.10 | 84 (15) | 124 (14) | 1.5× | GRU ~57× faster |
| 0.07 | 94 (15) | 214 (13) | 2.3× | GRU ~37× faster |
| **0.05 (near-Bayes)** | **116 (13)** | **448 (11)** | **3.9×** | GRU ~22× faster |
| 0.04 | 130 (10) | 578 (9) | 4.5× | GRU ~19× faster |
| 0.03 | 158 (8) | 1475 (1) | *mrn-only* | GRU 1/15 reaches |

**Per-instance (independent unit N=3 frozen instances × 5 inits on shared per-instance data):**
inst0 mrn 300ep/3-of-5-reach/plateau 0.048 vs GRU 1648ep/2-of-5/0.057 (5.5×, **marginal — both
near the 0.05 line**); inst1 mrn 113/5-of-5/0.023 vs GRU 465/5-of-5/0.034 (**4.1×**); inst2 mrn
116/5-of-5/0.019 vs GRU 250/4-of-5/0.035 (**2.2×**). **Direction is uniform across all 3
instances** (mrn faster *and* reaches ≥ as often on each; zero reversals), so the pooled ~4× is
not a pooling/Simpson artifact — but the per-instance range is 2.2–5.5× and the pooled 116 is *not*
typical of inst0 (median reacher 300ep). The ≥2.1× floor holds under **any** baseline lr: even the
GRU's *fastest* lr (0.01, median 250ep) is 2.15× slower than mrn's 116 — though that lr reaches
near-Bayes in only 5/15, so its median is itself survivorship-optimistic while mrn's 116 is over
13/15.

**Not capability:** asymptotic plateau mrn_geom **0.025** [.020,.044], GRU **0.036** [.034,.051]
(best-reaching lr), LSTM 0.039 — the mechanism plateaus lower on **all three** instances (by
**0.009–0.016**; pooled ~0.011), **below the pre-registered 0.05 margin and NOT claimed as a
capability gap** (Gate M fails at convergence). **Not wall-clock:** mrn 12.38 s/epoch vs GRU 0.15
(un-fused Python timestep loop vs cuDNN) = **~84× slower/epoch**, so at equal near-Bayes accuracy
the mechanism costs **~22× more training time**. **LR-cutoff confound ruled out:** every schedule
annealed to the 1e-6 floor (verified via logged `lr_history`), so baseline slowness is genuine.
This is the honest positive headline: a **~4× gradient-update (sample) efficiency** advantage from
the multi-timescale inductive bias — in updates at fixed data, **not** compute, **not** asymptote.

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
- **Gate R2 (beat generic chrono-RNNs): FAIL** — but the honest reason is TIE-not-LOSS for the
  pre-registered linear champion. Clean per-asset test QLIKE (5 finals seeds, hpo excluded):
  mrn_geom 0.2035/0.2072/0.2236/0.1437 vs GRU 0.2101/0.2117/0.2238/0.1441 (mrn ≤ GRU on all 4,
  by 0.0002–0.0066) vs LSTM 0.2175/0.2194/0.2285/0.1485 (mrn better by 0.005–0.014). So mrn_geom
  does NOT lose to the RNNs — it ties/edges them but does not *significantly beat* them, so R2
  (which requires beating) is not met. The "+0.0164 loses to GRU" figure is the AUTOMATIC
  val-frozen champion (the val-overfitting spline mrkan 0.2404/0.2378/0.2264/0.1557), which does
  lose; we report the pre-registered linear mrn_geom as primary. DM task-matched FPR 0.042.
- **Composed Gate R: FAIL** (§9.6 "Gate M pass, Gate R fail → workshop mechanism+boundary" cell —
  and note Gate M itself is now a convergence-FAIL, weakening the anchor further).

Interpretability: the learned readout mass is ~uniform over the ladder (≈0.08–0.10 per τ) — it
does **not** sharply rediscover HAR's {1,5,22} concentration.

---

## Part III — What we can and cannot claim

**CAN claim (defensible):**
- The synthetic task provably requires beyond-window memory (analytic window floor); the
  mechanism reaches near-Bayes there (budget-robust competence).
- The mechanism is **more gradient-update-efficient** than chrono-GRU/LSTM on in-bias tasks:
  **~4× fewer gradient updates to near-Bayes** (116 vs ~448 epochs, median; ≥2.1× under any
  baseline LR, 2.2–5.5× per-instance, direction uniform across all 3 instances), with a
  best-reaching-LR baseline, held-10 crossings, and LR-schedules fully annealed. **Must be
  stated with:** this is in *gradient updates at fixed data*, not wall-clock (the un-fused
  recurrence is ~84×/epoch slower → ~22× more training time at equal accuracy) and not asymptote
  (best-tuned GRU plateaus within 0.009–0.016). Evidence base is **N=3** instances (× 5 inits).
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
- Sample-efficiency (Result 2b): learning-curve study `experiments/ktr/_lcurve` (mrn_geom,
  800ep/pat150, 0/15 cap-hits = converged) + LR-fairness sweep `experiments/ktr/_lrsweep`
  (gru/lstm × {0.005,0.01,0.02} × 3 inst × 5 seeds @ 3000ep/pat300). Analysis
  `experiments/ktr/lcurve_analysis.py` uses **held-10** crossings + **reach-aware** (anti-
  survivorship) baseline-LR selection; figure `experiments/ktr/sample_efficiency.png`.
- Reviews: **4** independent adversarial supervisor passes — KT-R gates, RV Gate R, the Gate-M
  convergence ruling (Opus; Fable 5 was monthly-spend-capped earlier), and the **final
  sample-efficiency sign-off (Opus + Fable, both reproducing every headline number from the raw
  run JSONs and independently computing the per-instance breakdown)**. The first three each
  overturned a claimed win (chrono-GRU init, RV seed-7 contamination, Gate-M undertraining); the
  fourth **signed the ~4× claim conditional on wording fixes** (mechanism = learned-sigmoid layer
  not linear-readout-alone; plateau gap 0.009–0.016; wall-clock ~22×; per-instance N=3 disclosed;
  "≥2.1× under any LR"). The review process is load-bearing, not decorative.
