# RV/HAR Benchmark Report (H=1)

Realized-variance next-day forecasting on the sha-pinned Oxford-Man panel; HAR-log-roll1008 is the incumbent gate anchor. Champion = per-asset best mechanism family by **validation** QLIKE (val-frozen, decoupled from Gate M).

## Data & admission
- Admission (`admission.json`): **24/24 panel symbols admit** by A1∧A2∧A3. Negative controls -- ETTh1 HUFL (hourly) [negative control]: REJECT; ETTh1 OT (hourly) [negative control]: REJECT (the pre-registered ETTh1 rejection: same rule that admits RV rejects the seasonal dataset the mechanism provably fails).

## Per-asset test QLIKE (variance levels; seed-mean; lower is better)

| model | .SPX | .DJI | .FTSE | .GDAXI |
|---|---|---|---|---|
| persistence | 0.2606 | 0.2559 | 0.3827 | 0.2367 |
| har_ols | 0.2782 | 0.2651 | 0.2523 | 0.1817 |
| har_wls | 0.2191 | 0.2138 | 0.2211 | 0.1458 |
| har_log | 0.2173 | 0.2153 | 0.2233 | 0.1452 |
| har_log_roll | 0.2052 | 0.2028 | 0.2232 | 0.1449 |
| mrn_geom | **0.2055** | **0.2082** | 0.2238 | **0.1436** |
| mrn_mlp_geom | 0.2620 | 0.2618 | **0.2361** | 0.1606 |
| mrkan_geom | 0.3625 | 0.3440 | 0.2258 | 0.1563 |
| gru | 0.2105 | 0.2115 | 0.2245 | 0.1445 |
| lstm | 0.2213 | 0.2213 | 0.2277 | 0.1472 |
| esn | 0.2274 | 0.2302 | 0.2263 | 0.1432 |

*(bold = val-frozen champion; recurrent QLIKE is seed-mean over 6 seeds)*

Trainable params (tier-S, D=1): mrn_geom=5101, mrn_mlp_geom=4966, mrkan_geom=4894, gru=4954, lstm=5067, esn=253.

## Champion (val-frozen, per asset)
- .SPX: **mrn_geom** (val QLIKE 0.2659, test 0.2055), .DJI: **mrn_geom** (val QLIKE 0.3238, test 0.2082), .FTSE: **mrn_mlp_geom** (val QLIKE 0.2923, test 0.2361), .GDAXI: **mrn_geom** (val QLIKE 0.1905, test 0.1436)

## Gate R0 -- validity: PASS
- .SPX: HAR-log-roll 0.2052 vs persistence 0.2606 (beats); §9.8 ref 0.2039 diff 0.0013 (reproduces)
- .DJI: HAR-log-roll 0.2028 vs persistence 0.2559 (beats); §9.8 ref 0.1995 diff 0.0033 (reproduces)
- .FTSE: HAR-log-roll 0.2232 vs persistence 0.3827 (beats); §9.8 ref 0.2227 diff 0.0005 (reproduces)
- .GDAXI: HAR-log-roll 0.1449 vs persistence 0.2367 (beats); §9.8 ref 0.1438 diff 0.0011 (reproduces)

## Gate R1 -- non-inferiority to HAR: PASS
- non-inferior on 3/4 assets (need >= 3); panel-mean non-inferior: True (CI-upper 0.0127 vs delta 0.0142)
  - .SPX: champ **mrn_geom** 0.2055 vs HAR har_log_roll 0.2052; delta=0.0144 CI-upper=0.0059 -> NON-INFERIOR
  - .DJI: champ **mrn_geom** 0.2082 vs HAR har_log_roll 0.2028; delta=0.0176 CI-upper=0.0145 -> NON-INFERIOR
  - .FTSE: champ **mrn_mlp_geom** 0.2361 vs HAR har_log 0.2233; delta=0.0152 CI-upper=0.0338 -> INFERIOR
  - .GDAXI: champ **mrn_geom** 0.1436 vs HAR har_log 0.1452; delta=0.0095 CI-upper=0.0035 -> NON-INFERIOR

## Gate R2 -- beat generic chrono-RNNs: FAIL
- vs gru: panel mean-diff 0.0004 (p=0.587, Holm-beat=False); per-asset champion-beats 0/4 (majority=False); sig-opposite=0 (0 -> OK)
- vs lstm: panel mean-diff -0.0062 (p=0.003, Holm-beat=True); per-asset champion-beats 2/4 (majority=False); sig-opposite=0 (0 -> OK)

### Statistical validity
- task-matched DM FPR (H=1, phi=0.19, N=771) = 0.038 [OK; target 0.03-0.07]

## Interpretability: per-timescale readout mass vs HAR {1,5,22}
- geometric ladder tau_i (days): 0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047
- HAR fixes averages at {1, 5, 22} days; the mechanism learns a continuous readout mass over the ladder (does it rediscover HAR's scales and extend the tail?).
  - .SPX (mrn_geom): mass-fraction per tau = [0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.09, 0.10]
  - .DJI (mrn_geom): mass-fraction per tau = [0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.09, 0.10]
  - .GDAXI (mrn_geom): mass-fraction per tau = [0.08, 0.08, 0.08, 0.08, 0.09, 0.09, 0.09, 0.08, 0.08, 0.08, 0.08, 0.08]

## Composed Gate R verdict
- R0=True R1=True R2=False -- see per-gate detail; the deliverable claim (R1) is the load-bearing gate.
