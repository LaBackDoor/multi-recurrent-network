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
| mrn_geom | 0.2035 | 0.2072 | 0.2236 | **0.1437** |
| mrn_mlp_geom | 0.2530 | 0.2592 | **0.2374** | 0.1589 |
| mrkan_geom | **0.2404** | **0.2378** | 0.2264 | 0.1557 |
| gru | 0.2101 | 0.2117 | 0.2238 | 0.1441 |
| lstm | 0.2175 | 0.2194 | 0.2285 | 0.1485 |
| esn | 0.2274 | 0.2302 | 0.2263 | 0.1432 |

*(bold = val-frozen champion; recurrent QLIKE is seed-mean over 5 seeds)*

Trainable params (tier-S, D=1): mrn_geom=5101, mrn_mlp_geom=4966, mrkan_geom=4894, gru=4954, lstm=5067, esn=253.

## Champion (val-frozen, per asset)
- .SPX: **mrkan_geom** (val QLIKE 0.2639, test 0.2404), .DJI: **mrkan_geom** (val QLIKE 0.3208, test 0.2378), .FTSE: **mrn_mlp_geom** (val QLIKE 0.2930, test 0.2374), .GDAXI: **mrn_geom** (val QLIKE 0.1906, test 0.1437)

## Gate R0 -- validity: PASS
- .SPX: HAR-log-roll 0.2052 vs persistence 0.2606 (beats); §9.8 ref 0.2039 diff 0.0013 (reproduces)
- .DJI: HAR-log-roll 0.2028 vs persistence 0.2559 (beats); §9.8 ref 0.1995 diff 0.0033 (reproduces)
- .FTSE: HAR-log-roll 0.2232 vs persistence 0.3827 (beats); §9.8 ref 0.2227 diff 0.0005 (reproduces)
- .GDAXI: HAR-log-roll 0.1449 vs persistence 0.2367 (beats); §9.8 ref 0.1438 diff 0.0011 (reproduces)

## Gate R1 -- non-inferiority to HAR: FAIL
- non-inferior on 1/4 assets (need >= 3); panel-mean non-inferior: False (CI-upper 0.0330 vs delta 0.0158)
  - .SPX: champ **mrkan_geom** 0.2404 vs HAR har_log_roll 0.2052; delta=0.0167 CI-upper=0.0565 -> INFERIOR
  - .DJI: champ **mrkan_geom** 0.2378 vs HAR har_log_roll 0.2028; delta=0.0221 CI-upper=0.0571 -> INFERIOR
  - .FTSE: champ **mrn_mlp_geom** 0.2374 vs HAR har_log 0.2233; delta=0.0152 CI-upper=0.0368 -> INFERIOR
  - .GDAXI: champ **mrn_geom** 0.1437 vs HAR har_log 0.1452; delta=0.0095 CI-upper=0.0039 -> NON-INFERIOR

### Gate R1 scoped to pre-registered linear-readout MRN (`mrn_geom`): NON-INFERIOR
- non-inferior on 4/4 assets; panel-mean non-inferior: True (CI-upper 0.0057 vs delta 0.0142)
  - .SPX: mrn_geom 0.2035 vs HAR har_log_roll 0.2052; CI-upper=0.0037 -> NON-INFERIOR
  - .DJI: mrn_geom 0.2072 vs HAR har_log_roll 0.2028; CI-upper=0.0131 -> NON-INFERIOR
  - .FTSE: mrn_geom 0.2236 vs HAR har_log 0.2233; CI-upper=0.0077 -> NON-INFERIOR
  - .GDAXI: mrn_geom 0.1437 vs HAR har_log 0.1452; CI-upper=0.0039 -> NON-INFERIOR

## Gate R2 -- beat generic chrono-RNNs: FAIL
- vs gru: panel mean-diff 0.0164 (p=0.994, Holm-beat=False); per-asset champion-beats 0/4 (majority=False); sig-opposite=2 (FAIL)
- vs lstm: panel mean-diff 0.0104 (p=0.995, Holm-beat=False); per-asset champion-beats 1/4 (majority=False); sig-opposite=2 (FAIL)

### Statistical validity
- task-matched DM FPR (H=1, phi=0.37, N=771) = 0.042 [OK; target 0.03-0.07]

## Interpretability: per-timescale readout mass vs HAR {1,5,22}
- geometric ladder tau_i (days): 0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047
- HAR fixes averages at {1, 5, 22} days; the mechanism learns a continuous readout mass over the ladder (does it rediscover HAR's scales and extend the tail?).
  - .GDAXI (mrn_geom): mass-fraction per tau = [0.08, 0.08, 0.08, 0.09, 0.09, 0.09, 0.09, 0.08, 0.08, 0.08, 0.08, 0.08]

## Composed Gate R verdict
- R0=True R1=False R2=False -- see per-gate detail; the deliverable claim (R1) is the load-bearing gate.

### Honest reading (for the writeup)
- The pre-registered *composed* Gate R FAILS (R1 and R2). The automatic val-frozen bakeoff selects the spline (mrkan) on .SPX/.DJI, which val-overfits (wins val, loses test), so protocol-R1 fails; and the mechanism loses to GRU/LSTM, so R2 fails.
- Recoverable, scoped finding: the pre-registered linear-readout MRN (`mrn_geom`, §6/§8.1) is NON-INFERIOR to the best HAR on the headline panel (section above) -- the *mechanism* matches HAR, but val-selection is not robust and the spline/KAN readout adds nothing (consistent with KT-R Gate K, 'KAN demoted').
- Scope: 4 headline assets x H=1 only (68/72 pre-registered asset x horizon cells unrun); pre-COVID sha-pinned mirror; interpretability mass is ~uniform (no sharp rediscovery of HAR's {1,5,22}). Honest scale: workshop / applied (§9.6 'Gate M pass, Gate R fail -> mechanism + boundary-of-competence paper').
