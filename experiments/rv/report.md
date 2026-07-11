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

Trainable params (tier-S, D=1): mrn_geom=5101, mrn_mlp_geom=4966, mrkan_geom=4894, gru=4954, lstm=5067, esn=253.

## Champion (val-frozen, per asset)
- no mechanism finals present (champion undefined).

## Gate R0 -- validity: PASS
- .SPX: HAR-log-roll 0.2052 vs persistence 0.2606 (beats); §9.8 ref 0.2039 diff 0.0013 (reproduces)
- .DJI: HAR-log-roll 0.2028 vs persistence 0.2559 (beats); §9.8 ref 0.1995 diff 0.0033 (reproduces)
- .FTSE: HAR-log-roll 0.2232 vs persistence 0.3827 (beats); §9.8 ref 0.2227 diff 0.0005 (reproduces)
- .GDAXI: HAR-log-roll 0.1449 vs persistence 0.2367 (beats); §9.8 ref 0.1438 diff 0.0011 (reproduces)

## Gate R1 / R2 -- PENDING (no mechanism finals yet)
- R0 (validity) is evaluable from the baselines stage; R1/R2 require the recurrent finals (champion, GRU/LSTM gate baselines).
- launch finals with:

  ```
  PYTHONPATH=$(pwd) .venv/bin/python -m experiments.rv.run --stage finals --out experiments/rv/_run --assets headline --devices cuda:0,cuda:1 --slots 4
  ```

## Composed Gate R verdict
- R0=PASS (validity); R1/R2 pending finals.
