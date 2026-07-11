One note: further per-run speedup would need kernel fusion (torch.compile/CUDA graphs on the 336-step loop), not batch tweaks â I can prototype that as a follow-up if you want the recurrent runs materially faster.

KT-1 says PIVOT (weakest) â the spline-readout hypothesis is dead at tier-S, and the memory backbone trails linear baselines. How do you want to proceed from the gate?

  1. Close the open question first
     Run Fable's recommended cheap follow-ups: a zero-retrain memory-state-occupancy vs spline-knot diagnostic (explains WHY the spline underperforms â knot utilization), and optionally one grid-calibration-ON MR-KAN retrain (~2h). Inoculates the writeup against the obvious rebuttal before we commit to the pivot. Very unlikely to overturn.
  3. Probe the backbone gap
     The deeper finding is that ALL memory models trail linear at tier-S. Investigate that instead of the readout: e.g. per-horizon error decomposition, or whether the sluggish-memory backbone is fundamentally mismatched to ETTh1 â reframes the research question.


     permform 1, the 3 witha fable agent, also are we using a multilayer mrn and mrkan or single layer? if it is multiple layer i abrturily decided that the memory only recu and fed layers in front of them based on the original desier tation how should i actuall build a stacked mrn also look at other rnn implementation use a fable gaent to investigate this also keep aramemter count low. look at my mrn design to torch i might have also made a porting mistake check docs/ mrn.py that is the original code that might help. also gpu memmory improved but i still see run with 50% mememory used don forget to use your fable supervisor to check your work. how did you  deside the memoty configuration to use did you try other and try stacked in baseline experiemnt and also parameeter search