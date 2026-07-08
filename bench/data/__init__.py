"""Data subsystem for the MR-KAN Tier-1 LTSF benchmark harness.

Modules:
    splits   -- canonical Informer 12/4/4 ETT split borders.
    ltsf     -- channel-independent windowing + train-only StandardScaler.
    download -- ETTh1 fetch + SHA-256 verification.

Leakage rules (non-negotiable, see spec sec 4): the StandardScaler is fit on
the train slice only and applied to the full series; the Informer split stops
at the canonical row (14,400 for ETTh1), not len(df); valid window starts are
``range(border1, border2 - L - H + 1)`` so each window has room for both its L
input and its H target.
"""
