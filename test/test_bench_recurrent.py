"""Task 5 — Direct-H recurrent wrapper + MRN V0 builder.

DirectHRecurrent runs the MRN/MRKAN core over [B, L, 1] and reads out the last
timestep -> [B, H] (causal, leakage-free direct-H head).
"""

import torch
import torch.nn as nn

from bench.models.recurrent import DirectHRecurrent, build_mrn_v0, count_params


def test_direct_h_last_step_readout():
    m = build_mrn_v0(336, 96, hidden=[8], K=4)
    out = m(torch.rand(3, 336, 1))
    assert out.shape == (3, 96)


def test_direct_h_uses_last_timestep():
    class Core(nn.Module):
        def forward(self, x):
            B, L, _ = x.shape
            # H=5, each timestep t broadcasts its own step index across H
            return torch.arange(L).float().view(1, L, 1).expand(B, L, 5)

    out = DirectHRecurrent(Core())(torch.zeros(2, 7, 1))
    # last timestep index is L-1 = 6 for every one of the H=5 outputs
    assert torch.equal(out[0], torch.full((5,), 6.0))
    assert out.shape == (2, 5)


def test_count_params_reexport_matches():
    # count_params is a single canonical definition re-exported here
    m = build_mrn_v0(336, 96, hidden=[8], K=4)
    assert count_params(m) == sum(p.numel() for p in m.parameters())
