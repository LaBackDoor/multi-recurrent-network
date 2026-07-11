"""MLPEdge — the same-locus MLP replacement for a memory-bank KANLinear edge.

Forward ``[B, in] -> [B, out]``:

    [LayerNorm(in) if in_features > 1 else None] -> Linear(in, hidden)
        -> SiLU -> Linear(hidden, out)

This mirrors KANLinear's behaviour of silently disabling LayerNorm when
``in_features == 1`` (a single-feature LayerNorm collapses to ~0). Because the
bank loop path calls ``per_item[i](memory[:, i, :])`` with a ``[B, in]`` tensor,
an MLPEdge is a drop-in replacement for a memory KANLinear (spec §5.5).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["MLPEdge", "fused_mlp_context"]


def fused_mlp_context(per_item, memory: torch.Tensor) -> torch.Tensor:
    """Batched, numerically-exact fusion of ``sum_i per_item[i](memory[:, i, :])`` for a
    bank of homogeneous MLPEdges (same in/hidden/out, same LayerNorm presence/eps).

    The per-item loop launches ~4 kernels x K items per timestep (LN, fc1, SiLU, fc2) --
    launch-bound. This stacks the K edges' weights and evaluates them as two batched
    matmuls (einsum over the item axis), ~K-fold fewer launches. The per-item MLPEdges
    stay the source of truth (state_dict, .to(), grads all unchanged); this only changes
    HOW their identical arithmetic is scheduled. Returns [B, out].

    memory: [B, K, in].
    """
    K = len(per_item)
    first = per_item[0]
    x = memory  # [B, K, in]
    if first.layer_norm is not None:
        w = torch.stack([m.layer_norm.weight for m in per_item])  # [K, in]
        b = torch.stack([m.layer_norm.bias for m in per_item])    # [K, in]
        mu = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        x = (x - mu) / torch.sqrt(var + first.layer_norm.eps)
        x = x * w + b                                             # [B,K,in] * [K,in]
    W1 = torch.stack([m.fc1.weight for m in per_item])            # [K, H, in]
    b1 = torch.stack([m.fc1.bias for m in per_item])             # [K, H]
    h = torch.einsum("bki,khi->bkh", x, W1) + b1                  # [B, K, H]
    h = F.silu(h)
    W2 = torch.stack([m.fc2.weight for m in per_item])           # [K, out, H]
    b2 = torch.stack([m.fc2.bias for m in per_item])             # [K, out]
    out = torch.einsum("bkh,koh->bko", h, W2) + b2                # [B, K, out]
    return out.sum(1)                                             # [B, out]


class MLPEdge(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden: int,
        use_layernorm: bool,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Mirror KANLinear: LayerNorm is disabled whenever the source width is 1,
        # regardless of the requested flag.
        if use_layernorm and in_features > 1:
            self.layer_norm: nn.Module | None = nn.LayerNorm(in_features)
        else:
            self.layer_norm = None

        self.fc1 = nn.Linear(in_features, hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, out_features)

        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, in] -> [B, out]
        if self.layer_norm is not None:
            x = self.layer_norm(x)
        x = self.fc1(x)
        x = self.act(x)
        return self.fc2(x)
