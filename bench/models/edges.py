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

__all__ = ["MLPEdge"]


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
