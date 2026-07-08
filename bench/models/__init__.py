"""Model subsystem for the MR-KAN benchmark harness.

``count_params`` is defined ONCE here (a leaf module that imports nothing from
``bench``) and re-exported from ``dlinear`` and ``recurrent`` so both
``from bench.models.dlinear import count_params`` and
``from bench.models.recurrent import count_params`` resolve to the same
function without any circular import.
"""

import torch.nn as nn


def count_params(model: nn.Module) -> int:
    """Total number of trainable parameters (registered buffers excluded).

    ``nn.Module.parameters()`` yields only ``nn.Parameter`` tensors, so KAN grid
    buffers and layer-link-ratio buffers are correctly excluded.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["count_params"]
