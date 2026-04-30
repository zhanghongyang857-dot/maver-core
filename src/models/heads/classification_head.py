"""Classification head."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.heads.base import HeadBase
from src.utils.protocols import PooledFeatures


class ClassificationHead(HeadBase):
    """Minimal classification head for the 3-way verification task.

    TODO: Keep this head simple until the representation path is stable. If
    label smoothing or calibration is needed later, add it in the training
    wrapper instead of overloading the head.
    """

    def __init__(self, num_classes: int = 3, input_dim: int | None = None, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.LazyLinear(num_classes) if input_dim is None else nn.Linear(input_dim, num_classes)

    def forward(self, features: PooledFeatures) -> torch.Tensor:
        return self.classifier(self.dropout(features.embedding))
