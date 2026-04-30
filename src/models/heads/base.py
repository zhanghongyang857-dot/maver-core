"""Abstract interfaces for task heads."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from src.utils.protocols import PooledFeatures


class HeadBase(nn.Module, ABC):
    """Abstract task head interface.

    TODO: Keep heads narrow and task-specific. Training loss and logging belong
    in the LightningModule, not here.
    """

    @abstractmethod
    def forward(self, features: PooledFeatures) -> torch.Tensor:
        """Map pooled features to task logits."""
