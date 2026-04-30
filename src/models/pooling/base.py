"""Abstract interfaces for pooling modules."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch.nn as nn

from src.utils.protocols import EncoderFeatures, PooledFeatures


class PoolingBase(nn.Module, ABC):
    """Abstract pooling interface.

    TODO: Keep pooling modules responsible only for reducing features to a
    single embedding. They should not own classification logic.
    """

    @abstractmethod
    def forward(self, features: EncoderFeatures) -> PooledFeatures:
        """Pool encoder features into a single batch embedding."""
