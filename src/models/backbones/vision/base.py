"""Abstract interfaces for vision backbones."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch.nn as nn

from src.utils.protocols import EncoderFeatures, VisionBatch


class VisionBackboneBase(nn.Module, ABC):
    """Abstract vision backbone interface.

    TODO: Replace placeholder vision backbones with wrappers around selected
    image encoders while preserving the `VisionBatch -> EncoderFeatures`
    contract.
    """

    is_enabled: bool = True

    @abstractmethod
    def forward(self, batch: VisionBatch) -> EncoderFeatures:
        """Encode a `VisionBatch` into the unified encoder feature protocol."""
