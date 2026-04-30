"""Abstract interfaces for text backbones."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch.nn as nn

from src.utils.protocols import EncoderFeatures, TextBatch


class TextBackboneBase(nn.Module, ABC):
    """Abstract text backbone interface.

    TODO: Replace placeholder backbones with adapters around selected pretrained
    text encoders while preserving the `TextBatch -> EncoderFeatures` contract.
    """

    @abstractmethod
    def forward(self, batch: TextBatch) -> EncoderFeatures:
        """Encode a `TextBatch` into the unified encoder feature protocol."""
