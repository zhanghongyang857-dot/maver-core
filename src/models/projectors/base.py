"""Abstract interfaces for feature projectors."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch.nn as nn

from src.utils.protocols import EncoderFeatures


class ProjectorBase(nn.Module, ABC):
    """Abstract projector interface.

    TODO: Keep projector modules focused on feature-space alignment only. Do not
    move reasoning logic into projector implementations.
    """

    @abstractmethod
    def forward(self, features: EncoderFeatures) -> EncoderFeatures:
        """Project encoder features into the next stage representation space."""
