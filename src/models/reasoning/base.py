"""Abstract interfaces for reasoners."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from src.utils.protocols import EncoderFeatures, ReasonerState


class ReasonerBase(nn.Module, ABC):
    """Abstract reasoner interface.

    TODO: Preserve this `ReasonerState -> ReasonerState` boundary even when
    adding stronger multimodal interaction blocks.
    """

    @abstractmethod
    def forward(self, state: ReasonerState) -> ReasonerState:
        """Transform a multimodal state into a new multimodal state."""

    def _ensure_pooled(self, features: EncoderFeatures) -> torch.Tensor:
        if features.pooled is not None:
            return features.pooled
        assert features.sequence is not None
        if features.mask is None:
            return features.sequence.mean(dim=1)
        weights = features.mask.unsqueeze(-1).to(features.sequence.dtype)
        total = (features.sequence * weights).sum(dim=1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return total / denom
