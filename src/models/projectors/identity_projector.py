"""Identity projector."""

from __future__ import annotations

from src.models.projectors.base import ProjectorBase
from src.utils.protocols import EncoderFeatures


class IdentityProjector(ProjectorBase):
    """No-op feature projector.

    TODO: Keep this as the simplest baseline for verifying that the rest of the
    pipeline is wired correctly.
    """

    def forward(self, features: EncoderFeatures) -> EncoderFeatures:
        return features
