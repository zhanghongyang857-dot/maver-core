"""Attentive pooling over sequence features."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.pooling.base import PoolingBase
from src.utils.protocols import EncoderFeatures, PooledFeatures


class AttentivePooling(PoolingBase):
    """Read out a sequence with masked attentive pooling."""

    def __init__(self, input_dim: int | None = None, hidden_dim: int | None = None, dropout: float = 0.1) -> None:
        super().__init__()
        scorer_hidden_dim = hidden_dim or input_dim or 256
        self.score_proj = (
            nn.LazyLinear(scorer_hidden_dim)
            if input_dim is None
            else nn.Linear(input_dim, scorer_hidden_dim)
        )
        self.score_vector = nn.Linear(scorer_hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: EncoderFeatures) -> PooledFeatures:
        if features.sequence is None:
            raise ValueError("AttentivePooling requires sequence features.")

        mask = features.mask
        if mask is None:
            mask = torch.ones(features.sequence.shape[:2], dtype=torch.long, device=features.sequence.device)

        sequence = features.sequence
        scores = self.score_vector(torch.tanh(self.score_proj(sequence))).squeeze(-1)
        scores = scores.masked_fill(~mask.bool(), torch.finfo(scores.dtype).min)
        attention = torch.softmax(scores, dim=-1)
        attention = attention * mask.to(dtype=attention.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        embedding = torch.sum(sequence * attention.unsqueeze(-1), dim=1)
        embedding = self.dropout(embedding)

        return PooledFeatures(
            embedding=embedding,
            metadata={
                **features.metadata,
                "source": "attentive_pooling",
                "embedding_dim": int(embedding.shape[-1]),
            },
        )
