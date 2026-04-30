"""Static memory refiner built from one self-attention block."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.projectors.base import ProjectorBase
from src.utils.protocols import EncoderFeatures


class SelfAttentionMemoryRefiner(ProjectorBase):
    """Refine projected memory once before claim-centric reasoning."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        ffn_hidden_dim: int | None = None,
        return_pooled: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.return_pooled = return_pooled
        self.self_attn_norm = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_hidden_dim or hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden_dim or hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, features: EncoderFeatures) -> EncoderFeatures:
        sequence, mask = self._to_sequence_and_mask(features)
        self._validate_hidden_dim(sequence)

        sequence = self._refine_sequence(sequence, mask)
        pooled = self._masked_mean(sequence, mask) if self.return_pooled else None

        return EncoderFeatures(
            sequence=sequence,
            pooled=pooled,
            mask=mask,
            metadata={
                **features.metadata,
                "source": "self_attention_memory_refiner",
                "feature_dim": self.hidden_dim,
                "return_pooled": self.return_pooled,
            },
        )

    def _refine_sequence(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        safe_mask, all_padding = self._safe_attention_mask(mask)
        attended, _ = self.self_attn(
            query=self.self_attn_norm(sequence),
            key=self.self_attn_norm(sequence),
            value=self.self_attn_norm(sequence),
            key_padding_mask=~safe_mask.bool(),
            need_weights=False,
        )
        if all_padding.any():
            attended = attended.clone()
            attended[all_padding] = 0
        sequence = self._mask_sequence(sequence + attended, mask)

        refined = self.ffn(self.ffn_norm(sequence))
        sequence = self._mask_sequence(sequence + refined, mask)
        return sequence

    def _to_sequence_and_mask(self, features: EncoderFeatures) -> tuple[torch.Tensor, torch.Tensor]:
        if features.sequence is not None:
            if features.mask is not None:
                return features.sequence, features.mask
            mask = torch.ones(features.sequence.shape[:2], dtype=torch.long, device=features.sequence.device)
            return features.sequence, mask

        if features.pooled is None:
            raise ValueError("SelfAttentionMemoryRefiner requires sequence or pooled features.")
        sequence = features.pooled.unsqueeze(1)
        mask = torch.ones(sequence.shape[:2], dtype=torch.long, device=sequence.device)
        return sequence, mask

    def _validate_hidden_dim(self, sequence: torch.Tensor) -> None:
        actual_dim = int(sequence.shape[-1])
        if actual_dim != self.hidden_dim:
            raise ValueError(
                f"SelfAttentionMemoryRefiner expected hidden dim {self.hidden_dim}, got {actual_dim}."
            )

    def _safe_attention_mask(self, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        safe_mask = mask.bool()
        all_padding = ~safe_mask.any(dim=1)
        if all_padding.any():
            safe_mask = safe_mask.clone()
            safe_mask[all_padding, 0] = True
        return safe_mask, all_padding

    def _mask_sequence(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return sequence * mask.unsqueeze(-1).to(dtype=sequence.dtype)

    def _masked_mean(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(sequence.dtype)
        total = (sequence * weights).sum(dim=1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return total / denom
