"""Claim-centric transformer reasoner."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.reasoning.base import ReasonerBase
from src.utils.protocols import EncoderFeatures, ReasonerState


class _VerificationLayer(nn.Module):
    """One verification layer that updates only the claim branch."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float, ffn_hidden_dim: int) -> None:
        super().__init__()
        self.claim_norm = nn.LayerNorm(hidden_dim)
        self.evidence_norm = nn.LayerNorm(hidden_dim)
        self.vision_norm = nn.LayerNorm(hidden_dim)
        self.ffn_norm = nn.LayerNorm(hidden_dim)

        self.claim_self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.claim_evidence_cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.claim_vision_cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.claim_ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        *,
        claim_sequence: torch.Tensor,
        claim_mask: torch.Tensor,
        evidence_sequence: torch.Tensor,
        evidence_mask: torch.Tensor,
        vision_sequence: torch.Tensor | None,
        vision_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        claim = claim_sequence
        claim = claim + self._self_attention(self.claim_norm(claim), claim_mask)
        claim = self._mask_sequence(claim, claim_mask)

        claim = claim + self._cross_attention(
            query=self.evidence_norm(claim),
            query_mask=claim_mask,
            memory=evidence_sequence,
            memory_mask=evidence_mask,
            attention=self.claim_evidence_cross_attn,
        )
        claim = self._mask_sequence(claim, claim_mask)

        if vision_sequence is not None and vision_mask is not None:
            claim = claim + self._cross_attention(
                query=self.vision_norm(claim),
                query_mask=claim_mask,
                memory=vision_sequence,
                memory_mask=vision_mask,
                attention=self.claim_vision_cross_attn,
            )
            claim = self._mask_sequence(claim, claim_mask)

        claim = claim + self.claim_ffn(self.ffn_norm(claim))
        claim = self._mask_sequence(claim, claim_mask)
        return claim

    def _self_attention(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        safe_mask, all_padding = self._safe_attention_mask(mask)
        attended, _ = self.claim_self_attn(
            query=sequence,
            key=sequence,
            value=sequence,
            key_padding_mask=~safe_mask,
            need_weights=False,
        )
        if all_padding.any():
            attended = attended.clone()
            attended[all_padding] = 0
        return attended

    def _cross_attention(
        self,
        *,
        query: torch.Tensor,
        query_mask: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        attention: nn.MultiheadAttention,
    ) -> torch.Tensor:
        safe_memory_mask, all_padding = self._safe_attention_mask(memory_mask)
        attended, _ = attention(
            query=query,
            key=memory,
            value=memory,
            key_padding_mask=~safe_memory_mask,
            need_weights=False,
        )
        if all_padding.any():
            attended = attended.clone()
            attended[all_padding] = 0
        return self._mask_sequence(attended, query_mask)

    def _mask_sequence(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return sequence * mask.unsqueeze(-1).to(dtype=sequence.dtype)

    def _safe_attention_mask(self, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        safe_mask = mask.bool()
        all_padding = ~safe_mask.any(dim=1)
        if all_padding.any():
            safe_mask = safe_mask.clone()
            safe_mask[all_padding, 0] = True
        return safe_mask, all_padding


class TransformerReasoner(ReasonerBase):
    """Hierarchical verification reasoner that only updates the claim branch."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        ffn_hidden_dim: int | None = None,
        return_pooled: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.return_pooled = return_pooled
        self.layers = nn.ModuleList(
            [
                _VerificationLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    ffn_hidden_dim=ffn_hidden_dim or hidden_dim * 4,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, state: ReasonerState) -> ReasonerState:
        if state.claim is None or state.evidence is None:
            raise ValueError("TransformerReasoner requires both claim and evidence features.")

        claim_sequence, claim_mask = self._to_sequence_and_mask(state.claim)
        evidence_sequence, evidence_mask = self._to_sequence_and_mask(state.evidence)
        vision_sequence = None
        vision_mask = None
        if state.vision is not None:
            vision_sequence, vision_mask = self._to_sequence_and_mask(state.vision)

        claim_sequence = self._validate_hidden_dim(claim_sequence, name="claim")
        evidence_sequence = self._validate_hidden_dim(evidence_sequence, name="evidence")
        if vision_sequence is not None:
            vision_sequence = self._validate_hidden_dim(vision_sequence, name="vision")

        for layer in self.layers:
            claim_sequence = layer(
                claim_sequence=claim_sequence,
                claim_mask=claim_mask,
                evidence_sequence=evidence_sequence,
                evidence_mask=evidence_mask,
                vision_sequence=vision_sequence,
                vision_mask=vision_mask,
            )

        claim_pooled = self._masked_mean(claim_sequence, claim_mask) if self.return_pooled else None
        claim_final = EncoderFeatures(
            sequence=claim_sequence,
            pooled=claim_pooled,
            mask=claim_mask,
            metadata={
                "source": "transformer_reasoner",
                "feature_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "used_vision": vision_sequence is not None,
                "return_pooled": self.return_pooled,
            },
        )
        return ReasonerState(
            claim=claim_final,
            evidence=state.evidence,
            vision=state.vision,
            metadata=state.metadata,
        )

    def _to_sequence_and_mask(self, features: EncoderFeatures) -> tuple[torch.Tensor, torch.Tensor]:
        if features.sequence is not None:
            if features.mask is not None:
                return features.sequence, features.mask
            mask = torch.ones(features.sequence.shape[:2], dtype=torch.long, device=features.sequence.device)
            return features.sequence, mask

        assert features.pooled is not None
        sequence = features.pooled.unsqueeze(1)
        mask = torch.ones(sequence.shape[:2], dtype=torch.long, device=sequence.device)
        return sequence, mask

    def _validate_hidden_dim(self, sequence: torch.Tensor, *, name: str) -> torch.Tensor:
        actual_dim = int(sequence.shape[-1])
        if actual_dim != self.hidden_dim:
            raise ValueError(
                f"TransformerReasoner expected {name} dim {self.hidden_dim}, got {actual_dim}."
            )
        return sequence

    def _masked_mean(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(sequence.dtype)
        total = (sequence * weights).sum(dim=1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return total / denom
