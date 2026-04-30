"""Hugging Face text backbone adapter."""

from __future__ import annotations

import inspect
from typing import Any

import torch
from transformers import AutoModel, PreTrainedModel

from src.models.backbones.text.base import TextBackboneBase
from src.utils.protocols import ChunkedTokenBatch, EncoderFeatures, TextBatch, TokenBatch


class HFTextBackbone(TextBackboneBase):
    """Encode pair/dual text inputs with a pretrained Hugging Face encoder.

    This adapter preserves the repository contract:
    `TextBatch -> EncoderFeatures(sequence, pooled, mask)`.
    """

    def __init__(
        self,
        pretrained_model_name_or_path: str,
        trust_remote_code: bool = False,
        local_files_only: bool = False,
        cache_dir: str | None = None,
        model_kwargs: dict[str, Any] | None = None,
        pooling: str = "masked_mean",
    ) -> None:
        super().__init__()
        self.pretrained_model_name_or_path = pretrained_model_name_or_path
        self.pooling = pooling
        self.model: PreTrainedModel = AutoModel.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
            **dict(model_kwargs or {}),
        )
        self._forward_arg_names = set(inspect.signature(self.model.forward).parameters)

    def forward(self, batch: TextBatch) -> EncoderFeatures:
        if batch.mode == "pair":
            assert batch.pair is not None
            features = self._encode_token_batch(batch.pair)
            return EncoderFeatures(
                sequence=features.sequence,
                pooled=features.pooled,
                mask=features.mask,
                metadata={
                    **features.metadata,
                    "source": "hf_text_backbone",
                    "model_name": self.pretrained_model_name_or_path,
                    "text_mode": "pair",
                },
            )

        if batch.mode == "dual":
            assert batch.claim is not None
            assert batch.context is not None
            claim_features = self._encode_token_batch(batch.claim)
            context_features = self._encode_token_batch(batch.context)
            features = self._merge_dual_features(claim_features=claim_features, context_features=context_features)
            return EncoderFeatures(
                sequence=features.sequence,
                pooled=features.pooled,
                mask=features.mask,
                metadata={
                    **features.metadata,
                    "source": "hf_text_backbone",
                    "model_name": self.pretrained_model_name_or_path,
                    "text_mode": "dual",
                },
            )

        raise ValueError(f"Unsupported TextBatch mode: {batch.mode}.")

    def _encode_token_batch(self, token_batch: TokenBatch | ChunkedTokenBatch) -> EncoderFeatures:
        if isinstance(token_batch, TokenBatch):
            outputs = self.model(**self._build_inputs(token_batch), return_dict=True)
            sequence = self._get_sequence(outputs)
            pooled = self._get_pooled(
                outputs=outputs,
                sequence=sequence,
                attention_mask=token_batch.attention_mask,
            )
            return EncoderFeatures(
                sequence=sequence,
                pooled=pooled,
                mask=token_batch.attention_mask,
                metadata={"chunking_mode": "disabled"},
            )

        flat_batch = self._flatten_chunked_batch(token_batch)
        outputs = self.model(**self._build_inputs(flat_batch), return_dict=True)
        sequence = self._get_sequence(outputs)
        pooled = self._masked_mean(sequence, flat_batch.attention_mask)

        batch_size, num_chunks = token_batch.input_ids.shape[:2]
        chunk_sequence = pooled.view(batch_size, num_chunks, -1)
        chunk_mask = token_batch.chunk_mask
        if chunk_mask is None:
            chunk_mask = torch.ones((batch_size, num_chunks), dtype=torch.long, device=chunk_sequence.device)
        else:
            chunk_mask = chunk_mask.to(device=chunk_sequence.device)
        chunk_sequence = chunk_sequence * chunk_mask.unsqueeze(-1).to(chunk_sequence.dtype)
        chunk_pooled = self._masked_mean(chunk_sequence, chunk_mask)

        return EncoderFeatures(
            sequence=chunk_sequence,
            pooled=chunk_pooled,
            mask=chunk_mask,
            metadata={
                "chunking_mode": "chunked",
                "num_chunks": int(num_chunks),
            },
        )

    def _flatten_chunked_batch(self, token_batch: ChunkedTokenBatch) -> TokenBatch:
        batch_size, num_chunks, sequence_length = token_batch.input_ids.shape
        input_ids = token_batch.input_ids.view(batch_size * num_chunks, sequence_length)
        attention_mask = token_batch.attention_mask.view(batch_size * num_chunks, sequence_length)
        token_type_ids = None
        if token_batch.token_type_ids is not None:
            token_type_ids = token_batch.token_type_ids.view(batch_size * num_chunks, sequence_length)
        return TokenBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

    def _merge_dual_features(
        self,
        *,
        claim_features: EncoderFeatures,
        context_features: EncoderFeatures,
    ) -> EncoderFeatures:
        claim_sequence, claim_mask = self._to_sequence_and_mask(claim_features)
        context_sequence, context_mask = self._to_sequence_and_mask(context_features)
        sequence = torch.cat([claim_sequence, context_sequence], dim=1)
        mask = torch.cat([claim_mask, context_mask], dim=1)
        pooled = self._masked_mean(sequence, mask)

        chunking_mode = "chunked" if (
            claim_features.metadata.get("chunking_mode") == "chunked"
            or context_features.metadata.get("chunking_mode") == "chunked"
        ) else "disabled"

        return EncoderFeatures(
            sequence=sequence,
            pooled=pooled,
            mask=mask,
            metadata={
                "chunking_mode": chunking_mode,
                "claim_sequence_length": int(claim_sequence.shape[1]),
                "context_sequence_length": int(context_sequence.shape[1]),
            },
        )

    def _build_inputs(self, token_batch: TokenBatch) -> dict[str, torch.Tensor]:
        candidate_inputs = {
            "input_ids": token_batch.input_ids,
            "attention_mask": token_batch.attention_mask,
            "token_type_ids": token_batch.token_type_ids,
        }
        return {
            key: value
            for key, value in candidate_inputs.items()
            if value is not None and key in self._forward_arg_names
        }

    def _get_sequence(self, outputs: Any) -> torch.Tensor:
        sequence = getattr(outputs, "last_hidden_state", None)
        if sequence is None:
            raise ValueError(
                f"Text backbone '{self.pretrained_model_name_or_path}' did not return last_hidden_state."
            )
        return sequence

    def _get_pooled(self, outputs: Any, sequence: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is not None:
            return pooled
        if self.pooling == "cls":
            return sequence[:, 0]
        return self._masked_mean(sequence, attention_mask)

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

    def _masked_mean(self, sequence: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        weights = attention_mask.unsqueeze(-1).to(sequence.dtype)
        total = (sequence * weights).sum(dim=1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return total / denom
