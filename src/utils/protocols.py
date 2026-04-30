"""Formal protocol objects for multimodal verification experiments.

These dataclasses define the only supported payload shapes passed across the
data, model assembly, and training layers. The goal is to keep module
boundaries stable while allowing backbones, projectors, reasoners, and pooling
strategies to be swapped through configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch


Metadata = dict[str, Any]


def _check_rank(name: str, tensor: torch.Tensor, expected_rank: int) -> None:
    """Raise a clear error when a tensor rank violates the contract."""
    if tensor.ndim != expected_rank:
        raise ValueError(
            f"{name} must have rank {expected_rank}, but got shape {tuple(tensor.shape)}."
        )


def _check_same_batch_size(name: str, left: int, right: int) -> None:
    """Raise when two protocol objects do not share the same batch dimension."""
    if left != right:
        raise ValueError(f"{name} batch size mismatch: {left} != {right}.")


@dataclass(slots=True)
class TokenBatch:
    """Standard tokenizer output.

    Shapes:
    - input_ids: [B, L]
    - attention_mask: [B, L]
    - token_type_ids: [B, L] or None
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    token_type_ids: torch.Tensor | None = None

    def __post_init__(self) -> None:
        _check_rank("TokenBatch.input_ids", self.input_ids, 2)
        _check_rank("TokenBatch.attention_mask", self.attention_mask, 2)
        if self.input_ids.shape != self.attention_mask.shape:
            raise ValueError("TokenBatch.input_ids and attention_mask must share shape [B, L].")
        if self.token_type_ids is not None:
            _check_rank("TokenBatch.token_type_ids", self.token_type_ids, 2)
            if self.token_type_ids.shape != self.input_ids.shape:
                raise ValueError("TokenBatch.token_type_ids must share shape [B, L].")

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def sequence_length(self) -> int:
        return int(self.input_ids.shape[1])


@dataclass(slots=True)
class ChunkedTokenBatch:
    """Chunked tokenizer output for long-context routing.

    Shapes:
    - input_ids: [B, C, L]
    - attention_mask: [B, C, L]
    - token_type_ids: [B, C, L] or None
    - chunk_mask: [B, C] or None
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    token_type_ids: torch.Tensor | None = None
    chunk_mask: torch.Tensor | None = None

    def __post_init__(self) -> None:
        _check_rank("ChunkedTokenBatch.input_ids", self.input_ids, 3)
        _check_rank("ChunkedTokenBatch.attention_mask", self.attention_mask, 3)
        if self.input_ids.shape != self.attention_mask.shape:
            raise ValueError(
                "ChunkedTokenBatch.input_ids and attention_mask must share shape [B, C, L]."
            )
        if self.token_type_ids is not None:
            _check_rank("ChunkedTokenBatch.token_type_ids", self.token_type_ids, 3)
            if self.token_type_ids.shape != self.input_ids.shape:
                raise ValueError("ChunkedTokenBatch.token_type_ids must share shape [B, C, L].")
        if self.chunk_mask is not None:
            _check_rank("ChunkedTokenBatch.chunk_mask", self.chunk_mask, 2)
            expected_shape = self.input_ids.shape[:2]
            if tuple(self.chunk_mask.shape) != tuple(expected_shape):
                raise ValueError(
                    "ChunkedTokenBatch.chunk_mask must align with input_ids as [B, C], "
                    f"expected {tuple(expected_shape)}, got {tuple(self.chunk_mask.shape)}."
                )

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def num_chunks(self) -> int:
        return int(self.input_ids.shape[1])

    @property
    def sequence_length(self) -> int:
        return int(self.input_ids.shape[2])


TextTokenBatch = TokenBatch | ChunkedTokenBatch


@dataclass(slots=True)
class TextBatch:
    """Unified text input for multimodal verification.

    Rules:
    - mode == "pair": pair is required, claim/context must be None.
    - mode == "dual": claim and context are required, pair must be None.
    """

    mode: Literal["pair", "dual"]
    pair: TextTokenBatch | None = None
    claim: TextTokenBatch | None = None
    context: TextTokenBatch | None = None

    def __post_init__(self) -> None:
        if self.mode == "pair":
            if self.pair is None or self.claim is not None or self.context is not None:
                raise ValueError(
                    "TextBatch(mode='pair') requires pair != None and claim/context == None."
                )
        elif self.mode == "dual":
            if self.pair is not None or self.claim is None or self.context is None:
                raise ValueError(
                    "TextBatch(mode='dual') requires pair == None and claim/context != None."
                )
            _check_same_batch_size(
                "TextBatch.dual",
                self.claim.batch_size,
                self.context.batch_size,
            )
        else:
            raise ValueError(f"Unsupported TextBatch mode: {self.mode}.")

    @property
    def batch_size(self) -> int:
        if self.mode == "pair":
            assert self.pair is not None
            return self.pair.batch_size
        assert self.claim is not None
        return self.claim.batch_size


@dataclass(slots=True)
class VisionBatch:
    """Unified vision input.

    Semantics:
    - pixel_values contains processed image tensors in a batch-first format.
    - image_mask is an input-level mask. It is not the encoder output sequence
      mask and may be None when the vision backbone does not need it.
    """

    pixel_values: torch.Tensor
    image_mask: torch.Tensor | None = None
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.pixel_values.ndim < 4:
            raise ValueError(
                "VisionBatch.pixel_values must be batch-first and at least rank 4, "
                f"but got shape {tuple(self.pixel_values.shape)}."
            )
        if self.image_mask is not None and self.image_mask.shape[0] != self.pixel_values.shape[0]:
            raise ValueError("VisionBatch.image_mask must share the batch dimension with pixel_values.")

    @property
    def batch_size(self) -> int:
        return int(self.pixel_values.shape[0])


@dataclass(slots=True)
class MMBatch:
    """Training entry batch.

    This is the only supported output of the collator/DataModule layer and the
    only supported input to the assembler and LightningModule layers.
    """

    sample_ids: list[str]
    claim: TextTokenBatch
    evidence: TextTokenBatch
    vision: VisionBatch | None = None
    label_ids: torch.Tensor | None = None
    metadata: Metadata = field(default_factory=dict)
    text_mode: Literal["pair", "dual"] = "dual"
    pair: TextTokenBatch | None = None

    def __post_init__(self) -> None:
        if len(self.sample_ids) != self.claim.batch_size:
            raise ValueError("MMBatch.sample_ids length must match the claim batch size.")
        _check_same_batch_size("MMBatch.claim_vs_evidence", self.claim.batch_size, self.evidence.batch_size)
        if self.text_mode == "pair" and self.pair is None:
            raise ValueError("MMBatch(text_mode='pair') requires pair != None.")
        if self.text_mode not in {"pair", "dual"}:
            raise ValueError(f"Unsupported MMBatch.text_mode: {self.text_mode}.")
        if self.pair is not None:
            _check_same_batch_size("MMBatch.claim_vs_pair", self.claim.batch_size, self.pair.batch_size)
        if self.vision is not None:
            _check_same_batch_size("MMBatch.claim_vs_vision", self.claim.batch_size, self.vision.batch_size)
        if self.label_ids is not None:
            _check_rank("MMBatch.label_ids", self.label_ids, 1)
            if int(self.label_ids.shape[0]) != self.claim.batch_size:
                raise ValueError("MMBatch.label_ids must have shape [B].")

    @property
    def batch_size(self) -> int:
        return self.claim.batch_size

    @property
    def text(self) -> TextBatch:
        if self.text_mode == "pair":
            assert self.pair is not None
            return TextBatch(mode="pair", pair=self.pair)
        return TextBatch(mode="dual", claim=self.claim, context=self.evidence)


@dataclass(slots=True)
class EncoderFeatures:
    """Unified encoder output for text and vision backbones.

    Shapes:
    - sequence: [B, L, D] or None
    - pooled: [B, D] or None
    - mask: [B, L] or None, aligned with sequence
    """

    sequence: torch.Tensor | None = None
    pooled: torch.Tensor | None = None
    mask: torch.Tensor | None = None
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sequence is None and self.pooled is None:
            raise ValueError("EncoderFeatures requires at least one of sequence or pooled.")

        if self.sequence is not None:
            _check_rank("EncoderFeatures.sequence", self.sequence, 3)
        if self.pooled is not None:
            _check_rank("EncoderFeatures.pooled", self.pooled, 2)

        if self.sequence is not None and self.pooled is not None:
            _check_same_batch_size(
                "EncoderFeatures.sequence_vs_pooled",
                int(self.sequence.shape[0]),
                int(self.pooled.shape[0]),
            )

        if self.mask is not None:
            if self.sequence is None:
                raise ValueError("EncoderFeatures.mask requires sequence to be present.")
            _check_rank("EncoderFeatures.mask", self.mask, 2)
            expected_shape = (int(self.sequence.shape[0]), int(self.sequence.shape[1]))
            if tuple(self.mask.shape) != expected_shape:
                raise ValueError(
                    "EncoderFeatures.mask must align with sequence as [B, L], "
                    f"expected {expected_shape}, got {tuple(self.mask.shape)}."
                )

    @property
    def batch_size(self) -> int:
        if self.sequence is not None:
            return int(self.sequence.shape[0])
        assert self.pooled is not None
        return int(self.pooled.shape[0])


@dataclass(slots=True)
class ReasonerState:
    """Unified reasoner input/output state centered on the dynamic claim branch."""

    claim: EncoderFeatures | None = None
    evidence: EncoderFeatures | None = None
    vision: EncoderFeatures | None = None
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.claim is None and self.evidence is None and self.vision is None:
            raise ValueError("ReasonerState requires at least one of claim, evidence, or vision.")

        batch_sizes = [
            features.batch_size
            for features in (self.claim, self.evidence, self.vision)
            if features is not None
        ]
        reference = batch_sizes[0]
        for batch_size in batch_sizes[1:]:
            _check_same_batch_size("ReasonerState", reference, batch_size)

    @property
    def batch_size(self) -> int:
        for features in (self.claim, self.evidence, self.vision):
            if features is not None:
                return features.batch_size
        raise RuntimeError("ReasonerState is invalid without any active features.")


@dataclass(slots=True)
class PooledFeatures:
    """Unified output for pooling modules."""

    embedding: torch.Tensor
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_rank("PooledFeatures.embedding", self.embedding, 2)

    @property
    def batch_size(self) -> int:
        return int(self.embedding.shape[0])


@dataclass(slots=True)
class ModelOutput:
    """Unified forward output consumed by the LightningModule."""

    logits: torch.Tensor
    predictions: torch.Tensor | None = None
    probabilities: torch.Tensor | None = None
    loss: torch.Tensor | None = None
    state: ReasonerState | None = None
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_rank("ModelOutput.logits", self.logits, 2)

        if self.predictions is not None:
            _check_rank("ModelOutput.predictions", self.predictions, 1)
            if int(self.predictions.shape[0]) != int(self.logits.shape[0]):
                raise ValueError("ModelOutput.predictions must have shape [B].")

        if self.probabilities is not None:
            _check_rank("ModelOutput.probabilities", self.probabilities, 2)
            if self.probabilities.shape != self.logits.shape:
                raise ValueError("ModelOutput.probabilities must share shape [B, C] with logits.")

        if self.state is not None:
            _check_same_batch_size(
                "ModelOutput.logits_vs_state",
                int(self.logits.shape[0]),
                self.state.batch_size,
            )

    @property
    def batch_size(self) -> int:
        return int(self.logits.shape[0])
