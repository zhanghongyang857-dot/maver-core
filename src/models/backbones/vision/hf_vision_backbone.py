"""Hugging Face vision backbone adapter."""

from __future__ import annotations

import inspect
from typing import Any

import torch
from transformers import AutoModel, PreTrainedModel

from src.models.backbones.vision.base import VisionBackboneBase
from src.utils.protocols import EncoderFeatures, VisionBatch


class HFVisionBackbone(VisionBackboneBase):
    """Encode images with a pretrained Hugging Face vision encoder.

    This adapter keeps the vision branch on the same unified protocol as the
    text branch while allowing backbone replacement through config.

    TODO: If later experiments need multi-image or region features, extend this
    adapter without breaking `VisionBatch -> EncoderFeatures`.
    """

    def __init__(
        self,
        pretrained_model_name_or_path: str,
        trust_remote_code: bool = False,
        local_files_only: bool = False,
        cache_dir: str | None = None,
        model_kwargs: dict[str, Any] | None = None,
        pooling: str = "cls",
    ) -> None:
        super().__init__()
        self.pretrained_model_name_or_path = pretrained_model_name_or_path
        self.pooling = pooling
        loaded_model: PreTrainedModel = AutoModel.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
            **dict(model_kwargs or {}),
        )
        self.model = self._resolve_vision_model(loaded_model)
        self._forward_arg_names = set(inspect.signature(self.model.forward).parameters)

    def forward(self, batch: VisionBatch) -> EncoderFeatures:
        outputs = self.model(**self._build_inputs(batch), return_dict=True)
        sequence = self._get_sequence(outputs)
        mask = self._get_mask(batch=batch, sequence=sequence)
        pooled = self._get_pooled(outputs=outputs, sequence=sequence, mask=mask)

        return EncoderFeatures(
            sequence=sequence,
            pooled=pooled,
            mask=mask,
            metadata={
                "source": "hf_vision_backbone",
                "model_name": self.pretrained_model_name_or_path,
                "resolved_model_type": type(self.model).__name__,
            },
        )

    def _resolve_vision_model(self, model: PreTrainedModel) -> PreTrainedModel:
        vision_model = getattr(model, "vision_model", None)
        if vision_model is not None:
            return vision_model
        vision_tower = getattr(model, "vision_tower", None)
        if vision_tower is not None:
            return vision_tower
        return model

    def _build_inputs(self, batch: VisionBatch) -> dict[str, torch.Tensor]:
        candidate_inputs = {"pixel_values": batch.pixel_values}
        return {key: value for key, value in candidate_inputs.items() if key in self._forward_arg_names}

    def _get_sequence(self, outputs: Any) -> torch.Tensor:
        sequence = getattr(outputs, "last_hidden_state", None)
        if sequence is None:
            hidden_states = getattr(outputs, "hidden_states", None)
            if hidden_states:
                sequence = hidden_states[-1]
        if sequence is None:
            raise ValueError(
                f"Vision backbone '{self.pretrained_model_name_or_path}' did not return a sequence feature."
            )
        return sequence

    def _get_mask(self, batch: VisionBatch, sequence: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length = sequence.shape[:2]
        if batch.image_mask is None:
            return torch.ones(batch_size, sequence_length, dtype=torch.long, device=sequence.device)
        return batch.image_mask.view(batch_size, 1).expand(batch_size, sequence_length).to(sequence.device)

    def _get_pooled(self, outputs: Any, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is not None:
            return pooled
        image_embeds = getattr(outputs, "image_embeds", None)
        if image_embeds is not None:
            return image_embeds
        if self.pooling == "masked_mean":
            weights = mask.unsqueeze(-1).to(sequence.dtype)
            total = (sequence * weights).sum(dim=1)
            denom = weights.sum(dim=1).clamp_min(1.0)
            return total / denom
        return sequence[:, 0]
