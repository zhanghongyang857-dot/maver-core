"""Model assembly for multimodal verification."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn

from src.models.backbones.text.base import TextBackboneBase
from src.models.backbones.vision.base import VisionBackboneBase
from src.models.heads.base import HeadBase
from src.models.pooling.base import PoolingBase
from src.models.projectors.base import ProjectorBase
from src.models.reasoning.base import ReasonerBase
from src.models.runtime_context import MMVerifyRuntimeContext
from src.utils.protocols import EncoderFeatures, MMBatch, ModelOutput, PooledFeatures, ReasonerState, TextBatch


class MMVerifyAssembler(nn.Module):
    """Assemble the claim/evidence/vision verification graph."""

    def __init__(
        self,
        text_backbone: TextBackboneBase,
        vision_backbone: VisionBackboneBase,
        text_projector: ProjectorBase,
        vision_projector: ProjectorBase,
        claim_adapter: ProjectorBase,
        evidence_adapter: ProjectorBase,
        evidence_memory_refiner: ProjectorBase,
        vision_memory_refiner: ProjectorBase,
        reasoner: ReasonerBase,
        pooling: PoolingBase,
        head: HeadBase,
    ) -> None:
        super().__init__()
        self.text_backbone = text_backbone
        self.vision_backbone = vision_backbone
        self.text_projector = text_projector
        self.vision_projector = vision_projector
        self.claim_adapter = claim_adapter
        self.evidence_adapter = evidence_adapter
        self.evidence_memory_refiner = evidence_memory_refiner
        self.vision_memory_refiner = vision_memory_refiner
        self.reasoner = reasoner
        self.pooling = pooling
        self.head = head
        self.runtime_context: MMVerifyRuntimeContext | None = None

    def set_runtime_context(self, runtime_context: MMVerifyRuntimeContext) -> None:
        self.runtime_context = runtime_context

    def runtime_context_dict(self) -> dict[str, object] | None:
        if self.runtime_context is None:
            return None
        return self.runtime_context.as_dict()

    def forward(self, batch: MMBatch) -> ModelOutput:
        if not isinstance(batch, MMBatch):
            raise TypeError(f"MMVerifyAssembler expects MMBatch, got {type(batch)!r}.")

        claim_features = self._encode_text_branch(batch.claim, branch_name="claim")
        evidence_features = self._encode_text_branch(batch.evidence, branch_name="evidence")
        evidence_memory = self.evidence_memory_refiner(evidence_features)
        evidence_memory = self._annotate_features(evidence_memory, branch_name="evidence_memory")

        vision_features = None
        if batch.vision is not None and getattr(self.vision_backbone, "is_enabled", True):
            vision_features = self.vision_projector(self.vision_backbone(batch.vision))
            vision_features = self._annotate_features(vision_features, branch_name="vision_projected")
            vision_features = self.vision_memory_refiner(vision_features)
            vision_features = self._annotate_features(vision_features, branch_name="vision_memory")

        self._validate_branch_features(
            claim_features=claim_features,
            evidence_features=evidence_memory,
            vision_features=vision_features,
        )
        self._validate_reasoner_input(
            claim_features=claim_features,
            evidence_features=evidence_memory,
            vision_features=vision_features,
        )

        state = self.reasoner(
            ReasonerState(
                claim=claim_features,
                evidence=evidence_memory,
                vision=vision_features,
                metadata=self._runtime_metadata(sample_ids=batch.sample_ids, batch=batch),
            )
        )

        features_for_pooling = self._select_features_for_pooling(state)
        self._validate_features_for_pooling(features_for_pooling)
        pooled_features = self.pooling(features_for_pooling)
        self._validate_pooled_features(pooled_features)
        logits = self.head(pooled_features)
        predictions = torch.argmax(logits, dim=-1)
        probabilities = torch.softmax(logits, dim=-1)

        return ModelOutput(
            logits=logits,
            predictions=predictions,
            probabilities=probabilities,
            state=state,
            metadata={
                **self._runtime_metadata(sample_ids=batch.sample_ids, batch=batch),
                "logits_dim": int(logits.shape[-1]),
            },
        )

    def module_map(self) -> Mapping[str, nn.Module]:
        return {
            "text_backbone": self.text_backbone,
            "vision_backbone": self.vision_backbone,
            "text_projector": self.text_projector,
            "vision_projector": self.vision_projector,
            "claim_adapter": self.claim_adapter,
            "evidence_adapter": self.evidence_adapter,
            "evidence_memory_refiner": self.evidence_memory_refiner,
            "vision_memory_refiner": self.vision_memory_refiner,
            "reasoner": self.reasoner,
            "pooling": self.pooling,
            "head": self.head,
        }

    def _encode_text_branch(self, token_batch, *, branch_name: str) -> EncoderFeatures:
        features = self.text_backbone(TextBatch(mode="pair", pair=token_batch))
        features = self.text_projector(features)
        features = self._annotate_features(features, branch_name=f"{branch_name}_projected")
        if self.runtime_context is not None:
            self.runtime_context.validate_branch_features(branch_name, features)
        adapter = self.claim_adapter if branch_name == "claim" else self.evidence_adapter
        features = adapter(features)
        return self._annotate_features(features, branch_name=branch_name)

    def _select_features_for_pooling(self, state: ReasonerState) -> EncoderFeatures:
        if state.claim is None:
            raise RuntimeError("ReasonerState does not contain final claim features for pooling.")
        return state.claim

    def _annotate_features(self, features: EncoderFeatures, *, branch_name: str) -> EncoderFeatures:
        feature_dim = self._resolve_feature_dim(features)
        return EncoderFeatures(
            sequence=features.sequence,
            pooled=features.pooled,
            mask=features.mask,
            metadata={
                **features.metadata,
                "branch": branch_name,
                "feature_dim": feature_dim,
                **self._runtime_metadata(),
            },
        )

    def _validate_branch_features(
        self,
        *,
        claim_features: EncoderFeatures,
        evidence_features: EncoderFeatures,
        vision_features: EncoderFeatures | None,
    ) -> None:
        if self.runtime_context is None:
            return
        self.runtime_context.validate_branch_features("claim", claim_features)
        self.runtime_context.validate_branch_features("evidence", evidence_features)
        if vision_features is not None:
            self.runtime_context.validate_branch_features("vision", vision_features)

    def _validate_reasoner_input(
        self,
        *,
        claim_features: EncoderFeatures,
        evidence_features: EncoderFeatures,
        vision_features: EncoderFeatures | None,
    ) -> None:
        if self.runtime_context is None:
            return
        self.runtime_context.validate_reasoner_input(
            claim_features=claim_features,
            evidence_features=evidence_features,
            vision_features=vision_features,
        )

    def _validate_features_for_pooling(self, features: EncoderFeatures) -> None:
        if self.runtime_context is None:
            return
        self.runtime_context.validate_features_for_pooling(features)

    def _validate_pooled_features(self, features: PooledFeatures) -> None:
        if self.runtime_context is None:
            return
        self.runtime_context.validate_pooled_features(features)

    def _resolve_feature_dim(self, features: EncoderFeatures) -> int:
        dims = []
        if features.sequence is not None:
            dims.append(int(features.sequence.shape[-1]))
        if features.pooled is not None:
            dims.append(int(features.pooled.shape[-1]))
        if not dims or len(set(dims)) != 1:
            raise ValueError(f"Inconsistent feature dims encountered in assembler: {dims}.")
        return dims[0]

    def _runtime_metadata(
        self,
        *,
        sample_ids: list[str] | None = None,
        batch: MMBatch | None = None,
    ) -> dict[str, object]:
        metadata = {}
        if self.runtime_context is not None:
            metadata.update(self.runtime_context.as_dict())
        if batch is not None:
            metadata["batch_route_mode"] = batch.metadata.get("route_mode")
        if sample_ids is not None:
            metadata["sample_ids"] = sample_ids
        return metadata
