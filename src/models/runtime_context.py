"""Runtime context and dimension contract for formal mm_verify routes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.utils.protocols import EncoderFeatures, PooledFeatures


def _cfg_value(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _feature_dim(features: EncoderFeatures, *, name: str) -> int:
    dims = []
    if features.sequence is not None:
        dims.append(int(features.sequence.shape[-1]))
    if features.pooled is not None:
        dims.append(int(features.pooled.shape[-1]))

    if not dims:
        raise ValueError(f"{name} does not contain any feature tensors.")
    if len(set(dims)) != 1:
        raise ValueError(f"{name} has inconsistent feature dims: {dims}.")
    return dims[0]


@dataclass(frozen=True, slots=True)
class MMVerifyRuntimeContext:
    """Formal route context used for logging and shape validation."""

    route_mode: str
    modality_mode: str
    text_encoder_mode: str
    text_chunking_mode: str
    vision_encoder_mode: str
    projector_mode: str
    fusion_mode: str
    pooling_mode: str
    freeze_mode: str
    classifier_mode: str
    loss_mode: str
    representation_dim: int | None
    use_text: bool
    use_vision: bool

    @property
    def active_branches(self) -> tuple[str, ...]:
        branches = ["claim", "evidence"]
        if self.use_vision:
            branches.append("vision")
        return tuple(branches)

    @property
    def branch_representation_dim(self) -> int | None:
        return self.representation_dim

    @property
    def reasoner_output_dim(self) -> int | None:
        return self.representation_dim

    @property
    def head_input_dim(self) -> int | None:
        return self.representation_dim

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["active_branches"] = list(self.active_branches)
        payload["branch_representation_dim"] = self.branch_representation_dim
        payload["reasoner_output_dim"] = self.reasoner_output_dim
        payload["head_input_dim"] = self.head_input_dim
        return payload

    def validate_branch_features(self, branch_name: str, features: EncoderFeatures) -> None:
        expected_dim = self.branch_representation_dim
        if expected_dim is None:
            return
        actual_dim = _feature_dim(features, name=f"{branch_name} features")
        if actual_dim != expected_dim:
            raise ValueError(
                f"{branch_name} branch feature dim mismatch: expected {expected_dim}, got {actual_dim} "
                f"for route={self.route_mode}."
            )

    def validate_reasoner_input(
        self,
        *,
        claim_features: EncoderFeatures,
        evidence_features: EncoderFeatures,
        vision_features: EncoderFeatures | None,
    ) -> None:
        self.validate_branch_features("claim", claim_features)
        self.validate_branch_features("evidence", evidence_features)
        if vision_features is not None:
            self.validate_branch_features("vision", vision_features)

    def validate_features_for_pooling(self, features: EncoderFeatures) -> None:
        expected_dim = self.head_input_dim
        if expected_dim is None:
            return
        actual_dim = _feature_dim(features, name="features_for_pooling")
        if actual_dim != expected_dim:
            raise ValueError(
                f"Pooling input dim mismatch: expected {expected_dim}, got {actual_dim} "
                f"for route={self.route_mode}."
            )

    def validate_pooled_features(self, features: PooledFeatures) -> None:
        expected_dim = self.head_input_dim
        if expected_dim is None:
            return
        actual_dim = int(features.embedding.shape[-1])
        if actual_dim != expected_dim:
            raise ValueError(
                f"Head input dim mismatch: expected {expected_dim}, got {actual_dim} "
                f"for route={self.route_mode}."
            )


def build_mm_verify_runtime_context(
    *,
    route: Any | None,
    modality: Any | None,
    text_encoder: Any | None,
    vision_encoder: Any | None,
    projector: Any | None,
    fusion: Any | None,
    pooling: Any | None,
    freeze: Any | None,
    classifier: Any | None,
    loss: Any | None,
    representation_dim: int | None,
) -> MMVerifyRuntimeContext:
    return MMVerifyRuntimeContext(
        route_mode=str(_cfg_value(route, "mode", "unknown")),
        modality_mode=str(_cfg_value(modality, "mode", "unknown")),
        text_encoder_mode=str(_cfg_value(text_encoder, "mode", "unknown")),
        text_chunking_mode=str(_cfg_value(text_encoder, "chunking_mode", "disabled")),
        vision_encoder_mode=str(_cfg_value(vision_encoder, "mode", "unknown")),
        projector_mode=str(_cfg_value(projector, "mode", "unknown")),
        fusion_mode=str(_cfg_value(fusion, "mode", "unknown")),
        pooling_mode=str(_cfg_value(pooling, "mode", "unknown")),
        freeze_mode=str(_cfg_value(freeze, "mode", "unknown")),
        classifier_mode=str(_cfg_value(classifier, "mode", "unknown")),
        loss_mode=str(_cfg_value(loss, "mode", "unknown")),
        representation_dim=representation_dim,
        use_text=bool(_cfg_value(modality, "use_text", True)),
        use_vision=bool(_cfg_value(modality, "use_vision", False)),
    )
