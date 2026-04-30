"""Two-layer MLP projector for unified representation alignment."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.projectors.base import ProjectorBase
from src.utils.protocols import EncoderFeatures


class _ProjectorMLP(nn.Module):
    """Project one feature tensor with a lightweight MLP."""

    def __init__(
        self,
        *,
        output_dim: int,
        input_dim: int | None,
        hidden_dim: int,
        use_layer_norm: bool,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_proj = nn.LazyLinear(hidden_dim) if input_dim is None else nn.Linear(input_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(output_dim) if use_layer_norm else nn.Identity()

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        hidden_inputs = self._align_dtype(tensor, self.input_proj)
        hidden = self.input_proj(hidden_inputs)
        hidden = self.activation(hidden)
        hidden = self.dropout(hidden)

        output_inputs = self._align_dtype(hidden, self.output_proj)
        output = self.output_proj(output_inputs)
        return self.norm(output)

    def _align_dtype(self, tensor: torch.Tensor, layer: nn.Module) -> torch.Tensor:
        weight = getattr(layer, "weight", None)
        if weight is None or tensor.dtype == weight.dtype:
            return tensor
        return tensor.to(dtype=weight.dtype)


class MLPProjector(ProjectorBase):
    """Project sequence and pooled features into the shared representation space."""

    def __init__(
        self,
        output_dim: int,
        input_dim: int | None = None,
        hidden_dim: int | None = None,
        use_layer_norm: bool = True,
        dropout: float = 0.0,
        project_pooled: bool = True,
    ) -> None:
        super().__init__()
        projector_hidden_dim = hidden_dim or output_dim
        self.output_dim = output_dim
        self.project_pooled = project_pooled
        self.sequence_mlp = _ProjectorMLP(
            output_dim=output_dim,
            input_dim=input_dim,
            hidden_dim=projector_hidden_dim,
            use_layer_norm=use_layer_norm,
            dropout=dropout,
        )
        self.pooled_mlp = (
            _ProjectorMLP(
                output_dim=output_dim,
                input_dim=input_dim,
                hidden_dim=projector_hidden_dim,
                use_layer_norm=use_layer_norm,
                dropout=dropout,
            )
            if project_pooled
            else None
        )

    def forward(self, features: EncoderFeatures) -> EncoderFeatures:
        sequence = None
        pooled = None

        if features.sequence is not None:
            sequence = self.sequence_mlp(features.sequence)
        if self.pooled_mlp is not None and features.pooled is not None:
            pooled = self.pooled_mlp(features.pooled)

        if sequence is None and pooled is None:
            raise ValueError("MLPProjector requires at least one feature tensor.")

        return EncoderFeatures(
            sequence=sequence,
            pooled=pooled,
            mask=features.mask,
            metadata={
                **features.metadata,
                "source": "mlp_projector",
                "feature_dim": self.output_dim,
                "project_pooled": self.project_pooled,
            },
        )
