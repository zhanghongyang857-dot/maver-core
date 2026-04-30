"""Centralized utilities for applying freeze strategies."""

from __future__ import annotations

from collections.abc import Mapping

import torch.nn as nn


def set_module_trainable(module: nn.Module, trainable: bool) -> None:
    """Set `requires_grad` consistently for every parameter in a module."""
    for parameter in module.parameters():
        parameter.requires_grad = trainable


def apply_freeze_flags(module_map: Mapping[str, nn.Module], freeze_flags: Mapping[str, bool] | None) -> None:
    """Apply a simple config-driven freeze policy.

    `freeze_flags[name] == True` means that module `name` should be frozen.
    Unknown keys are rejected so freeze policy stays explicit.
    """

    if freeze_flags is None:
        return

    unknown_keys = sorted(set(freeze_flags) - set(module_map))
    if unknown_keys:
        raise KeyError(f"Unknown freeze targets: {unknown_keys}")

    for name, module in module_map.items():
        freeze = bool(freeze_flags.get(name, False))
        set_module_trainable(module, trainable=not freeze)


def count_trainable_parameters(module: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
