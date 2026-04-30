"""Helpers for logging and exporting the formal mm_verify mainline context."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf
from torch.nn.parameter import UninitializedParameter


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _cfg_target(cfg: Any) -> str | None:
    return _cfg_get(cfg, "_target_")


def _cfg_model_name(cfg: Any) -> str | None:
    return _cfg_get(cfg, "pretrained_model_name_or_path")


def _cfg_data_files(cfg_section: Any, split_name: str) -> list[str]:
    plural_value = _cfg_get(cfg_section, f"{split_name}_files")
    if plural_value is not None:
        resolved = _resolved_cfg(plural_value)
        if isinstance(resolved, list):
            return [str(item) for item in resolved]
    singular_value = _cfg_get(cfg_section, f"{split_name}_file")
    if singular_value is None:
        return []
    return [str(singular_value)]


def _resolved_cfg(cfg: Any) -> Any:
    if cfg is None:
        return None
    if OmegaConf.is_config(cfg):
        return OmegaConf.to_container(cfg, resolve=True)
    return cfg


def _configured_objects_summary(cfg_section: Any) -> list[dict[str, Any]]:
    if not isinstance(cfg_section, DictConfig):
        return []

    objects: list[dict[str, Any]] = []
    for name, item in cfg_section.items():
        if isinstance(item, DictConfig) and "_target_" in item:
            objects.append(
                {
                    "name": str(name),
                    "target": _cfg_target(item),
                    "monitor": _cfg_get(item, "monitor"),
                    "mode": _cfg_get(item, "mode"),
                }
            )
    return objects


def _runtime_logger_summary(loggers: list[Any] | None) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for logger in loggers or []:
        summaries.append(
            {
                "class_name": logger.__class__.__name__,
                "save_dir": str(getattr(logger, "save_dir", "")) or None,
                "name": getattr(logger, "name", None),
                "version": to_jsonable(getattr(logger, "version", None)),
                "log_dir": str(getattr(logger, "log_dir", "")) or None,
            }
        )
    return summaries


def _runtime_callback_summary(callbacks: list[Any] | None) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for callback in callbacks or []:
        summaries.append(
            {
                "class_name": callback.__class__.__name__,
                "monitor": getattr(callback, "monitor", None),
                "mode": getattr(callback, "mode", None),
                "dirpath": str(getattr(callback, "dirpath", "")) or None,
                "save_last": getattr(callback, "save_last", None),
            }
        )
    return summaries


def _parameter_numel(parameter: Any) -> int:
    if isinstance(parameter, UninitializedParameter):
        return 0
    return int(parameter.numel())


def _parameter_stats(module: Any) -> dict[str, int]:
    parameters = list(module.parameters())
    return {
        "total": sum(_parameter_numel(parameter) for parameter in parameters),
        "trainable": sum(_parameter_numel(parameter) for parameter in parameters if parameter.requires_grad),
        "non_trainable": sum(
            _parameter_numel(parameter) for parameter in parameters if not parameter.requires_grad
        ),
        "uninitialized": sum(
            1 for parameter in parameters if isinstance(parameter, UninitializedParameter)
        ),
    }


def _assembler_module_stats(model: Any) -> dict[str, dict[str, int]]:
    assembler = getattr(model, "assembler", None)
    module_map = getattr(assembler, "module_map", None)
    if not callable(module_map):
        return {}

    stats: dict[str, dict[str, int]] = {}
    for name, module in module_map().items():
        if module is None or not hasattr(module, "parameters"):
            continue
        stats[str(name)] = _parameter_stats(module)
    return stats


def _config_snapshot_paths(cfg: DictConfig) -> dict[str, str]:
    hydra_dir = Path(cfg.paths.output_dir) / ".hydra"
    return {
        "hydra_dir": str(hydra_dir),
        "config_yaml": str(hydra_dir / "config.yaml"),
        "resolved_config_yaml": str(hydra_dir / "resolved_config.yaml"),
    }


def build_mm_verify_component_summary(cfg: DictConfig) -> dict[str, Any]:
    model_cfg = cfg.model
    assembler_cfg = model_cfg.assembler

    return {
        "route_mode": str(_cfg_get(model_cfg.route, "mode", "unknown")),
        "modality_mode": str(_cfg_get(model_cfg.modality, "mode", "unknown")),
        "text_encoder_mode": str(_cfg_get(model_cfg.text_encoder, "mode", "unknown")),
        "vision_encoder_mode": str(_cfg_get(model_cfg.vision_encoder, "mode", "unknown")),
        "projector_mode": str(_cfg_get(model_cfg.projector, "mode", "unknown")),
        "fusion_mode": str(_cfg_get(model_cfg.fusion, "mode", "unknown")),
        "pooling_mode": str(_cfg_get(model_cfg.pooling, "mode", "unknown")),
        "classifier_mode": str(_cfg_get(model_cfg.classifier, "mode", "unknown")),
        "loss_mode": str(_cfg_get(model_cfg.loss, "mode", "unknown")),
        "representation_dim": _cfg_get(model_cfg, "representation_dim"),
        "mainline_chain": {
            "text_encoder": {
                "target": _cfg_target(assembler_cfg.text_backbone),
                "model_name": _cfg_model_name(assembler_cfg.text_backbone),
                "pooling": _cfg_get(assembler_cfg.text_backbone, "pooling"),
            },
            "vision_encoder": {
                "target": _cfg_target(assembler_cfg.vision_backbone),
                "model_name": _cfg_model_name(assembler_cfg.vision_backbone),
                "pooling": _cfg_get(assembler_cfg.vision_backbone, "pooling"),
            },
            "text_projector": {
                "target": _cfg_target(assembler_cfg.text_projector),
                "output_dim": _cfg_get(assembler_cfg.text_projector, "output_dim"),
                "project_pooled": _cfg_get(assembler_cfg.text_projector, "project_pooled"),
            },
            "claim_adapter": {
                "target": _cfg_target(_cfg_get(assembler_cfg, "claim_adapter")),
            },
            "evidence_adapter": {
                "target": _cfg_target(_cfg_get(assembler_cfg, "evidence_adapter")),
            },
            "evidence_memory_refiner": {
                "target": _cfg_target(_cfg_get(assembler_cfg, "evidence_memory_refiner")),
                "return_pooled": _cfg_get(_cfg_get(assembler_cfg, "evidence_memory_refiner"), "return_pooled"),
            },
            "vision_projector": {
                "target": _cfg_target(assembler_cfg.vision_projector),
                "output_dim": _cfg_get(assembler_cfg.vision_projector, "output_dim"),
                "project_pooled": _cfg_get(assembler_cfg.vision_projector, "project_pooled"),
            },
            "vision_memory_refiner": {
                "target": _cfg_target(_cfg_get(assembler_cfg, "vision_memory_refiner")),
                "return_pooled": _cfg_get(_cfg_get(assembler_cfg, "vision_memory_refiner"), "return_pooled"),
            },
            "fusion_module": {
                "target": _cfg_target(assembler_cfg.reasoner),
                "hidden_dim": _cfg_get(assembler_cfg.reasoner, "hidden_dim"),
                "num_layers": _cfg_get(assembler_cfg.reasoner, "num_layers"),
                "num_heads": _cfg_get(assembler_cfg.reasoner, "num_heads"),
                "return_pooled": _cfg_get(assembler_cfg.reasoner, "return_pooled"),
            },
            "pooling": {
                "target": _cfg_target(assembler_cfg.pooling),
            },
            "classifier": {
                "target": _cfg_target(assembler_cfg.head),
                "num_classes": _cfg_get(model_cfg, "num_classes"),
                "class_names": list(_cfg_get(model_cfg, "class_names", [])),
            },
        },
        "data": {
            "train_files": _cfg_data_files(cfg.data, "train"),
            "val_files": _cfg_data_files(cfg.data, "val"),
            "test_files": _cfg_data_files(cfg.data, "test"),
            "batch_size": _cfg_get(cfg.data, "batch_size"),
            "num_workers": _cfg_get(cfg.data, "num_workers"),
            "labels": list(_cfg_get(cfg.data, "labels", [])),
            "route_homogeneous_batches": _cfg_get(cfg.data, "route_homogeneous_batches"),
            "collator": {
                "text_mode": _cfg_get(cfg.data.collator, "text_mode"),
                "enable_vision": _cfg_get(cfg.data.collator, "enable_vision"),
                "max_length": _cfg_get(cfg.data.collator, "max_length"),
                "claim_max_length": _cfg_get(cfg.data.collator, "claim_max_length"),
                "evidence_max_length": _cfg_get(cfg.data.collator, "evidence_max_length"),
                "pair_max_length": _cfg_get(cfg.data.collator, "pair_max_length"),
                "image_size": _cfg_get(cfg.data.collator, "image_size"),
                "chunking_mode": _cfg_get(cfg.data.collator, "chunking_mode"),
                "image_processor": {
                    "target": _cfg_target(_cfg_get(cfg.data.collator, "image_processor")),
                    "model_name": _cfg_model_name(_cfg_get(cfg.data.collator, "image_processor")),
                },
            },
        },
    }


def build_mm_verify_runtime_summary(
    cfg: DictConfig,
    *,
    timing: dict[str, Any] | None = None,
    loggers: list[Any] | None = None,
    callbacks: list[Any] | None = None,
    trainer: Any | None = None,
) -> dict[str, Any]:
    trainer_cfg = cfg.trainer

    trainer_summary = {
        "target": _cfg_target(trainer_cfg),
        "accelerator": _cfg_get(trainer_cfg, "accelerator"),
        "devices": _cfg_get(trainer_cfg, "devices"),
        "strategy": _cfg_get(trainer_cfg, "strategy"),
        "precision": _cfg_get(trainer_cfg, "precision"),
        "max_epochs": _cfg_get(trainer_cfg, "max_epochs"),
        "limit_train_batches": _cfg_get(trainer_cfg, "limit_train_batches"),
        "limit_val_batches": _cfg_get(trainer_cfg, "limit_val_batches"),
        "limit_test_batches": _cfg_get(trainer_cfg, "limit_test_batches"),
        "num_sanity_val_steps": _cfg_get(trainer_cfg, "num_sanity_val_steps"),
    }
    if trainer is not None:
        trainer_summary["num_devices"] = getattr(trainer, "num_devices", None)

    return {
        "runtime_profile": str(cfg.get("runtime_profile", "unspecified")),
        "output_dir": str(cfg.paths.output_dir),
        "log_dir": str(cfg.paths.log_dir),
        "seed": _cfg_get(cfg, "seed"),
        "ckpt_path": _cfg_get(cfg, "ckpt_path"),
        "timing": to_jsonable(timing or {}),
        "config_snapshot": _config_snapshot_paths(cfg),
        "trainer": trainer_summary,
        "configured_loggers": _configured_objects_summary(_cfg_get(cfg, "logger")),
        "active_loggers": _runtime_logger_summary(loggers),
        "configured_callbacks": _configured_objects_summary(_cfg_get(cfg, "callbacks")),
        "active_callbacks": _runtime_callback_summary(callbacks),
    }


def build_mm_verify_run_context_report(
    cfg: DictConfig,
    *,
    split_stats: dict[str, Any] | None = None,
    timing: dict[str, Any] | None = None,
    loggers: list[Any] | None = None,
    callbacks: list[Any] | None = None,
    trainer: Any | None = None,
) -> dict[str, Any]:
    return {
        "task_name": str(cfg.get("task_name", "unknown")),
        "tags": list(cfg.get("tags", [])),
        "runtime": build_mm_verify_runtime_summary(
            cfg,
            timing=timing,
            loggers=loggers,
            callbacks=callbacks,
            trainer=trainer,
        ),
        "mainline": build_mm_verify_component_summary(cfg),
        "split_stats": to_jsonable(split_stats or {}),
    }


def build_mm_verify_result_report(
    cfg: DictConfig,
    *,
    metric_dict: dict[str, Any],
    split_stats: dict[str, Any] | None = None,
    stage_summaries: dict[str, Any] | None = None,
    checkpoint: dict[str, Any] | None = None,
    timing: dict[str, Any] | None = None,
    loggers: list[Any] | None = None,
    callbacks: list[Any] | None = None,
    trainer: Any | None = None,
) -> dict[str, Any]:
    return {
        "task_name": str(cfg.get("task_name", "unknown")),
        "tags": list(cfg.get("tags", [])),
        "runtime": build_mm_verify_runtime_summary(
            cfg,
            timing=timing,
            loggers=loggers,
            callbacks=callbacks,
            trainer=trainer,
        ),
        "mainline": build_mm_verify_component_summary(cfg),
        "metrics": to_jsonable(metric_dict),
        "stage_summaries": to_jsonable(stage_summaries or {}),
        "split_stats": to_jsonable(split_stats or {}),
        "checkpoint": to_jsonable(checkpoint or {}),
    }


def build_mm_verify_parameter_manifest(
    cfg: DictConfig,
    *,
    model: Any | None = None,
    timing: dict[str, Any] | None = None,
    loggers: list[Any] | None = None,
    callbacks: list[Any] | None = None,
    trainer: Any | None = None,
) -> dict[str, Any]:
    manifest = {
        "task_name": str(cfg.get("task_name", "unknown")),
        "tags": list(cfg.get("tags", [])),
        "runtime": build_mm_verify_runtime_summary(
            cfg,
            timing=timing,
            loggers=loggers,
            callbacks=callbacks,
            trainer=trainer,
        ),
        "mainline": build_mm_verify_component_summary(cfg),
        "freeze_flags": to_jsonable(_cfg_get(cfg.model, "freeze_flags", {})),
        "effective_config": {
            "data": to_jsonable(_resolved_cfg(cfg.get("data"))),
            "model": to_jsonable(_resolved_cfg(cfg.get("model"))),
            "trainer": to_jsonable(_resolved_cfg(cfg.get("trainer"))),
            "callbacks": to_jsonable(_resolved_cfg(cfg.get("callbacks"))),
            "logger": to_jsonable(_resolved_cfg(cfg.get("logger"))),
        },
    }

    if model is not None:
        manifest["parameter_stats"] = _parameter_stats(model)
        manifest["assembler_module_stats"] = _assembler_module_stats(model)

        assembler = getattr(model, "assembler", None)
        runtime_context_dict = getattr(assembler, "runtime_context_dict", None)
        if callable(runtime_context_dict):
            manifest["runtime_context"] = to_jsonable(runtime_context_dict())

    return manifest


def format_mm_verify_split_stats(split_stats: dict[str, dict[str, Any]] | None) -> list[str]:
    if not split_stats:
        return ["split_stats=unavailable"]

    lines: list[str] = []
    for split_name in ("train", "val", "test"):
        stats = split_stats.get(split_name)
        if not stats:
            continue
        canonical_labels = stats.get("canonical_label_distribution", {})
        lines.append(
            f"{split_name}(samples={stats.get('num_samples')}, missing_images={stats.get('missing_image_count')}, "
            f"missing_evidence={stats.get('missing_evidence_count')}, multimodal={stats.get('multimodal_count')}, "
            f"text_only={stats.get('text_only_count')}, labels={canonical_labels})"
        )
    return lines or ["split_stats=unavailable"]


def to_jsonable(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return to_jsonable(OmegaConf.to_container(value, resolve=True))
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        detached = value.detach().cpu()
        if detached.ndim == 0:
            return detached.item()
        return detached.tolist()
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, Path):
        return str(value)
    return value


def write_mm_verify_json_report(path: str | Path, payload: dict[str, Any]) -> None:
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def write_mm_verify_config_snapshot(cfg: DictConfig) -> dict[str, str]:
    snapshot_paths = _config_snapshot_paths(cfg)
    hydra_dir = Path(snapshot_paths["hydra_dir"])
    hydra_dir.mkdir(parents=True, exist_ok=True)

    resolved_snapshot = OmegaConf.create(
        {
            "task_name": cfg.get("task_name"),
            "tags": list(cfg.get("tags", [])),
            "train": cfg.get("train"),
            "test": cfg.get("test"),
            "ckpt_path": cfg.get("ckpt_path"),
            "ckpt_weights_only": cfg.get("ckpt_weights_only"),
            "seed": cfg.get("seed"),
            "runtime_profile": cfg.get("runtime_profile", "unspecified"),
            "data": _resolved_cfg(cfg.get("data")),
            "model": _resolved_cfg(cfg.get("model")),
            "callbacks": _resolved_cfg(cfg.get("callbacks")),
            "logger": _resolved_cfg(cfg.get("logger")),
            "trainer": _resolved_cfg(cfg.get("trainer")),
            "paths": _resolved_cfg(cfg.get("paths")),
            "extras": _resolved_cfg(cfg.get("extras")),
            "experiment": _resolved_cfg(cfg.get("experiment")),
        }
    )

    Path(snapshot_paths["config_yaml"]).write_text(
        OmegaConf.to_yaml(cfg, resolve=False),
        encoding="utf-8",
    )
    Path(snapshot_paths["resolved_config_yaml"]).write_text(
        OmegaConf.to_yaml(resolved_snapshot, resolve=True),
        encoding="utf-8",
    )
    return snapshot_paths
