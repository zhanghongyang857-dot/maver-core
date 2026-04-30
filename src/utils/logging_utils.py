import logging
from collections.abc import Mapping
from typing import Any, Dict

from torch.nn.parameter import UninitializedParameter
from lightning_utilities.core.rank_zero import rank_zero_only
from omegaconf import OmegaConf

from src.utils import pylogger

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


def _resolve_log_level(level: int | str) -> int:
    if isinstance(level, int):
        return level

    normalized = str(level).upper()
    resolved = getattr(logging, normalized, None)
    if not isinstance(resolved, int):
        raise ValueError(f"Unsupported logging level: {level!r}")
    return resolved


@rank_zero_only
def configure_external_loggers(levels: Mapping[str, int | str] | None) -> None:
    """Apply explicit levels to noisy third-party loggers."""
    if not levels:
        return

    resolved_levels: dict[str, str] = {}
    for logger_name, level in levels.items():
        resolved_level = _resolve_log_level(level)
        logging.getLogger(str(logger_name)).setLevel(resolved_level)
        resolved_levels[str(logger_name)] = logging.getLevelName(resolved_level)

    summary = ", ".join(f"{name}={level}" for name, level in sorted(resolved_levels.items()))
    log.info(f"Configured external logger levels | {summary}")


def _parameter_numel(parameter: Any) -> int:
    if isinstance(parameter, UninitializedParameter):
        return 0
    return int(parameter.numel())


def _count_uninitialized_parameters(model: Any) -> int:
    return sum(1 for parameter in model.parameters() if isinstance(parameter, UninitializedParameter))


@rank_zero_only
def log_hyperparameters(object_dict: Dict[str, Any]) -> None:
    """Controls which config parts are saved by Lightning loggers.

    Additionally saves:
        - Number of model parameters

    :param object_dict: A dictionary containing the following objects:
        - `"cfg"`: A DictConfig object containing the main config.
        - `"model"`: The Lightning model.
        - `"trainer"`: The Lightning trainer.
    """
    hparams = {}

    cfg = OmegaConf.to_container(object_dict["cfg"])
    model = object_dict["model"]
    trainer = object_dict["trainer"]

    if not trainer.logger:
        log.warning("Logger not found! Skipping hyperparameter logging...")
        return

    hparams["model"] = cfg["model"]

    # save number of model parameters
    hparams["model/params/total"] = sum(_parameter_numel(p) for p in model.parameters())
    hparams["model/params/trainable"] = sum(
        _parameter_numel(p) for p in model.parameters() if p.requires_grad
    )
    hparams["model/params/non_trainable"] = sum(
        _parameter_numel(p) for p in model.parameters() if not p.requires_grad
    )
    hparams["model/params/uninitialized"] = _count_uninitialized_parameters(model)

    hparams["data"] = cfg["data"]
    hparams["trainer"] = cfg["trainer"]

    hparams["callbacks"] = cfg.get("callbacks")
    hparams["extras"] = cfg.get("extras")

    hparams["task_name"] = cfg.get("task_name")
    hparams["tags"] = cfg.get("tags")
    hparams["ckpt_path"] = cfg.get("ckpt_path")
    hparams["seed"] = cfg.get("seed")

    runtime_context_dict = None
    if hasattr(model, "assembler") and hasattr(model.assembler, "runtime_context_dict"):
        runtime_context_dict = model.assembler.runtime_context_dict()

    if runtime_context_dict is not None:
        for key, value in runtime_context_dict.items():
            hparams[f"model/runtime_context/{key}"] = value

    # send hparams to all loggers
    for logger in trainer.loggers:
        logger.log_hyperparams(hparams)
