from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import hydra
import lightning as L
import rootutils
import torch
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import CSVLogger, Logger
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# ------------------------------------------------------------------------------------ #
# the setup_root above is equivalent to:
# - adding project root dir to PYTHONPATH
#       (so you don't need to force user to install project as a package)
#       (necessary before importing any local modules e.g. `from src import utils`)
# - setting up PROJECT_ROOT environment variable
#       (which is used as a base for paths in "configs/paths/default.yaml")
#       (this way all filepaths are the same no matter where you run the code)
# - loading environment variables from ".env" in root dir
#
# you can remove it if you:
# 1. either install project as a package or move entry files to project root dir
# 2. set `root_dir` to "." in "configs/paths/default.yaml"
#
# more info: https://github.com/ashleve/rootutils
# ------------------------------------------------------------------------------------ #

from src.utils import (
    RankedLogger,
    configure_hf_cache,
    extras,
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    build_mm_verify_parameter_manifest,
    build_mm_verify_result_report,
    build_mm_verify_run_context_report,
    format_mm_verify_split_stats,
    task_wrapper,
    to_jsonable,
    write_mm_verify_config_snapshot,
    write_mm_verify_json_report,
)

configure_hf_cache()

log = RankedLogger(__name__, rank_zero_only=True)


def _collect_split_file_paths(
    split_name: str,
    *,
    split_stats: dict[str, dict[str, Any]] | None,
    fallback_paths: list[str] | None,
) -> list[str]:
    if split_stats:
        split_payload = split_stats.get(split_name, {})
        file_paths = split_payload.get("file_paths")
        if isinstance(file_paths, list) and file_paths:
            return [str(item) for item in file_paths]
    return [str(item) for item in (fallback_paths or [])]


def _format_split_file_summary(split_name: str, file_paths: list[str]) -> str:
    if not file_paths:
        return f"{split_name}=0 files"

    labels = [Path(path).name for path in file_paths]
    display = ", ".join(labels[:3])
    if len(labels) > 3:
        display = f"{display}, +{len(labels) - 3} more"
    return f"{split_name}={len(file_paths)} [{display}]"


def _metric_scalar(metric_dict: dict[str, Any], name: str) -> Any | None:
    if name not in metric_dict:
        return None
    return to_jsonable(metric_dict[name])


def _build_timing_summary(duration_seconds: float) -> dict[str, Any]:
    rounded_seconds = max(0.0, float(duration_seconds))
    whole_seconds = int(round(rounded_seconds))
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return {
        "seconds": round(rounded_seconds, 3),
        "human_readable": f"{hours:02d}:{minutes:02d}:{seconds:02d}",
    }


def _log_artifact_paths(cfg: DictConfig, loggers: list[Logger] | None = None) -> None:
    csv_metrics_path = None
    for active_logger in loggers or []:
        if isinstance(active_logger, CSVLogger):
            csv_metrics_path = Path(active_logger.log_dir) / "metrics.csv"
            break

    artifact_parts = [
        f"run_dir={cfg.paths.output_dir}",
        f"train_log={Path(cfg.paths.output_dir) / f'{cfg.task_name}.log'}",
        f"run_context={Path(cfg.paths.output_dir) / 'mm_verify_run_context.json'}",
        f"manifest={Path(cfg.paths.output_dir) / 'mm_verify_parameter_manifest.json'}",
        f"summary={Path(cfg.paths.output_dir) / 'mm_verify_train_summary.json'}",
    ]
    if csv_metrics_path is not None:
        artifact_parts.append(f"metrics_csv={csv_metrics_path}")
    log.info("Artifacts | " + " ".join(str(part) for part in artifact_parts))


def _log_result_summary(
    metric_dict: dict[str, Any],
    *,
    best_ckpt_path: str | None = None,
    timing: dict[str, Any] | None = None,
) -> None:
    summary_keys = (
        "train/loss",
        "train/acc",
        "val/loss",
        "val/macro_f1",
        "test/loss",
        "test/acc",
        "test/macro_f1",
    )
    parts = []
    for key in summary_keys:
        value = _metric_scalar(metric_dict, key)
        if value is None:
            continue
        parts.append(f"{key}={value}")
    fit_timing = (timing or {}).get("fit")
    if isinstance(fit_timing, dict) and fit_timing.get("human_readable"):
        parts.append(f"fit_duration={fit_timing['human_readable']}")
    total_timing = (timing or {}).get("total")
    if isinstance(total_timing, dict) and total_timing.get("human_readable"):
        parts.append(f"total_duration={total_timing['human_readable']}")
    if best_ckpt_path:
        parts.append(f"best_ckpt={best_ckpt_path}")
    if parts:
        log.info("Result summary | " + " ".join(parts))


def _ensure_csv_logger(cfg: DictConfig, loggers: list[Logger]) -> list[Logger]:
    if any(isinstance(logger, CSVLogger) for logger in loggers):
        return loggers

    log.warning("CSVLogger missing from config. Injecting the default MMVerify CSV logger.")
    return [
        *loggers,
        CSVLogger(
            save_dir=str(Path(cfg.paths.output_dir)),
            name="csv/",
            prefix="",
        ),
    ]


def _log_run_context(
    cfg: DictConfig,
    *,
    split_stats: dict[str, dict[str, Any]] | None = None,
    loggers: list[Logger] | None = None,
    callbacks: list[Callback] | None = None,
    trainer: Trainer | None = None,
) -> None:
    report = build_mm_verify_run_context_report(
        cfg,
        split_stats=split_stats,
        loggers=loggers,
        callbacks=callbacks,
        trainer=trainer,
    )
    mainline = report["mainline"]
    runtime = report["runtime"]
    train_files = _collect_split_file_paths(
        "train",
        split_stats=split_stats,
        fallback_paths=mainline["data"].get("train_files", []),
    )
    val_files = _collect_split_file_paths(
        "val",
        split_stats=split_stats,
        fallback_paths=mainline["data"].get("val_files", []),
    )
    test_files = _collect_split_file_paths(
        "test",
        split_stats=split_stats,
        fallback_paths=mainline["data"].get("test_files", []),
    )
    log.info(
        "Run context | "
        f"task={cfg.task_name} route={mainline['route_mode']} modality={mainline['modality_mode']} "
        f"text={mainline['text_encoder_mode']} vision={mainline['vision_encoder_mode']} "
        f"fusion={mainline['fusion_mode']} pooling={mainline['pooling_mode']} "
        f"classifier={mainline['classifier_mode']} loss={mainline['loss_mode']} "
        f"repr_dim={mainline['representation_dim']} tags={list(cfg.get('tags', []))}"
    )
    log.info(
        "Mainline modules | "
        f"text={mainline['mainline_chain']['text_encoder']['model_name']} "
        f"vision={mainline['mainline_chain']['vision_encoder']['model_name']} "
        f"projector={mainline['mainline_chain']['text_projector']['target']} "
        f"fusion={mainline['mainline_chain']['fusion_module']['target']} "
        f"classifier={mainline['mainline_chain']['classifier']['target']}"
    )
    log.info(
        "Data files | "
        f"{_format_split_file_summary('train', train_files)} "
        f"{_format_split_file_summary('val', val_files)} "
        f"{_format_split_file_summary('test', test_files)}"
    )
    log.info(
        "Runtime outputs | "
        f"profile={runtime['runtime_profile']} output_dir={runtime['output_dir']} "
        f"loggers={[item['class_name'] for item in runtime['active_loggers']]} "
        f"callbacks={[item['class_name'] for item in runtime['active_callbacks']]}"
    )
    log.info(f"Split stats | {'; '.join(format_mm_verify_split_stats(split_stats))}")


def _write_run_context_report(
    cfg: DictConfig,
    *,
    split_stats: dict[str, dict[str, Any]] | None = None,
    timing: dict[str, Any] | None = None,
    loggers: list[Logger] | None = None,
    callbacks: list[Callback] | None = None,
    trainer: Trainer | None = None,
) -> None:
    write_mm_verify_json_report(
        Path(cfg.paths.output_dir) / "mm_verify_run_context.json",
        build_mm_verify_run_context_report(
            cfg,
            split_stats=split_stats,
            timing=timing,
            loggers=loggers,
            callbacks=callbacks,
            trainer=trainer,
        ),
    )


def _write_parameter_manifest(
    cfg: DictConfig,
    *,
    model: LightningModule,
    timing: dict[str, Any] | None = None,
    loggers: list[Logger] | None = None,
    callbacks: list[Callback] | None = None,
    trainer: Trainer | None = None,
) -> None:
    write_mm_verify_json_report(
        Path(cfg.paths.output_dir) / "mm_verify_parameter_manifest.json",
        build_mm_verify_parameter_manifest(
            cfg,
            model=model,
            timing=timing,
            loggers=loggers,
            callbacks=callbacks,
            trainer=trainer,
        ),
    )


def _write_result_report(
    cfg: DictConfig,
    *,
    datamodule: LightningDataModule,
    model: LightningModule,
    metric_dict: dict[str, Any],
    checkpoint_path: str | None,
    timing: dict[str, Any] | None = None,
    loggers: list[Logger] | None = None,
    callbacks: list[Callback] | None = None,
    trainer: Trainer | None = None,
) -> None:
    write_mm_verify_json_report(
        Path(cfg.paths.output_dir) / "mm_verify_train_summary.json",
        build_mm_verify_result_report(
            cfg,
            metric_dict=metric_dict,
            split_stats=getattr(datamodule, "split_stats", None),
            stage_summaries=getattr(model, "stage_result_summaries", None),
            checkpoint={"best_ckpt_path": checkpoint_path},
            timing=timing,
            loggers=loggers,
            callbacks=callbacks,
            trainer=trainer,
        ),
    )


@task_wrapper
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Trains the model. Can additionally evaluate on a testset, using best weights obtained during
    training.

    This method is wrapped in optional @task_wrapper decorator, that controls the behavior during
    failure. Useful for multiruns, saving info about the crash, etc.

    :param cfg: A DictConfig configuration composed by Hydra.
    :return: A tuple with metrics and dict with all instantiated objects.
    """
    # set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    run_start_time = time.perf_counter()
    timing: dict[str, Any] = {}

    write_mm_verify_config_snapshot(cfg)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)
    datamodule.prepare_data()

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: List[Logger] = _ensure_csv_logger(cfg, instantiate_loggers(cfg.get("logger")))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    _log_run_context(
        cfg,
        split_stats=getattr(datamodule, "split_stats", None),
        loggers=logger,
        callbacks=callbacks,
        trainer=trainer,
    )
    _write_run_context_report(
        cfg,
        split_stats=getattr(datamodule, "split_stats", None),
        timing=timing,
        loggers=logger,
        callbacks=callbacks,
        trainer=trainer,
    )
    _write_parameter_manifest(
        cfg,
        model=model,
        timing=timing,
        loggers=logger,
        callbacks=callbacks,
        trainer=trainer,
    )
    _log_artifact_paths(cfg, loggers=logger)

    if cfg.get("train"):
        log.info("Starting training!")
        fit_start_time = time.perf_counter()
        trainer.fit(
            model=model,
            datamodule=datamodule,
            ckpt_path=cfg.get("ckpt_path"),
            weights_only=cfg.get("ckpt_weights_only", False),
        )
        timing["fit"] = _build_timing_summary(time.perf_counter() - fit_start_time)

    train_metrics = trainer.callback_metrics

    best_ckpt_path = None

    if cfg.get("test"):
        log.info("Starting testing!")
        ckpt_path = trainer.checkpoint_callback.best_model_path
        if ckpt_path == "":
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        test_start_time = time.perf_counter()
        trainer.test(
            model=model,
            datamodule=datamodule,
            ckpt_path=ckpt_path,
            weights_only=cfg.get("ckpt_weights_only", False),
        )
        timing["test"] = _build_timing_summary(time.perf_counter() - test_start_time)
        log.info(f"Best ckpt path: {ckpt_path}")
        best_ckpt_path = ckpt_path
    elif hasattr(trainer, "checkpoint_callback") and trainer.checkpoint_callback is not None:
        best_ckpt_path = trainer.checkpoint_callback.best_model_path or None

    test_metrics = trainer.callback_metrics
    timing["total"] = _build_timing_summary(time.perf_counter() - run_start_time)

    # merge train and test metrics
    metric_dict = {**train_metrics, **test_metrics}
    _write_result_report(
        cfg,
        datamodule=datamodule,
        model=model,
        metric_dict=metric_dict,
        checkpoint_path=best_ckpt_path,
        timing=timing,
        loggers=logger,
        callbacks=callbacks,
        trainer=trainer,
    )
    _log_result_summary(metric_dict, best_ckpt_path=best_ckpt_path, timing=timing)

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    extras(cfg)

    # train the model
    metric_dict, _ = train(cfg)

    # safely retrieve metric value for hydra-based hyperparameter optimization
    metric_value = get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )

    # return optimized metric
    return metric_value


if __name__ == "__main__":
    main()
