from pathlib import Path
from typing import Any, Dict, List, Tuple
import json
import time

import hydra
import rootutils
from lightning import LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.utils import (
    RankedLogger,
    build_mm_verify_parameter_manifest,
    build_mm_verify_run_context_report,
    configure_hf_cache,
    extras,
    instantiate_loggers,
    task_wrapper,
    write_mm_verify_config_snapshot,
    write_mm_verify_json_report,
)

configure_hf_cache()

log = RankedLogger(__name__, rank_zero_only=True)


def _build_timing_summary(duration_seconds: float) -> dict[str, Any]:
    rounded_seconds = max(0.0, float(duration_seconds))
    whole_seconds = int(round(rounded_seconds))
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return {
        "seconds": round(rounded_seconds, 3),
        "human_readable": f"{hours:02d}:{minutes:02d}:{seconds:02d}",
    }


def _iter_dataset_samples(dataset: Any) -> list[dict[str, Any]]:
    if hasattr(dataset, "samples"):
        return list(dataset.samples)
    return [dataset[index] for index in range(len(dataset))]


def _flatten_prediction_batches(prediction_batches: list[Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for batch in prediction_batches:
        if batch is None:
            continue
        if isinstance(batch, list):
            records.extend(batch)
        else:
            records.append(batch)
    return records


def _enrich_prediction_records(
    records: list[dict[str, Any]],
    *,
    datamodule: LightningDataModule,
) -> list[dict[str, Any]]:
    dataset = getattr(datamodule, "data_test", None)
    if dataset is None:
        return records

    sample_lookup = {
        str(sample.get("sample_id")): sample
        for sample in _iter_dataset_samples(dataset)
    }
    enriched: list[dict[str, Any]] = []
    for record in records:
        sample = sample_lookup.get(str(record["sample_id"]), {})
        metadata = sample.get("metadata", {}) if isinstance(sample, dict) else {}
        enriched.append(
            {
                **record,
                "claim": sample.get("claim_text", sample.get("claim")) if isinstance(sample, dict) else None,
                "text_evidence": (
                    sample.get("evidence_text", sample.get("context"))
                    if isinstance(sample, dict)
                    else None
                ),
                "image_paths": list(sample.get("images", [])) if isinstance(sample, dict) else [],
                "sample_route": metadata.get("sample_route"),
                "has_evidence": metadata.get("has_evidence"),
                "valid_image_count": metadata.get("valid_image_count"),
                "dataset_file": metadata.get("dataset_file"),
                "dataset_name": metadata.get("dataset_name"),
            }
        )
    return enriched


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _write_prediction_summary(
    cfg: DictConfig,
    *,
    records: list[dict[str, Any]],
    timing: dict[str, Any],
    loggers: list[Logger],
    trainer: Trainer,
    model: LightningModule,
    datamodule: LightningDataModule,
) -> None:
    correct_count = sum(1 for record in records if record.get("correct"))
    labeled_count = sum(1 for record in records if record.get("true_label_id") is not None)
    summary = {
        "task_name": str(cfg.get("task_name", "predict")),
        "tags": list(cfg.get("tags", [])),
        "prediction_output": str(cfg.prediction_output),
        "checkpoint": {"ckpt_path": str(cfg.ckpt_path)},
        "num_predictions": len(records),
        "num_labeled": labeled_count,
        "accuracy": correct_count / labeled_count if labeled_count else None,
        "runtime": build_mm_verify_run_context_report(
            cfg,
            split_stats=getattr(datamodule, "split_stats", None),
            timing=timing,
            loggers=loggers,
            trainer=trainer,
        )["runtime"],
        "mainline": build_mm_verify_run_context_report(
            cfg,
            split_stats=getattr(datamodule, "split_stats", None),
            timing=timing,
            loggers=loggers,
            trainer=trainer,
        )["mainline"],
    }
    write_mm_verify_json_report(
        Path(cfg.paths.output_dir) / "mm_verify_prediction_summary.json",
        summary,
    )
    write_mm_verify_json_report(
        Path(cfg.paths.output_dir) / "mm_verify_parameter_manifest.json",
        build_mm_verify_parameter_manifest(
            cfg,
            model=model,
            timing=timing,
            loggers=loggers,
            trainer=trainer,
        ),
    )


@task_wrapper
def predict(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    assert cfg.ckpt_path

    run_start_time = time.perf_counter()
    timing: dict[str, Any] = {}
    write_mm_verify_config_snapshot(cfg)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)
    datamodule.prepare_data()
    datamodule.setup("test")

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger)

    log.info("Starting prediction!")
    prediction_batches = trainer.predict(
        model=model,
        dataloaders=datamodule.test_dataloader(),
        ckpt_path=cfg.ckpt_path,
        weights_only=cfg.get("ckpt_weights_only", False),
        return_predictions=True,
    )
    records = _flatten_prediction_batches(prediction_batches or [])
    records = _enrich_prediction_records(records, datamodule=datamodule)
    output_path = Path(cfg.prediction_output)
    _write_jsonl(output_path, records)

    timing["total"] = _build_timing_summary(time.perf_counter() - run_start_time)
    _write_prediction_summary(
        cfg,
        records=records,
        timing=timing,
        loggers=logger,
        trainer=trainer,
        model=model,
        datamodule=datamodule,
    )
    log.info(f"Prediction output: {output_path}")

    return {"num_predictions": len(records)}, {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "logger": logger,
        "trainer": trainer,
    }


@hydra.main(version_base="1.3", config_path="../configs", config_name="predict.yaml")
def main(cfg: DictConfig) -> None:
    extras(cfg)
    predict(cfg)


if __name__ == "__main__":
    main()
