"""Lightning callback for persistent training progress logs."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from lightning import Callback, LightningModule, Trainer

from src.utils import pylogger

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


class TrainingStatusLogger(Callback):
    """Write coarse training progress into the normal Hydra log file."""

    def __init__(
        self,
        log_every_n_steps: int = 100,
        status_filename: str = "run_status.json",
        include_cuda_memory: bool = True,
        warn_on_nonfinite: bool = True,
    ) -> None:
        if log_every_n_steps < 1:
            raise ValueError("log_every_n_steps must be >= 1.")
        self.log_every_n_steps = int(log_every_n_steps)
        self.status_filename = status_filename
        self.include_cuda_memory = include_cuda_memory
        self.warn_on_nonfinite = warn_on_nonfinite
        self._fit_started_at: float | None = None
        self._fit_started_at_iso: str | None = None
        self._epoch_started_at: float | None = None
        self._last_batch_log_at: float | None = None

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._fit_started_at = time.perf_counter()
        self._fit_started_at_iso = self._now_iso()
        train_batches = self._format_count(getattr(trainer, "num_training_batches", None))
        val_batches = self._format_count(getattr(trainer, "num_val_batches", None))
        log.info(
            "Training status | "
            f"fit_start max_epochs={trainer.max_epochs} "
            f"train_batches_per_epoch={train_batches} val_batches={val_batches} "
            f"status_log_every_n_steps={self.log_every_n_steps}"
        )
        self._write_status(
            trainer,
            event="fit_start",
            status="running",
            extra={
                "train_batches_per_epoch": train_batches,
                "val_batches": val_batches,
                "status_log_every_n_steps": self.log_every_n_steps,
            },
        )

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._epoch_started_at = time.perf_counter()
        self._last_batch_log_at = self._epoch_started_at
        log.info(
            "Training status | "
            f"epoch_start epoch={trainer.current_epoch + 1}/{trainer.max_epochs} "
            f"global_step={trainer.global_step}"
        )
        self._write_status(trainer, event="epoch_start", status="running")

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        batch_number = batch_idx + 1
        total_batches = getattr(trainer, "num_training_batches", None)
        is_last_batch = isinstance(total_batches, int) and batch_number >= total_batches
        if batch_number % self.log_every_n_steps != 0 and not is_last_batch:
            return

        now = time.perf_counter()
        interval_seconds = None
        if self._last_batch_log_at is not None:
            interval_seconds = now - self._last_batch_log_at
        self._last_batch_log_at = now

        loss = self._extract_loss(outputs)
        progress = f"{batch_number}/{self._format_count(total_batches)}"
        parts = [
            "Training status | train_step",
            f"epoch={trainer.current_epoch + 1}/{trainer.max_epochs}",
            f"batch={progress}",
            f"global_step={trainer.global_step}",
        ]
        if loss is not None:
            parts.append(f"loss={self._format_scalar(loss)}")
            self._warn_if_nonfinite("train_step loss", {"loss": loss})
        lr = self._current_lr(trainer)
        if lr is not None:
            parts.append(f"lr={self._format_scalar(lr)}")
        cuda_memory = self._cuda_memory(pl_module)
        if cuda_memory:
            parts.extend(f"{key}={value}" for key, value in cuda_memory.items())
        if interval_seconds is not None:
            parts.append(f"interval={self._format_duration(interval_seconds)}")
        log.info(" ".join(parts))
        self._write_status(
            trainer,
            event="train_step",
            status="running",
            metrics={"loss": loss, "lr": lr},
            extra={
                "batch": batch_number,
                "total_batches": self._format_count(total_batches),
                "interval": self._format_duration(interval_seconds) if interval_seconds is not None else None,
                "cuda_memory": cuda_memory,
            },
        )

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        duration = self._elapsed_since(self._epoch_started_at)
        metric_values = self._select_metrics(trainer.callback_metrics, ("train/loss", "train/acc", "train/macro_f1"))
        self._warn_if_nonfinite("train_epoch metrics", metric_values)
        metrics = self._format_metrics(metric_values)
        log.info(
            "Training status | "
            f"epoch_train_end epoch={trainer.current_epoch + 1}/{trainer.max_epochs} "
            f"global_step={trainer.global_step} duration={duration}"
            f"{metrics}"
        )
        self._write_status(
            trainer,
            event="epoch_train_end",
            status="running",
            metrics=metric_values,
            extra={"epoch_duration": duration},
        )

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if trainer.sanity_checking:
            return

        metric_values = self._select_metrics(
            trainer.callback_metrics,
            (
                "val/loss",
                "val/acc",
                "val/macro_f1",
                "val/macro_f1_best",
            ),
        )
        self._warn_if_nonfinite("validation metrics", metric_values)
        metrics = self._format_metrics(metric_values)
        log.info(
            "Training status | "
            f"validation_end epoch={trainer.current_epoch + 1}/{trainer.max_epochs} "
            f"global_step={trainer.global_step}"
            f"{metrics}"
        )
        self._write_status(trainer, event="validation_end", status="running", metrics=metric_values)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        duration = self._elapsed_since(self._fit_started_at)
        log.info(
            "Training status | "
            f"fit_end epoch={trainer.current_epoch}/{trainer.max_epochs} "
            f"global_step={trainer.global_step} duration={duration}"
        )
        self._write_status(trainer, event="fit_end", status="succeeded", extra={"fit_duration": duration})

    def on_exception(self, trainer: Trainer, pl_module: LightningModule, exception: BaseException) -> None:
        log.exception(
            "Training status | "
            f"exception epoch={trainer.current_epoch + 1}/{trainer.max_epochs} "
            f"global_step={trainer.global_step}: {exception}"
        )
        self._write_status(
            trainer,
            event="exception",
            status="failed",
            extra={"exception_type": exception.__class__.__name__, "exception": str(exception)},
        )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _status_path(self, trainer: Trainer) -> Path:
        return Path(str(trainer.default_root_dir)) / self.status_filename

    def _write_status(
        self,
        trainer: Trainer,
        *,
        event: str,
        status: str,
        metrics: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        payload = {
            "status": status,
            "event": event,
            "started_at": self._fit_started_at_iso,
            "updated_at": self._now_iso(),
            "epoch": trainer.current_epoch,
            "epoch_display": f"{trainer.current_epoch + 1}/{trainer.max_epochs}",
            "max_epochs": trainer.max_epochs,
            "global_step": trainer.global_step,
            "metrics": self._jsonable_metrics(metrics or {}),
            "extra": self._jsonable_metrics(extra or {}),
        }
        if self._fit_started_at is not None:
            payload["elapsed"] = self._format_duration(time.perf_counter() - self._fit_started_at)

        status_path = self._status_path(trainer)
        status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = status_path.with_suffix(status_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        tmp_path.replace(status_path)

    @staticmethod
    def _format_count(value: Any) -> str:
        if value is None:
            return "unknown"
        if isinstance(value, float) and math.isinf(value):
            return "inf"
        return str(value)

    @staticmethod
    def _format_duration(seconds: float) -> str:
        seconds = max(0.0, float(seconds))
        if seconds < 60:
            return f"{seconds:.1f}s"
        minutes, remainder = divmod(int(round(seconds)), 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return f"{hours:d}h{minutes:02d}m{remainder:02d}s"
        return f"{minutes:d}m{remainder:02d}s"

    def _elapsed_since(self, started_at: float | None) -> str:
        if started_at is None:
            return "unknown"
        return self._format_duration(time.perf_counter() - started_at)

    @staticmethod
    def _extract_loss(outputs: Any) -> float | None:
        value = None
        if isinstance(outputs, torch.Tensor):
            value = outputs
        elif isinstance(outputs, dict):
            value = outputs.get("loss")

        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return None
            value = value.detach().float().cpu().item()
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _scalar_or_none(value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return None
            value = value.detach().float().cpu().item()
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _format_scalar(value: Any) -> str:
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return "non_scalar"
            value = value.detach().float().cpu().item()
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            return str(value)
        if math.isnan(scalar):
            return "nan"
        if math.isinf(scalar):
            return "inf" if scalar > 0 else "-inf"
        return f"{scalar:.6g}"

    def _select_metrics(self, metrics: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
        return {name: metrics[name] for name in names if name in metrics}

    def _format_metrics(self, metrics: dict[str, Any]) -> str:
        parts = []
        for name, value in metrics.items():
            parts.append(f"{name}={self._format_scalar(value)}")
        if not parts:
            return ""
        return " " + " ".join(parts)

    def _warn_if_nonfinite(self, label: str, values: dict[str, Any]) -> None:
        if not self.warn_on_nonfinite:
            return
        bad_values = []
        for name, value in values.items():
            scalar = self._scalar_or_none(value)
            if scalar is not None and not math.isfinite(scalar):
                bad_values.append(f"{name}={self._format_scalar(scalar)}")
        if bad_values:
            log.warning(f"Training status | nonfinite detected in {label}: {' '.join(bad_values)}")

    @staticmethod
    def _current_lr(trainer: Trainer) -> float | None:
        if not trainer.optimizers:
            return None
        param_groups = getattr(trainer.optimizers[0], "param_groups", None)
        if not param_groups:
            return None
        return TrainingStatusLogger._scalar_or_none(param_groups[0].get("lr"))

    def _cuda_memory(self, pl_module: LightningModule) -> dict[str, str]:
        if not self.include_cuda_memory or not torch.cuda.is_available():
            return {}
        device = getattr(pl_module, "device", None)
        if getattr(device, "type", None) == "cuda" and device.index is not None:
            device_index = device.index
        else:
            device_index = torch.cuda.current_device()
        return {
            "cuda_allocated_mb": str(round(torch.cuda.memory_allocated(device_index) / 1024 / 1024, 1)),
            "cuda_reserved_mb": str(round(torch.cuda.memory_reserved(device_index) / 1024 / 1024, 1)),
            "cuda_max_allocated_mb": str(round(torch.cuda.max_memory_allocated(device_index) / 1024 / 1024, 1)),
        }

    def _jsonable_metrics(self, values: dict[str, Any]) -> dict[str, Any]:
        payload = {}
        for name, value in values.items():
            if value is None:
                payload[name] = None
                continue
            if isinstance(value, dict):
                payload[name] = self._jsonable_metrics(value)
                continue
            scalar = self._scalar_or_none(value)
            if scalar is None:
                payload[name] = str(value)
            elif math.isnan(scalar):
                payload[name] = "nan"
            elif math.isinf(scalar):
                payload[name] = "inf" if scalar > 0 else "-inf"
            else:
                payload[name] = scalar
        return payload
