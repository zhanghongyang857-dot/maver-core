"""LightningModule wrapper for multimodal verification."""

from __future__ import annotations

from typing import Any

import torch
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification import Accuracy, ConfusionMatrix, F1Score, Precision, Recall

from src.models.runtime_context import build_mm_verify_runtime_context
from src.utils.freeze import apply_freeze_flags
from src.utils.protocols import MMBatch, ModelOutput


class MMVerifyLitModule(LightningModule):
    """Training wrapper around the multimodal assembler.

    This module owns training concerns only: loss, metrics, logging, optimizer
    configuration, and centralized freeze application.

    TODO: Add richer metric suites or advanced training policies only after the
    placeholder architecture is stable and protocol-safe.
    """

    def __init__(
        self,
        assembler: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any | None = None,
        loss: dict[str, Any] | None = None,
        route: dict[str, Any] | None = None,
        modality: dict[str, Any] | None = None,
        text_encoder: dict[str, Any] | None = None,
        vision_encoder: dict[str, Any] | None = None,
        projector: dict[str, Any] | None = None,
        fusion: dict[str, Any] | None = None,
        pooling: dict[str, Any] | None = None,
        freeze: dict[str, Any] | None = None,
        classifier: dict[str, Any] | None = None,
        compile: bool = False,
        representation_dim: int | None = None,
        num_classes: int = 3,
        class_names: list[str] | None = None,
        freeze_flags: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["assembler"])

        self.assembler = assembler
        self.runtime_context = build_mm_verify_runtime_context(
            route=route,
            modality=modality,
            text_encoder=text_encoder,
            vision_encoder=vision_encoder,
            projector=projector,
            fusion=fusion,
            pooling=pooling,
            freeze=freeze,
            classifier=classifier,
            loss=loss,
            representation_dim=representation_dim,
        )
        if hasattr(self.assembler, "set_runtime_context"):
            self.assembler.set_runtime_context(self.runtime_context)
        self.register_buffer("_loss_weight", self._build_loss_weight(loss), persistent=False)
        self.criterion = self._build_loss(loss)
        self.class_names = list(class_names or [f"class_{index}" for index in range(num_classes)])
        if len(self.class_names) != num_classes:
            raise ValueError(
                f"class_names length mismatch: expected {num_classes}, got {len(self.class_names)}."
            )

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_acc = Accuracy(task="multiclass", num_classes=num_classes)

        self.train_macro_f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro")
        self.val_macro_f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro")
        self.test_macro_f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro")

        self.val_per_class_precision = Precision(task="multiclass", num_classes=num_classes, average=None)
        self.val_per_class_recall = Recall(task="multiclass", num_classes=num_classes, average=None)
        self.val_per_class_f1 = F1Score(task="multiclass", num_classes=num_classes, average=None)
        self.val_confusion = ConfusionMatrix(task="multiclass", num_classes=num_classes)

        self.test_per_class_precision = Precision(task="multiclass", num_classes=num_classes, average=None)
        self.test_per_class_recall = Recall(task="multiclass", num_classes=num_classes, average=None)
        self.test_per_class_f1 = F1Score(task="multiclass", num_classes=num_classes, average=None)
        self.test_confusion = ConfusionMatrix(task="multiclass", num_classes=num_classes)

        self.val_macro_f1_best = MaxMetric()
        self._freeze_applied = False
        self._apply_freeze_flags()
        self.stage_result_summaries: dict[str, dict[str, Any]] = {}

    def forward(self, batch: MMBatch) -> ModelOutput:
        return self.assembler(batch)

    def _build_loss_weight(self, loss: dict[str, Any] | None) -> torch.Tensor | None:
        if loss is None:
            return None
        class_weights = loss.get("class_weights")
        if class_weights is None:
            return None
        return torch.tensor(class_weights, dtype=torch.float)

    def _build_loss(self, loss: dict[str, Any] | None) -> torch.nn.Module:
        loss_cfg = dict(loss or {})
        mode = loss_cfg.get("mode", "cross_entropy")
        if mode != "cross_entropy":
            raise ValueError(f"Unsupported loss mode: {mode}")
        return torch.nn.CrossEntropyLoss(
            weight=self._loss_weight,
            label_smoothing=float(loss_cfg.get("label_smoothing", 0.0)),
        )

    def on_train_start(self) -> None:
        self.val_loss.reset()
        self.val_acc.reset()
        self.val_macro_f1.reset()
        self.val_macro_f1_best.reset()
        self._reset_val_detail_metrics()
        self._reset_test_detail_metrics()

    def setup(self, stage: str) -> None:
        self._apply_freeze_flags()

        if self.hparams.compile and stage == "fit":
            self.assembler = torch.compile(self.assembler)

    def _apply_freeze_flags(self) -> None:
        if self._freeze_applied:
            return
        apply_freeze_flags(self.assembler.module_map(), self.hparams.freeze_flags)
        self._freeze_applied = True

    def model_step(self, batch: MMBatch) -> tuple[torch.Tensor, ModelOutput, torch.Tensor]:
        if batch.label_ids is None:
            raise ValueError("MMVerifyLitModule requires batch.label_ids for supervised training/evaluation.")

        output = self.forward(batch)
        loss = self.criterion(output.logits, batch.label_ids)
        return loss, output, batch.label_ids

    def training_step(self, batch: MMBatch, batch_idx: int) -> torch.Tensor:
        loss, output, targets = self.model_step(batch)
        self.train_loss(loss)
        self.train_acc(output.predictions, targets)
        self.train_macro_f1(output.predictions, targets)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/macro_f1", self.train_macro_f1, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: MMBatch, batch_idx: int) -> None:
        loss, output, targets = self.model_step(batch)
        self.val_loss(loss)
        self.val_acc(output.predictions, targets)
        self.val_macro_f1(output.predictions, targets)
        self.val_per_class_precision(output.predictions, targets)
        self.val_per_class_recall(output.predictions, targets)
        self.val_per_class_f1(output.predictions, targets)
        self.val_confusion(output.predictions, targets)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/macro_f1", self.val_macro_f1, on_step=False, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self) -> None:
        current = self.val_macro_f1.compute()
        self.val_macro_f1_best(current)
        self.log("val/macro_f1_best", self.val_macro_f1_best.compute(), sync_dist=True, prog_bar=True)
        self.stage_result_summaries["val"] = self._build_stage_summary(
            stage="val",
            accuracy=float(self.val_acc.compute()),
            macro_f1=float(current),
            precision=self.val_per_class_precision.compute(),
            recall=self.val_per_class_recall.compute(),
            f1=self.val_per_class_f1.compute(),
            confusion=self.val_confusion.compute(),
        )
        self._log_stage_summary("val", self.stage_result_summaries["val"])
        self._reset_val_detail_metrics()

    def test_step(self, batch: MMBatch, batch_idx: int) -> None:
        loss, output, targets = self.model_step(batch)
        self.test_loss(loss)
        self.test_acc(output.predictions, targets)
        self.test_macro_f1(output.predictions, targets)
        self.test_per_class_precision(output.predictions, targets)
        self.test_per_class_recall(output.predictions, targets)
        self.test_per_class_f1(output.predictions, targets)
        self.test_confusion(output.predictions, targets)
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/acc", self.test_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/macro_f1", self.test_macro_f1, on_step=False, on_epoch=True, prog_bar=True)

    def predict_step(
        self,
        batch: MMBatch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> list[dict[str, Any]]:
        output = self.forward(batch)
        prediction_ids = output.predictions.detach().cpu().tolist()
        probability_rows = (
            output.probabilities.detach().cpu().tolist()
            if output.probabilities is not None
            else [None for _ in prediction_ids]
        )
        logit_rows = output.logits.detach().cpu().tolist()
        label_ids = (
            batch.label_ids.detach().cpu().tolist()
            if batch.label_ids is not None
            else [None for _ in prediction_ids]
        )
        raw_labels = list(batch.metadata.get("raw_labels", [None for _ in prediction_ids]))

        records = []
        for index, sample_id in enumerate(batch.sample_ids):
            predicted_id = int(prediction_ids[index])
            true_id = label_ids[index]
            record = {
                "sample_id": str(sample_id),
                "batch_idx": int(batch_idx),
                "dataloader_idx": int(dataloader_idx),
                "predicted_label_id": predicted_id,
                "predicted_label": self.class_names[predicted_id],
                "true_label_id": int(true_id) if true_id is not None else None,
                "true_label": self.class_names[int(true_id)] if true_id is not None else raw_labels[index],
                "raw_label": raw_labels[index],
                "correct": bool(true_id is not None and predicted_id == int(true_id)),
                "logits": logit_rows[index],
                "probabilities": probability_rows[index],
            }
            records.append(record)
        return records

    def on_test_epoch_end(self) -> None:
        self.stage_result_summaries["test"] = self._build_stage_summary(
            stage="test",
            accuracy=float(self.test_acc.compute()),
            macro_f1=float(self.test_macro_f1.compute()),
            precision=self.test_per_class_precision.compute(),
            recall=self.test_per_class_recall.compute(),
            f1=self.test_per_class_f1.compute(),
            confusion=self.test_confusion.compute(),
        )
        self._log_stage_summary("test", self.stage_result_summaries["test"])
        self._reset_test_detail_metrics()

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = self.hparams.optimizer(params=self.assembler.parameters())
        if self.hparams.scheduler is None:
            return {"optimizer": optimizer}

        scheduler = self.hparams.scheduler(optimizer=optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/macro_f1",
                "interval": "epoch",
                "frequency": 1,
            },
        }

    def _build_stage_summary(
        self,
        *,
        stage: str,
        accuracy: float,
        macro_f1: float,
        precision: torch.Tensor,
        recall: torch.Tensor,
        f1: torch.Tensor,
        confusion: torch.Tensor,
    ) -> dict[str, Any]:
        precision_list = precision.detach().cpu().tolist()
        recall_list = recall.detach().cpu().tolist()
        f1_list = f1.detach().cpu().tolist()
        confusion_list = confusion.detach().cpu().tolist()

        per_class = {}
        for index, class_name in enumerate(self.class_names):
            support = int(sum(confusion_list[index]))
            per_class[class_name] = {
                "precision": float(precision_list[index]),
                "recall": float(recall_list[index]),
                "f1": float(f1_list[index]),
                "support": support,
            }

        return {
            "stage": stage,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "per_class": per_class,
            "confusion_matrix": confusion_list,
        }

    def _log_stage_summary(self, stage: str, summary: dict[str, Any]) -> None:
        for class_name, metrics in summary["per_class"].items():
            self.log(f"{stage}/precision_{class_name}", metrics["precision"], sync_dist=True)
            self.log(f"{stage}/recall_{class_name}", metrics["recall"], sync_dist=True)
            self.log(f"{stage}/f1_{class_name}", metrics["f1"], sync_dist=True)

    def _reset_val_detail_metrics(self) -> None:
        self.val_per_class_precision.reset()
        self.val_per_class_recall.reset()
        self.val_per_class_f1.reset()
        self.val_confusion.reset()

    def _reset_test_detail_metrics(self) -> None:
        self.test_per_class_precision.reset()
        self.test_per_class_recall.reset()
        self.test_per_class_f1.reset()
        self.test_confusion.reset()
