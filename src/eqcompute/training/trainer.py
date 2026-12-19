import csv
import logging
import math
import shutil
from pathlib import Path

import torch

from eqcompute.evaluation.thresholdSweep import calibrate_best, threshold_grid
from eqcompute.training.checkpoint import (
    capture_rng,
    load_checkpoint,
    require_current_controller,
    restore_rng,
    save_checkpoint,
)
from eqcompute.training.optim import build_scheduler

log = logging.getLogger(__name__)


class Trainer:
    """Owns optimization and epochs; knows neither the backbone nor execution depth."""

    def __init__(
        self,
        model,
        task,
        optimizer,
        metric_factory,
        device,
        output_dir,
        config,
        metadata,
        generator,
    ):
        self.model, self.task, self.optimizer = model, task, optimizer
        self.metric_factory = metric_factory
        self.device = device
        self.output_dir = Path(output_dir)
        self.config, self.metadata = config, metadata
        self.scheduler = build_scheduler(config["trainer"].get("scheduler"), optimizer)
        self.generator = generator
        self.halting = config["task"].get("phase") == "halting"
        self.best_metric = "mae"
        if self.halting:
            rule = model.execution.inference_rule
            self.best_metric = task.halting_loss if rule == "max_net_gain" else "argmax_accuracy"
            self.threshold_grid = threshold_grid(
                config["trainer"].get("halting_threshold_grid"), rule
            )
        self.maximize_accuracy = self.best_metric == "argmax_accuracy"
        self.start_epoch = 0
        self.best_value = -math.inf if self.maximize_accuracy else math.inf

    def restore(self, path):
        path = Path(path)
        if path.name != "last.pt":
            raise ValueError("Resume from last.pt; best.pt is for evaluation")
        checkpoint = load_checkpoint(path)
        require_current_controller(checkpoint["config"])
        if self.halting and (
            checkpoint["task"].get("halting_loss") != self.task.halting_loss
            or checkpoint.get("best_metric") != self.best_metric
        ):
            raise ValueError(
                f"Resume requires {self.task.halting_loss} selected by {self.best_metric}"
            )
        for key in ("model", "task", "dataset", "optimizer", "loader", "seed"):
            saved, current = checkpoint["config"][key], self.config[key]
            if key == "model" and current["execution"]["name"] == "adaptive":
                # Archived adaptive runs saved a threshold for per-epoch reporting.
                saved = {**saved, "execution": dict(saved["execution"])}
                current = {**current, "execution": dict(current["execution"])}
                saved["execution"].pop("threshold", None)
                current["execution"].pop("threshold", None)
                for config in (saved, current):
                    config["halting"] = {"input": "delta", "pooling": "sum", **config["halting"]}
                    if config["execution"].get("inference_rule") == "max_net_gain":
                        config["halting"].setdefault("gain_normalization", "none")
                    else:
                        config["halting"].pop("gain_normalization", None)
            if saved != current:
                raise ValueError(f"Resume configuration mismatch: {key}")
        if (
            checkpoint["config"]["trainer"]["gradient_clip"]
            != self.config["trainer"]["gradient_clip"]
        ):
            raise ValueError("Resume configuration mismatch: gradient_clip")
        if checkpoint["metadata"]["split_id"] != self.metadata["split_id"]:
            raise ValueError("Resume split mismatch")
        if checkpoint["config"]["trainer"].get("scheduler") != self.config["trainer"].get(
            "scheduler"
        ):
            raise ValueError("Resume scheduler mismatch; keep the original scheduler.t_max")
        if (checkpoint.get("scheduler") is None) != (self.scheduler is None):
            raise ValueError("Checkpoint scheduler state is missing or incompatible")
        for key in ("init_from", "init_from_sha256"):
            if key in checkpoint["metadata"]:
                self.metadata[key] = checkpoint["metadata"][key]
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.task.load_state_dict(checkpoint["task"])
        restore_rng(checkpoint["rng"], self.generator)
        self.start_epoch = checkpoint["epoch"] + 1
        self.best_value = checkpoint["best_value"]
        destination = self.output_dir / "checkpoints"
        destination.mkdir(parents=True, exist_ok=True)
        if math.isfinite(self.best_value):
            shutil.copy2(path.with_name("best.pt"), destination / "best.pt")

    def _epoch(self, loader, training):
        self.model.train(training)
        metric = None if self.halting else self.metric_factory()
        total_loss, count = 0.0, 0
        statistics, statistic_counts = {}, {}
        with torch.set_grad_enabled(training):
            for batch in loader:
                batch = batch.to(self.device)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                result = self.task.run(self.model, batch, "train" if training else "validation")
                if not torch.isfinite(result.loss):
                    raise FloatingPointError("Non-finite loss")
                if training and not result.skip_backward:
                    result.loss.backward()
                    clip = self.config["trainer"]["gradient_clip"]
                    if clip is not None:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), clip, error_if_nonfinite=True
                        )
                if training:
                    # With all gradients None, Adam skips parameters and optimizer state.
                    self.optimizer.step()
                total_loss += result.loss.item() * result.num_graphs
                count += result.num_graphs
                if metric is not None:
                    metric.update(result.prediction, result.target)
                for key, value in result.statistics.items():
                    statistics.setdefault(key, 0.0)
                    statistic_counts.setdefault(key, 0)
                    if value is not None:
                        if not math.isfinite(value):
                            raise FloatingPointError(f"Non-finite task statistic: {key}")
                        contribution = value * result.num_graphs
                        # Recover integer hit counts before pooling uneven batches.
                        if key in ("argmax_accuracy", "argmax_within_one_accuracy"):
                            contribution = round(contribution)
                        statistics[key] += contribution
                        statistic_counts[key] += result.num_graphs
        return {
            "loss": total_loss / count, **(metric.compute() if metric is not None else {}),
            **{key: value / statistic_counts[key] if statistic_counts[key] else None
               for key, value in statistics.items()},
        }

    def fit(self, train_loader, validation_loader, epochs):
        if epochs <= self.start_epoch:
            raise ValueError("epochs must exceed the completed epoch count")
        if self.scheduler is not None and epochs > self.scheduler.T_max:
            raise ValueError("epochs must not exceed the fixed cosine scheduler.t_max")
        for epoch in range(self.start_epoch, epochs):
            if hasattr(self.task, "on_epoch_start"):
                self.task.on_epoch_start(self.model, epoch)
            learning_rate = self.optimizer.param_groups[0]["lr"]
            train = self._epoch(train_loader, True)
            validation = self._epoch(validation_loader, False)
            eligible = (
                self.task.checkpoint_eligible(epoch)
                if hasattr(self.task, "checkpoint_eligible") else True
            )
            value = validation[self.best_metric]
            improved = eligible and (
                value > self.best_value if self.maximize_accuracy else value < self.best_value
            )
            if improved:
                self.best_value = value
            # Exactly once per completed epoch, after optimization and validation.
            # Save the advanced state so resumed training uses the next epoch's LR.
            if self.scheduler is not None:
                self.scheduler.step()
            payload = {
                "format_version": 1,
                "epoch": epoch,
                "best_metric": self.best_metric,
                "best_value": self.best_value,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
                "task": self.task.state_dict(),
                "rng": capture_rng(self.generator),
                "config": self.config,
                "metadata": self.metadata,
            }
            save_checkpoint(self.output_dir / "checkpoints/last.pt", payload)
            if improved:
                save_checkpoint(self.output_dir / "checkpoints/best.pt", payload)
            row = {
                "epoch": epoch + 1,
                "learning_rate": learning_rate,
                **{f"train_{k}": v for k, v in train.items()},
                **{f"validation_{k}": v for k, v in validation.items()},
            }
            if self.config["logging"]["csv"]:
                path = self.output_dir / "metrics.csv"
                exists = path.exists()
                with path.open("a", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    if not exists:
                        writer.writeheader()
                    writer.writerow(row)
            if self.maximize_accuracy:
                log.info(
                    "epoch=%d train_loss=%.6f validation_argmax_accuracy=%.6f "
                    "validation_argmax_mae=%.6f %s train_argmax_within_one_accuracy=%.6f "
                    "validation_argmax_within_one_accuracy=%.6f",
                    epoch + 1, train["loss"], validation["argmax_accuracy"],
                    validation["argmax_mae"], self.task.unit, train["argmax_within_one_accuracy"],
                    validation["argmax_within_one_accuracy"],
                )
            elif self.best_metric == "normalized_gain_mae":
                log.info(
                    "epoch=%d train_loss=%.6f validation_normalized_gain_mae=%.6f "
                    "validation_gain_mae=%.6f %s",
                    epoch + 1, train["loss"], value, validation["gain_mae"], self.task.unit,
                )
            else:
                log.info(
                    "epoch=%d train_loss=%.6f validation_%s=%.6f %s",
                    epoch + 1, train["loss"], self.best_metric, value, self.task.unit,
                )
        if self.halting:
            rng = capture_rng(self.generator)
            try:
                calibrate_best(self.output_dir, self.model, self.task, validation_loader,
                               self.device, self.threshold_grid)
            finally:
                restore_rng(rng, self.generator)
