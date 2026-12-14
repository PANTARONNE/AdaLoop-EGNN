"""Held-out test metrics for the validation-calibrated best halting checkpoint."""

import json

import torch

from eqcompute.evaluation.predict import load_evaluation
from eqcompute.evaluation.thresholdSweep import sweep_metrics, threshold_grid, write_sweep
from eqcompute.tasks.adaptiveRegression import max_net_gain


@torch.inference_mode()
def evaluate_halting(checkpoint, device="auto", batch_size=None, *,
                     threshold=None, thresholds=None, sweep=False):
    if sum((threshold is not None, thresholds is not None, sweep)) > 1:
        raise ValueError("Choose only one of threshold, thresholds or sweep")
    path, config, model, task, loader, device, provenance = load_evaluation(
        checkpoint, "test", device, batch_size, require_halting_best=True,
    )
    model.eval()
    rule = model.execution.inference_rule
    gain = rule == "max_net_gain"
    if threshold is not None or thresholds is not None or sweep:
        if not gain:
            raise ValueError("Test threshold overrides require a max_net_gain checkpoint")
        if threshold is not None:
            model.execution.threshold = threshold_grid([threshold], rule)[0]
        else:
            grid = list(config.trainer.halting_threshold_grid) if sweep else thresholds
            rows = sweep_metrics(model, task, loader, device, threshold_grid(grid, rule))
            metrics = [
                {**provenance, "inference_rule": rule, "unit": task.unit, **row}
                for row in rows
            ]
            destination = path.parent.parent / "test_threshold_sweep.csv"
            write_sweep(destination, metrics)
            return destination, metrics
    count = hits = argmax_hits = depth_sum = final_count = 0
    error_sum = oracle_sum = gain_sum = 0.
    for batch in loader:
        batch = batch.to(device)
        hard = task.predict(model, batch, execution_mode="hard")
        full = task.predict(model, batch, execution_mode="full")
        target = task.targets(batch)
        errors = task.depth_errors(full, target)
        absolute_error = (task.transform.decode(hard.prediction) - target).abs().mean(-1)
        scores = full.adaptive.stop_scores if gain else full.adaptive.stop_probabilities
        if not (torch.isfinite(errors).all() and torch.isfinite(absolute_error).all()
                and torch.isfinite(scores).all()):
            raise FloatingPointError("Non-finite test predictions or stopping scores")
        oracle, oracle_index = errors.min(dim=1)
        depths = hard.adaptive.halt_depth
        hits += (depths == oracle_index + 1).sum().item()
        if gain:
            gain_sum += (scores - max_net_gain(errors)).abs().sum(dtype=torch.double).item()
        else:
            argmax_hits += (scores.argmax(dim=1) == oracle_index).sum().item()
        depth_sum += depths.sum().item()
        final_count += (depths == model.execution.depth).sum().item()
        error_sum += absolute_error.sum(dtype=torch.double).item()
        oracle_sum += oracle.sum(dtype=torch.double).item()
        count += depths.numel()
    if not count:
        raise ValueError("Empty test split")
    metrics = {
        **provenance, "inference_rule": model.execution.inference_rule,
        "threshold": model.execution.threshold, "sample_count": count,
        "halt_accuracy": hits / count,
        "mean_halt_depth": depth_sum / count, "halt_at_max_fraction": final_count / count,
        "mae": error_sum / count, "oracle_mae": oracle_sum / count,
        "mae_regret": (error_sum - oracle_sum) / count, "unit": task.unit,
    }
    if gain:
        metrics["gain_mae"] = gain_sum / (count * max(1, model.execution.depth - 1))
    else:
        metrics["argmax_accuracy"] = argmax_hits / count
    destination = path.parent.parent / "test_halting_metrics.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination, metrics
