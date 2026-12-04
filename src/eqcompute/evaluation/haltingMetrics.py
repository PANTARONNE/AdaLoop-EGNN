"""Held-out test metrics for the validation-calibrated best halting checkpoint."""

import json

import torch

from eqcompute.evaluation.predict import load_evaluation


@torch.inference_mode()
def evaluate_halting(checkpoint, device="auto", batch_size=None):
    path, _, model, task, loader, device, provenance = load_evaluation(
        checkpoint, "test", device, batch_size, require_halting_best=True,
    )
    model.eval()
    count = hits = argmax_hits = depth_sum = final_count = 0
    error_sum = oracle_sum = 0.
    for batch in loader:
        batch = batch.to(device)
        hard = task.predict(model, batch, execution_mode="hard")
        full = task.predict(model, batch, execution_mode="full")
        target = task.targets(batch)
        errors = task.depth_errors(full, target)
        absolute_error = (task.transform.decode(hard.prediction) - target).abs().mean(-1)
        probabilities = full.adaptive.stop_probabilities
        if not (torch.isfinite(errors).all() and torch.isfinite(absolute_error).all()
                and torch.isfinite(probabilities).all()):
            raise FloatingPointError("Non-finite test predictions or stopping probabilities")
        oracle, oracle_index = errors.min(dim=1)
        depths = hard.adaptive.halt_depth
        hits += (depths == oracle_index + 1).sum().item()
        argmax_hits += (probabilities.argmax(dim=1) == oracle_index).sum().item()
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
        "halt_accuracy": hits / count, "argmax_accuracy": argmax_hits / count,
        "mean_halt_depth": depth_sum / count, "halt_at_max_fraction": final_count / count,
        "mae": error_sum / count, "oracle_mae": oracle_sum / count,
        "mae_regret": (error_sum - oracle_sum) / count, "unit": task.unit,
    }
    destination = path.parent.parent / "test_halting_metrics.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination, metrics
