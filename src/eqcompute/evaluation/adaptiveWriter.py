"""Separate early-exit exports from full, label-free diagnostic trajectories."""

import csv
import os
from pathlib import Path

import torch

from eqcompute.evaluation.predictionWriter import FIELDS

POLICY_FIELDS = ["execution_mode", "inference_rule", "threshold"]
SUMMARY_FIELDS = [
    key for key in FIELDS if key != "readout_depth"
] + POLICY_FIELDS + ["halt_depth", "executed_depth"]
DIAGNOSTIC_FIELDS = FIELDS + POLICY_FIELDS + [
    "stop_score", "stop_probability", "halt_depth", "executed_depth", "valid_depth",
]


@torch.inference_mode()
def write_adaptive_predictions(
    model, task, loader, device, destination, provenance, overwrite=False, mode="hard"
):
    if mode not in ("hard", "diagnostic"):
        raise ValueError("Export mode must be hard or diagnostic")
    destination = Path(destination)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Predictions exist: {destination}; explicitly enable overwrite")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    model.eval()
    seen, count = set(), 0
    policy = {
        "execution_mode": mode,
        "inference_rule": model.execution.inference_rule,
        "threshold": model.execution.threshold,
    }
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            fields = SUMMARY_FIELDS if mode == "hard" else DIAGNOSTIC_FIELDS
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for batch in loader:
                if len(set(batch.sample_id)) != len(batch.sample_id) or seen.intersection(
                    batch.sample_id
                ):
                    raise ValueError("Duplicate sample IDs during prediction export")
                seen.update(batch.sample_id)
                batch = batch.to(device)
                output = task.predict(model, batch, execution_mode=mode)
                info = output.adaptive
                targets = task.targets(batch).flatten().cpu().tolist()
                depths = info.halt_depth.cpu().tolist()
                executed = info.executed_depth.cpu().tolist()
                predictions = (
                    {None: output.prediction} if mode == "hard" else output.predictions_by_depth
                )
                if mode == "diagnostic":
                    scores = info.stop_scores.cpu()
                    probabilities = info.stop_probabilities
                    if probabilities is not None:
                        probabilities = probabilities.cpu()
                        if not torch.isfinite(probabilities).all():
                            raise FloatingPointError("Non-finite stop probability")
                    if not torch.isfinite(scores).all():
                        raise FloatingPointError("Non-finite stop score")
                for depth, normalized in predictions.items():
                    values = task.transform.decode(normalized).flatten().cpu()
                    if not torch.isfinite(values).all():
                        raise FloatingPointError("Non-finite adaptive prediction")
                    for index, (sample_id, target, value) in enumerate(zip(
                        batch.sample_id, targets, values.tolist(), strict=True
                    )):
                        row = {
                            **provenance, **policy, "sample_id": sample_id,
                            "property": task.context.name, "unit": task.unit,
                            "y_true": target, "y_pred": value,
                            "halt_depth": depths[index], "executed_depth": executed[index],
                        }
                        if mode == "diagnostic":
                            row.update(
                                readout_depth=depth, valid_depth=True,
                                stop_probability=(
                                    probabilities[index, depth - 1].item()
                                    if probabilities is not None else None
                                ),
                                stop_score=(
                                    scores[index, depth - 1].item()
                                    if depth <= scores.shape[1] else None
                                ),
                            )
                        writer.writerow(row)
                        count += 1
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return count
