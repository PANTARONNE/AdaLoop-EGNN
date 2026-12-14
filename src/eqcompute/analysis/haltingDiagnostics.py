"""Reusable trajectory and label diagnostics for adaptive regression runs."""

import csv
import json
import math
from pathlib import Path

import torch

from eqcompute.evaluation.predict import load_evaluation
from eqcompute.tasks.adaptiveRegression import max_net_gain


def output_directory(checkpoint_path, output):
    checkpoint_path = Path(checkpoint_path).resolve()
    run_dir = checkpoint_path.parent.parent
    return Path(output).resolve() if output else run_dir / "analysis"


def validate_property(trajectory, expected=None):
    if expected is not None and trajectory["property"] != expected:
        raise ValueError(
            f"Expected property {expected!r}, checkpoint contains {trajectory['property']!r}"
        )


@torch.inference_mode()
def collect_trajectories(checkpoint_path, splits, device="auto", batch_size=None):
    """Collect physical-unit per-depth errors and stopping outputs for each split."""
    result = {}
    for split in splits:
        checkpoint, config, model, task, loader, device_obj, provenance = load_evaluation(
            checkpoint_path, split, device, batch_size
        )
        model.eval()
        gain = model.execution.inference_rule == "max_net_gain"
        errors, oracle_depths, stop_depths, scores = [], [], [], []
        sample_ids, targets = [], []
        for batch in loader:
            batch = batch.to(device_obj)
            full = task.predict(model, batch, execution_mode="full" if gain else "argmax")
            target = task.targets(batch)
            depth_errors = task.depth_errors(full, target)
            if not torch.isfinite(depth_errors).all():
                raise FloatingPointError("Non-finite per-depth errors")
            oracle = depth_errors.argmin(dim=1)
            errors.append(depth_errors.cpu())
            oracle_depths.append(oracle.cpu() + 1)
            stop_depths.append(full.adaptive.halt_depth.cpu())
            values = full.adaptive.stop_scores if gain else full.adaptive.stop_probabilities
            scores.append(values.cpu())
            sample_ids.extend(batch.sample_id)
            targets.extend(target.detach().cpu().flatten().tolist())
        if not errors:
            raise ValueError(f"Empty {split} split")
        result[split] = {
            "errors": torch.cat(errors),
            "oracle_depth": torch.cat(oracle_depths),
            "halt_depth" if gain else "argmax_depth": torch.cat(stop_depths),
            "sample_id": sample_ids,
            "target": targets,
            "provenance": provenance,
            "property": str(config.task.target),
            "unit": task.unit,
            "normalization": config.task.normalization,
            "target_mean": float(task.transform.mean),
            "target_scale": float(task.transform.scale),
            "max_depth": int(config.model.execution.depth),
            "threshold": (
                model.execution.threshold if gain else config.model.execution.get("threshold")
            ),
        }
        values = torch.cat(scores)
        if gain:
            gains = max_net_gain(result[split]["errors"])
            result[split]["gain_mae"] = (
                float((values - gains).abs().mean()) if values.numel() else 0.
            )
        else:
            result[split]["stop_probabilities"] = values
    return result


def oracle_rows(trajectory, tolerances):
    errors = trajectory["errors"]
    physical_tolerances = [value * trajectory["target_scale"] for value in tolerances]
    sorted_errors, sorted_indices = errors.sort(dim=1)
    margins = (
        sorted_errors[:, 1] - sorted_errors[:, 0]
        if errors.shape[1] > 1
        else torch.zeros(len(errors))
    )
    rows = []
    for index, sample_id in enumerate(trajectory["sample_id"]):
        row = {
            "sample_id": sample_id,
            "oracle_depth": int(trajectory["oracle_depth"][index]),
            "min_error": float(sorted_errors[index, 0]),
            "second_error": float(sorted_errors[index, 1])
            if errors.shape[1] > 1
            else float(sorted_errors[index, 0]),
            "oracle_margin": float(margins[index]),
        }
        for rank in range(min(3, errors.shape[1])):
            row[f"top{rank + 1}_depth"] = int(sorted_indices[index, rank]) + 1
            row[f"top{rank + 1}_error"] = float(sorted_errors[index, rank])
        for tolerance, physical_tolerance in zip(tolerances, physical_tolerances, strict=True):
            row[f"near_optimal_count_tol_{tolerance:g}"] = int(
                (errors[index] <= sorted_errors[index, 0] + physical_tolerance).sum()
            )
        rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def summary_for_oracles(trajectory, tolerances):
    errors = trajectory["errors"]
    depths = trajectory["oracle_depth"]
    counts = torch.bincount(depths, minlength=trajectory["max_depth"] + 1)[1:]
    probabilities = counts.double() / len(depths)
    entropy = -(probabilities[probabilities > 0] * probabilities[probabilities > 0].log()).sum()
    sorted_errors = errors.sort(dim=1).values
    margins = (
        sorted_errors[:, 1] - sorted_errors[:, 0]
        if errors.shape[1] > 1
        else torch.zeros(len(errors))
    )
    summary = {
        **trajectory["provenance"],
        "property": trajectory["property"],
        "unit": trajectory["unit"],
        "normalization": trajectory["normalization"],
        "target_mean": trajectory["target_mean"],
        "target_scale": trajectory["target_scale"],
        "max_depth": trajectory["max_depth"],
        "sample_count": len(depths),
        "mean_oracle_depth": float(depths.double().mean()),
        "oracle_depth_entropy": float(entropy),
        "distinct_oracle_depths": int((counts > 0).sum()),
        "majority_depth": int(counts.argmax()) + 1,
        "majority_accuracy": float(counts.max().double() / len(depths)),
        "depth_counts": {str(i + 1): int(value) for i, value in enumerate(counts)},
        "depth_proportions": {str(i + 1): float(value) for i, value in enumerate(probabilities)},
        "mean_oracle_error": float(errors.min(dim=1).values.mean()),
        "mean_second_best_margin": float(margins.mean()),
        "near_optimal_tolerances_in_train_mad_units": tolerances,
        "margin_quantiles": {
            str(q): float(torch.quantile(margins, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
        },
    }
    for tolerance in tolerances:
        near = (
            errors
            <= errors.min(dim=1, keepdim=True).values + tolerance * trajectory["target_scale"]
        ).sum(dim=1)
        summary[f"near_optimal_mean_count_tol_{tolerance:g}"] = float(near.double().mean())
        summary[f"near_optimal_depth_coverage_tol_{tolerance:g}"] = float(
            (near > 1).double().mean()
        )
    return summary


def finite_float(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Expected a finite numeric value")
    return value
