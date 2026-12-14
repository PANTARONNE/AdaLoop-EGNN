"""Replay thresholds on full trajectories. Only validation selects a winner."""

import csv
import math
from copy import deepcopy

import torch

from eqcompute.tasks.adaptiveRegression import max_net_gain
from eqcompute.training.checkpoint import load_checkpoint, save_checkpoint


def threshold_grid(values, rule="stop_probability"):
    gain = rule == "max_net_gain"
    if not isinstance(values, list) or not values or any(
        type(x) not in (int, float) or not math.isfinite(x) or (not gain and not 0 <= x <= 1)
        for x in values
    ):
        domain = "of finite numbers" if gain else "in [0, 1]"
        raise ValueError(f"trainer.halting_threshold_grid must be a nonempty list {domain}")
    return sorted(set(map(float, values)))


def replay_thresholds(probabilities, thresholds, rule="stop_probability"):
    """Return zero-based exit indices [threshold, molecule], with a forced final exit."""
    if rule == "max_net_gain":
        # Gain scores only exist before the forced final layer.
        stops = probabilities.double().unsqueeze(0) <= thresholds[:, None, None]
        return torch.nn.functional.pad(stops, (0, 1), value=True).long().argmax(dim=-1)
    stops = probabilities.double().unsqueeze(0) > thresholds[:, None, None]
    stops[:, :, -1] = True
    return stops.long().argmax(dim=-1)


@torch.inference_mode()
def sweep_metrics(model, task, loader, device, grid):
    model.eval()
    rule = model.execution.inference_rule
    gain = rule == "max_net_gain"
    thresholds = torch.tensor(grid, dtype=torch.double, device=device)
    hits, depth_sum, final_count = torch.zeros(3, len(grid), dtype=torch.long, device=device)
    error_sum = torch.zeros_like(thresholds)
    gain_sum = oracle_sum = 0.0
    count = 0
    for batch in loader:
        batch = batch.to(device)
        output = task.predict(model, batch, execution_mode="full" if gain else "argmax")
        scores = output.adaptive.stop_scores if gain else output.adaptive.stop_probabilities
        errors = task.depth_errors(output, task.targets(batch))
        if not (torch.isfinite(scores).all() and torch.isfinite(errors).all()):
            raise FloatingPointError("Non-finite stopping scores or errors")
        if gain:
            gain_sum += (scores - max_net_gain(errors)).abs().sum(dtype=torch.double).item()
            oracle_sum += errors.amin(dim=1).sum(dtype=torch.double).item()
        indices = replay_thresholds(scores, thresholds, rule)
        hits += (indices == errors.argmin(dim=1)).sum(dim=1)
        depth_sum += (indices + 1).sum(dim=1)
        final_count += (indices == errors.shape[1] - 1).sum(dim=1)
        error_sum += errors.T.gather(0, indices).sum(dim=1, dtype=torch.double)
        count += errors.shape[0]
    if not count:
        raise ValueError("Threshold sweep requires a nonempty split")
    total_depths = depth_sum.tolist()
    rows = [
        dict(threshold=t, hits=h, sample_count=count, halt_accuracy=h / count,
             mean_halt_depth=d / count, halt_at_max_fraction=f / count, mae=e / count)
        for t, h, d, f, e in zip(grid, hits.tolist(), total_depths, final_count.tolist(),
                                 error_sum.tolist(), strict=True)
    ]
    if gain:
        for row in rows:
            row.update(
                gain_mae=gain_sum / (count * max(1, model.execution.depth - 1)),
                oracle_mae=oracle_sum / count, mae_regret=row["mae"] - oracle_sum / count,
            )
    return rows


def sweep_validation(model, task, loader, device, grid):
    rows = sweep_metrics(model, task, loader, device, grid)
    winner = min(range(len(rows)), key=lambda i: (
        -rows[i]["hits"], rows[i]["mean_halt_depth"], grid[i]
    ))
    for i, row in enumerate(rows):
        row["selected"] = i == winner
    return rows, rows[winner]


def write_sweep(table, rows):
    temporary = table.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(table)


def calibrate_best(output_dir, model, task, validation_loader, device, grid):
    path = output_dir / "checkpoints/best.pt"
    checkpoint = load_checkpoint(path)
    best_model = deepcopy(model)
    best_model.load_state_dict(checkpoint["model"])
    rows, selected = sweep_validation(best_model, task, validation_loader, device, grid)
    checkpoint["calibration"] = {
        **selected, "split": "validation", "epoch": checkpoint["epoch"] + 1,
        "split_id": checkpoint["metadata"]["split_id"], "threshold_grid": grid,
    }
    write_sweep(output_dir / "validation_threshold_sweep.csv", rows)
    save_checkpoint(path, checkpoint)
