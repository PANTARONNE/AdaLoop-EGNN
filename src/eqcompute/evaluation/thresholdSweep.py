"""Calibrate the online exit threshold once on the selected model's validation split."""

import csv
from copy import deepcopy

import torch

from eqcompute.training.checkpoint import load_checkpoint, save_checkpoint


def threshold_grid(values):
    if not isinstance(values, list) or not values or any(
        type(x) not in (int, float) or not 0 <= x <= 1 for x in values
    ):
        raise ValueError("trainer.halting_threshold_grid must be a nonempty list in [0, 1]")
    return sorted(set(map(float, values)))


def replay_thresholds(probabilities, thresholds):
    """Return zero-based exit indices [threshold, molecule], with a forced final exit."""
    stops = probabilities.double().unsqueeze(0) > thresholds[:, None, None]
    stops[:, :, -1] = True
    return stops.long().argmax(dim=-1)


@torch.inference_mode()
def sweep_validation(model, task, loader, device, grid):
    model.eval()
    thresholds = torch.tensor(grid, dtype=torch.double, device=device)
    hits, depth_sum, final_count = torch.zeros(3, len(grid), dtype=torch.long, device=device)
    error_sum = torch.zeros_like(thresholds)
    count = 0
    for batch in loader:
        batch = batch.to(device)
        output = task.predict(model, batch, execution_mode="argmax")
        probabilities = output.adaptive.stop_probabilities
        errors = task.depth_errors(output, task.targets(batch))
        if not (torch.isfinite(probabilities).all() and torch.isfinite(errors).all()):
            raise FloatingPointError("Non-finite validation probabilities or errors")
        indices = replay_thresholds(probabilities, thresholds)
        hits += (indices == errors.argmin(dim=1)).sum(dim=1)
        depth_sum += (indices + 1).sum(dim=1)
        final_count += (indices == errors.shape[1] - 1).sum(dim=1)
        error_sum += errors.T.gather(0, indices).sum(dim=1, dtype=torch.double)
        count += errors.shape[0]
    if not count:
        raise ValueError("Threshold selection requires a nonempty validation split")
    total_depths = depth_sum.tolist()
    rows = [
        dict(threshold=t, hits=h, sample_count=count, halt_accuracy=h / count,
             mean_halt_depth=d / count, halt_at_max_fraction=f / count, mae=e / count)
        for t, h, d, f, e in zip(grid, hits.tolist(), total_depths, final_count.tolist(),
                                 error_sum.tolist(), strict=True)
    ]
    winner = min(range(len(rows)), key=lambda i: (-rows[i]["hits"], total_depths[i], grid[i]))
    for i, row in enumerate(rows):
        row["selected"] = i == winner
    return rows, rows[winner]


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
    table = output_dir / "validation_threshold_sweep.csv"
    temporary = table.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(table)
    save_checkpoint(path, checkpoint)
