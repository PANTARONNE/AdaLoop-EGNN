"""Analyze halting training curves, baselines, and selected-stop quality."""

import argparse
import csv
from pathlib import Path

import torch

from eqcompute.analysis.haltingDiagnostics import (
    collect_trajectories,
    finite_float,
    output_directory,
    validate_property,
    write_csv,
    write_json,
)


def read_metrics(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty metrics file: {path}")
    return rows


def history_summary(rows):
    if "validation_gain_mae" in rows[0]:
        best = min(rows, key=lambda row: float(row["validation_gain_mae"]))
        result = {
            "epochs": len(rows),
            "best_validation_gain_mae_epoch": int(best["epoch"]),
            "best_validation_gain_mae": finite_float(best["validation_gain_mae"]),
            "last_validation_gain_mae": finite_float(rows[-1]["validation_gain_mae"]),
            "last_train_gain_mae": finite_float(rows[-1]["train_gain_mae"]),
        }
        key = "validation_normalized_gain_mae"
        if key in rows[0]:
            selected = min(rows, key=lambda row: float(row[key]))
            result.update(
                best_validation_normalized_gain_mae_epoch=int(selected["epoch"]),
                best_validation_normalized_gain_mae=finite_float(selected[key]),
                validation_gain_mae_at_best_normalized=finite_float(selected["validation_gain_mae"]),
                last_validation_normalized_gain_mae=finite_float(rows[-1][key]),
                last_train_normalized_gain_mae=finite_float(rows[-1]["train_normalized_gain_mae"]),
            )
        return result
    accuracy_key = "validation_argmax_accuracy"
    best = max(rows, key=lambda row: float(row[accuracy_key]))
    last = rows[-1]
    return {
        "epochs": len(rows),
        "best_validation_accuracy_epoch": int(best["epoch"]),
        "best_validation_accuracy": finite_float(best[accuracy_key]),
        "best_validation_accuracy_train_accuracy": finite_float(best["train_argmax_accuracy"]),
        "last_validation_accuracy": finite_float(last[accuracy_key]),
        "last_train_accuracy": finite_float(last["train_argmax_accuracy"]),
        "best_validation_argmax_mae": finite_float(best["validation_argmax_mae"]),
        "best_validation_oracle_mae": finite_float(best["validation_oracle_mae"]),
        "last_validation_argmax_mae": finite_float(last["validation_argmax_mae"]),
    }


def oracle_margin(errors):
    if errors.shape[1] == 1:
        return torch.zeros_like(errors[:, 0])
    best = errors.topk(2, dim=1, largest=False).values
    return best[:, 1] - best[:, 0]


def quality_rows(trajectory, majority_depth):
    errors = trajectory["errors"]
    oracle = trajectory["oracle_depth"]
    gain = "gain_mae" in trajectory
    argmax = trajectory["halt_depth" if gain else "argmax_depth"]
    selected = errors.gather(1, argmax[:, None] - 1).squeeze(1)
    oracle_error = errors.min(dim=1).values
    margin = oracle_margin(errors)
    result = {
        "sample_count": len(oracle),
        "exact_accuracy": float((argmax == oracle).double().mean()),
        "top2_accuracy": float(
            (
                argmax.unsqueeze(1)
                == errors.topk(min(2, errors.shape[1]), dim=1, largest=False).indices + 1
            )
            .any(dim=1)
            .double()
            .mean()
        ),
        "top3_accuracy": float(
            (
                argmax.unsqueeze(1)
                == errors.topk(min(3, errors.shape[1]), dim=1, largest=False).indices + 1
            )
            .any(dim=1)
            .double()
            .mean()
        ),
        "within_one_depth_accuracy": float(((argmax - oracle).abs() <= 1).double().mean()),
        "hard_mae" if gain else "argmax_mae": float(selected.mean()),
        "oracle_mae": float(oracle_error.mean()),
        "mae_regret": float((selected - oracle_error).mean()),
        "hard_mean_depth" if gain else "mean_argmax_depth": float(argmax.double().mean()),
        "halt_at_max_fraction": float((argmax == errors.shape[1]).double().mean()),
        "majority_depth": majority_depth,
        "majority_accuracy": float((oracle == majority_depth).double().mean()),
        "majority_mae": float(errors[:, majority_depth - 1].mean()),
        "mean_oracle_margin": float(margin.mean()),
    }
    threshold = trajectory["threshold"]
    if gain:
        result.update(gain_mae=trajectory["gain_mae"], calibrated_threshold=threshold)
    elif threshold is not None:
        probabilities = trajectory["stop_probabilities"].double()
        hard_depth = probabilities > float(threshold)
        hard_depth[:, -1] = True
        hard_depth = hard_depth.long().argmax(dim=1) + 1
        hard_error = errors.gather(1, hard_depth[:, None] - 1).squeeze(1)
        result.update(
            {
                "calibrated_threshold": float(threshold),
                "hard_exact_accuracy": float((hard_depth == oracle).double().mean()),
                "hard_top2_accuracy": float(
                    (
                        hard_depth.unsqueeze(1)
                        == errors.topk(min(2, errors.shape[1]), dim=1, largest=False).indices + 1
                    )
                    .any(dim=1)
                    .double()
                    .mean()
                ),
                "hard_within_one_depth_accuracy": float(
                    ((hard_depth - oracle).abs() <= 1).double().mean()
                ),
                "hard_mae": float(hard_error.mean()),
                "hard_mae_regret": float((hard_error - oracle_error).mean()),
                "hard_mean_depth": float(hard_depth.double().mean()),
                "hard_at_max_fraction": float((hard_depth == errors.shape[1]).double().mean()),
            }
        )
    return result


def fixed_depth_rows(trajectories, train_majority_depth):
    rows = []
    maximum = next(iter(trajectories.values()))["max_depth"]
    train_errors = (
        trajectories["train"]["errors"]
        if "train" in trajectories
        else next(iter(trajectories.values()))["errors"]
    )
    train_best_mae_depth = int(train_errors.mean(dim=0).argmin()) + 1
    for depth in range(1, maximum + 1):
        row = {"depth": depth}
        for split, trajectory in trajectories.items():
            errors = trajectory["errors"]
            oracle = trajectory["oracle_depth"]
            row[f"{split}_accuracy"] = float((oracle == depth).double().mean())
            row[f"{split}_mae"] = float(errors[:, depth - 1].mean())
            row[f"{split}_regret"] = float((errors[:, depth - 1] - errors.min(dim=1).values).mean())
        row["is_train_majority_depth"] = depth == train_majority_depth
        row["is_train_best_mae_depth"] = depth == train_best_mae_depth
        rows.append(row)
    return rows


def margin_bin_rows(trajectories):
    train = trajectories["train"] if "train" in trajectories else next(iter(trajectories.values()))
    train_sorted = oracle_margin(train["errors"])
    boundaries = torch.quantile(train_sorted, torch.tensor([0.25, 0.5, 0.75]))
    rows = []
    for split, trajectory in trajectories.items():
        errors = trajectory["errors"]
        oracle = trajectory["oracle_depth"]
        chosen = trajectory["halt_depth" if "gain_mae" in trajectory else "argmax_depth"]
        margin = oracle_margin(errors)
        bins = torch.bucketize(margin, boundaries)
        for index, label in enumerate(("Q1", "Q2", "Q3", "Q4")):
            selected = bins == index
            if not selected.any():
                continue
            rows.append(
                {
                    "split": split,
                    "margin_bin": label,
                    "margin_lower": float(margin[selected].min()),
                    "margin_upper": float(margin[selected].max()),
                    "sample_count": int(selected.sum()),
                    "oracle_margin_mean": float(margin[selected].mean()),
                    "exact_accuracy": float((chosen[selected] == oracle[selected]).double().mean()),
                    "within_one_depth_accuracy": float(
                        ((chosen[selected] - oracle[selected]).abs() <= 1).double().mean()
                    ),
                    "mae_regret": float(
                        (
                            errors[selected].gather(1, chosen[selected, None] - 1).squeeze(1)
                            - errors[selected].min(dim=1).values
                        ).mean()
                    ),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--split",
        nargs="+",
        choices=["train", "validation", "test"],
        default=["train", "validation"],
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--property")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    checkpoint = (args.checkpoint or run_dir / "checkpoints/best.pt").resolve()
    trajectories = collect_trajectories(checkpoint, args.split, args.device, args.batch_size)
    validate_property(next(iter(trajectories.values())), args.property)
    destination = output_directory(checkpoint, args.output)
    destination.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.csv"
    history = read_metrics(metrics_path)
    write_csv(destination / "halting_training_history.csv", history)
    train_oracle = (
        trajectories["train"]["oracle_depth"]
        if "train" in trajectories
        else next(iter(trajectories.values()))["oracle_depth"]
    )
    counts = torch.bincount(
        train_oracle, minlength=next(iter(trajectories.values()))["max_depth"] + 1
    )[1:]
    majority_depth = int(counts.argmax()) + 1
    quality = {
        split: quality_rows(trajectory, majority_depth)
        for split, trajectory in trajectories.items()
    }
    write_csv(
        destination / "fixed_depth_baseline.csv", fixed_depth_rows(trajectories, majority_depth)
    )
    write_csv(destination / "oracle_margin_bins.csv", margin_bin_rows(trajectories))
    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint),
        "checkpoint_id": next(iter(trajectories.values()))["provenance"]["checkpoint_id"],
        "split_id": next(iter(trajectories.values()))["provenance"]["split_id"],
        "property": next(iter(trajectories.values()))["property"],
        "history": history_summary(history),
        "selected_checkpoint_quality": quality,
        "train_majority_oracle_depth": majority_depth,
    }
    write_json(destination / "halting_training_summary.json", summary)
    print(f"Saved halting-training analysis to {destination}")


if __name__ == "__main__":
    main()
