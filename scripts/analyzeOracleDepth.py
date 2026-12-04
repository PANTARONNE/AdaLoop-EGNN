"""Analyze oracle stopping-depth labels and their ambiguity."""

import argparse
from pathlib import Path

from eqcompute.analysis.haltingDiagnostics import (
    collect_trajectories,
    oracle_rows,
    output_directory,
    summary_for_oracles,
    validate_property,
    write_csv,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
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
    parser.add_argument(
        "--tolerances", nargs="+", type=float, default=[0.0, 0.001, 0.005, 0.01, 0.02]
    )
    args = parser.parse_args()
    if any(value < 0 for value in args.tolerances):
        raise ValueError("Tolerances must be nonnegative")
    trajectories = collect_trajectories(args.checkpoint, args.split, args.device, args.batch_size)
    validate_property(next(iter(trajectories.values())), args.property)
    destination = output_directory(args.checkpoint, args.output)
    destination.mkdir(parents=True, exist_ok=True)
    for split, trajectory in trajectories.items():
        rows = oracle_rows(trajectory, args.tolerances)
        write_csv(destination / f"oracle_depth_{split}_by_sample.csv", rows)
        write_json(
            destination / f"oracle_depth_{split}_summary.json",
            summary_for_oracles(trajectory, args.tolerances),
        )
    print(f"Saved oracle-depth analysis to {destination}")


if __name__ == "__main__":
    main()
