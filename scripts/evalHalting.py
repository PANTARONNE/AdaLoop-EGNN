import argparse
import json

from eqcompute.evaluation.haltingMetrics import evaluate_halting


def main():
    parser = argparse.ArgumentParser(description="Test a validation-calibrated halting checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--threshold", type=float, help="Override the calibrated gain threshold")
    group.add_argument("--thresholds", type=float, nargs="+", help="Replay gain thresholds")
    group.add_argument("--sweep", action="store_true", help="Replay the calibration grid")
    args = parser.parse_args()
    destination, metrics = evaluate_halting(**vars(args))
    print(json.dumps(metrics, indent=2))
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
