import argparse
import json

from eqcompute.evaluation.haltingMetrics import evaluate_halting


def main():
    parser = argparse.ArgumentParser(description="Test a validation-calibrated halting checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    destination, metrics = evaluate_halting(args.checkpoint, args.device, args.batch_size)
    print(json.dumps(metrics, indent=2))
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
