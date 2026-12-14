import csv

import pytest
import torch
from omegaconf import open_dict

from eqcompute.application import make_loader
from eqcompute.evaluation.adaptiveWriter import write_adaptive_predictions
from eqcompute.models.iterative import build_egnn
from eqcompute.tasks.adaptiveRegression import AdaptiveRegressionTask
from eqcompute.tasks.targetTransform import TargetTransform


@pytest.mark.parametrize("rule,threshold", [
    ("stop_probability", 0.5), ("stop_probability", 0.1),
    ("first_nonnegative", 0.0), ("cdf", 0.5),
    ("max_net_gain", -0.1), ("max_net_gain", 2.0),
])
def test_hard_and_diagnostic_exports(adaptive_config, samples, tmp_path, rule, threshold):
    if rule == "first_nonnegative":
        del adaptive_config.model.execution.inference_rule
    else:
        adaptive_config.model.execution.inference_rule = rule
        with open_dict(adaptive_config.model.execution):
            adaptive_config.model.execution.threshold = threshold
    model = build_egnn(adaptive_config.model, "mu")
    task = AdaptiveRegressionTask(adaptive_config.task, 0, "D", TargetTransform(2.5, 2.))
    loader = make_loader(samples, adaptive_config.loader)
    provenance = dict(run_id="r", checkpoint_id="hash", split_id="split", split="test",
                      train_depth=4, weight_tying=True, supervision="adaptive", seed=0)
    hard, full = tmp_path / "hard.csv", tmp_path / "full.csv"
    assert write_adaptive_predictions(model, task, loader, "cpu", hard, provenance) == 4
    assert write_adaptive_predictions(
        model, task, loader, "cpu", full, provenance, mode="diagnostic"
    ) == 16
    with hard.open() as handle:
        hard_rows = list(csv.DictReader(handle))
    with full.open() as handle:
        full_rows = list(csv.DictReader(handle))
    assert "lambda_compute" not in hard_rows[0]
    assert "lambda_compute" not in full_rows[0]
    assert all(row["inference_rule"] == rule for row in full_rows)
    assert all(float(row["threshold"]) == threshold for row in full_rows)
    for row in hard_rows:
        trajectory = [r for r in full_rows if r["sample_id"] == row["sample_id"]]
        chosen = trajectory[int(row["halt_depth"]) - 1]
        assert float(row["y_pred"]) == pytest.approx(float(chosen["y_pred"]), abs=1e-5)
        assert row["executed_depth"] == row["halt_depth"]
        assert all(int(r["executed_depth"]) == 4 for r in trajectory)
        assert trajectory[-1]["stop_score"] == ""
        if rule == "max_net_gain":
            assert all(r["stop_probability"] == "" for r in trajectory)
            decisions = [float(r["stop_score"]) <= threshold for r in trajectory[:-1]]
            assert (decisions + [True]).index(True) + 1 == int(row["halt_depth"])
            continue
        masses = [float(r["stop_probability"]) for r in trajectory]
        assert sum(masses) == pytest.approx(1.)
        if rule == "stop_probability":
            decisions = [mass > threshold for mass in masses[:-1]]
        elif rule == "cdf":
            decisions = [sum(masses[:k]) >= threshold for k in range(1, len(masses))]
        else:
            decisions = [float(r["stop_score"]) >= 0 for r in trajectory[:-1]]
        assert (decisions + [True]).index(True) + 1 == int(row["halt_depth"])
    assert {float(r["y_true"]) for r in hard_rows} == {1, 2, 3, 4}
    with pytest.raises(FileExistsError):
        write_adaptive_predictions(model, task, loader, "cpu", hard, provenance)
    with pytest.raises(ValueError, match="Duplicate"):
        write_adaptive_predictions(
            model, task, make_loader([samples[0], samples[0]], adaptive_config.loader),
            "cpu", tmp_path / "duplicate.csv", provenance,
        )
    assert not (tmp_path / "duplicate.csv").exists()
    assert torch.is_grad_enabled()  # The export decorator restores caller grad mode.
