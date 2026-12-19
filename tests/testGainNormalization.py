import csv

import pytest
import torch
from omegaconf import OmegaConf

from eqcompute.application import train
from eqcompute.data.QM9 import DatasetBundle
from eqcompute.evaluation.haltingMetrics import evaluate_halting
from eqcompute.evaluation.predict import load_evaluation
from eqcompute.evaluation.thresholdSweep import replay_thresholds
from eqcompute.factories import DATASETS
from eqcompute.models.gainNormalization import DepthGainMAD
from eqcompute.models.iterative import build_egnn
from eqcompute.tasks.adaptiveRegression import AdaptiveRegressionTask, max_net_gain
from eqcompute.tasks.targetTransform import TargetTransform
from eqcompute.training.checkpoint import load_checkpoint


def test_depth_mad_signed_constant_and_tiny_gains():
    transform = DepthGainMAD(5)
    gains = torch.tensor([[-2., 4., -1., 1e-10], [0., 1., -1., -1e-10],
                          [5., -2., -1., 0.]], dtype=torch.double)
    transform.fit(gains)
    z = transform.encode(gains)
    torch.testing.assert_close(z.mean(0), gains.new_zeros(4))
    torch.testing.assert_close(z.abs().mean(0)[:2], gains.new_ones(2))
    assert transform.scale.tolist()[2:] == [1e-8, 1e-8]
    assert transform.mad[2] == 0 and 0 < transform.mad[3] < 1e-8
    for i in range(4):
        torch.testing.assert_close(transform.decode_step(z[:, i], i + 1), gains[:, i])
    with pytest.raises(FloatingPointError):
        transform.fit(gains * torch.nan)


def enable_normalization(config):
    config.task.phase = "halting"
    config.model.execution.inference_rule = "max_net_gain"
    OmegaConf.update(config.model.halting, "gain_normalization", "depth_mad", force_add=True)


@pytest.mark.parametrize("mode", ["delta", "gru"])
def test_normalized_loss_and_physical_stopping(adaptive_config, batch, mode):
    cfg = adaptive_config
    enable_normalization(cfg)
    cfg.model.halting.input = mode
    model = build_egnn(cfg.model, "mu")
    task = AdaptiveRegressionTask(cfg.task, 0, "D", TargetTransform(2.5, 2.))
    task.configure_model(model)
    transform = model.execution.gain_transform
    transform.fit(torch.tensor([[1., -4., -1.], [3., 0., 5.]]))
    result = task.run(model, batch, "train")
    full = task.predict(model, batch, execution_mode="full")
    gains = max_net_gain(task.depth_errors(full, task.targets(batch)))
    mean, scale = gains.new_tensor([2., -2., 2.]), gains.new_tensor([1., 2., 3.])
    raw = full.adaptive.normalized_gains
    physical = raw * scale + mean
    torch.testing.assert_close(full.adaptive.stop_scores, physical)
    torch.testing.assert_close(result.loss, (raw - (gains - mean) / scale).abs().mean())
    assert result.statistics["gain_mae"] == pytest.approx((physical - gains).abs().mean().item())
    assert result.statistics["normalized_gain_mae"] == result.loss.item()
    result.loss.backward()
    for name, param in model.named_parameters():
        if name.startswith("execution.controller."):
            assert torch.isfinite(param.grad).all()
        else:
            assert param.grad is None
    model.eval()
    with torch.inference_mode():
        grid = torch.tensor([-20., 0., 20.])
        indices = replay_thresholds(physical, grid, "max_net_gain")
        for threshold, index in zip(grid.tolist(), indices, strict=True):
            model.execution.threshold = threshold
            hard = task.predict(model, batch, execution_mode="hard")
            diagnostic = task.predict(model, batch, execution_mode="diagnostic")
            torch.testing.assert_close(hard.adaptive.halt_depth, index + 1)
            torch.testing.assert_close(diagnostic.adaptive.halt_depth, index + 1)
            torch.testing.assert_close(diagnostic.prediction, hard.prediction)


@pytest.mark.parametrize("depth", [1, 4])
def test_normalized_training_resume_and_selection(
    adaptive_config, samples, tmp_path, monkeypatch, depth,
):
    cfg = adaptive_config
    cfg.output_root = str(tmp_path)
    cfg.model.execution.depth = depth
    cfg.loader.batch_size = 2
    cfg.trainer.scheduler.t_max = 3
    cfg.trainer.epochs = 1
    bundle = DatasetBundle(samples[:3], samples[3:], samples[3:],
                           {"split_id": "fixture", "dataset": "qm9"}, 0, "D")
    monkeypatch.setitem(DATASETS, "qm9", lambda *args: bundle)
    source = train(cfg)
    cfg.init_from = str(source / "checkpoints/best.pt")
    enable_normalization(cfg)
    cfg.trainer.epochs = 3
    output = train(cfg)
    best_path = output / "checkpoints/best.pt"
    best = load_checkpoint(best_path)
    with (output / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    key = "validation_normalized_gain_mae"
    selected = min(rows, key=lambda r: float(r[key]))
    assert best["best_metric"] == best["task"]["halting_loss"] == "normalized_gain_mae"
    assert best["best_value"] == float(selected[key])
    assert best["epoch"] + 1 == int(selected["epoch"])
    for stage in ("train", "validation"):
        for row in rows:
            assert row[f"{stage}_loss"] == row[f"{stage}_normalized_gain_mae"]
            if depth == 1:
                assert float(row[f"{stage}_loss"]) == float(row[f"{stage}_gain_mae"]) == 0.
    _, report = evaluate_halting(best_path, "cpu")
    assert report["gain_mae"] == pytest.approx(float(selected["validation_gain_mae"]))
    _, _, model, task, loader, _, _ = load_evaluation(best_path, "train", "cpu")
    model.eval()
    transform = model.execution.gain_transform
    assert transform.sample_count == 3
    with torch.inference_mode():
        gains = torch.cat([
            max_net_gain(task.depth_errors(task.predict(model, b, execution_mode="full"),
                                           task.targets(b))) for b in loader
        ]).double()
    torch.testing.assert_close(transform.mean, gains.mean(0))
    torch.testing.assert_close(transform.mad, (gains - gains.mean(0)).abs().mean(0))
    with (output / "gain_normalization.csv").open() as handle:
        stats = list(csv.DictReader(handle))
    assert len(stats) == depth - 1
    assert all(int(row["sample_count"]) == 3 for row in stats)
    for name, value in load_checkpoint(cfg.init_from)["model"].items():
        if not name.startswith("execution.controller."):
            assert torch.equal(best["model"][name], value)

    cfg.trainer.epochs = 1
    first = train(cfg)
    cfg.resume = str(first / "checkpoints/last.pt")
    cfg.init_from = None
    cfg.trainer.epochs = 3
    monkeypatch.setattr(DepthGainMAD, "fit", lambda *args: pytest.fail("refit during resume"))
    resumed = train(cfg)
    assert (output / "gain_normalization.csv").read_bytes() == (
        resumed / "gain_normalization.csv"
    ).read_bytes()
    original = load_checkpoint(output / "checkpoints/last.pt")
    restored = load_checkpoint(resumed / "checkpoints/last.pt")
    for key, value in original["model"].items():
        assert torch.equal(restored["model"][key], value)
    cfg.model.halting.gain_normalization = "none"
    with pytest.raises(ValueError, match="Resume requires"):
        train(cfg)
