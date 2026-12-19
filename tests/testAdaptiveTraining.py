import csv
import logging
import math

import pytest
import torch
from omegaconf import OmegaConf

from eqcompute.application import make_loader, train
from eqcompute.data.QM9 import DatasetBundle
from eqcompute.evaluation.haltingMetrics import evaluate_halting
from eqcompute.evaluation.predict import load_evaluation
from eqcompute.evaluation.thresholdSweep import replay_thresholds, threshold_grid
from eqcompute.factories import DATASETS
from eqcompute.metrics.regression import RegressionMetrics
from eqcompute.models.iterative import build_egnn
from eqcompute.models.trace import AdaptiveInfo, ModelOutput
from eqcompute.tasks.adaptiveRegression import AdaptiveRegressionTask, max_net_gain
from eqcompute.tasks.targetTransform import TargetTransform
from eqcompute.training.checkpoint import load_checkpoint, seed_everything
from eqcompute.training.initialization import initialize_halting
from eqcompute.training.optim import build_optimizer
from eqcompute.training.trainer import Trainer


def assemble(config, samples, directory):
    seed_everything(config.seed)
    model = build_egnn(config.model, config.task.target)
    task = AdaptiveRegressionTask(config.task, 0, "D", TargetTransform(2.5, 2.0))
    task.configure_model(model)
    optimizer = build_optimizer(
        config.optimizer, (p for p in model.parameters() if p.requires_grad),
    )
    generator = torch.Generator().manual_seed(config.seed)
    directory.mkdir()
    trainer = Trainer(
        model, task, optimizer, RegressionMetrics, "cpu", directory,
        OmegaConf.to_container(config, resolve=True),
        {"run_id": "fixture", "split_id": "fixture", "dataset": "qm9", "property": "mu",
         "unit": "D", "target_convention": "raw"}, generator,
    )
    return (trainer, make_loader(samples, config.loader, True, generator),
            make_loader(samples, config.loader))


@pytest.mark.parametrize("phase", ["predictor", "halting"])
@pytest.mark.parametrize("pause_after", [1, 2])
@pytest.mark.parametrize("pooling", ["sum", "sum_max_var"])
@pytest.mark.parametrize("input_mode", ["delta", "gru"])
def test_resume_each_phase(
    adaptive_config, samples, tmp_path, phase, pause_after, pooling, input_mode,
):
    adaptive_config.task.phase = phase
    adaptive_config.model.halting.input = input_mode
    adaptive_config.model.halting.pooling = pooling
    adaptive_config.loader.batch_size = 3
    full, training, validation = assemble(adaptive_config, samples, tmp_path / "full")
    full.fit(training, validation, 3)
    part, training, validation = assemble(adaptive_config, samples, tmp_path / "part")
    part.fit(training, validation, pause_after)
    assert (tmp_path / "part/checkpoints/best.pt").exists()
    last = tmp_path / "part/checkpoints/last.pt"
    archived = load_checkpoint(last)
    archived["config"]["model"]["execution"]["threshold"] = 0.3
    if input_mode == "delta":
        archived["config"]["model"]["halting"].pop("input")
    if pooling == "sum":
        archived["config"]["model"]["halting"].pop("pooling")
    torch.save(archived, last)
    resumed, training, validation = assemble(adaptive_config, samples, tmp_path / "resumed")
    resumed.restore(last)
    resumed.fit(training, validation, 3)
    for key, value in full.model.state_dict().items():
        torch.testing.assert_close(value, resumed.model.state_dict()[key], rtol=0, atol=0)
    assert full.best_value == resumed.best_value
    saved = load_checkpoint(tmp_path / "resumed/checkpoints/last.pt")
    assert saved["task"] == resumed.task.state_dict()
    assert saved["task"]["phase"] == phase
    with (tmp_path / "full/metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if phase == "halting":
        accuracy = [float(row["validation_argmax_accuracy"]) for row in rows]
        assert full.best_value == max(accuracy)
        metrics = (
            "loss", "argmax_accuracy", "argmax_within_one_accuracy", "argmax_mae", "oracle_mae",
        )
        assert set(rows[0]) == {
            "epoch", "learning_rate", "train_executed_depth",
            *(f"{stage}_{metric}" for stage in ("train", "validation") for metric in metrics),
        }
        assert "threshold" not in saved["config"]["model"]["execution"]
        for row in rows:
            for stage in ("train", "validation"):
                assert 0 <= float(row[f"{stage}_argmax_accuracy"]) <= 1
                assert float(row[f"{stage}_argmax_mae"]) >= float(row[f"{stage}_oracle_mae"])
        full_best = load_checkpoint(full.output_dir / "checkpoints/best.pt")
        resumed_best = load_checkpoint(resumed.output_dir / "checkpoints/best.pt")
        assert full_best["calibration"] == resumed_best["calibration"]
        assert full_best["epoch"] == resumed_best["epoch"]
        table = "validation_threshold_sweep.csv"
        assert (full.output_dir / table).read_bytes() == (resumed.output_dir / table).read_bytes()
        with (full.output_dir / table).open() as handle:
            scan = list(csv.DictReader(handle))
        assert len(scan) == 12
        thresholds = [float(r["threshold"]) for r in scan]
        assert thresholds == list(adaptive_config.trainer.halting_threshold_grid)
        selected, = [r for r in scan if r["selected"] == "True"]
        assert float(selected["threshold"]) == full_best["calibration"]["threshold"]
        assert load_checkpoint(full.output_dir / "checkpoints/best.pt")["epoch"] == accuracy.index(
            max(accuracy)
        )
    else:
        assert full.best_value == min(float(row["validation_mae"]) for row in rows)
    if phase == "predictor":
        assert "validation_mean_depth_mae" in rows[0]
        assert "validation_final_depth_mae" in rows[0]


@pytest.mark.parametrize("phase", ["predictor", "halting"])
@pytest.mark.parametrize("pooling", ["sum", "sum_max_var"])
@pytest.mark.parametrize("input_mode", ["delta", "gru"])
def test_only_selected_parameters_update(adaptive_config, batch, phase, pooling, input_mode):
    adaptive_config.task.phase = phase
    adaptive_config.model.halting.input = input_mode
    adaptive_config.model.halting.pooling = pooling
    model = build_egnn(adaptive_config.model, "mu")
    task = AdaptiveRegressionTask(adaptive_config.task, 0, "D", TargetTransform())
    task.configure_model(model)
    optimizer = build_optimizer(adaptive_config.optimizer,
                                (p for p in model.parameters() if p.requires_grad))
    before = {key: value.clone() for key, value in model.state_dict().items()}
    observed = set()
    for _ in range(40):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        result = task.run(model, batch, "train")
        observed.add(result.statistics["executed_depth"])
        result.loss.backward()
        for parameter in model.parameters():
            if not parameter.requires_grad:
                assert parameter.grad is None
        optimizer.step()
    changed = []
    for key, value in model.state_dict().items():
        controller = key.startswith("execution.controller.")
        frozen = controller if phase == "predictor" else not controller
        if frozen:
            torch.testing.assert_close(before[key], value, rtol=0, atol=0)
        else:
            changed.append(not torch.equal(before[key], value))
    assert any(changed)
    assert observed == ({1, 2, 3, 4} if phase == "predictor" else {4})
    if phase == "halting":
        assert not model.operators.training
        assert model.execution.controller.training
        if input_mode == "gru":
            for prefix in ("execution.controller.gru.", "execution.controller.score_head."):
                assert any(not torch.equal(before[key], value)
                           for key, value in model.state_dict().items() if key.startswith(prefix))


def test_predictor_batch_shares_one_depth_and_validation_skips_controller(
    adaptive_config, batch, monkeypatch,
):
    model = build_egnn(adaptive_config.model, "mu")
    task = AdaptiveRegressionTask(adaptive_config.task, 0, "D", TargetTransform())
    task.configure_model(model)

    def forbidden(*args):
        pytest.fail("Predictor training/validation must not call the controller")

    monkeypatch.setattr(model.execution.controller, "forward", forbidden)
    for _ in range(10):
        output = task.predict(model, batch, execution_mode="random_depth")
        assert output.adaptive.executed_depth.unique().numel() == 1
        assert output.adaptive.halt_depth.equal(output.adaptive.executed_depth)
    model.eval()
    with torch.no_grad():
        result = task.run(model, batch, "validation")
    assert result.statistics["executed_depth"] == 4


def test_oracle_metrics_denormalization_ties_and_uneven_batches(
    adaptive_config, samples, tmp_path, monkeypatch,
):
    adaptive_config.loader.batch_size = 3
    trainer, _, validation = assemble(adaptive_config, samples, tmp_path / "oracle")
    errors = torch.tensor([[1., -1., 3., 4.], [5., 0., -2., 3.],
                           [4., 3., -1., 2.], [2., 4., 6., 8.]])

    def predictions(model, batch, trace=None, *, execution_mode=None):
        assert execution_mode == "predictor_full"
        assert trace.predictions
        target = trainer.task.targets(batch)
        ids = target[:, 0].long() - 1
        values = trainer.task.transform.encode(target + errors[ids])
        return ModelOutput(values[:, -1:], {k + 1: values[:, k:k + 1] for k in range(4)})

    monkeypatch.setattr(trainer.task, "predict", predictions)
    metrics = trainer._epoch(validation, False)
    assert metrics["mae"] == pytest.approx(1.)
    assert metrics["rmse"] == pytest.approx(math.sqrt(1.5))
    assert metrics["oracle_depth"] == pytest.approx(1.75)
    assert metrics["mean_depth_mae"] == pytest.approx(errors.abs().mean().item())
    assert metrics["final_depth_mae"] == pytest.approx(errors[:, -1].abs().mean().item())
    assert metrics["loss"] == pytest.approx(errors.abs().mean().item() / 2.)


def test_signed_gain_targets_and_replay():
    errors = torch.tensor([[5., 3., 1., 2., 1.5], [1., 1., 2., 3., 4.]])
    gains = max_net_gain(errors)
    assert gains.tolist() == [[4., 2., -.5, .5], [0., -1., -1., -1.]]
    assert max_net_gain(errors[:, :1]).shape == (2, 0)
    grid = threshold_grid([4, -2, -.5, 0, -.5], "max_net_gain")
    assert grid == [-2, -.5, 0, 4]
    stops = replay_thresholds(gains, torch.tensor(grid), "max_net_gain")
    assert stops.tolist() == [[4, 4], [2, 1], [2, 0], [0, 0]]
    assert replay_thresholds(gains[:, :0], torch.tensor(grid), "max_net_gain").sum() == 0
    for invalid in ([], [True], [math.inf], [math.nan]):
        with pytest.raises(ValueError):
            threshold_grid(invalid, "max_net_gain")


@pytest.mark.parametrize("pooling", ["sum", "sum_max_var"])
@pytest.mark.parametrize("input_mode", ["delta", "gru"])
def test_gain_regression(adaptive_config, batch, input_mode, pooling):
    adaptive_config.task.phase = "halting"
    adaptive_config.model.execution.inference_rule = "max_net_gain"
    adaptive_config.model.halting.input = input_mode
    adaptive_config.model.halting.pooling = pooling
    model = build_egnn(adaptive_config.model, "mu")
    task = AdaptiveRegressionTask(adaptive_config.task, 0, "D", TargetTransform(2.5, 2.))
    task.configure_model(model)
    result = task.run(model, batch, "train")
    full = task.predict(model, batch, execution_mode="full")
    assert full.adaptive.stop_probabilities is None
    values = torch.cat(list(full.predictions_by_depth.values()), 1)
    errors = (values * 2 + 2.5 - task.targets(batch)).abs()
    target = torch.stack([errors[:, i] - errors[:, i+1:].amin(1) for i in range(3)], 1)
    expected = (target - full.adaptive.stop_scores).abs().mean()
    torch.testing.assert_close(result.loss, expected)
    assert result.statistics["gain_mae"] == pytest.approx(expected.item())
    result.loss.backward()
    for name, parameter in model.named_parameters():
        if name.startswith("execution.controller."):
            assert torch.isfinite(parameter.grad).all()
        else:
            assert parameter.grad is None
    model.eval()
    with torch.inference_mode():
        grid = torch.tensor([-10., 0., 10.])
        replay = replay_thresholds(full.adaptive.stop_scores, grid, "max_net_gain")
        for threshold, indices in zip(grid.tolist(), replay, strict=True):
            model.execution.threshold = threshold
            hard = task.predict(model, batch, execution_mode="hard")
            torch.testing.assert_close(hard.adaptive.halt_depth, indices + 1)
            torch.testing.assert_close(hard.prediction, values.gather(1, indices[:, None]))


def test_halting_nll_and_argmax_metric(adaptive_config, batch):
    adaptive_config.task.phase = "halting"
    model = build_egnn(adaptive_config.model, "mu")
    task = AdaptiveRegressionTask(adaptive_config.task, 0, "D", TargetTransform(2.5, 2.))
    task.configure_model(model)
    result = task.run(model, batch, "train")
    output = task.predict(model, batch, execution_mode="full")
    values = torch.stack(list(output.predictions_by_depth.values()), 1)
    errors = (task.transform.decode(values) - task.targets(batch)[:, None, :]).abs().squeeze(-1)
    oracle = errors.argmin(1, keepdim=True)
    expected = -output.adaptive.stop_probabilities.gather(1, oracle).log().mean()
    argmax = output.adaptive.stop_probabilities.argmax(1, keepdim=True)
    accuracy = (argmax == oracle).double().mean().item()
    assert result.statistics["argmax_accuracy"] == accuracy
    assert result.statistics["argmax_within_one_accuracy"] == (
        (argmax - oracle).abs() <= 1
    ).double().mean().item()
    assert result.statistics["argmax_mae"] == pytest.approx(errors.gather(1, argmax).mean().item())
    torch.testing.assert_close(result.loss, expected)
    selected = values.gather(1, argmax[:, :, None]).squeeze(1)
    torch.testing.assert_close(result.prediction, task.transform.decode(selected))
    parameters = tuple(model.execution.controller.parameters())
    actual = torch.autograd.grad(result.loss, parameters)
    reference = torch.autograd.grad(expected, parameters)
    for left, right in zip(actual, reference, strict=True):
        torch.testing.assert_close(left, right)
    model.eval()
    with torch.no_grad():
        validation = task.run(model, batch, "validation")
    torch.testing.assert_close(validation.prediction, task.transform.decode(selected))


def test_argmax_selects_weights_before_threshold_sweep(
    adaptive_config, samples, tmp_path, monkeypatch, caplog,
):
    adaptive_config.task.phase = "halting"
    adaptive_config.model.execution.depth = 3
    adaptive_config.trainer.scheduler = None
    adaptive_config.trainer.halting_threshold_grid = [0.5, 0.4, 0.3, 0.4]
    adaptive_config.loader.batch_size = 3
    trainer, training, validation = assemble(adaptive_config, samples, tmp_path / "run")
    observed = []
    original_epoch = trainer._epoch
    trainer.optimizer.param_groups[0]["lr"] = 0.
    caplog.set_level(logging.INFO, logger="eqcompute.training.trainer")

    def epoch(loader, training):
        if training:
            with torch.no_grad():
                trainer.model.execution.controller.score_head[-1].bias.fill_(
                    1 if not observed else 2
                )
        return original_epoch(loader, training)

    def predict(model, batch, *, execution_mode):
        assert execution_mode == "argmax"
        bias = model.execution.controller.score_head[-1].bias
        version = int(bias.item())
        observed.append((model.training, version))
        target = trainer.task.targets(batch)
        # Layer 2 is the oracle. The fixed threshold prefers epoch 2.
        values = trainer.task.transform.encode(target + target.new_tensor([2., 0., 1.]))
        mass = [.31, .53, .16] if version == 1 else [.20, .31, .49]
        probabilities = target.new_tensor(mass).expand(len(target), -1)
        logits = torch.stack((probabilities[:, 0], probabilities[:, 1] / (1 - probabilities[:, 0])),
                             dim=1).logit() + bias * 0
        depths = probabilities.argmax(dim=1)
        info = AdaptiveInfo("argmax", depths + 1, torch.full_like(depths, 3),
                            torch.ones_like(values, dtype=torch.bool), logits, probabilities)
        return ModelOutput(values.gather(1, depths[:, None]),
                           {k + 1: values[:, k:k + 1] for k in range(3)}, adaptive=info)

    monkeypatch.setattr(trainer, "_epoch", epoch)
    monkeypatch.setattr(trainer.task, "predict", predict)
    trainer.fit(training, validation, 2)
    assert observed == (
        [(True, 1)] * 2 + [(False, 1)] * 2
        + [(True, 2)] * 2 + [(False, 2)] * 2 + [(False, 1)] * 2
    )
    best = load_checkpoint(trainer.output_dir / "checkpoints/best.pt")
    assert best["epoch"] == 0 and best["best_value"] == 1.
    assert best["calibration"]["threshold"] == 0.4 and best["calibration"]["hits"] == len(samples)
    with (trainer.output_dir / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for stage in ("train", "validation"):
        assert [float(r[f"{stage}_argmax_accuracy"]) for r in rows] == [1., 0.]
        assert [float(r[f"{stage}_argmax_within_one_accuracy"]) for r in rows] == [1., 1.]
        assert [float(r[f"{stage}_argmax_mae"]) for r in rows] == [0., 1.]
    messages = [record.getMessage() for record in caplog.records if "epoch=" in record.message]
    assert len(messages) == 2
    assert "validation_argmax_accuracy=1.000000 validation_argmax_mae=0.000000" in messages[0]
    assert "validation_argmax_accuracy=0.000000 validation_argmax_mae=1.000000" in messages[1]
    assert all("validation_mae=" not in message for message in messages)
    with (trainer.output_dir / "validation_threshold_sweep.csv").open() as handle:
        scan = list(csv.DictReader(handle))
    assert [float(r["threshold"]) for r in scan] == [0.3, 0.4, 0.5]
    assert [int(r["hits"]) for r in scan] == [0, len(samples), len(samples)]


def test_threshold_replay_boundaries():
    thresholds = torch.tensor([0., 0.25, 0.50, 1.], dtype=torch.double)
    probabilities = torch.tensor([[0.25, 0.5, 0.25], [0.5, 0.5, 0.]])
    assert replay_thresholds(probabilities, thresholds).tolist() == [[0, 0], [1, 0], [2, 2], [2, 2]]
    assert probabilities.argmax(1).tolist() == [1, 0]
    assert replay_thresholds(torch.ones(2, 1), thresholds).tolist() == [[0, 0]] * 4


@pytest.mark.parametrize("values", [None, [], [float("nan")], [float("inf")], [-.1], [1.1],
                                    [True], ["0.5"]])
def test_invalid_threshold_grid(values):
    with pytest.raises(ValueError, match="halting_threshold_grid"):
        threshold_grid(values)


@pytest.mark.parametrize("rule", ["stop_probability", "max_net_gain"])
def test_single_depth_halting_skips_updates(adaptive_config, samples, tmp_path, rule):
    adaptive_config.task.phase = "halting"
    adaptive_config.model.execution.inference_rule = rule
    adaptive_config.model.execution.depth = 1
    trainer, training, validation = assemble(adaptive_config, samples, tmp_path / "single")
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    trainer.fit(training, validation, 1)
    assert not trainer.optimizer.state
    for k, v in trainer.model.state_dict().items():
        assert torch.equal(v, before[k])
    with (trainer.output_dir / "metrics.csv").open() as f:
        row = next(csv.DictReader(f))
    assert float(row["train_executed_depth"]) == 1.
    for stage in ("train", "validation"):
        assert float(row[f"{stage}_loss"]) == 0.
        if rule == "max_net_gain":
            assert float(row[f"{stage}_gain_mae"]) == 0.
        else:
            assert float(row[f"{stage}_argmax_accuracy"]) == 1.
            assert row[f"{stage}_argmax_mae"] == row[f"{stage}_oracle_mae"]


def test_gain_selection_resume_and_test_sweep(adaptive_config, samples, tmp_path, monkeypatch):
    cfg = adaptive_config
    cfg.task.phase = "halting"
    cfg.model.execution.inference_rule = "max_net_gain"
    cfg.trainer.halting_threshold_grid = [10., -10., 0., 0.]
    cfg.loader.batch_size = 3
    trainer, training, validation = assemble(cfg, samples, tmp_path / "gain")
    trainer.fit(training, validation, 3)
    path = trainer.output_dir / "checkpoints/best.pt"
    best = load_checkpoint(path)
    with (trainer.output_dir / "metrics.csv").open() as handle:
        values = [float(r["validation_gain_mae"]) for r in csv.DictReader(handle)]
    assert best["best_metric"] == best["task"]["halting_loss"] == "gain_mae"
    assert best["best_value"] == min(values)
    assert best["epoch"] == values.index(min(values))
    calibration = best["calibration"]
    assert calibration["epoch"] == best["epoch"] + 1
    assert calibration["gain_mae"] == pytest.approx(best["best_value"])
    with (trainer.output_dir / "validation_threshold_sweep.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    winner = min(rows, key=lambda r: (-int(r["hits"]), float(r["mean_halt_depth"]),
                                      float(r["threshold"])))
    assert winner["selected"] == "True"
    assert float(winner["threshold"]) == calibration["threshold"]

    bundle = DatasetBundle(samples, samples, samples, {"split_id": "fixture"}, 0, "D")
    monkeypatch.setitem(DATASETS, "qm9", lambda *args: bundle)
    original = path.read_bytes()
    _, default = evaluate_halting(path, "cpu")
    assert default["threshold"] == calibration["threshold"]
    assert "argmax_accuracy" not in default
    table, scan = evaluate_halting(path, "cpu", sweep=True)
    assert table.name == "test_threshold_sweep.csv" and table.exists()
    assert [r["threshold"] for r in scan] == [-10., 0., 10.]
    for row in scan:
        assert "selected" not in row
        _, hard = evaluate_halting(path, "cpu", threshold=row["threshold"])
        for key in ("gain_mae", "mae", "oracle_mae", "halt_accuracy", "mean_halt_depth"):
            assert row[key] == pytest.approx(hard[key], abs=1e-6)
    _, custom = evaluate_halting(path, "cpu", thresholds=[1.5, -2.])
    assert [r["threshold"] for r in custom] == [-2., 1.5]
    assert path.read_bytes() == original
    del best["calibration"]
    torch.save(best, path)
    with pytest.raises(ValueError, match="validation calibration"):
        evaluate_halting(path, "cpu")

    first, training, validation = assemble(cfg, samples, tmp_path / "first")
    first.fit(training, validation, 1)
    last = first.output_dir / "checkpoints/last.pt"
    # The original checkpoint has no gain_normalization field.
    assert "gain_normalization" not in load_checkpoint(last)["config"]["model"]["halting"]
    OmegaConf.update(cfg.model.halting, "gain_normalization", "none", force_add=True)
    resumed, training, validation = assemble(cfg, samples, tmp_path / "resume")
    resumed.restore(last)
    resumed.fit(training, validation, 3)
    assert resumed.best_value == trainer.best_value
    assert load_checkpoint(resumed.output_dir / "checkpoints/best.pt")["calibration"] == calibration
    cfg.model.execution.inference_rule = "stop_probability"
    cfg.trainer.halting_threshold_grid = [0.5]
    old, _, _ = assemble(cfg, samples, tmp_path / "probability")
    with pytest.raises(ValueError, match="path_nll"):
        old.restore(last)


@pytest.mark.parametrize("value", ["joint", "warmup", "", None])
def test_invalid_phase(adaptive_config, value):
    adaptive_config.task.phase = value
    with pytest.raises(ValueError, match="phase"):
        AdaptiveRegressionTask(adaptive_config.task, 0, "D", TargetTransform())


def test_task_state_rejects_phase_change(adaptive_config):
    task = AdaptiveRegressionTask(adaptive_config.task, 0, "D", TargetTransform())
    state = task.state_dict()
    state["phase"] = "halting"
    with pytest.raises(ValueError, match="phase"):
        task.load_state_dict(state)


def test_legacy_halting_checkpoint_reports_incompatibility(adaptive_config, samples, tmp_path):
    adaptive_config.task.phase = "halting"
    trainer, training, validation = assemble(adaptive_config, samples, tmp_path / "legacy")
    trainer.fit(training, validation, 1)
    path = trainer.output_dir / "checkpoints/last.pt"
    checkpoint = load_checkpoint(path)
    checkpoint["config"]["model"]["execution"].update(inference_rule="cdf", threshold=0.5)
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="Legacy CDF"):
        trainer.restore(path)
    with pytest.raises(ValueError, match="Legacy CDF"):
        load_evaluation(path)


@pytest.mark.parametrize("change", ["best_metric", "loss", "rule"])
def test_halting_resume_rejects_incompatible_policy_or_loss(adaptive_config, samples, tmp_path,
                                                           change):
    adaptive_config.task.phase = "halting"
    trainer, training, validation = assemble(adaptive_config, samples, tmp_path / "run")
    trainer.fit(training, validation, 1)
    path = trainer.output_dir / "checkpoints/last.pt"
    checkpoint = load_checkpoint(path)
    execution = checkpoint["config"]["model"]["execution"]
    if change == "best_metric":
        checkpoint["best_metric"] = "halt_accuracy"
    elif change == "rule":
        del execution["inference_rule"]
    else:
        del checkpoint["task"]["halting_loss"]
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="path_nll|configuration mismatch"):
        trainer.restore(path)


def test_cross_stage_initialization(adaptive_config, samples, tmp_path):
    source, training, validation = assemble(adaptive_config, samples, tmp_path / "source")
    source.fit(training, validation, 1)
    adaptive_config.task.phase = "halting"
    destination, _, _ = assemble(adaptive_config, samples, tmp_path / "destination")
    controller = {
        k: v.clone() for k, v in destination.model.execution.controller.state_dict().items()
    }
    path = tmp_path / "source/checkpoints/best.pt"
    # Deliberately different controller proves that its source weights are ignored.
    saved = load_checkpoint(path)
    saved["config"]["model"]["execution"].update(inference_rule="cdf", threshold=0.5)
    saved["config"]["model"]["halting"] = {"use_delta": True, "hidden_dim": 64}
    for key in saved["model"]:
        if key.startswith("execution.controller."):
            saved["model"][key].fill_(42.)
    torch.save(saved, path)
    provenance = initialize_halting(path, destination.model, destination.task, adaptive_config,
                                    destination.metadata)
    for key, value in destination.model.state_dict().items():
        if not key.startswith("execution.controller."):
            torch.testing.assert_close(value, saved["model"][key], rtol=0, atol=0)
    for key, value in controller.items():
        assert torch.equal(value, destination.model.execution.controller.state_dict()[key])
    assert destination.task.transform.state_dict() == saved["task"]["transform"]
    assert destination.optimizer.state_dict()["state"] == {}
    assert destination.start_epoch == 0 and destination.best_value == -math.inf
    assert provenance["init_from"] == str(path.resolve())
    assert len(provenance["init_from_sha256"]) == 64


@pytest.mark.parametrize("section,key,value", [
    ("task", "phase", "halting"), ("task", "normalization", "standard"),
    ("task", "target", "alpha"), ("model", "hidden_dim", 99),
    ("metadata", "split_id", "other"), ("metadata", "unit", "eV"),
])
def test_initialization_rejects_mismatches(adaptive_config, samples, tmp_path, section, key, value):
    source, training, validation = assemble(adaptive_config, samples, tmp_path / "source")
    source.fit(training, validation, 1)
    path = tmp_path / "source/checkpoints/last.pt"
    saved = load_checkpoint(path)
    (saved["metadata"] if section == "metadata" else saved["config"][section])[key] = value
    torch.save(saved, path)
    adaptive_config.task.phase = "halting"
    destination, _, _ = assemble(adaptive_config, samples, tmp_path / "destination")
    with pytest.raises(ValueError):
        initialize_halting(path, destination.model, destination.task, adaptive_config,
                           destination.metadata)


@pytest.mark.parametrize("pooling", ["sum", "sum_max_var"])
@pytest.mark.parametrize("input_mode", ["delta_current_previous", "gru"])
def test_two_stage_application_and_resume(
    adaptive_config, samples, tmp_path, monkeypatch, pooling, input_mode,
):
    config = adaptive_config
    config.output_root = str(tmp_path)
    # A fixed scheduler horizon permits resuming from epoch 1 to epoch 2.
    config.trainer.scheduler.t_max = 3
    config.trainer.epochs = 1
    bundle = DatasetBundle(samples[:2], samples[2:], samples[2:],
                           {"split_id": "fixture", "dataset": "qm9"}, 0, "D")
    monkeypatch.setitem(DATASETS, "qm9", lambda *args: bundle)
    source = train(config)
    config.task.phase = "halting"
    config.model.halting.input = input_mode
    config.model.halting.pooling = pooling
    with pytest.raises(ValueError, match="requires init_from or resume"):
        train(config)
    config.init_from = str(source / "checkpoints/best.pt")
    if input_mode == "gru":
        legacy_predictor = load_checkpoint(config.init_from)
        legacy_predictor["config"]["model"]["halting"].pop("input")
        legacy_predictor["config"]["model"]["halting"].pop("pooling")
        torch.save(legacy_predictor, config.init_from)
    destination = train(config)
    path, report = evaluate_halting(destination / "checkpoints/best.pt", "cpu", batch_size=1)
    calibration = load_checkpoint(destination / "checkpoints/best.pt")["calibration"]
    assert path.is_file() and report["sample_count"] == len(bundle.test)
    assert report["threshold"] == calibration["threshold"]
    assert report["mae_regret"] == pytest.approx(report["mae"] - report["oracle_mae"])
    with pytest.raises(ValueError, match="halting best.pt"):
        evaluate_halting(destination / "checkpoints/last.pt", "cpu")
    saved = load_checkpoint(destination / "checkpoints/last.pt")
    original = load_checkpoint(config.init_from)
    for key, value in original["model"].items():
        if not key.startswith("execution.controller."):
            assert torch.equal(value, saved["model"][key])
    assert saved["metadata"]["init_from"] == config.init_from
    # Archived halting checkpoints evaluate with the threshold saved at training time.
    historical = dict(load_checkpoint(destination / "checkpoints/best.pt"))
    del historical["calibration"]
    historic_path = tmp_path / "archive/checkpoints/best.pt"
    historic_path.parent.mkdir(parents=True)
    torch.save(historical, historic_path)
    with pytest.raises(ValueError, match="validation calibration"):
        evaluate_halting(historic_path, "cpu")
    historical["best_metric"] = "halt_accuracy"
    historical["config"]["model"]["execution"]["threshold"] = 0.3
    torch.save(historical, historic_path)
    _, archived_report = evaluate_halting(historic_path, "cpu")
    assert archived_report["threshold"] == 0.3
    config.resume = str(destination / "checkpoints/last.pt")
    with pytest.raises(ValueError, match="mutually exclusive"):
        train(config)
    config.init_from = None
    config.trainer.epochs = 2
    resumed = train(config)
    saved_resume = load_checkpoint(resumed / "checkpoints/last.pt")
    assert saved_resume["epoch"] == 1
    assert saved_resume["metadata"]["init_from"] == saved["metadata"]["init_from"]
    config.model.halting.pooling = "sum" if pooling == "sum_max_var" else "sum_max_var"
    with pytest.raises(ValueError, match="configuration mismatch: model"):
        train(config)
    config.model.halting.pooling = pooling
    config.model.halting.input = "delta" if input_mode == "gru" else "gru"
    with pytest.raises(ValueError, match="configuration mismatch: model"):
        train(config)
    config.model.halting.input = input_mode
    config.task.phase = "predictor"
    with pytest.raises(ValueError, match="configuration mismatch: task"):
        train(config)
