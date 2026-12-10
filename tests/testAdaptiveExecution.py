from dataclasses import replace

import pytest
import torch
from torch import nn

from eqcompute.contracts import PropertyContext
from eqcompute.data.collate import collate_molecules
from eqcompute.models.activeGraphs import select_graphs
from eqcompute.models.halting import delta_initial
from eqcompute.models.iterative import build_egnn
from eqcompute.models.trace import TraceSpec


class SizeScores(nn.Module):
    """Test-only prescribed stops: N=3 -> 1; N=5 -> 2; others -> 4."""

    def __init__(self):
        super().__init__()
        self.step = 0

    def forward(self, delta, batch_index, num_graphs):
        self.step += 1
        counts = torch.bincount(batch_index, minlength=num_graphs)
        stop = (counts == 3) | ((counts == 5) & (self.step == 2))
        return torch.where(stop, 2., -2.)



@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable"
    )),
])
def test_compact_matches_full_and_skips_real_message_work(adaptive_config, batch, device):
    batch = batch.to(device)
    model = build_egnn(adaptive_config.model, "mu").to(device).eval()
    model.execution.controller = SizeScores()
    work = []
    hook = model.operators.at(1).register_forward_pre_hook(
        lambda _, args: work.append((len(args[0].node_features), args[0].edge_index.shape[1]))
    )
    with torch.inference_mode():
        reference = model(batch.graph, PropertyContext("mu"), execution_mode="diagnostic")
        model.execution.controller = SizeScores()
        work.clear()
        hard = model(batch.graph, PropertyContext("mu"))
    hook.remove()
    torch.testing.assert_close(hard.prediction, reference.prediction)
    assert hard.adaptive.halt_depth.tolist() == [1, 2, 4, 4]
    assert work == [(13, 38), (10, 32), (5, 12), (5, 12)]
    assert reference.adaptive.executed_depth.tolist() == [4] * 4
    assert hard.adaptive.executed_depth.tolist() == [1, 2, 4, 4]
    assert hard.adaptive.stop_scores is None
    assert hard.adaptive.valid_depth_mask.sum(1).tolist() == [1, 2, 4, 4]


def test_argmax_uses_full_probability_mass_without_threshold(adaptive_config, batch, monkeypatch):
    adaptive_config.model.execution.depth = 2
    model = build_egnn(adaptive_config.model, "mu").eval()
    model.execution.threshold = 0.25
    logits = torch.tensor([0.5, 0.4, 0.7, 0.3]).logit()
    monkeypatch.setattr(model.execution, "_score", lambda *args: logits)
    context = PropertyContext("mu")
    with torch.inference_mode():
        threshold = model(batch.graph, context, execution_mode="full")
        argmax = model(batch.graph, context, execution_mode="argmax")
    torch.testing.assert_close(argmax.adaptive.stop_probabilities,
                               threshold.adaptive.stop_probabilities)
    assert threshold.adaptive.halt_depth.tolist() == [1, 1, 1, 1]
    assert argmax.adaptive.halt_depth.tolist() == [1, 2, 1, 2]
    assert argmax.adaptive.executed_depth.tolist() == [2] * 4
    expected = torch.stack([argmax.predictions_by_depth[depth][i]
                            for i, depth in enumerate([1, 2, 1, 2])])
    torch.testing.assert_close(argmax.prediction, expected)


@pytest.mark.parametrize("input_mode", ["delta_current_previous", "current_previous"])
def test_concat_halting_input_order(adaptive_config, batch, input_mode):
    adaptive_config.model.halting.input = input_mode
    model = build_egnn(adaptive_config.model, "mu")
    initial = model.initialize(batch.graph)
    previous = initial.node_features
    current = model.step(initial, batch.graph).node_features
    parts = (current, previous)
    if input_mode == "delta_current_previous":
        parts = (current - previous, *parts)
    features = torch.cat(parts, dim=-1)
    expected = model.execution.controller(features, batch.graph.batch_index, batch.graph.num_graphs)
    output = model(batch.graph, PropertyContext("mu"), execution_mode="argmax")
    torch.testing.assert_close(output.adaptive.stop_scores[:, 0], expected)


def test_delta_initial_uses_initializer_representation(adaptive_config, batch):
    adaptive_config.model.halting.input = "delta_initial"
    model = build_egnn(adaptive_config.model, "mu")
    initial = model.initialize(batch.graph)
    previous = initial.node_features
    current = model.step(initial, batch.graph).node_features
    features = delta_initial(current, previous, initial.node_features)
    expected = model.execution.controller(features, batch.graph.batch_index, batch.graph.num_graphs)
    changed_initial = initial.node_features + 3
    changed = model.execution.controller(
        delta_initial(current, previous, changed_initial),
        batch.graph.batch_index,
        batch.graph.num_graphs,
    )
    output = model(batch.graph, PropertyContext("mu"), execution_mode="argmax")
    torch.testing.assert_close(output.adaptive.stop_scores[:, 0], expected)
    assert not torch.allclose(expected, changed)


@pytest.mark.parametrize("input_mode", ["delta", "gru"])
def test_controller_registered_shared_gradients_and_depth_capacity(
    adaptive_config, batch, input_mode,
):
    adaptive_config.model.halting.input = input_mode
    model = build_egnn(adaptive_config.model, "mu")
    names = dict(model.named_parameters())
    assert any(name.startswith("execution.controller.") for name in names)
    output = model(batch.graph, PropertyContext("mu"))
    loss = output.adaptive.stop_scores.sum() + output.prediction.sum()
    loss.backward()
    for module in (model.execution.controller, model.operators.at(1), model.head):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert model.operators.at(1) is model.operators.at(12)
    size = sum(p.numel() for p in model.parameters())
    adaptive_config.model.execution.depth = 12
    assert sum(p.numel() for p in build_egnn(adaptive_config.model, "mu").parameters()) == size


@pytest.mark.parametrize("pooling", ["sum", "sum_max_var"])
@pytest.mark.parametrize("input_mode", ["delta", "gru"])
def test_adaptive_symmetries_and_batch_isolation(
    adaptive_config, batch, samples, pooling, input_mode,
):
    adaptive_config.model.halting.input = input_mode
    adaptive_config.model.halting.pooling = pooling
    model = build_egnn(adaptive_config.model, "mu").double().eval()
    graph = replace(batch.graph, positions=batch.graph.positions.double())
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double))
    reflection = torch.diag(torch.tensor([-1., 1., 1.], dtype=torch.double))
    with torch.inference_mode():
        original = model(graph, PropertyContext("mu"), execution_mode="diagnostic")
        for matrix in (rotation, reflection):
            transformed = replace(graph, positions=graph.positions @ matrix + 4)
            changed = model(transformed, PropertyContext("mu"), execution_mode="diagnostic")
            torch.testing.assert_close(original.prediction, changed.prediction)
            torch.testing.assert_close(
                original.adaptive.stop_scores, changed.adaptive.stop_scores
            )
            assert torch.equal(original.adaptive.halt_depth, changed.adaptive.halt_depth)
        permutation = torch.randperm(len(graph.positions))
        permuted = replace(
            graph, positions=graph.positions[permutation],
            atomic_numbers=graph.atomic_numbers[permutation],
            batch_index=graph.batch_index[permutation],
        )
        changed = model(permuted, PropertyContext("mu"), execution_mode="diagnostic")
        torch.testing.assert_close(original.prediction, changed.prediction)
        torch.testing.assert_close(original.adaptive.stop_scores, changed.adaptive.stop_scores)
        assert torch.equal(original.adaptive.halt_depth, changed.adaptive.halt_depth)
        for index, sample in enumerate(samples):
            single = collate_molecules([sample]).graph
            single = replace(single, positions=single.positions.double())
            output = model(single, PropertyContext("mu"))
            torch.testing.assert_close(output.prediction[0], original.prediction[index])
            trajectory = model(single, PropertyContext("mu"), execution_mode="diagnostic")
            torch.testing.assert_close(trajectory.adaptive.stop_scores[0],
                                       original.adaptive.stop_scores[index])
        repeated = model(graph, PropertyContext("mu"), execution_mode="diagnostic")
        torch.testing.assert_close(repeated.adaptive.stop_scores, original.adaptive.stop_scores)


def test_compaction_remaps_supplied_edges_and_preserves_state(adaptive_config, batch):
    model = build_egnn(adaptive_config.model, "mu")
    state = model.initialize(batch.graph)
    graph = replace(
        batch.graph, edge_index=state.edge_index,
        edge_attr=torch.arange(state.edge_index.shape[1])[:, None],
    )
    keep = torch.tensor([False, True, False, True])
    compact, graph = select_graphs(state, graph, keep)
    assert graph.num_graphs == 2
    assert graph.batch_index.tolist() == [0] * 5 + [1] * 4
    torch.testing.assert_close(compact.edge_index, graph.edge_index)
    assert graph.edge_attr.flatten().tolist() == list(range(6, 38))
    torch.testing.assert_close(
        compact.node_features, state.node_features[keep[batch.graph.batch_index]]
    )


@pytest.mark.parametrize("input_mode", ["delta", "gru"])
def test_modes_do_not_mutate_policy_and_single_step(adaptive_config, batch, input_mode):
    adaptive_config.model.halting.input = input_mode
    adaptive_config.model.execution.depth = 1
    model = build_egnn(adaptive_config.model, "mu").eval()
    with torch.inference_mode():
        full = model(batch.graph, PropertyContext("mu"), execution_mode="diagnostic")
        hard = model(batch.graph, PropertyContext("mu"))
        torch.testing.assert_close(full.prediction, hard.prediction)
        assert hard.adaptive.mode == "hard"
        assert full.adaptive.stop_scores.shape == (4, 0)
        with pytest.raises(ValueError, match="diagnostic"):
            model(batch.graph, PropertyContext("mu"), trace=TraceSpec(predictions=True))
    with pytest.raises(ValueError, match="inference_mode"):
        model(batch.graph, PropertyContext("mu"))


@pytest.mark.parametrize("field,value", [
    ("weight_tying", False), ("execution.depth", 0), ("halting.hidden_dim", 0),
    ("halting.input", "unknown"),
    ("halting.pooling", "unknown"),
])
def test_invalid_adaptive_config(adaptive_config, field, value):
    from omegaconf import OmegaConf

    OmegaConf.update(adaptive_config.model, field, value)
    with pytest.raises(ValueError):
        build_egnn(adaptive_config.model, "mu")


@pytest.mark.parametrize("input_mode", [
    "delta", "delta_current_previous", "delta_initial", "current_previous", "gru",
])
@pytest.mark.parametrize("pooling", ["sum", "sum_max_var"])
def test_pooling_modes_compact_execution(adaptive_config, batch, input_mode, pooling):
    torch.manual_seed(42)
    adaptive_config.model.halting.input = input_mode
    adaptive_config.model.halting.pooling = pooling
    model = build_egnn(adaptive_config.model, "mu").double().eval()
    controller = model.execution.controller
    if input_mode == "gru":
        assert controller.gru.input_size == adaptive_config.model.hidden_dim
        assert controller.gru.hidden_size == adaptive_config.model.halting.hidden_dim
        assert not hasattr(controller, "node_encoder")
    else:
        node_width = adaptive_config.model.hidden_dim * {
            "delta": 1, "delta_initial": 2, "delta_current_previous": 3, "current_previous": 2,
        }[input_mode]
        assert controller.node_encoder[0].in_features == node_width
    graph_width = adaptive_config.model.halting.hidden_dim * (1 if pooling == "sum" else 3)
    assert controller.score_head[0].in_features == graph_width
    graph = replace(batch.graph, positions=batch.graph.positions.double())
    context = PropertyContext("mu")
    with torch.inference_mode():
        trajectory = model(graph, context, execution_mode="argmax")
        first_mass = trajectory.adaptive.stop_probabilities[:, 0].sort().values
        model.execution.threshold = float((first_mass[1] + first_mass[2]) / 2)
        full = model(graph, context, execution_mode="full")
        assert (full.adaptive.halt_depth == 1).sum() == 2
        observed_sizes = []
        hook = controller.register_forward_pre_hook(
            lambda module, args: observed_sizes.append(args[2])
        )
        hard = model(graph, context, execution_mode="hard")
        hook.remove()
    assert observed_sizes[:2] == [4, 2]
    torch.testing.assert_close(hard.prediction, full.prediction)
    assert torch.equal(hard.adaptive.halt_depth, full.adaptive.halt_depth)


@pytest.mark.parametrize("pooling", ["sum", "sum_max_var"])
def test_gru_execution_reads_initial_and_past_features(adaptive_config, batch, pooling):
    adaptive_config.model.halting.input = "gru"
    adaptive_config.model.halting.pooling = pooling
    adaptive_config.model.halting.hidden_dim = 5
    model = build_egnn(adaptive_config.model, "mu").eval()
    controller = model.execution.controller
    sequence = nn.GRU(adaptive_config.model.hidden_dim, 5)
    sequence.load_state_dict({f"{key}_l0": value
                              for key, value in controller.gru.state_dict().items()})
    with torch.no_grad():
        state = model.initialize(batch.graph)
        features = [state.node_features]
        for depth in range(1, model.execution.depth):
            state = model.step(state, batch.graph, depth=depth)
            features.append(state.node_features)
        history, _ = sequence(torch.stack(features))
        expected = torch.stack([
            controller(hidden, batch.graph.batch_index, batch.graph.num_graphs)
            for hidden in history[1:]
        ], dim=1)
        for mode in ("full", "argmax", "diagnostic"):
            output = model(batch.graph, PropertyContext("mu"), execution_mode=mode)
            torch.testing.assert_close(output.adaptive.stop_scores, expected)


@pytest.mark.parametrize("pooling", ["sum", "sum_max_var"])
@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable"
    )),
])
def test_gru_compaction_preserves_each_atoms_history(adaptive_config, batch, pooling, device):
    adaptive_config.model.halting.input = "gru"
    adaptive_config.model.halting.pooling = pooling
    adaptive_config.model.halting.hidden_dim = 5
    batch = batch.to(device)
    model = build_egnn(adaptive_config.model, "mu").to(device).eval()
    model.execution.threshold = 0.5
    records = []

    def prescribe_stops(module, args, output):
        hidden, index, count = args
        depth = len(records) + 1
        records.append((hidden.clone(), output.clone()))
        sizes = torch.bincount(index, minlength=count)
        stop = (sizes == 3) | ((sizes == 5) & (depth >= 2))
        # Keep the actual GRU scores observable while forcing distinct exit depths.
        return torch.where(stop, 10., -10.) + output.tanh()

    hook = model.execution.controller.register_forward_hook(prescribe_stops)
    with torch.no_grad():
        full = model(batch.graph, PropertyContext("mu"), execution_mode="full")
        reference = list(records)
        records.clear()
        hard = model(batch.graph, PropertyContext("mu"), execution_mode="hard")
    hook.remove()
    assert hard.adaptive.halt_depth.tolist() == [1, 2, 4, 4]
    torch.testing.assert_close(hard.adaptive.halt_depth, full.adaptive.halt_depth)
    torch.testing.assert_close(hard.prediction, full.prediction)
    assert [hidden.shape[0] for hidden, _ in records] == [13, 10, 5]
    for depth, ((hidden, score), (full_hidden, full_score)) in enumerate(
        zip(records, reference), 1,
    ):
        active = full.adaptive.halt_depth >= depth
        torch.testing.assert_close(hidden, full_hidden[active[batch.graph.batch_index]])
        torch.testing.assert_close(score, full_score[active])


@pytest.mark.parametrize("mode,depth", [
    ("random_depth", 4), ("predictor_full", 4), ("full", 1), ("hard", 1),
])
def test_gru_is_skipped_when_no_stopping_decision_is_needed(adaptive_config, batch, mode, depth):
    adaptive_config.model.halting.input = "gru"
    adaptive_config.model.execution.depth = depth
    model = build_egnn(adaptive_config.model, "mu")
    model.train(mode == "random_depth")

    def unexpected_call(*args):
        pytest.fail("The GRU should not run without a stopping decision")

    hook = model.execution.controller.gru.register_forward_pre_hook(unexpected_call)
    with torch.no_grad():
        output = model(batch.graph, PropertyContext("mu"), execution_mode=mode)
    hook.remove()
    assert torch.isfinite(output.prediction).all()
