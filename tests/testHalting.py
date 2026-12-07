import math

import pytest
import torch

from eqcompute.models.adaptiveExecution import AdaptiveExecution
from eqcompute.models.halting import HaltingController, delta_initial, stop_policy
from eqcompute.tasks.adaptiveRegression import path_nll


@pytest.mark.parametrize("threshold, hazards, expected", [
    (0.5, [0.3, 0.3], 3),
    (0.5, [0.5, 0.8], 3),
    (0.5, [0.2, 0.75], 2),
    (0.0, [0.1, 0.8], 1),
    (1.0, [0.99, 0.9], 3),
    (0.5, [], 1),
])
def test_stop_mass_threshold(threshold, hazards, expected):
    execution = AdaptiveExecution(len(hazards) + 1, 8, threshold=threshold)
    reach = torch.ones(1, dtype=torch.float64)
    depth = len(hazards) + 1
    probabilities = []
    for step, q in enumerate(hazards, 1):
        score = torch.full_like(reach, math.log(q / (1 - q)))
        probability, reach = execution._probability_step(score, reach)
        stop = execution._should_stop(score, probability, reach)
        probabilities.append(probability.item())
        if stop.item():
            depth = min(depth, step)
    assert sum(probabilities) + reach.item() == pytest.approx(1.0)
    assert depth == expected


@pytest.mark.parametrize("threshold", [-0.1, 1.01, math.nan, math.inf, True])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        stop_policy({"inference_rule": "stop_probability", "threshold": threshold})


def test_oracle_path_nll_and_gradients():
    q = torch.tensor([[0.25, 0.75]] * 3, dtype=torch.double)
    scores = q.logit().requires_grad_()
    errors = torch.tensor([[1, 1, 2], [2, 1, 3], [4, 2, 1]])
    loss = path_nll(scores, errors.argmin(1))
    assert loss.item() == pytest.approx(
        -(math.log(0.25) + math.log(0.75 * 0.75) + math.log(0.75 * 0.25)) / 3
    )
    loss.backward()
    torch.testing.assert_close(scores.grad, q.new_tensor([
        [-0.75, 0.0], [0.25, -0.25], [0.25, 0.75],
    ]) / 3)
    extreme = torch.tensor([[10000., -10000.]], requires_grad=True)
    loss = path_nll(extreme, torch.tensor([1]))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(extreme.grad).all()


def test_delta_initial_input_order():
    current = torch.tensor([[1., 2.], [3., 5.]])
    previous = torch.tensor([[0.5, 4.], [1., 2.]])
    initial = torch.tensor([[-2., 7.], [8., -1.]])
    expected = torch.tensor([[0.5, -2., -2., 7.], [2., 3., 8., -1.]])
    torch.testing.assert_close(delta_initial(current, previous, initial), expected)


@pytest.mark.parametrize("pooling", ["sum", "sum_max_var"])
def test_controller_uses_signed_increment_and_is_permutation_invariant(batch, pooling):
    h0, h1 = torch.randn(13, 8), torch.randn(13, 8, requires_grad=True)
    offset = torch.randn_like(h0)
    controller = HaltingController(8, 5, pooling=pooling)
    index, count = batch.graph.batch_index, batch.graph.num_graphs
    score = controller(h1 - h0, index, count)
    torch.testing.assert_close(score, controller((h1 + offset) - (h0 + offset), index, count))
    assert not torch.allclose(score, controller(h0 - h1, index, count))
    perm = torch.randperm(13)
    torch.testing.assert_close(score, controller((h1 - h0)[perm], index[perm], count))
    assert torch.isfinite(score).all()
    score.sum().backward()
    assert torch.isfinite(h1.grad).all() and h1.grad.abs().sum() > 0


def test_sum_max_var_pools_encoded_nodes():
    controller = HaltingController(2, 2, pooling="sum_max_var").double()
    controller.node_encoder = torch.nn.Linear(2, 2, bias=False).double()
    with torch.no_grad():
        controller.node_encoder.weight.copy_(2 * torch.eye(2))
    controller.score_head = torch.nn.Identity()
    features = torch.tensor([
        [-1., -3.], [-3., -1.], [-2., -4.], [-1., -2.], [-2., -3.], [-3., -4.],
    ], dtype=torch.double, requires_grad=True)
    index = torch.tensor([0, 0, 1, 2, 2, 2])
    pooled = controller(features, index, 3)
    expected = features.new_tensor([
        [-8., -8., -2., -2., 4., 4.],
        [-4., -8., -4., -8., 0., 0.],
        [-12., -18., -2., -4., 8 / 3, 8 / 3],
    ])
    torch.testing.assert_close(pooled, expected)
    for graph_index in range(3):
        nodes = features[index == graph_index]
        single = controller(nodes, torch.zeros(len(nodes), dtype=torch.long), 1)
        torch.testing.assert_close(single[0], pooled[graph_index])
    pooled.sum().backward()
    assert torch.isfinite(features.grad).all()
    assert torch.isfinite(controller.node_encoder.weight.grad).all()
