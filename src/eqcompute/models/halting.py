"""Node-level halting inputs and permutation-invariant graph scores."""

import math

import torch
from torch import nn

from eqcompute.models.geometry import aggregate


def signed_delta(current, previous, initial=None):
    return current - previous


def delta_current_previous(current, previous, initial=None):
    return torch.cat((signed_delta(current, previous), current, previous), dim=-1)


def delta_initial(current, previous, initial):
    return torch.cat((signed_delta(current, previous), initial), dim=-1)


def current_previous(current, previous, initial=None):
    return torch.cat((current, previous), dim=-1)


HALTING_FEATURES = {
    "delta": (1, signed_delta),
    "delta_current_previous": (3, delta_current_previous),
    "delta_initial": (2, delta_initial),
    "current_previous": (2, current_previous),
}
HALTING_INPUTS = (*HALTING_FEATURES, "gru")


def _pooled_dim(controller_dim, pooling):
    if type(controller_dim) is not int or controller_dim < 1:
        raise ValueError("controller hidden_dim must be a positive integer")
    if pooling not in ("sum", "sum_max_var"):
        raise ValueError(f"Unknown halting pooling {pooling!r}. Choose sum or sum_max_var")
    return controller_dim if pooling == "sum" else 3 * controller_dim


def _pool_nodes(encoded, batch_index, num_graphs, pooling):
    total = aggregate(encoded, batch_index, num_graphs, "sum")
    if pooling == "sum":
        return total
    mean = aggregate(encoded, batch_index, num_graphs, "mean")
    maximum = encoded.new_full((num_graphs, encoded.shape[-1]), -torch.inf)
    maximum = maximum.scatter_reduce(
        0, batch_index[:, None].expand_as(encoded), encoded, reduce="amax",
    )
    variance = aggregate(
        (encoded - mean[batch_index]).square(), batch_index, num_graphs, "mean",
    )
    return torch.cat((total, maximum, variance), dim=-1)


class HaltingController(nn.Module):
    def __init__(self, hidden_dim, controller_dim=64, *, pooling="sum"):
        super().__init__()
        pooled_dim = _pooled_dim(controller_dim, pooling)
        self.pooling = pooling
        self.node_encoder = nn.Sequential(
            nn.Linear(hidden_dim, controller_dim), nn.SiLU(),
            nn.Linear(controller_dim, controller_dim),
        )
        self.score_head = nn.Sequential(
            nn.Linear(pooled_dim, controller_dim), nn.SiLU(), nn.Linear(controller_dim, 1)
        )

    def forward(self, delta, batch_index, num_graphs):
        encoded = self.node_encoder(delta)
        pooled = _pool_nodes(encoded, batch_index, num_graphs, self.pooling)
        return self.score_head(pooled).squeeze(-1)


class GRUHaltingController(nn.Module):
    """Encode each atom's history; the caller owns and compacts the recurrent state."""

    def __init__(self, hidden_dim, controller_dim=64, *, pooling="sum"):
        super().__init__()
        pooled_dim = _pooled_dim(controller_dim, pooling)
        self.pooling = pooling
        self.gru = nn.GRUCell(hidden_dim, controller_dim)
        self.score_head = nn.Sequential(
            nn.Linear(pooled_dim, controller_dim), nn.SiLU(), nn.Linear(controller_dim, 1)
        )

    def update_state(self, features, state=None):
        # GRUCell uses a zero hidden state when state is None.
        return self.gru(features, state)

    def forward(self, state, batch_index, num_graphs):
        pooled = _pool_nodes(state, batch_index, num_graphs, self.pooling)
        return self.score_head(pooled).squeeze(-1)


class LegacyCDFController(nn.Module):
    """Evaluation of archived controllers using graph means and standard deviations."""

    def __init__(self, hidden_dim, controller_dim, use_delta):
        super().__init__()
        self.use_delta = use_delta
        self.network = nn.Sequential(
            nn.Linear(2 * hidden_dim + int(use_delta), controller_dim),
            nn.SiLU(), nn.Linear(controller_dim, 1),
        )

    def forward(self, current, previous, graph):
        index, count = graph.batch_index, graph.num_graphs
        mean = aggregate(current, index, count, "mean")
        variance = aggregate((current - mean[index]).square(), index, count, "mean")
        features = [mean, (variance + 1e-8).sqrt()]
        if self.use_delta:
            delta = torch.linalg.vector_norm(current - previous, dim=-1, keepdim=True)
            features.append(aggregate(delta, index, count, "mean"))
        return self.network(torch.cat(features, dim=-1)).squeeze(-1)


def stop_policy(execution):
    """An absent rule identifies older signed-increment checkpoints."""
    rule = execution.get("inference_rule", "first_nonnegative")
    if rule == "max_net_gain":
        threshold = execution.get("threshold", 0.0)
        if type(threshold) not in (int, float) or not math.isfinite(threshold):
            raise ValueError("Gain threshold must be a finite number")
        return {"inference_rule": rule, "threshold": float(threshold)}
    threshold = execution.get("threshold", 0.0 if rule == "first_nonnegative" else 0.5)
    if rule not in ("stop_probability", "first_nonnegative", "cdf"):
        raise ValueError(f"Unknown stopping rule: {rule}")
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("Stopping threshold must be a finite number in [0, 1]")
    if rule == "cdf" and not 0 < threshold < 1:
        raise ValueError("Legacy CDF threshold must lie strictly between zero and one")
    if rule == "first_nonnegative" and threshold != 0:
        raise ValueError("first_nonnegative requires threshold zero")
    return {"inference_rule": rule, "threshold": float(threshold)}
