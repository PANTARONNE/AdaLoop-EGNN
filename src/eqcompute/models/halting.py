"""Shared, permutation-invariant score from signed node feature increments."""

import torch
from torch import nn

from eqcompute.models.geometry import aggregate


class HaltingController(nn.Module):
    def __init__(self, hidden_dim, controller_dim=64):
        super().__init__()
        if type(controller_dim) is not int or controller_dim < 1:
            raise ValueError("controller hidden_dim must be a positive integer")
        self.node_encoder = nn.Sequential(
            nn.Linear(hidden_dim, controller_dim), nn.SiLU(),
            nn.Linear(controller_dim, controller_dim),
        )
        self.score_head = nn.Sequential(
            nn.Linear(controller_dim, controller_dim), nn.SiLU(), nn.Linear(controller_dim, 1)
        )

    def forward(self, delta, batch_index, num_graphs):
        pooled = aggregate(self.node_encoder(delta), batch_index, num_graphs, "sum")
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
