"""Shared EGNN execution for random-depth training, full score trajectories and online exit."""

import torch
from torch import nn

from eqcompute.models.activeGraphs import select_graphs
from eqcompute.models.execution import FixedDepthExecution
from eqcompute.models.gainNormalization import DepthGainMAD
from eqcompute.models.halting import (
    HALTING_FEATURES,
    HALTING_INPUTS,
    GRUHaltingController,
    HaltingController,
    LegacyCDFController,
)
from eqcompute.models.trace import AdaptiveInfo, ModelOutput, snapshot


class AdaptiveExecution(nn.Module):
    def __init__(self, depth, hidden_dim, controller_dim=64, *,
                 inference_rule="stop_probability", threshold=0.5, use_delta=True,
                 input_mode="delta", pooling="sum", gain_normalization="none"):
        super().__init__()
        FixedDepthExecution(depth)  # Reuse the fixed-policy depth contract.
        self.depth = depth
        self.inference_rule = inference_rule
        self.threshold = threshold
        if gain_normalization not in ("none", "depth_mad"):
            raise ValueError("gain_normalization must be none or depth_mad")
        self.gain_transform = None
        if inference_rule == "max_net_gain" and gain_normalization == "depth_mad":
            self.gain_transform = DepthGainMAD(depth)
        self.recurrent = input_mode == "gru" and inference_rule != "cdf"
        if inference_rule == "cdf":
            self.controller = LegacyCDFController(hidden_dim, controller_dim, use_delta)
        else:
            if input_mode not in HALTING_INPUTS:
                raise ValueError(
                    f"Unknown halting input {input_mode!r}. Choose from {list(HALTING_INPUTS)}"
                )
            if self.recurrent:
                self.controller = GRUHaltingController(hidden_dim, controller_dim, pooling=pooling)
            else:
                blocks, self.build_input = HALTING_FEATURES[input_mode]
                self.controller = HaltingController(
                    blocks * hidden_dim, controller_dim, pooling=pooling,
                )

    def _score(self, current, previous, initial, graph):
        if self.inference_rule == "cdf":
            return self.controller(current, previous, graph)
        features = self.build_input(current, previous, initial)
        return self.controller(features, graph.batch_index, graph.num_graphs)

    def _score_step(self, current, previous, initial, graph, controller_state):
        if not self.recurrent:
            return self._score(current, previous, initial, graph), None
        if controller_state is None:
            controller_state = self.controller.update_state(initial)
        controller_state = self.controller.update_state(current, controller_state)
        score = self.controller(controller_state, graph.batch_index, graph.num_graphs)
        return score, controller_state

    def _probability_step(self, score, reach):
        if self.inference_rule == "max_net_gain":
            return None, reach
        conditional = score.sigmoid()
        return reach * conditional, reach * (1 - conditional)

    def _should_stop(self, score, probability, remaining):
        if self.inference_rule == "max_net_gain":
            return score.double() <= self.threshold
        if self.inference_rule == "first_nonnegative":
            return score >= 0
        if self.inference_rule == "cdf":
            return remaining <= 1 - self.threshold
        # Compare the stored mass to the configured (Python double) threshold.
        return probability.double() > self.threshold

    def run(
        self, initializer, operators, readout, head, graph, context, trace, *, execution_mode=None
    ):
        if not operators.weight_tying:
            raise ValueError("Adaptive execution requires shared operators")
        trace.validate(self.depth)
        mode = execution_mode or ("full" if self.training else "hard")
        if mode == "argmax" and self.inference_rule == "max_net_gain":
            raise ValueError("Gain regression has no probability argmax; use full execution")
        if mode == "predictor_full":
            return FixedDepthExecution(self.depth).run(
                initializer, operators, readout, head, graph, context, trace
            )
        if mode not in ("random_depth", "full", "argmax", "diagnostic", "hard"):
            raise ValueError(f"Unknown adaptive execution mode: {mode}")
        if mode == "random_depth":
            if not self.training:
                raise ValueError("random_depth mode is only available during training")
            depth = int(torch.randint(1, self.depth + 1, ()))
            output = FixedDepthExecution(depth).run(
                initializer, operators, readout, head, graph, context, trace
            )
            depths = torch.full(
                (graph.num_graphs,), depth, device=graph.positions.device, dtype=torch.long
            )
            valid = torch.arange(1, self.depth + 1, device=depths.device)[None] <= depths[:, None]
            output.adaptive = AdaptiveInfo(mode, depths, depths.clone(), valid)
            return output
        if mode == "hard":
            if self.training or torch.is_grad_enabled():
                raise ValueError("hard mode requires model.eval() and inference_mode/no_grad")
            if trace.predictions or trace.node_features or trace.graph_features or trace.positions:
                raise ValueError("Full traces require execution_mode='diagnostic'")
            return self._hard(initializer, operators, readout, head, graph, context)
        state = initializer.initialize(graph)
        initial = state.node_features
        controller_state = None
        predictions, records, scores = {}, {}, []
        normalized = []
        probabilities = []
        reach = state.node_features.new_ones(graph.num_graphs)
        depths = torch.full((graph.num_graphs,), self.depth, device=reach.device, dtype=torch.long)
        for depth in range(1, self.depth + 1):
            previous = state.node_features
            state = operators.at(depth)(state, graph)
            representation = readout(state, graph)
            predictions[depth] = head(representation, context)
            if depth < self.depth:
                score, controller_state = self._score_step(
                    state.node_features, previous, initial, graph, controller_state,
                )
                if self.gain_transform is not None:
                    normalized.append(score)
                    score = self.gain_transform.decode_step(score, depth)
                scores.append(score)
                probability, reach = self._probability_step(score, reach)
                if probability is not None:
                    probabilities.append(probability)
                if mode != "argmax":
                    stop = self._should_stop(score, probability, reach)
                    depths = torch.where(stop & (depths == self.depth), depth, depths)
            if trace.selects(depth):
                record = {}
                for enabled, key, value in (
                    (trace.node_features, "node_features", state.node_features),
                    (trace.positions, "positions", state.positions),
                    (trace.graph_features, "graph_features", representation),
                ):
                    if enabled:
                        record[key] = snapshot(value)
                if record:
                    records[depth] = record
        values = torch.stack(list(predictions.values()), 1)
        stop_scores = torch.stack(scores, 1) if scores else values.new_empty((graph.num_graphs, 0))
        stop_probabilities = None
        if self.inference_rule != "max_net_gain":
            stop_probabilities = torch.stack([*probabilities, reach], dim=1)
        if mode == "argmax":
            # The first maximum is the shallowest depth, including the final layer's mass.
            depths = stop_probabilities.argmax(dim=1) + 1
        prediction = values[torch.arange(graph.num_graphs, device=values.device), depths - 1]
        info = AdaptiveInfo(
            mode, depths, torch.full_like(depths, self.depth),
            torch.ones_like(values[:, :, 0], dtype=torch.bool), stop_scores,
            stop_probabilities,
        )
        if self.gain_transform is not None:
            info.normalized_gains = torch.stack(normalized, 1) if normalized else stop_scores
        return ModelOutput(prediction, predictions, records, info)

    def _hard(self, initializer, operators, readout, head, graph, context):
        state = initializer.initialize(graph)
        initial = state.node_features
        controller_state = None
        count, device = graph.num_graphs, graph.positions.device
        active_ids = torch.arange(count, device=device)
        result = state.node_features.new_empty(count, 1)
        depths = torch.empty(count, device=device, dtype=torch.long)
        reach = result.new_ones(count)
        for depth in range(1, self.depth + 1):
            previous = state.node_features
            state = operators.at(depth)(state, graph)
            prediction = head(readout(state, graph), context)
            if depth == self.depth:
                stop = torch.ones_like(active_ids, dtype=torch.bool)
            else:
                score, controller_state = self._score_step(
                    state.node_features, previous, initial, graph, controller_state,
                )
                if self.gain_transform is not None:
                    score = self.gain_transform.decode_step(score, depth)
                probability, reach = self._probability_step(score, reach)
                stop = self._should_stop(score, probability, reach)
            result[active_ids[stop]] = prediction[stop]
            depths[active_ids[stop]] = depth
            keep = ~stop
            if not keep.any():
                break
            if stop.any():
                node_keep = keep[graph.batch_index]
                state, graph = select_graphs(state, graph, keep)
                initial = initial[node_keep]
                if controller_state is not None:
                    controller_state = controller_state[node_keep]
                active_ids = active_ids[keep]
                reach = reach[keep]
        valid = torch.arange(1, self.depth + 1, device=device)[None] <= depths[:, None]
        return ModelOutput(result, adaptive=AdaptiveInfo("hard", depths, depths.clone(), valid))
