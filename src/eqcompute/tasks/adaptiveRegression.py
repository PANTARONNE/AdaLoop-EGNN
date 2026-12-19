import torch
import torch.nn.functional as F

from eqcompute.contracts import TaskResult
from eqcompute.models.trace import TraceSpec
from eqcompute.tasks.regression import RegressionTask


def max_net_gain(errors):
    """Signed improvement over the current error at the best strictly later depth."""
    future_min = errors[:, 1:].flip(1).cummin(dim=1).values.flip(1)
    return errors[:, :-1] - future_min


def path_nll(stop_scores, oracle_index):
    """Sum binary log losses along each oracle path, then average over molecules."""
    steps = torch.arange(stop_scores.shape[1], device=stop_scores.device)
    stop = steps == oracle_index[:, None]
    losses = F.binary_cross_entropy_with_logits(
        stop_scores, stop.to(stop_scores.dtype), reduction="none",
    )
    return losses.masked_fill(steps > oracle_index[:, None], 0).sum(dim=1).mean()


class AdaptiveRegressionTask(RegressionTask):
    supervision_modes = ("adaptive",)

    def __init__(self, config, target_index, unit, transform):
        super().__init__(config, target_index, unit, transform)
        self.halting_loss = "path_nll"
        if config.phase not in ("predictor", "halting"):
            raise ValueError("phase must be predictor or halting")

    def configure_model(self, model):
        """Apply before constructing the optimizer, including on resume."""
        model.requires_grad_(self.config.phase == "predictor")
        model.execution.controller.requires_grad_(self.config.phase == "halting")
        if model.execution.inference_rule == "max_net_gain":
            self.halting_loss = (
                "normalized_gain_mae" if model.execution.gain_transform is not None else "gain_mae"
            )
        else:
            self.halting_loss = "path_nll"

    def _training_mode(self, model):
        if self.config.phase == "halting":
            # Frozen predictor buffers must also remain unchanged.
            for module in (model.initializer, model.operators, model.readout, model.head):
                module.eval()
        else:
            model.execution.controller.eval()

    def predict(self, model, batch, trace=None, *, execution_mode=None):
        return model(batch.graph, self.context, trace=trace, execution_mode=execution_mode)

    def depth_errors(self, output, target):
        values = torch.stack(list(output.predictions_by_depth.values()), 1)
        return (self.transform.decode(values.detach()) - target[:, None, :]).abs().mean(-1)

    def run(self, model, batch, stage):
        if stage == "train":
            self._training_mode(model)
        if self.config.phase == "predictor":
            return self._run_predictor(model, batch, stage)
        gain = model.execution.inference_rule == "max_net_gain"
        output = self.predict(model, batch, execution_mode="full" if gain else "argmax")
        target = self.targets(batch)
        info = output.adaptive
        errors = self.depth_errors(output, target)
        oracle, oracle_index = errors.min(dim=1, keepdim=True)
        oracle_index = oracle_index.squeeze(1)
        statistics = {"oracle_mae": oracle.mean().item()}
        if gain:
            gains = max_net_gain(errors)
            loss = (
                F.l1_loss(info.stop_scores, gains)
                if info.stop_scores.numel() else errors.new_zeros(())
            )
            statistics["gain_mae"] = loss.detach().item()
            transform = model.execution.gain_transform
            if transform is not None:
                if gains.numel():
                    loss = F.l1_loss(info.normalized_gains, transform.encode(gains))
                statistics["normalized_gain_mae"] = loss.detach().item()
        else:
            loss = path_nll(info.stop_scores, oracle_index)
            argmax_index = info.halt_depth - 1
            statistics.update(
                argmax_accuracy=(argmax_index == oracle_index).double().mean().item(),
                argmax_within_one_accuracy=(
                    (argmax_index - oracle_index).abs() <= 1
                ).double().mean().item(),
                argmax_mae=errors.gather(1, argmax_index[:, None]).mean().item(),
            )
        if stage == "train":
            statistics["executed_depth"] = info.executed_depth.float().mean().item()
        return TaskResult(
            loss, self.transform.decode(output.prediction.detach()), target.detach(),
            batch.graph.num_graphs, statistics, skip_backward=model.execution.depth == 1,
        )

    def _run_predictor(self, model, batch, stage):
        target = self.targets(batch)
        normalized = self.transform.encode(target)
        statistics = {}
        if stage == "train":
            output = self.predict(model, batch, execution_mode="random_depth")
            prediction = output.prediction
            error = prediction - normalized
            statistics["executed_depth"] = output.adaptive.executed_depth.float().mean().item()
        else:
            output = self.predict(
                model, batch, TraceSpec(predictions=True), execution_mode="predictor_full",
            )
            values = torch.stack(list(output.predictions_by_depth.values()), 1)
            error = values - normalized[:, None, :]
            physical_error = (self.transform.decode(values) - target[:, None, :]).abs()
            # argmin returns the shallowest depth on ties.
            depths = physical_error.mean(-1).argmin(1)
            prediction = values[torch.arange(len(depths), device=depths.device), depths]
            statistics.update(
                mean_depth_mae=physical_error.mean().item(),
                final_depth_mae=physical_error[:, -1].mean().item(),
                oracle_depth=(depths + 1).float().mean().item(),
                executed_depth=float(model.execution.depth),
            )
        loss = (error.abs() if self.config.loss == "mae" else error.square()).mean()
        statistics["prediction_loss"] = loss.detach().item()
        return TaskResult(
            loss, self.transform.decode(prediction.detach()), target.detach(),
            batch.graph.num_graphs, statistics,
        )

    def state_dict(self):
        state = {**super().state_dict(), "phase": self.config.phase}
        if self.config.phase == "halting":
            state["halting_loss"] = self.halting_loss
        return state

    def load_state_dict(self, state):
        if state["phase"] != self.config.phase:
            raise ValueError("Checkpoint phase mismatch")
        self.halting_loss = state.get("halting_loss", "path_nll")
        super().load_state_dict(state)
