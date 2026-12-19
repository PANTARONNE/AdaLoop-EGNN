"""Initialize a fresh halting run from a trained predictor, without optimizer state."""

import csv
import hashlib
from pathlib import Path

import torch
from omegaconf import OmegaConf

from eqcompute.models.trace import TraceSpec
from eqcompute.tasks.adaptiveRegression import max_net_gain
from eqcompute.tasks.targetTransform import TargetTransform
from eqcompute.training.checkpoint import load_checkpoint


@torch.inference_mode()
def fit_gain_transform(model, task, loader, device):
    """One deterministic pass of the frozen predictor, never the controller."""
    training = model.training
    model.eval()
    gains = []
    try:
        for batch in loader:
            batch = batch.to(device)
            output = task.predict(
                model, batch, TraceSpec(predictions=True), execution_mode="predictor_full",
            )
            errors = task.depth_errors(output, task.targets(batch))
            gains.append(max_net_gain(errors).cpu())
        if not gains:
            raise ValueError("Cannot fit gain normalization on an empty training split")
        model.execution.gain_transform.fit(torch.cat(gains))
    finally:
        model.train(training)


def write_gain_statistics(path, transform):
    count = transform.sample_count.item()
    columns = (transform.mean.tolist(), transform.mad.tolist(), transform.scale.tolist())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["depth", "mean", "mad", "scale", "sample_count"])
        for depth, row in enumerate(zip(*columns, strict=True), 1):
            writer.writerow([depth, *row, count])


def _predictor_config(model_config):
    execution = {
        key: value for key, value in model_config["execution"].items()
        if key not in ("inference_rule", "threshold")
    }
    return {key: value for key, value in model_config.items() if key != "halting"} | {
        "execution": execution
    }


def initialize_halting(path, model, task, config, metadata):
    path = Path(path).resolve()
    checkpoint = load_checkpoint(path)
    saved = checkpoint["config"]
    current = OmegaConf.to_container(config, resolve=True)
    if task.config.phase != "halting" or saved["task"].get("phase") != "predictor":
        raise ValueError("init_from requires a predictor checkpoint and a halting destination")
    if checkpoint["task"].get("phase") != "predictor":
        raise ValueError("init_from checkpoint task phase mismatch")
    if _predictor_config(saved["model"]) != _predictor_config(current["model"]):
        raise ValueError("init_from model configuration mismatch")
    for key in ("name", "target", "normalization"):
        if saved["task"][key] != current["task"][key]:
            raise ValueError(f"init_from task mismatch: {key}")
    for key in ("split_id", "dataset", "property", "unit", "target_convention"):
        if checkpoint["metadata"][key] != metadata[key]:
            raise ValueError(f"init_from metadata mismatch: {key}")
    state = checkpoint["task"]
    if (state["target"], state["index"], state["unit"]) != (
        task.context.name, task.target_index, task.unit,
    ):
        raise ValueError("init_from property metadata mismatch")
    for name in ("initializer", "operators", "readout", "head"):
        prefix = name + "."
        weights = {
            key[len(prefix):]: value for key, value in checkpoint["model"].items()
            if key.startswith(prefix)
        }
        getattr(model, name).load_state_dict(weights, strict=True)
    task.transform = TargetTransform(**state["transform"])
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"init_from": str(path), "init_from_sha256": digest}
