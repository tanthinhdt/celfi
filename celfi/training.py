"""Fitting, inference and checkpoint serialization.

One procedure serves every partition. `fit_partition` either selects a
duration on an inner validation split (early stopping on BCE) or refits for a
fixed number of epochs -- never both, and it refuses a call that asks for
neither. The descriptor scaler is fitted on the fitting indices alone, so no
held-out or test record contributes to standardization.
"""

from dataclasses import dataclass
import copy
import math
import os
from pathlib import Path
import random

import numpy as np
import torch

from celfi.descriptors import DescriptorScaler
from celfi.schema import TOTAL


@dataclass(frozen=True)
class TrainingConfig:
    """The frozen optimizer and stopping settings."""

    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 32
    max_epochs: int = 100
    patience: int = 10
    min_delta: float = 0.0001
    gradient_clip: float = 1.0
    inner_fraction: float = 0.2

    def __post_init__(self):
        if any(not isinstance(n, int) or isinstance(n, bool) or n <= 0
               for n in (self.batch_size, self.max_epochs, self.patience)):
            raise ValueError("Batch size, epochs and patience must be positive integers")
        if (not all(math.isfinite(x) for x in (self.learning_rate, self.weight_decay,
                                               self.min_delta, self.gradient_clip, self.inner_fraction))
                or self.learning_rate <= 0 or self.weight_decay < 0
                or self.min_delta < 0 or self.gradient_clip <= 0
                or not 0 < self.inner_fraction < 1):
            raise ValueError("Invalid optimizer or stopping configuration")


def seed_everything(seed):
    """Seed every generator and demand deterministic kernels."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def batches(streams, values, missing, indices, device):
    """Pad one batch of ragged residue streams and move it to the device."""
    tensors, masks = {}, {}
    for key, arrays in streams.items():
        selected = [arrays[int(i)] for i in indices]
        padded = np.zeros((len(indices), max(map(len, selected)), selected[0].shape[1]), np.float32)
        valid = np.zeros(padded.shape[:2], bool)
        for j, array in enumerate(selected):
            padded[j, :len(array)] = array
            valid[j, :len(array)] = True
        tensors[key] = torch.as_tensor(padded, device=device)
        masks[key] = torch.as_tensor(valid, device=device)
    return (tensors, torch.as_tensor(values[indices], device=device), masks,
            torch.as_tensor(missing[indices], device=device))


@torch.inference_mode()
def predict(model, scaler, streams, descriptors, indices, device="cpu", batch_size=32):
    """Probabilities for the given row indices under a fitted scaler."""
    values, missing = scaler.transform(descriptors, names=scaler.names)
    model.eval()
    result = []
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        result.append(model(*batches(streams, values, missing, batch, device)).logits.sigmoid().cpu().numpy())
    return np.concatenate(result).astype(np.float64)


def fit_partition(streams, descriptors, names, labels, fitting, seed, model_factory,
                  validation=None, epochs=None, config=None, device="cpu"):
    """Fit one partition, either with early stopping or for a fixed duration.

    Returns `(model, scaler, record)`, where `record` carries the selected
    duration, the seed, the exact fitting and validation indices and the full
    per-epoch loss history.
    """
    cfg = config or TrainingConfig()
    fitting = np.asarray(fitting, dtype=int)
    validation = np.asarray([] if validation is None else validation, dtype=int)
    n = len(labels)
    if (not len(fitting) or fitting.ndim != 1 or validation.ndim != 1
            or len(set(fitting)) != len(fitting) or len(set(validation)) != len(validation)
            or np.intersect1d(fitting, validation).size
            or any(i < 0 or i >= n for i in [*fitting, *validation])
            or descriptors.shape != (n, TOTAL) or len(names) != TOTAL
            or not streams or any(len(v) != n for v in streams.values())
            or set(np.unique(labels)) != {0, 1} or set(np.unique(labels[fitting])) != {0, 1}):
        raise ValueError("Invalid fitting data or partitions")
    if bool(len(validation)) == (epochs is not None) or (
            epochs is not None and (type(epochs) is not int or epochs <= 0)):
        raise ValueError("Choose inner validation or fixed positive duration")
    if len(validation) and set(np.unique(labels[validation])) != {0, 1}:
        raise ValueError("Inner validation lacks a class")
    seed_everything(seed)
    model = model_factory().to(device)
    active = getattr(model, "active_streams", None)
    if active is not None and set(streams) != set(active):
        raise ValueError("Supplied streams differ from the model's active encoders")
    scaler = DescriptorScaler.fit(descriptors[fitting], names=names)
    values, missing = scaler.transform(descriptors, names=names)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(seed)
    history, best_loss, best_epoch, best_state, stale = [], math.inf, 0, None, 0
    for epoch in range(1, (epochs or cfg.max_epochs) + 1):
        model.train()
        order, total = rng.permutation(fitting), 0.
        for start in range(0, len(order), cfg.batch_size):
            ix = order[start:start + cfg.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(*batches(streams, values, missing, ix, device)).logits
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, torch.as_tensor(labels[ix], dtype=torch.float32, device=device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite fitting loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(ix)
        row = {"epoch": epoch, "fitting_bce": total / len(fitting)}
        if len(validation):
            model.eval()
            total = 0.
            with torch.inference_mode():
                for start in range(0, len(validation), cfg.batch_size):
                    ix = validation[start:start + cfg.batch_size]
                    logits = model(*batches(streams, values, missing, ix, device)).logits
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        logits, torch.as_tensor(labels[ix], dtype=torch.float32, device=device))
                    total += loss.item() * len(ix)
            val = total / len(validation)
            if not math.isfinite(val):
                raise FloatingPointError("Non-finite inner loss")
            row["validation_bce"] = val
            if val < best_loss - cfg.min_delta:
                best_loss, best_epoch, best_state, stale = val, epoch, copy.deepcopy(model.state_dict()), 0
            else:
                stale += 1
        history.append(row)
        if len(validation) and stale >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, scaler, {"selected_epochs": best_epoch if len(validation) else epochs, "seed": seed,
                           "fitting_indices": fitting.tolist(), "validation_indices": validation.tolist(),
                           "history": history}


def save(path, model, scaler, metadata):
    """Write a checkpoint carrying its own complete architecture specification."""
    with Path(path).open("xb") as stream:
        torch.save({"format": model.VARIANT, "specification": model.specification(),
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "scaler": scaler.to_dict(), "metadata": metadata}, stream)


def load(path, model_class, device="cpu"):
    """Load a checkpoint and refuse any architecture drift."""
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if obj["format"] != model_class.VARIANT:
        raise ValueError("Checkpoint belongs to a different architecture")
    model = model_class.from_specification(obj["specification"])
    model.load_state_dict(obj["state_dict"], strict=True)
    if model.specification() != obj["specification"]:
        raise ValueError("Loaded architecture differs from its saved specification")
    return model.to(device).eval(), DescriptorScaler.from_dict(obj["scaler"]), obj["metadata"]
