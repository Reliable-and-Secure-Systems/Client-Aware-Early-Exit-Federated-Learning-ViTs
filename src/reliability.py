"""Parameter-fault reliability utilities for the multi-exit ViT experiment.

This module intentionally stays separate from adversarial-input robustness (FGSM/PGD).
It models transient single-bit upsets in FP32 model parameters and provides reliability
metrics for each early exit.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import random
import struct
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.func import functional_call


@dataclass(frozen=True)
class FaultSpec:
    parameter_name: str
    scalar_index: int
    bit_index: int
    bit_category: str

    def to_dict(self) -> dict:
        return asdict(self)


def bit_category(bit_index: int) -> str:
    """Classify a zero-based IEEE-754 FP32 bit index (LSB=0)."""
    bit_index = int(bit_index)
    if not 0 <= bit_index <= 31:
        raise ValueError(f"FP32 bit index must be in [0, 31], got {bit_index}")
    if bit_index == 31:
        return "sign"
    if 23 <= bit_index <= 30:
        return "exponent"
    return "mantissa"


def float32_to_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def bits_to_float32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0]


def flip_float32_bit(value: float, bit_index: int) -> float:
    """Return an FP32 value with exactly one selected bit toggled."""
    bit_index = int(bit_index)
    if not 0 <= bit_index <= 31:
        raise ValueError(f"FP32 bit index must be in [0, 31], got {bit_index}")
    return bits_to_float32(float32_to_bits(value) ^ (1 << bit_index))


def _known_vit_parameter_is_active(name: str, max_exit: int) -> Optional[bool]:
    """Return True/False for known ViT parameter names, None for generic modules."""
    if name.startswith("backbone.blocks."):
        try:
            return int(name.split(".")[2]) <= max_exit
        except (IndexError, ValueError):
            return False
    if name.startswith("blocks."):
        try:
            return int(name.split(".")[1]) <= max_exit
        except (IndexError, ValueError):
            return False
    if name.startswith("exit_heads."):
        try:
            return int(name.split(".")[1]) <= max_exit
        except (IndexError, ValueError):
            return False
    if name.startswith("backbone."):
        # _forward_features_start() uses these shared embedding parameters.
        active_prefixes = (
            "backbone.patch_embed.",
            "backbone.cls_token",
            "backbone.pos_embed",
            "backbone.reg_token",
            "backbone.norm_pre.",
        )
        return name.startswith(active_prefixes)
    return None


def active_parameter_names(model: torch.nn.Module, max_exit: int) -> set[str]:
    """Find FP32 parameters executed by forward_until_exit(..., max_exit)."""
    max_exit = int(max_exit)
    covered = None
    if hasattr(model, "covered_parameter_names"):
        try:
            covered = set(model.covered_parameter_names(max_exit))
        except Exception:
            covered = None

    names: set[str] = set()
    for name, param in model.named_parameters():
        if param.dtype != torch.float32 or param.numel() == 0:
            continue
        known = _known_vit_parameter_is_active(name, max_exit)
        if known is True:
            names.add(name)
        elif known is False:
            continue
        elif covered is None or name in covered:
            names.add(name)
    return names


def sample_fault_spec(
    model: torch.nn.Module,
    max_exit: int,
    rng: random.Random,
    *,
    trainable_only: bool = False,
) -> FaultSpec:
    """Sample one FP32 parameter scalar and one of its 32 bits."""
    active = active_parameter_names(model, max_exit)
    candidates = [
        (name, p)
        for name, p in model.named_parameters()
        if name in active
        and p.dtype == torch.float32
        and p.numel() > 0
        and (p.requires_grad or not trainable_only)
    ]
    if not candidates:
        raise RuntimeError(f"No active FP32 parameters available for exit {max_exit + 1}")

    # Model a uniformly random SEU over the active FP32 parameter memory.
    # Each scalar contributes 32 equally likely storage bits, so selecting a
    # scalar uniformly across the concatenated active parameter space and then
    # a bit uniformly in [0, 31] gives every active parameter bit equal
    # probability. Sampling tensors uniformly would over-sample small tensors
    # such as LayerNorm/bias parameters.
    total_scalars = sum(param.numel() for _, param in candidates)
    global_scalar_index = rng.randrange(total_scalars)

    offset = 0
    name = None
    param = None
    scalar_index = None
    for candidate_name, candidate_param in candidates:
        next_offset = offset + candidate_param.numel()
        if global_scalar_index < next_offset:
            name = candidate_name
            param = candidate_param
            scalar_index = global_scalar_index - offset
            break
        offset = next_offset

    if name is None or param is None or scalar_index is None:
        raise RuntimeError("Failed to map sampled scalar index to an active parameter")

    bit_index = rng.randrange(32)
    return FaultSpec(
        parameter_name=name,
        scalar_index=int(scalar_index),
        bit_index=bit_index,
        bit_category=bit_category(bit_index),
    )


def flip_fp32_tensor_bit(
    tensor: torch.Tensor,
    scalar_index: int,
    bit_index: int,
) -> Tuple[torch.Tensor, int, int]:
    """Clone an FP32 tensor and toggle exactly one raw IEEE-754 bit.

    The XOR is performed through an int32 view, so NaN/Inf payloads are not
    canonicalized through a Python float conversion.
    """
    if tensor.dtype != torch.float32:
        raise TypeError(f"Fault injection expects FP32 tensor, got {tensor.dtype}")
    scalar_index = int(scalar_index)
    bit_index = int(bit_index)
    if not 0 <= scalar_index < tensor.numel():
        raise IndexError(f"scalar_index {scalar_index} out of bounds for {tensor.numel()} elements")
    if not 0 <= bit_index <= 31:
        raise ValueError(f"FP32 bit index must be in [0, 31], got {bit_index}")

    fault_copy = tensor.detach().clone()
    int_view = fault_copy.view(torch.int32).reshape(-1)
    clean_signed = int(int_view[scalar_index].item())
    clean_bits = clean_signed & 0xFFFFFFFF
    mask_signed = -(1 << 31) if bit_index == 31 else (1 << bit_index)
    int_view[scalar_index] = int_view[scalar_index] ^ mask_signed
    faulty_bits = int(int_view[scalar_index].item()) & 0xFFFFFFFF
    return fault_copy, clean_bits, faulty_bits


def _faulted_parameter_tensor(
    parameter: torch.Tensor,
    scalar_index: int,
    bit_index: int,
    *,
    straight_through: bool,
) -> Tuple[torch.Tensor, float, float, int, int]:
    fault_copy, clean_bits, faulty_bits = flip_fp32_tensor_bit(
        parameter, scalar_index, bit_index
    )
    clean_value = float(parameter.detach().reshape(-1)[int(scalar_index)].cpu().item())
    faulty_value = float(fault_copy.reshape(-1)[int(scalar_index)].cpu().item())

    if straight_through:
        # Forward uses fault_copy, while d/d(parameter) remains the identity.
        replacement = parameter + (fault_copy - parameter.detach())
    else:
        replacement = fault_copy
    return replacement, clean_value, faulty_value, clean_bits, faulty_bits


def functional_faulted_forward_until_exit(
    model: torch.nn.Module,
    images: torch.Tensor,
    max_exit: int,
    fault: FaultSpec,
    *,
    straight_through: bool = False,
):
    """Stateless faulted forward; the clean model is never mutated."""
    params = dict(model.named_parameters())
    if fault.parameter_name not in params:
        raise KeyError(f"Parameter {fault.parameter_name!r} not present in model")

    replacement, clean_value, faulty_value, clean_bits, faulty_bits = _faulted_parameter_tensor(
        params[fault.parameter_name],
        fault.scalar_index,
        fault.bit_index,
        straight_through=straight_through,
    )

    faulted_params = dict(params)
    faulted_params[fault.parameter_name] = replacement
    buffers = dict(model.named_buffers())

    outputs = functional_call(
        model,
        (faulted_params, buffers),
        (images,),
        {"max_exit": int(max_exit)},
        strict=False,
        tie_weights=False,
    )
    info = fault.to_dict()
    info["clean_value"] = clean_value
    info["faulty_value"] = faulty_value
    info["clean_bits_hex"] = f"0x{clean_bits:08x}"
    info["faulty_bits_hex"] = f"0x{faulty_bits:08x}"
    info["faulty_value_finite"] = bool(math.isfinite(faulty_value))
    return outputs, info


def classification_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross entropy for hard labels or MixUp/CutMix soft labels."""
    if targets.dim() == 2:
        log_probs = F.log_softmax(logits, dim=-1)
        return -(targets * log_probs).sum(dim=-1).mean()
    return F.cross_entropy(logits, targets)


def consistency_kl(faulty_logits: torch.Tensor, clean_logits: torch.Tensor) -> torch.Tensor:
    return F.kl_div(
        F.log_softmax(faulty_logits, dim=-1),
        F.softmax(clean_logits.detach(), dim=-1),
        reduction="batchmean",
    )


def _accuracy_for_forward(
    model: torch.nn.Module,
    dataloader,
    device,
    max_exit: int,
    *,
    fault: Optional[FaultSpec] = None,
    max_batches: int = 0,
) -> Tuple[float, int]:
    correct = 0
    total = 0
    nonfinite_batches = 0

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(dataloader):
            if max_batches > 0 and batch_idx >= max_batches:
                break
            images, labels = images.to(device), labels.to(device)
            if fault is None:
                outputs = model.forward_until_exit(images, max_exit=max_exit)
            else:
                outputs, _ = functional_faulted_forward_until_exit(
                    model,
                    images,
                    max_exit=max_exit,
                    fault=fault,
                    straight_through=False,
                )
            logits = outputs[-1]
            total += labels.size(0)
            if not torch.isfinite(logits).all():
                nonfinite_batches += 1
                # Non-finite output is treated as a catastrophic wrong batch.
                continue
            predicted = logits.argmax(dim=1)
            correct += predicted.eq(labels).sum().item()

    accuracy = 100.0 * correct / total if total > 0 else 0.0
    return float(accuracy), int(nonfinite_batches)


def evaluate_model_reliability(
    model: torch.nn.Module,
    dataloader,
    device,
    *,
    fault_trials: int = 20,
    failure_drop_pp: float = 5.0,
    seed: int = 42,
    max_batches: int = 0,
) -> Dict[str, dict]:
    """Evaluate clean/faulty accuracy independently at every exit."""
    model.eval()
    depth = int(model.depth)
    results: Dict[str, dict] = {}

    for exit_number in range(1, depth + 1):
        max_exit = exit_number - 1
        clean_accuracy, clean_nonfinite = _accuracy_for_forward(
            model, dataloader, device, max_exit, fault=None, max_batches=max_batches
        )

        faulty_accuracies = []
        trial_records = []
        failures = 0
        catastrophic = 0

        for trial_idx in range(int(fault_trials)):
            trial_seed = int(seed) + exit_number * 100_003 + trial_idx
            rng = random.Random(trial_seed)
            fault = sample_fault_spec(model, max_exit=max_exit, rng=rng, trainable_only=False)
            faulty_accuracy, nonfinite_batches = _accuracy_for_forward(
                model,
                dataloader,
                device,
                max_exit,
                fault=fault,
                max_batches=max_batches,
            )
            drop = clean_accuracy - faulty_accuracy
            failed = drop > float(failure_drop_pp)
            failures += int(failed)
            catastrophic += int(nonfinite_batches > 0)
            faulty_accuracies.append(faulty_accuracy)
            trial_records.append(
                {
                    "trial": trial_idx,
                    "seed": trial_seed,
                    **fault.to_dict(),
                    "faulty_accuracy": faulty_accuracy,
                    "accuracy_drop_pp": drop,
                    "failed": bool(failed),
                    "nonfinite_batches": int(nonfinite_batches),
                }
            )

        n = len(faulty_accuracies)
        mean_faulty = sum(faulty_accuracies) / n if n else clean_accuracy
        variance = (
            sum((value - mean_faulty) ** 2 for value in faulty_accuracies) / n
            if n
            else 0.0
        )
        std_faulty = math.sqrt(variance)

        results[f"exit_{exit_number}"] = {
            "exit": exit_number,
            "clean_accuracy": float(clean_accuracy),
            "mean_faulty_accuracy": float(mean_faulty),
            "std_faulty_accuracy": float(std_faulty),
            "accuracy_drop": float(clean_accuracy - mean_faulty),
            "failure_rate": float(failures / n) if n else 0.0,
            "failure_rate_percent": float(100.0 * failures / n) if n else 0.0,
            "catastrophic_trial_rate": float(catastrophic / n) if n else 0.0,
            "number_of_fault_trials": int(n),
            "failure_threshold_pp": float(failure_drop_pp),
            "clean_nonfinite_batches": int(clean_nonfinite),
            "trials": trial_records,
        }

    return results


def select_best_reliable_exit(
    exit_results: Dict[str, dict],
    *,
    tolerance_pp: float,
    depth: int,
) -> dict:
    """Choose the shallowest exit within tolerance of the best faulty accuracy."""
    candidates = []
    for exit_number in range(1, int(depth) + 1):
        metrics = exit_results.get(f"exit_{exit_number}")
        if not metrics:
            continue
        score = float(metrics.get("mean_faulty_accuracy", float("-inf")))
        if math.isfinite(score):
            candidates.append((exit_number, score, metrics))
    if not candidates:
        raise ValueError("No finite per-exit reliability results available")

    best_faulty_accuracy = max(score for _, score, _ in candidates)
    acceptable = [
        item for item in candidates
        if item[1] >= best_faulty_accuracy - float(tolerance_pp)
    ]
    selected_exit, _, metrics = min(acceptable, key=lambda item: item[0])

    return {
        "selected_exit": int(selected_exit),
        "clean_accuracy": float(metrics["clean_accuracy"]),
        "faulty_accuracy": float(metrics["mean_faulty_accuracy"]),
        "accuracy_drop": float(metrics["accuracy_drop"]),
        "failure_rate": float(metrics["failure_rate"]),
        "failure_rate_percent": float(metrics["failure_rate_percent"]),
        "compute_saved_percent": float((1.0 - selected_exit / float(depth)) * 100.0),
        "compute_saving_basis": "depth_based_proxy_not_measured_flops",
        "reliability_tolerance_pp": float(tolerance_pp),
        "best_mean_faulty_accuracy": float(best_faulty_accuracy),
    }
