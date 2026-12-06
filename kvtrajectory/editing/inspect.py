from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open


def _tensor_summary(tensor: torch.Tensor, sample_elements: int = 32768) -> dict[str, Any]:
    flat = tensor.detach().reshape(-1)
    if flat.numel() > sample_elements:
        stride = max(1, flat.numel() // sample_elements)
        flat = flat[::stride][:sample_elements]
    values = flat.float().cpu()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "sample_mean": float(values.mean().item()),
        "sample_std": float(values.std().item()) if values.numel() > 1 else 0.0,
        "sample_abs_max": float(values.abs().max().item()),
        "sample_l2": float(torch.linalg.vector_norm(values).item()),
    }


def inspect_local_checkpoint(path: str, max_tensors: int = 128) -> dict[str, Any]:
    root = Path(path)
    if not root.exists():
        return {"checkpoint": path, "available_locally": False}
    config = {}
    for config_name in ("config.json", "adapter_config.json"):
        candidate = root / config_name
        if candidate.exists():
            with candidate.open("r", encoding="utf-8") as handle:
                config[config_name] = json.load(handle)
    tensor_files = sorted(root.glob("*.safetensors"))
    if not tensor_files:
        tensor_files = sorted(root.glob("**/*.safetensors"))
    summaries: dict[str, Any] = {}
    for tensor_file in tensor_files:
        with safe_open(tensor_file, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if len(summaries) >= max_tensors:
                    break
                summaries[key] = _tensor_summary(handle.get_tensor(key))
        if len(summaries) >= max_tensors:
            break
    return {
        "checkpoint": str(root.resolve()),
        "available_locally": True,
        "configs": config,
        "tensor_file_count": len(tensor_files),
        "tensor_summaries": summaries,
        "truncated": len(summaries) >= max_tensors,
    }


_LORA_FACTOR_PATTERN = re.compile(
    r"^(?P<module>.+)\.lora_(?P<factor>[AB])(?:\.[^.]+)?\.weight$"
)


def _pattern_value(pattern: Any, module: str, default: Any) -> Any:
    if not isinstance(pattern, dict):
        return default
    matches = [
        (len(str(key)), value)
        for key, value in pattern.items()
        if module == str(key) or module.endswith("." + str(key))
    ]
    return max(matches, default=(0, default), key=lambda item: item[0])[1]


def _adapter_modules(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load paired LoRA factors and their PEFT scaling for each adapted module."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {root}")
    config: dict[str, Any] = {}
    config_path = root / "adapter_config.json"
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
    preferred = root / "adapter_model.safetensors"
    files = [preferred] if preferred.exists() else sorted(root.glob("*adapter*.safetensors"))
    factors: dict[str, dict[str, torch.Tensor]] = {}
    for tensor_file in files:
        with safe_open(tensor_file, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                match = _LORA_FACTOR_PATTERN.match(key)
                if match:
                    factors.setdefault(match.group("module"), {})[
                        match.group("factor")
                    ] = handle.get_tensor(key).float()

    modules: dict[str, dict[str, Any]] = {}
    for module, pair in factors.items():
        if set(pair) != {"A", "B"}:
            raise ValueError(
                f"Incomplete LoRA factors for {module}: found {sorted(pair)}"
            )
        rank = int(pair["A"].shape[0])
        if pair["B"].shape[1] != rank:
            raise ValueError(f"Incompatible LoRA factor shapes for {module}")
        configured_rank = int(
            _pattern_value(config.get("rank_pattern"), module, config.get("r", rank))
        )
        if configured_rank != rank:
            raise ValueError(
                f"LoRA rank mismatch for {module}: tensor={rank}, config={configured_rank}"
            )
        alpha = float(
            _pattern_value(
                config.get("alpha_pattern"),
                module,
                config.get("lora_alpha", rank),
            )
        )
        scaling = alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)
        modules[module] = {
            "A": pair["A"],
            "B": pair["B"],
            "rank": rank,
            "alpha": alpha,
            "scaling": scaling,
        }
    return modules


def _effective_norm_sq(module: dict[str, Any]) -> float:
    a = module["A"].double()
    b = module["B"].double()
    value = torch.trace((b.T @ b) @ (a @ a.T))
    return max(0.0, float(value.item()) * float(module["scaling"]) ** 2)


def _effective_inner(left: dict[str, Any], right: dict[str, Any]) -> float:
    a_left = left["A"].double()
    b_left = left["B"].double()
    a_right = right["A"].double()
    b_right = right["B"].double()
    value = torch.trace((b_left.T @ b_right) @ (a_right @ a_left.T))
    return float(value.item()) * float(left["scaling"]) * float(right["scaling"])


def _effective_mean(module: dict[str, Any]) -> float:
    a = module["A"].double()
    b = module["B"].double()
    total = float(module["scaling"]) * float((b.sum(dim=0) @ a.sum(dim=1)).item())
    return total / (b.shape[0] * a.shape[1])


def inspect_adapter_transition(
    previous_checkpoint: str,
    current_checkpoint: str,
    *,
    max_tensors: int = 64,
) -> dict[str, Any]:
    """Summarize a LoRA transition without exposing a future large-model checkpoint.

    The dense base model contains no adapter tensors.  For a base-to-first-checkpoint
    transition its missing adapter is therefore treated as an all-zero adapter with
    the shapes found in the current checkpoint.
    """
    previous = _adapter_modules(previous_checkpoint)
    current = _adapter_modules(current_checkpoint)
    keys = sorted(set(previous) | set(current))
    if not keys:
        raise ValueError(
            "No paired LoRA modules were found in either transition endpoint: "
            f"{previous_checkpoint} -> {current_checkpoint}"
        )

    ranked: list[tuple[float, str, dict[str, Any]]] = []
    total_delta_sq = 0.0
    total_current_sq = 0.0
    for key in keys:
        before = previous.get(key)
        after = current.get(key)
        reference = after or before
        assert reference is not None
        shape = [reference["B"].shape[0], reference["A"].shape[1]]
        if before is not None:
            before_shape = [before["B"].shape[0], before["A"].shape[1]]
            if before_shape != shape:
                raise ValueError(
                    f"Effective LoRA shape changed for {key}: {before_shape} != {shape}"
                )
        before_sq = _effective_norm_sq(before) if before is not None else 0.0
        after_sq = _effective_norm_sq(after) if after is not None else 0.0
        inner = (
            _effective_inner(before, after)
            if before is not None and after is not None
            else 0.0
        )
        delta_sq = max(0.0, before_sq + after_sq - 2.0 * inner)
        before_norm = math.sqrt(before_sq)
        after_norm = math.sqrt(after_sq)
        delta_norm = math.sqrt(delta_sq)
        total_delta_sq += delta_sq
        total_current_sq += after_sq
        cosine = inner / (before_norm * after_norm) if before_norm and after_norm else 0.0
        before_mean = _effective_mean(before) if before is not None else 0.0
        after_mean = _effective_mean(after) if after is not None else 0.0
        delta_mean = after_mean - before_mean
        numel = shape[0] * shape[1]
        delta_variance = max(0.0, delta_sq / numel - delta_mean**2)
        entry = {
            "shape": shape,
            "previous_l2": before_norm,
            "current_l2": after_norm,
            "delta_l2": delta_norm,
            "relative_delta_l2": delta_norm / max(before_norm, 1e-12),
            "endpoint_cosine": cosine,
            "previous_rank": before["rank"] if before is not None else 0,
            "current_rank": after["rank"] if after is not None else 0,
            "previous_scaling": before["scaling"] if before is not None else 0.0,
            "current_scaling": after["scaling"] if after is not None else 0.0,
            "delta": {
                "mean": delta_mean,
                "std": math.sqrt(delta_variance),
                "rms": delta_norm / math.sqrt(numel),
                "l2": delta_norm,
            },
        }
        ranked.append((delta_norm, key, entry))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected = ranked[:max_tensors]
    return {
        "previous_checkpoint": str(Path(previous_checkpoint).resolve()),
        "current_checkpoint": str(Path(current_checkpoint).resolve()),
        "previous_is_dense_base": not bool(previous),
        "tensor_count": len(keys),
        "reported_tensor_count": len(selected),
        "global_delta_l2": total_delta_sq**0.5,
        "global_current_l2": total_current_sq**0.5,
        "top_tensor_deltas": {key: entry for _, key, entry in selected},
        "representation": "effective_merged_lora_update=(lora_alpha/r)*B@A",
        "selection": (
            "largest exact effective dense LoRA delta L2; norms, cosine, mean, and "
            "standard deviation are computed without materializing the dense matrices"
        ),
    }


def inspect_loaded_parameters(
    model: Any, parameter_names: list[str], sample_elements: int = 32768
) -> dict[str, Any]:
    parameters = dict(model.named_parameters())
    result = {}
    for name in parameter_names:
        if name in parameters:
            result[name] = _tensor_summary(parameters[name], sample_elements=sample_elements)
    return result

