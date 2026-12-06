from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from kvtrajectory.config import load_yaml, save_resolved_config
from kvtrajectory.io import atomic_json_dump, seed_everything
from kvtrajectory.kv import KVCorpus
from kvtrajectory.ridge import accumulate_normal_equations, fit_ridge, r2_score, solve_normal_equations


@dataclass
class MapperConfig:
    source_kv: str
    target_kv: str
    output_dir: str
    alpha: float = 0.01
    probe_alpha: float = 1e-4
    top_k: int = 4
    probe_tokens: int = 2048
    fit_tokens: int | None = 32768
    validation_fraction: float = 0.1
    device: str = "cpu"
    solve_dtype: str = "float32"
    seed: int = 42
    overwrite: bool = False

    @classmethod
    def from_yaml(cls, path: str) -> "MapperConfig":
        raw = load_yaml(path)
        if "mapper" in raw:
            raw = raw["mapper"]
        return cls(**raw)


def _dtype(name: str) -> torch.dtype:
    supported = {"float32": torch.float32, "float64": torch.float64}
    if name not in supported:
        raise ValueError(f"solve_dtype must be one of {sorted(supported)}")
    return supported[name]


def _train_validation(x: torch.Tensor, y: torch.Tensor, fraction: float) -> tuple[torch.Tensor, ...]:
    if not 0 < fraction < 0.5:
        raise ValueError("validation_fraction must be in (0, 0.5)")
    boundary = max(1, min(x.shape[0] - 1, int(x.shape[0] * (1 - fraction))))
    return x[:boundary], y[:boundary], x[boundary:], y[boundary:]


def probe_layer_pairs(
    source: KVCorpus,
    target: KVCorpus,
    *,
    kind: str,
    max_tokens: int,
    alpha: float,
    validation_fraction: float,
    device: str,
    dtype: torch.dtype,
) -> np.ndarray:
    """Fit corresponding-head single-layer probes and return head-averaged held-out R2."""
    source.validate_aligned(target)
    source_layers = [source.load_layer(kind, layer, max_tokens) for layer in range(source.num_layers)]
    result = np.full((source.num_layers, target.num_layers), np.nan, dtype=np.float32)
    for target_layer in range(target.num_layers):
        y_all = target.load_layer(kind, target_layer, max_tokens)
        for source_layer, x_all in enumerate(source_layers):
            token_count = min(x_all.shape[0], y_all.shape[0])
            head_scores: list[float] = []
            for head in range(x_all.shape[1]):
                x_train, y_train, x_val, y_val = _train_validation(
                    x_all[:token_count, head], y_all[:token_count, head], validation_fraction
                )
                solution = fit_ridge(
                    x_train,
                    y_train,
                    alpha=alpha,
                    dtype=dtype,
                    device=device,
                )
                prediction = solution.predict(x_val.to(device=device, dtype=dtype)).cpu()
                head_scores.append(r2_score(y_val, prediction))
            result[source_layer, target_layer] = float(np.nanmean(head_scores))
    return result


def _stream_batches(
    source: KVCorpus,
    target: KVCorpus,
    kind: str,
    selected: list[int],
    target_layer: int,
    max_tokens: int | None,
    validation_fraction: float,
    train: bool,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    for source_tensor, target_tensor in source.iter_aligned_layers(
        target, kind, selected, target_layer, max_tokens=max_tokens
    ):
        boundary = max(
            1,
            min(
                source_tensor.shape[0] - 1,
                int(source_tensor.shape[0] * (1 - validation_fraction)),
            ),
        )
        section = slice(0, boundary) if train else slice(boundary, None)
        x = source_tensor[section].reshape(source_tensor[section].shape[0], -1)
        y = target_tensor[section].reshape(target_tensor[section].shape[0], -1)
        if x.shape[0]:
            yield x, y


def _heldout_r2(
    batches: Iterator[tuple[torch.Tensor, torch.Tensor]],
    weight: torch.Tensor,
    bias: torch.Tensor,
    device: str,
    dtype: torch.dtype,
) -> float:
    residual = torch.zeros((), dtype=torch.float64)
    total = torch.zeros((), dtype=torch.float64)
    sum_y: torch.Tensor | None = None
    sum_y2: torch.Tensor | None = None
    count = 0
    weight = weight.to(device=device, dtype=dtype)
    bias = bias.to(device=device, dtype=dtype)
    for x, y in batches:
        x = x.to(device=device, dtype=dtype)
        y = y.to(device=device, dtype=dtype)
        prediction = x @ weight + bias
        residual += torch.sum((y - prediction) ** 2).double().cpu()
        y_cpu = y.double().cpu()
        sum_y = y_cpu.sum(0) if sum_y is None else sum_y + y_cpu.sum(0)
        sum_y2 = (y_cpu**2).sum(0) if sum_y2 is None else sum_y2 + (y_cpu**2).sum(0)
        count += y.shape[0]
    if not count or sum_y is None or sum_y2 is None:
        return float("nan")
    centered = (sum_y2 - (sum_y**2) / count).sum()
    return float((1 - residual / centered).item()) if centered > 0 else float("nan")


def fit_mapper(config: MapperConfig) -> dict:
    seed_everything(config.seed)
    output = Path(config.output_dir)
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and not config.overwrite:
        raise FileExistsError(f"Refusing to overwrite mapper: {output}")
    output.mkdir(parents=True, exist_ok=True)
    save_resolved_config(config, output / "resolved_config.yaml")
    source, target = KVCorpus(config.source_kv), KVCorpus(config.target_kv)
    source.validate_aligned(target)
    source_heads = int(source.manifest["num_key_value_heads"])
    target_heads = int(target.manifest["num_key_value_heads"])
    source_head_dim = int(source.manifest["head_dim"])
    target_head_dim = int(target.manifest["head_dim"])
    if source_heads != target_heads or source_head_dim != target_head_dim:
        raise ValueError(
            "Matched-KV experiment required, got "
            f"source={source_heads}x{source_head_dim} and "
            f"target={target_heads}x{target_head_dim}"
        )
    dtype = _dtype(config.solve_dtype)
    probe_k = probe_layer_pairs(
        source,
        target,
        kind="k",
        max_tokens=config.probe_tokens,
        alpha=config.probe_alpha,
        validation_fraction=config.validation_fraction,
        device=config.device,
        dtype=dtype,
    )
    probe_v = probe_layer_pairs(
        source,
        target,
        kind="v",
        max_tokens=config.probe_tokens,
        alpha=config.probe_alpha,
        validation_fraction=config.validation_fraction,
        device=config.device,
        dtype=dtype,
    )
    np.savez_compressed(output / "single_source_probes.npz", key_r2=probe_k, value_r2=probe_v)
    layer_entries: list[dict] = []
    score = np.nanmean(np.stack((probe_k, probe_v)), axis=0)
    top_k = min(config.top_k, source.num_layers)
    for target_layer in range(target.num_layers):
        selected = np.argsort(score[:, target_layer])[-top_k:][::-1].astype(int).tolist()
        tensors: dict[str, torch.Tensor] = {}
        metrics: dict[str, float] = {}
        samples: dict[str, int] = {}
        for kind in ("k", "v"):
            stats = accumulate_normal_equations(
                _stream_batches(
                    source,
                    target,
                    kind,
                    selected,
                    target_layer,
                    config.fit_tokens,
                    config.validation_fraction,
                    train=True,
                ),
                dtype=dtype,
                device=config.device,
            )
            solution = solve_normal_equations(stats, alpha=config.alpha)
            metrics[f"{kind}_heldout_r2"] = _heldout_r2(
                _stream_batches(
                    source,
                    target,
                    kind,
                    selected,
                    target_layer,
                    config.fit_tokens,
                    config.validation_fraction,
                    train=False,
                ),
                solution.weight,
                solution.bias,
                config.device,
                dtype,
            )
            samples[kind] = solution.n_samples
            tensors[f"{kind}_weight"] = solution.weight.float().cpu().contiguous()
            tensors[f"{kind}_bias"] = solution.bias.float().cpu().contiguous()
        filename = f"layer_{target_layer:03d}.safetensors"
        save_file(tensors, output / filename)
        layer_entries.append(
            {
                "target_layer": target_layer,
                "selected_source_layers": selected,
                "probe_scores": [float(score[layer, target_layer]) for layer in selected],
                "metrics": metrics,
                "train_samples": samples,
                "file": filename,
            }
        )
    manifest = {
        "format_version": 1,
        "source_kv": str(Path(config.source_kv).resolve()),
        "target_kv": str(Path(config.target_kv).resolve()),
        "source_layers": source.num_layers,
        "target_layers": target.num_layers,
        "block_width": source.block_width,
        "top_k": top_k,
        "alpha": config.alpha,
        "probe_alpha": config.probe_alpha,
        "layers": layer_entries,
        "config": asdict(config),
    }
    atomic_json_dump(manifest, manifest_path)
    return manifest


def load_mapper_layer(root: str | Path, layer: int) -> tuple[dict, dict[str, torch.Tensor]]:
    root = Path(root)
    with (root / "manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    entry = manifest["layers"][layer]
    return entry, load_file(root / entry["file"], device="cpu")

