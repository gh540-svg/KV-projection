from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from kvtrajectory.config import load_yaml, save_resolved_config
from kvtrajectory.io import atomic_json_dump, seed_everything
from kvtrajectory.kv import KVCorpus
from kvtrajectory.ridge import fit_ridge, r2_score
from kvtrajectory.similarity import align_layer_block_rows


@dataclass
class FocusedMapperConfig:
    source_kv: str
    target_kv: str
    output_dir: str
    target_layers: list[int]
    top_k: int = 5
    alpha: float = 0.01
    probe_alpha: float = 1e-4
    probe_tokens: int | None = None
    fit_tokens: int | None = None
    validation_fraction: float = 0.2
    solve_dtype: str = "float64"
    fixed_selection_manifest: str | None = None
    seed: int = 42
    overwrite: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "FocusedMapperConfig":
        raw = load_yaml(path)
        if "focused_mapper" in raw:
            raw = raw["focused_mapper"]
        return cls(**raw)


def _dtype(name: str) -> torch.dtype:
    supported = {"float32": torch.float32, "float64": torch.float64}
    if name not in supported:
        raise ValueError(f"solve_dtype must be one of {sorted(supported)}")
    return supported[name]


def _stored_layers(corpus: KVCorpus) -> list[int]:
    return [int(layer) for layer in corpus.manifest.get("stored_layers", range(corpus.num_layers))]


def _load_layer_shards(
    corpus: KVCorpus,
    kind: str,
    layer: int,
    shard_indices: list[int],
    max_tokens: int | None,
) -> torch.Tensor:
    key = f"{kind}_{layer:03d}"
    chunks: list[torch.Tensor] = []
    consumed = 0
    for index in shard_indices:
        shard = corpus.manifest["shards"][index]
        with safe_open(corpus.root / shard["file"], framework="pt", device="cpu") as handle:
            if key not in handle.keys():
                raise KeyError(f"{key} was not stored in {corpus.root / shard['file']}")
            tensor = handle.get_tensor(key)
        if max_tokens is not None:
            tensor = tensor[: max(0, max_tokens - consumed)]
        if tensor.shape[0]:
            chunks.append(tensor)
            consumed += tensor.shape[0]
        if max_tokens is not None and consumed >= max_tokens:
            break
    if not chunks:
        raise ValueError(f"No tokens loaded for {kind} layer {layer}")
    return torch.cat(chunks, dim=0)


def _split_shards(corpus: KVCorpus, fraction: float) -> tuple[list[int], list[int]]:
    if not 0 < fraction < 0.5:
        raise ValueError("validation_fraction must be in (0, 0.5)")
    count = len(corpus.manifest["shards"])
    if count < 2:
        raise ValueError("Prompt-level validation requires at least two KV shards")
    boundary = max(1, min(count - 1, int(count * (1 - fraction))))
    return list(range(boundary)), list(range(boundary, count))


def _probe_scores(
    source: KVCorpus,
    target: KVCorpus,
    source_layers: list[int],
    target_layers: list[int],
    train_indices: list[int],
    validation_indices: list[int],
    config: FocusedMapperConfig,
    dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    results: dict[str, np.ndarray] = {
        kind: np.full((len(source_layers), len(target_layers)), np.nan, dtype=np.float32)
        for kind in ("k", "v")
    }
    for kind in ("k", "v"):
        for target_offset, target_layer in enumerate(target_layers):
            y_train = _load_layer_shards(
                target, kind, target_layer, train_indices, config.probe_tokens
            )
            y_validation = _load_layer_shards(
                target, kind, target_layer, validation_indices, config.probe_tokens
            )
            for source_offset, source_layer in enumerate(source_layers):
                x_train = _load_layer_shards(
                    source, kind, source_layer, train_indices, config.probe_tokens
                )
                x_validation = _load_layer_shards(
                    source, kind, source_layer, validation_indices, config.probe_tokens
                )
                head_scores: list[float] = []
                for head in range(x_train.shape[1]):
                    solution = fit_ridge(
                        x_train[:, head],
                        y_train[:, head],
                        alpha=config.probe_alpha,
                        dtype=dtype,
                        device="cpu",
                    )
                    prediction = solution.predict(
                        x_validation[:, head].to(dtype=dtype)
                    ).cpu()
                    head_scores.append(r2_score(y_validation[:, head], prediction))
                results[kind][source_offset, target_offset] = float(
                    np.nanmean(head_scores)
                )
    return results["k"], results["v"]


def _load_fixed_selection(
    path: str | Path,
    target_layers: list[int],
) -> dict[int, list[int]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    selected = {
        int(entry["target_layer"]): [int(layer) for layer in entry["selected_source_layers"]]
        for entry in manifest["layers"]
    }
    missing = [layer for layer in target_layers if layer not in selected]
    if missing:
        raise ValueError(f"Fixed selection manifest is missing target layers: {missing}")
    return {layer: selected[layer] for layer in target_layers}


def fit_focused_mapper(config: FocusedMapperConfig) -> dict[str, Any]:
    """Fit one structured K projection and one V projection for a checkpoint pair."""
    seed_everything(config.seed)
    output = Path(config.output_dir)
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and not config.overwrite:
        raise FileExistsError(f"Refusing to overwrite focused mapper: {output}")
    output.mkdir(parents=True, exist_ok=True)
    save_resolved_config(config, output / "resolved_config.yaml")

    source = KVCorpus(config.source_kv)
    target = KVCorpus(config.target_kv)
    source.validate_aligned(target)
    source_heads = int(source.manifest["num_key_value_heads"])
    target_heads = int(target.manifest["num_key_value_heads"])
    source_dim = int(source.manifest["head_dim"])
    target_dim = int(target.manifest["head_dim"])
    if source_heads != target_heads or source_dim != target_dim:
        raise ValueError(
            "Focused matched-KV mapping requires equal head count and dimension: "
            f"source={source_heads}x{source_dim}, target={target_heads}x{target_dim}"
        )
    target_layers = [int(layer) for layer in config.target_layers]
    available_targets = set(_stored_layers(target))
    missing_targets = [layer for layer in target_layers if layer not in available_targets]
    if missing_targets:
        raise ValueError(f"Target KV corpus is missing layers: {missing_targets}")
    source_layers = _stored_layers(source)
    train_indices, validation_indices = _split_shards(source, config.validation_fraction)
    dtype = _dtype(config.solve_dtype)

    probe_k: np.ndarray | None = None
    probe_v: np.ndarray | None = None
    if config.fixed_selection_manifest:
        selections = _load_fixed_selection(config.fixed_selection_manifest, target_layers)
        unavailable = sorted(
            {
                layer
                for selected in selections.values()
                for layer in selected
                if layer not in set(source_layers)
            }
        )
        if unavailable:
            raise ValueError(f"Source KV corpus is missing fixed selected layers: {unavailable}")
    else:
        probe_k, probe_v = _probe_scores(
            source,
            target,
            source_layers,
            target_layers,
            train_indices,
            validation_indices,
            config,
            dtype,
        )
        joint = np.nanmean(np.stack((probe_k, probe_v)), axis=0)
        top_k = min(config.top_k, len(source_layers))
        selections = {}
        for target_offset, target_layer in enumerate(target_layers):
            offsets = np.argsort(joint[:, target_offset])[-top_k:][::-1]
            selections[target_layer] = [source_layers[int(offset)] for offset in offsets]
        np.savez_compressed(
            output / "single_source_probes.npz",
            source_layers=np.asarray(source_layers),
            target_layers=np.asarray(target_layers),
            key_r2=probe_k,
            value_r2=probe_v,
        )

    block_width = source_heads * source_dim
    global_weights = {
        kind: torch.zeros(
            (source.num_layers * block_width, len(target_layers) * block_width),
            dtype=torch.float32,
        )
        for kind in ("k", "v")
    }
    global_biases = {
        kind: torch.zeros(len(target_layers) * block_width, dtype=torch.float32)
        for kind in ("k", "v")
    }
    layer_entries: list[dict[str, Any]] = []
    for target_offset, target_layer in enumerate(target_layers):
        selected = selections[target_layer]
        entry: dict[str, Any] = {
            "target_layer": target_layer,
            "selected_source_layers": selected,
            "metrics": {},
            "train_samples": {},
        }
        output_slice = slice(target_offset * block_width, (target_offset + 1) * block_width)
        for kind in ("k", "v"):
            x_train = torch.cat(
                [
                    _load_layer_shards(
                        source, kind, layer, train_indices, config.fit_tokens
                    )
                    for layer in selected
                ],
                dim=-2,
            ).flatten(1)
            y_train = _load_layer_shards(
                target, kind, target_layer, train_indices, config.fit_tokens
            ).flatten(1)
            x_validation = torch.cat(
                [
                    _load_layer_shards(
                        source, kind, layer, validation_indices, config.fit_tokens
                    )
                    for layer in selected
                ],
                dim=-2,
            ).flatten(1)
            y_validation = _load_layer_shards(
                target, kind, target_layer, validation_indices, config.fit_tokens
            ).flatten(1)
            solution = fit_ridge(
                x_train,
                y_train,
                alpha=config.alpha,
                dtype=dtype,
                device="cpu",
            )
            prediction = solution.predict(x_validation.to(dtype=dtype)).cpu()
            entry["metrics"][f"{kind}_heldout_r2"] = r2_score(
                y_validation, prediction
            )
            entry["train_samples"][kind] = solution.n_samples
            global_weights[kind][:, output_slice] = align_layer_block_rows(
                solution.weight.float().cpu().contiguous(),
                selected,
                source.num_layers,
                block_width,
            )
            global_biases[kind][output_slice] = solution.bias.float().cpu()
        layer_entries.append(entry)

    projection_file = "projection.safetensors"
    save_file(
        {
            "k_weight": global_weights["k"].contiguous(),
            "k_bias": global_biases["k"].contiguous(),
            "v_weight": global_weights["v"].contiguous(),
            "v_bias": global_biases["v"].contiguous(),
        },
        output / projection_file,
    )
    manifest: dict[str, Any] = {
        "format_version": 1,
        "direction": "small_to_large",
        "source_kv": str(Path(config.source_kv).resolve()),
        "target_kv": str(Path(config.target_kv).resolve()),
        "source_layers": source.num_layers,
        "target_model_layers": target.num_layers,
        "target_layers": target_layers,
        "block_width": block_width,
        "top_k": config.top_k,
        "alpha": config.alpha,
        "probe_alpha": config.probe_alpha,
        "validation": "prompt-level shard split",
        "train_shards": len(train_indices),
        "validation_shards": len(validation_indices),
        "fixed_selection_manifest": config.fixed_selection_manifest,
        "projection_file": projection_file,
        "layers": layer_entries,
        "config": asdict(config),
    }
    atomic_json_dump(manifest, manifest_path)
    return manifest
