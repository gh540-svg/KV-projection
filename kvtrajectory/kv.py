from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from kvtrajectory.config import load_yaml, save_resolved_config
from kvtrajectory.io import atomic_json_dump, seed_everything, sha256_file
from kvtrajectory.rope import remove_rope


@dataclass
class KVExtractionConfig:
    model_or_checkpoint: str
    output_dir: str
    base_model_override: str | None = None
    tokenizer_source: str | None = None
    layers: list[int] | None = None
    data_path: str | None = None
    dataset_name: str | None = None
    dataset_config: str | None = None
    split: str = "train"
    text_field: str = "text"
    max_samples: int = 64
    max_length: int = 512
    batch_size: int = 1
    dtype: str = "bfloat16"
    storage_dtype: str = "float16"
    quantization_bits: int | None = None
    device_map: str = "auto"
    attn_implementation: str = "eager"
    strip_rope: bool = True
    token_stride: int = 1
    progress_every: int = 8
    seed: int = 42
    overwrite: bool = False

    @classmethod
    def from_yaml(cls, path: str) -> "KVExtractionConfig":
        raw = load_yaml(path)
        if "extract" in raw:
            raw = raw["extract"]
        return cls(**raw)


def _cache_to_legacy(cache: Any) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    if hasattr(cache, "to_legacy_cache"):
        cache = cache.to_legacy_cache()
    if isinstance(cache, (tuple, list)):
        return tuple((layer[0], layer[1]) for layer in cache)
    if hasattr(cache, "layers"):
        return tuple((layer.keys, layer.values) for layer in cache.layers)
    raise TypeError(f"Unsupported transformers cache type: {type(cache)!r}")


def _update_token_fingerprint(
    digest: "hashlib._Hash",
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    token_stride: int,
) -> None:
    """Hash the exact sampled token observations, independent of model repository name."""
    lengths = attention_mask.sum(dim=-1).to(torch.int64).cpu().contiguous()
    sampled_ids = input_ids[attention_mask][::token_stride].to(torch.int64).cpu().contiguous()
    sampled_positions = (
        position_ids[attention_mask][::token_stride].to(torch.int64).cpu().contiguous()
    )
    digest.update(lengths.numpy().astype("<i8", copy=False).tobytes())
    digest.update(sampled_ids.numpy().astype("<i8", copy=False).tobytes())
    digest.update(sampled_positions.numpy().astype("<i8", copy=False).tobytes())


def extract_kv(config: KVExtractionConfig) -> dict[str, Any]:
    # Keep heavyweight Hugging Face imports off the analysis-only path.
    from kvtrajectory.data import load_records, render_record
    from kvtrajectory.modeling import load_model

    seed_everything(config.seed)
    output = Path(config.output_dir)
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and not config.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing KV corpus: {output}")
    output.mkdir(parents=True, exist_ok=True)
    save_resolved_config(config, output / "resolved_config.yaml")

    print(
        f"[kv] loading model checkpoint={config.model_or_checkpoint} "
        f"base_override={config.base_model_override or 'none'}",
        flush=True,
    )
    loaded = load_model(
        config.model_or_checkpoint,
        dtype=config.dtype,
        quantization_bits=config.quantization_bits,
        device_map=config.device_map,
        attn_implementation=config.attn_implementation,
        base_model_override=config.base_model_override,
        tokenizer_source=config.tokenizer_source,
    )
    model, tokenizer = loaded.model, loaded.tokenizer
    model.eval()
    print("[kv] model and tokenizer loaded", flush=True)
    print(f"[kv] loading calibration records: {config.data_path}", flush=True)
    records = load_records(
        path=config.data_path,
        dataset_name=config.dataset_name,
        dataset_config=config.dataset_config,
        split=config.split,
        max_samples=config.max_samples,
        seed=config.seed,
    )
    texts = [render_record(dict(row), tokenizer, config.text_field) for row in records]
    print(f"[kv] calibration records ready: {len(texts)}", flush=True)
    token_fingerprint = hashlib.sha256()
    token_fingerprint.update(f"kvtrajectory-v1:{config.max_length}:{config.token_stride}".encode())
    model_config = model.config
    total_layers = int(model_config.num_hidden_layers)
    stored_layers = list(range(total_layers)) if config.layers is None else sorted(set(config.layers))
    invalid_layers = [layer for layer in stored_layers if not 0 <= layer < total_layers]
    if invalid_layers:
        raise ValueError(
            f"Requested layers outside [0, {total_layers}): {invalid_layers}"
        )
    if not stored_layers:
        raise ValueError("At least one KV layer must be selected")
    head_dim = int(
        getattr(
            model_config,
            "head_dim",
            model_config.hidden_size // model_config.num_attention_heads,
        )
    )
    rope_theta = float(getattr(model_config, "rope_theta", 1_000_000.0))
    if config.strip_rope and getattr(model_config, "rope_scaling", None):
        raise NotImplementedError(
            "RoPE stripping currently supports the unscaled Qwen3 RoPE used by the supplied models"
        )
    storage_dtype = getattr(torch, config.storage_dtype)
    shards: list[dict[str, Any]] = []
    input_device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, len(texts), config.batch_size):
            batch_texts = texts[start : start + config.batch_size]
            tokens = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=config.max_length,
                add_special_tokens=False,
            )
            tokens = {key: value.to(input_device) for key, value in tokens.items()}
            attention_mask = tokens["attention_mask"].bool()
            position_ids = attention_mask.long().cumsum(dim=-1) - 1
            position_ids.masked_fill_(~attention_mask, 0)
            _update_token_fingerprint(
                token_fingerprint,
                tokens["input_ids"],
                attention_mask,
                position_ids,
                config.token_stride,
            )
            outputs = model(**tokens, use_cache=True, return_dict=True)
            cache = _cache_to_legacy(outputs.past_key_values)
            valid_positions = position_ids[attention_mask][:: config.token_stride]
            tensors: dict[str, torch.Tensor] = {
                "position_ids": valid_positions.to(torch.int64).cpu()
            }
            for layer_index in stored_layers:
                keys, values = cache[layer_index]
                # Transformers cache layout: [batch, kv_heads, tokens, head_dim].
                keys = keys.permute(0, 2, 1, 3)[attention_mask][:: config.token_stride]
                values = values.permute(0, 2, 1, 3)[attention_mask][:: config.token_stride]
                if config.strip_rope:
                    keys = remove_rope(keys, valid_positions, theta=rope_theta)
                tensors[f"k_{layer_index:03d}"] = keys.to(storage_dtype).cpu().contiguous()
                tensors[f"v_{layer_index:03d}"] = values.to(storage_dtype).cpu().contiguous()
            filename = f"shard_{len(shards):05d}.safetensors"
            save_file(tensors, output / filename)
            shards.append(
                {
                    "file": filename,
                    "samples": len(batch_texts),
                    "tokens": int(valid_positions.numel()),
                    "sha256": sha256_file(output / filename),
                }
            )
            completed = len(shards)
            total = len(texts)
            if completed == 1 or completed == total or completed % config.progress_every == 0:
                print(
                    f"[kv] extracted samples={completed}/{total} "
                    f"shard={filename} tokens={int(valid_positions.numel())}",
                    flush=True,
                )
            del outputs, cache, tensors
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    manifest = {
        "format_version": 1,
        "model_or_checkpoint": config.model_or_checkpoint,
        "base_model": loaded.model_id,
        "adapter_path": loaded.adapter_path,
        "dataset_fingerprint": token_fingerprint.hexdigest(),
        "tokenizer": tokenizer.name_or_path,
        "max_length": config.max_length,
        "token_stride": config.token_stride,
        "num_layers": total_layers,
        "stored_layers": stored_layers,
        "num_key_value_heads": int(model_config.num_key_value_heads),
        "head_dim": head_dim,
        "rope_theta": rope_theta,
        "keys_are_rope_stripped": config.strip_rope,
        "storage_dtype": config.storage_dtype,
        "total_tokens": sum(item["tokens"] for item in shards),
        "shards": shards,
        "config": asdict(config),
    }
    atomic_json_dump(manifest, manifest_path)
    print(
        f"[kv] extraction complete output={output} tokens={manifest['total_tokens']}",
        flush=True,
    )
    return manifest


class KVCorpus:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        with (self.root / "manifest.json").open("r", encoding="utf-8") as handle:
            self.manifest = json.load(handle)

    @property
    def num_layers(self) -> int:
        return int(self.manifest["num_layers"])

    @property
    def block_width(self) -> int:
        return int(self.manifest["num_key_value_heads"]) * int(self.manifest["head_dim"])

    def validate_aligned(self, other: "KVCorpus") -> None:
        if self.manifest["dataset_fingerprint"] != other.manifest["dataset_fingerprint"]:
            raise ValueError("KV corpora use different calibration text/tokenization")
        if len(self.manifest["shards"]) != len(other.manifest["shards"]):
            raise ValueError("KV corpora have different shard counts")
        left = [item["tokens"] for item in self.manifest["shards"]]
        right = [item["tokens"] for item in other.manifest["shards"]]
        if left != right:
            raise ValueError("KV corpora do not have aligned token counts")
        if not self.manifest["keys_are_rope_stripped"] or not other.manifest["keys_are_rope_stripped"]:
            raise ValueError("Content-space mapping requires RoPE-stripped key corpora")

    def iter_layer(self, kind: str, layer: int) -> Iterator[torch.Tensor]:
        if kind not in {"k", "v"}:
            raise ValueError("kind must be 'k' or 'v'")
        if not 0 <= layer < self.num_layers:
            raise IndexError(layer)
        key = f"{kind}_{layer:03d}"
        for shard in self.manifest["shards"]:
            with safe_open(self.root / shard["file"], framework="pt", device="cpu") as handle:
                yield handle.get_tensor(key)

    def load_layer(self, kind: str, layer: int, max_tokens: int | None = None) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        total = 0
        for tensor in self.iter_layer(kind, layer):
            if max_tokens is not None:
                tensor = tensor[: max(0, max_tokens - total)]
            chunks.append(tensor)
            total += tensor.shape[0]
            if max_tokens is not None and total >= max_tokens:
                break
        if not chunks:
            raise ValueError("KV corpus contains no tokens")
        return torch.cat(chunks, dim=0)

    def iter_aligned_layers(
        self,
        other: "KVCorpus",
        kind: str,
        source_layers: list[int],
        target_layer: int,
        max_tokens: int | None = None,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        self.validate_aligned(other)
        consumed = 0
        for source_shard, target_shard in zip(
            self.manifest["shards"], other.manifest["shards"], strict=True
        ):
            with safe_open(
                self.root / source_shard["file"], framework="pt", device="cpu"
            ) as source_handle, safe_open(
                other.root / target_shard["file"], framework="pt", device="cpu"
            ) as target_handle:
                source = torch.cat(
                    [source_handle.get_tensor(f"{kind}_{layer:03d}") for layer in source_layers],
                    dim=-2,
                )
                target = target_handle.get_tensor(f"{kind}_{target_layer:03d}")
                if max_tokens is not None:
                    remaining = max_tokens - consumed
                    if remaining <= 0:
                        break
                    source, target = source[:remaining], target[:remaining]
                consumed += source.shape[0]
                yield source, target

