import json
from pathlib import Path
from uuid import uuid4

import torch
from safetensors.torch import save_file

from kvtrajectory.mapping import MapperConfig, fit_mapper


def _write_corpus(root, layers):
    root.mkdir()
    tensors = {"position_ids": torch.arange(layers[0].shape[0], dtype=torch.int64)}
    for index, value in enumerate(layers):
        tensors[f"k_{index:03d}"] = value
        tensors[f"v_{index:03d}"] = value * 0.7
    save_file(tensors, root / "shard_00000.safetensors")
    manifest = {
        "format_version": 1,
        "dataset_fingerprint": "synthetic-aligned",
        "num_layers": len(layers),
        "num_key_value_heads": layers[0].shape[1],
        "head_dim": layers[0].shape[2],
        "keys_are_rope_stripped": True,
        "total_tokens": layers[0].shape[0],
        "shards": [{"file": "shard_00000.safetensors", "tokens": layers[0].shape[0]}],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_synthetic_end_to_end_mapper():
    tmp_path = Path("tests/_runtime") / f"mapping-{uuid4().hex}"
    tmp_path.mkdir(parents=True)
    generator = torch.Generator().manual_seed(17)
    source_layers = [torch.randn(80, 2, 3, generator=generator) for _ in range(2)]
    target_layers = [source_layers[0] * 1.4 + 0.2, source_layers[1] * -0.8 - 0.1]
    source_root, target_root = tmp_path / "source", tmp_path / "target"
    _write_corpus(source_root, source_layers)
    _write_corpus(target_root, target_layers)
    manifest = fit_mapper(
        MapperConfig(
            source_kv=str(source_root),
            target_kv=str(target_root),
            output_dir=str(tmp_path / "mapper"),
            top_k=1,
            probe_tokens=80,
            fit_tokens=80,
            validation_fraction=0.2,
            solve_dtype="float64",
        )
    )
    assert manifest["layers"][0]["selected_source_layers"] == [0]
    assert manifest["layers"][1]["selected_source_layers"] == [1]
    assert min(layer["metrics"]["k_heldout_r2"] for layer in manifest["layers"]) > 0.999

