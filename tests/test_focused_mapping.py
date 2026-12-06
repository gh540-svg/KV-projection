import json

import torch
from safetensors.torch import load_file, save_file

from kvtrajectory.focused_mapping import FocusedMapperConfig, fit_focused_mapper
from kvtrajectory.focused_trajectory import analyze_focused_trajectory


def _write_corpus(root, layer_shards):
    root.mkdir()
    shards = []
    for shard_index, layers in enumerate(layer_shards):
        tensors = {"position_ids": torch.arange(layers[0].shape[0])}
        for layer_index, value in enumerate(layers):
            tensors[f"k_{layer_index:03d}"] = value
            tensors[f"v_{layer_index:03d}"] = value * 0.5
        filename = f"shard_{shard_index:05d}.safetensors"
        save_file(tensors, root / filename)
        shards.append(
            {"file": filename, "tokens": layers[0].shape[0], "samples": 1}
        )
    manifest = {
        "format_version": 1,
        "dataset_fingerprint": "focused-synthetic",
        "num_layers": len(layer_shards[0]),
        "stored_layers": list(range(len(layer_shards[0]))),
        "num_key_value_heads": layer_shards[0][0].shape[1],
        "head_dim": layer_shards[0][0].shape[2],
        "keys_are_rope_stripped": True,
        "shards": shards,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_focused_mapper_builds_one_global_k_and_v_projection(tmp_path) -> None:
    generator = torch.Generator().manual_seed(123)
    source_shards = []
    target_shards = []
    for _ in range(10):
        source = [torch.randn(12, 2, 3, generator=generator) for _ in range(3)]
        target = [source[0] * 1.2 + 0.1, source[2] * -0.7 - 0.2]
        source_shards.append(source)
        target_shards.append(target)
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    mapper_root = tmp_path / "mapper"
    _write_corpus(source_root, source_shards)
    _write_corpus(target_root, target_shards)

    manifest = fit_focused_mapper(
        FocusedMapperConfig(
            source_kv=str(source_root),
            target_kv=str(target_root),
            output_dir=str(mapper_root),
            target_layers=[0, 1],
            top_k=1,
            validation_fraction=0.2,
        )
    )
    assert manifest["direction"] == "small_to_large"
    assert manifest["layers"][0]["selected_source_layers"] == [0]
    assert manifest["layers"][1]["selected_source_layers"] == [2]
    tensors = load_file(mapper_root / "projection.safetensors")
    block_width = 2 * 3
    assert tensors["k_weight"].shape == (3 * block_width, 2 * block_width)
    assert tensors["v_weight"].shape == (3 * block_width, 2 * block_width)
    assert min(
        entry["metrics"]["k_heldout_r2"] for entry in manifest["layers"]
    ) > 0.999

    summary = analyze_focused_trajectory(
        ["base", "final"],
        [str(mapper_root), str(mapper_root)],
        str(tmp_path / "trajectory"),
    )
    assert summary["checkpoint_pairs"] == 1
    assert summary["rows"] == 2
