from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from kvtrajectory.io import atomic_json_dump
from kvtrajectory.similarity import (
    align_layer_block_rows,
    cosine_similarity,
    normalized_frobenius_drift,
    output_gram_similarity,
)


@dataclass
class MapperRun:
    label: str
    root: Path
    manifest: dict


def _load_run(label: str, path: str) -> MapperRun:
    root = Path(path)
    with (root / "manifest.json").open("r", encoding="utf-8") as handle:
        return MapperRun(label=label, root=root, manifest=json.load(handle))


def analyze_mappers(labels: list[str], paths: list[str], output_dir: str) -> dict:
    if len(labels) != len(paths) or len(paths) < 2:
        raise ValueError("Supply equal label/path lists containing at least two mapper runs")
    runs = [_load_run(label, path) for label, path in zip(labels, paths, strict=True)]
    architecture = {
        (run.manifest["source_layers"], run.manifest["target_layers"], run.manifest["block_width"])
        for run in runs
    }
    if len(architecture) != 1:
        raise ValueError("All mapper runs must share source/target architecture")
    source_layers, target_layers, block_width = architecture.pop()
    rows: list[dict] = []
    for left, right in combinations(runs, 2):
        for target_layer in range(target_layers):
            left_entry = left.manifest["layers"][target_layer]
            right_entry = right.manifest["layers"][target_layer]
            left_tensors = load_file(left.root / left_entry["file"], device="cpu")
            right_tensors = load_file(right.root / right_entry["file"], device="cpu")
            for kind in ("k", "v"):
                left_weight = align_layer_block_rows(
                    left_tensors[f"{kind}_weight"],
                    left_entry["selected_source_layers"],
                    source_layers,
                    block_width,
                )
                right_weight = align_layer_block_rows(
                    right_tensors[f"{kind}_weight"],
                    right_entry["selected_source_layers"],
                    source_layers,
                    block_width,
                )
                rows.append(
                    {
                        "left": left.label,
                        "right": right.label,
                        "target_layer": target_layer,
                        "kind": kind,
                        "weight_cosine": cosine_similarity(left_weight, right_weight),
                        "normalized_drift": normalized_frobenius_drift(left_weight, right_weight),
                        "output_gram_cosine": output_gram_similarity(left_weight, right_weight),
                        "source_layer_jaccard": len(
                            set(left_entry["selected_source_layers"])
                            & set(right_entry["selected_source_layers"])
                        )
                        / len(
                            set(left_entry["selected_source_layers"])
                            | set(right_entry["selected_source_layers"])
                        ),
                    }
                )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with (destination / "layerwise_similarity.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    summary: dict[str, dict] = {}
    for left, right in combinations(labels, 2):
        selected = [row for row in rows if row["left"] == left and row["right"] == right]
        summary[f"{left}__{right}"] = {
            metric: float(np.nanmean([row[metric] for row in selected]))
            for metric in (
                "weight_cosine",
                "normalized_drift",
                "output_gram_cosine",
                "source_layer_jaccard",
            )
        }
    payload = {"labels": labels, "runs": paths, "summary": summary, "rows": len(rows)}
    atomic_json_dump(payload, destination / "summary.json")
    return payload

