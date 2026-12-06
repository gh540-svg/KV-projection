from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file

from kvtrajectory.io import atomic_json_dump
from kvtrajectory.similarity import (
    cosine_similarity,
    normalized_frobenius_drift,
    output_gram_similarity,
)


def analyze_focused_trajectory(
    labels: list[str], mapper_paths: list[str], output_dir: str
) -> dict[str, Any]:
    if len(labels) != len(mapper_paths) or len(labels) < 2:
        raise ValueError("Supply equal label/path lists with at least two focused mappers")
    runs: list[tuple[str, Path, dict[str, Any]]] = []
    signatures: set[tuple[Any, ...]] = set()
    for label, mapper_path in zip(labels, mapper_paths, strict=True):
        root = Path(mapper_path)
        with (root / "manifest.json").open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        signature = (
            manifest["direction"],
            tuple(manifest["target_layers"]),
            manifest["source_layers"],
            manifest["block_width"],
        )
        signatures.add(signature)
        runs.append((label, root, manifest))
    if len(signatures) != 1:
        raise ValueError("Focused mappers do not share a common projection coordinate system")

    rows: list[dict[str, Any]] = []
    for left, right in combinations(runs, 2):
        left_label, left_root, left_manifest = left
        right_label, right_root, right_manifest = right
        left_tensors = load_file(
            left_root / left_manifest["projection_file"], device="cpu"
        )
        right_tensors = load_file(
            right_root / right_manifest["projection_file"], device="cpu"
        )
        for kind in ("k", "v"):
            left_weight = left_tensors[f"{kind}_weight"]
            right_weight = right_tensors[f"{kind}_weight"]
            left_bias = left_tensors[f"{kind}_bias"]
            right_bias = right_tensors[f"{kind}_bias"]
            rows.append(
                {
                    "left": left_label,
                    "right": right_label,
                    "kind": kind,
                    "weight_cosine": cosine_similarity(left_weight, right_weight),
                    "normalized_drift": normalized_frobenius_drift(
                        left_weight, right_weight
                    ),
                    "output_gram_cosine": output_gram_similarity(
                        left_weight, right_weight
                    ),
                    "bias_cosine": cosine_similarity(left_bias, right_bias),
                    "bias_normalized_drift": normalized_frobenius_drift(
                        left_bias, right_bias
                    ),
                }
            )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "projection_similarity.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "labels": labels,
        "mapper_paths": mapper_paths,
        "checkpoint_pairs": len(labels) * (len(labels) - 1) // 2,
        "rows": len(rows),
        "mean": {
            metric: float(np.nanmean([float(row[metric]) for row in rows]))
            for metric in (
                "weight_cosine",
                "normalized_drift",
                "output_gram_cosine",
                "bias_cosine",
                "bias_normalized_drift",
            )
        },
    }
    atomic_json_dump(summary, destination / "summary.json")
    return summary
