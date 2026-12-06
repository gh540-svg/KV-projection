from __future__ import annotations

from pathlib import Path

from kvtrajectory.io import atomic_json_dump, read_jsonl, sha256_file, stable_split, write_jsonl


def split_evaluation_data(
    input_path: str,
    output_dir: str,
    *,
    seed: int = 42,
    controller_fraction: float = 0.6,
    development_fraction: float = 0.2,
) -> dict:
    test_fraction = 1.0 - controller_fraction - development_fraction
    if min(controller_fraction, development_fraction, test_fraction) <= 0:
        raise ValueError("All three split fractions must be positive")
    buckets = {"controller": [], "development": [], "test": []}
    for index, record in enumerate(read_jsonl(input_path)):
        key = str(record.get("id", f"row-{index}"))
        split = stable_split(
            key, seed, (controller_fraction, development_fraction, test_fraction)
        )
        record = dict(record)
        record["_split_id"] = key
        buckets[split].append(record)
    if any(not rows for rows in buckets.values()):
        raise ValueError("A split is empty; add data or change the seed/fractions")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in buckets.items():
        path = output / f"{name}.jsonl"
        write_jsonl(rows, path)
        files[name] = {"file": path.name, "rows": len(rows), "sha256": sha256_file(path)}
    manifest = {
        "format_version": 1,
        "source": str(Path(input_path).resolve()),
        "seed": seed,
        "fractions": {
            "controller": controller_fraction,
            "development": development_fraction,
            "test": test_fraction,
        },
        "files": files,
        "policy": "Controller may access controller and aggregate development scores, never test content/results.",
    }
    atomic_json_dump(manifest, output / "manifest.json")
    return manifest
