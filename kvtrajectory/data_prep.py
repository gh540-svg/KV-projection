from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import HfApi

MATH_DATASET_ID = "DigitalLearningGmbH/MATH-lighteval"
FINEWEB_DATASET_ID = "HuggingFaceFW/fineweb-edu"
FINEWEB_CONFIG = "sample-10BT"
EXPECTED_MATH_TRAIN_ROWS = 7_500


def resolve_dataset_revision(dataset_id: str, revision: str) -> str | None:
    """Resolve a moving Hub revision such as ``main`` for the run manifest."""
    try:
        return HfApi().dataset_info(dataset_id, revision=revision).sha
    except Exception:
        return None


def math_sft_record(row: dict[str, Any], index: int) -> dict[str, Any]:
    problem = str(row["problem"]).strip()
    solution = str(row["solution"]).strip()
    if not problem or not solution:
        raise ValueError(f"Empty MATH problem or solution at row {index}")
    return {
        "id": f"math-train-{index:05d}",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Solve the following competition mathematics problem. Show your reasoning "
                    "and finish with the final answer in \\boxed{}.\n\n"
                    f"Problem:\n{problem}"
                ),
            },
            {"role": "assistant", "content": solution},
        ],
        "metadata": {
            "source": "MATH train",
            "level": str(row.get("level", "")),
            "type": str(row.get("type", "")),
        },
    }


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    temporary.replace(output)
    return count


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_math_sft(
    output_path: str | Path,
    *,
    dataset_id: str = MATH_DATASET_ID,
    revision: str = "main",
) -> dict[str, Any]:
    dataset = load_dataset(dataset_id, split="train", revision=revision)
    if len(dataset) != EXPECTED_MATH_TRAIN_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_MATH_TRAIN_ROWS} MATH train rows, found {len(dataset)}; "
            "refusing to silently change the experiment dataset"
        )
    rows = [math_sft_record(row, index) for index, row in enumerate(dataset)]
    count = write_jsonl(output_path, rows)
    return {
        "path": Path(output_path).name,
        "rows": count,
        "sha256": sha256_file(output_path),
        "dataset_id": dataset_id,
        "revision": revision,
        "resolved_revision": resolve_dataset_revision(dataset_id, revision),
        "split": "train",
        "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
    }


def prepare_math_prompt_calibration(
    sft_path: str | Path,
    output_path: str | Path,
    *,
    samples: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Select a reproducible prompt-only calibration subset from MATH SFT data.

    The assistant solution is intentionally excluded: cross-model KV transfer is
    calibrated on the prompt prefill that is available before generation.
    """
    source = Path(sft_path)
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"Expected an object at {source}:{line_number}")
            rows.append(row)
    if not 1 <= samples <= len(rows):
        raise ValueError(f"samples must be in [1, {len(rows)}], got {samples}")

    selected_indices = random.Random(seed).sample(range(len(rows)), samples)
    selected: list[dict[str, Any]] = []
    for calibration_index, source_index in enumerate(selected_indices):
        row = rows[source_index]
        messages = row.get("messages")
        if not isinstance(messages, list):
            raise ValueError(f"Missing messages for source row {source_index}")
        user_messages = [message for message in messages if message.get("role") == "user"]
        if not user_messages:
            raise ValueError(f"Missing user prompt for source row {source_index}")
        prompt = str(user_messages[0].get("content", "")).strip()
        if not prompt:
            raise ValueError(f"Empty user prompt for source row {source_index}")
        selected.append(
            {
                "id": f"math-kv-calibration-{calibration_index:04d}",
                "text": prompt,
                "metadata": {
                    "source": "MATH train prompt-only",
                    "source_id": str(row.get("id", source_index)),
                    "source_index": source_index,
                },
            }
        )

    count = write_jsonl(output_path, selected)
    return {
        "path": Path(output_path).name,
        "rows": count,
        "sha256": sha256_file(output_path),
        "source_path": str(source.resolve()),
        "source_sha256": sha256_file(source),
        "selection": "seeded sample without replacement; seeded order retained for 80/20 split",
        "seed": seed,
        "prompt_only": True,
        "source_indices_sha256": hashlib.sha256(
            json.dumps(selected_indices, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def prepare_math_edit_eval(
    sft_path: str | Path,
    output_path: str | Path,
    *,
    samples: int = 300,
    seed: int = 43,
    exclude_prompt_calibration: str | Path | None = None,
) -> dict[str, Any]:
    """Create reproducible prompt/response records for trajectory-edit evaluation.

    These examples come from the SFT training distribution and therefore measure
    trajectory/behavior imitation, not held-out MATH generalization.  A supplied
    prompt-calibration file is excluded to keep representation fitting and edit
    evaluation records disjoint.
    """
    source = Path(sft_path)
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))

    excluded_ids: set[str] = set()
    if exclude_prompt_calibration:
        with Path(exclude_prompt_calibration).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                source_id = record.get("metadata", {}).get("source_id")
                if source_id is not None:
                    excluded_ids.add(str(source_id))

    eligible = [row for row in rows if str(row.get("id")) not in excluded_ids]
    if not 1 <= samples <= len(eligible):
        raise ValueError(f"samples must be in [1, {len(eligible)}], got {samples}")
    chosen = random.Random(seed).sample(eligible, samples)
    output_rows: list[dict[str, Any]] = []
    for index, row in enumerate(chosen):
        messages = row.get("messages")
        if not isinstance(messages, list):
            raise ValueError(f"Missing messages for selected row {row.get('id', index)}")
        prompts = [item for item in messages if item.get("role") == "user"]
        responses = [item for item in messages if item.get("role") == "assistant"]
        if not prompts or not responses:
            raise ValueError(f"Incomplete messages for selected row {row.get('id', index)}")
        output_rows.append(
            {
                "id": f"math-edit-eval-{index:04d}",
                "prompt": str(prompts[0]["content"]),
                "response": str(responses[0]["content"]),
                "metadata": {
                    "source": "MATH train trajectory-imitation evaluation",
                    "source_id": str(row.get("id", "")),
                },
            }
        )

    count = write_jsonl(output_path, output_rows)
    return {
        "path": Path(output_path).name,
        "rows": count,
        "sha256": sha256_file(output_path),
        "source_path": str(source.resolve()),
        "source_sha256": sha256_file(source),
        "excluded_calibration_ids": len(excluded_ids),
        "selection": "seeded sample without replacement from remaining MATH-train records",
        "seed": seed,
        "scope_warning": "SFT-training-distribution imitation metric; not generalization",
    }


def prepare_fineweb_calibration(
    output_path: str | Path,
    *,
    samples: int = 64,
    dataset_id: str = FINEWEB_DATASET_ID,
    dataset_config: str = FINEWEB_CONFIG,
    revision: str = "main",
    min_chars: int = 256,
    max_chars: int = 8_000,
) -> dict[str, Any]:
    if samples < 1:
        raise ValueError("samples must be positive")
    stream = load_dataset(
        dataset_id,
        dataset_config,
        split="train",
        revision=revision,
        streaming=True,
    )
    selected: list[dict[str, Any]] = []
    scanned = 0
    for row in stream:
        scanned += 1
        text = str(row.get("text", "")).strip()
        if len(text) < min_chars:
            continue
        selected.append(
            {
                "id": f"fineweb-edu-calibration-{len(selected):04d}",
                "text": text[:max_chars],
                "metadata": {
                    "source": "FineWeb-Edu sample-10BT",
                    "source_id": str(row.get("id", "")),
                },
            }
        )
        if len(selected) == samples:
            break
    if len(selected) != samples:
        raise RuntimeError(f"Requested {samples} calibration rows, found {len(selected)}")
    count = write_jsonl(output_path, selected)
    return {
        "path": Path(output_path).name,
        "rows": count,
        "sha256": sha256_file(output_path),
        "dataset_id": dataset_id,
        "dataset_config": dataset_config,
        "revision": revision,
        "resolved_revision": resolve_dataset_revision(dataset_id, revision),
        "split": "train",
        "selection": "first qualifying rows in source order",
        "min_chars": min_chars,
        "max_chars": max_chars,
        "source_rows_scanned": scanned,
    }


def prepare_exp1_data(
    output_dir: str | Path,
    *,
    calibration_samples: int = 64,
    math_revision: str = "main",
    fineweb_revision: str = "main",
) -> dict[str, Any]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    math_info = prepare_math_sft(
        root / "math_train_sft.jsonl",
        revision=math_revision,
    )
    calibration_info = prepare_fineweb_calibration(
        root / "fineweb_edu_calibration.jsonl",
        samples=calibration_samples,
        revision=fineweb_revision,
    )
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Experiment 1 SFT and disjoint KV calibration inputs",
        "math_sft": math_info,
        "kv_calibration": calibration_info,
        "leakage_control": (
            "SFT uses only the original 7,500-row MATH training split; KV calibration uses "
            "FineWeb-Edu and does not reuse MATH examples."
        ),
    }
    manifest_path = root / "manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return manifest
