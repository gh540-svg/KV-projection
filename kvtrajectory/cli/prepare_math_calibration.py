from __future__ import annotations

import argparse
import json
from pathlib import Path

from kvtrajectory.data_prep import prepare_math_prompt_calibration
from kvtrajectory.io import atomic_json_dump


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a deterministic prompt-only MATH calibration subset"
    )
    parser.add_argument("--sft-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--manifest",
        help="Manifest JSON path; defaults next to the output JSONL",
    )
    args = parser.parse_args()
    manifest = prepare_math_prompt_calibration(
        args.sft_path,
        args.output,
        samples=args.samples,
        seed=args.seed,
    )
    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else Path(args.output).with_suffix(".manifest.json")
    )
    atomic_json_dump(manifest, manifest_path)
    manifest["manifest_path"] = str(manifest_path)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
