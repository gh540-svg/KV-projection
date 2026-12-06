from __future__ import annotations

import argparse
import json
from pathlib import Path

from kvtrajectory.data_prep import prepare_math_edit_eval


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a deterministic MATH-train trajectory-edit evaluation subset"
    )
    parser.add_argument("--sft-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--exclude-prompt-calibration")
    args = parser.parse_args()
    manifest = prepare_math_edit_eval(
        args.sft_path,
        args.output,
        samples=args.samples,
        seed=args.seed,
        exclude_prompt_calibration=args.exclude_prompt_calibration,
    )
    manifest_path = Path(args.output).with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
