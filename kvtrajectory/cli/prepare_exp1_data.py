from __future__ import annotations

import argparse
import json

from kvtrajectory.data_prep import prepare_exp1_data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare the 7,500-row MATH SFT file and disjoint KV calibration file"
    )
    parser.add_argument("--output-dir", default="data/exp1")
    parser.add_argument("--calibration-samples", type=int, default=64)
    parser.add_argument("--math-revision", default="main")
    parser.add_argument("--fineweb-revision", default="main")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    manifest = prepare_exp1_data(
        args.output_dir,
        calibration_samples=args.calibration_samples,
        math_revision=args.math_revision,
        fineweb_revision=args.fineweb_revision,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
