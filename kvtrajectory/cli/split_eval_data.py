from __future__ import annotations

import argparse
import json

from kvtrajectory.splits import split_evaluation_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Create immutable controller/development/test splits")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--controller-fraction", type=float, default=0.6)
    parser.add_argument("--development-fraction", type=float, default=0.2)
    args = parser.parse_args()
    print(
        json.dumps(
            split_evaluation_data(
                args.input,
                args.output_dir,
                seed=args.seed,
                controller_fraction=args.controller_fraction,
                development_fraction=args.development_fraction,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
