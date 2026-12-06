from __future__ import annotations

import argparse
import json

from kvtrajectory.focused_trajectory import analyze_focused_trajectory


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare one global K and V projection per checkpoint"
    )
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--mappers", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = analyze_focused_trajectory(args.labels, args.mappers, args.output_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
