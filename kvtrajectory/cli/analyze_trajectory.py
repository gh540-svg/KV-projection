from __future__ import annotations

import argparse
import json

from kvtrajectory.trajectory import analyze_mappers


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare ridge projection matrices across checkpoints")
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--mappers", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    print(json.dumps(analyze_mappers(args.labels, args.mappers, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
