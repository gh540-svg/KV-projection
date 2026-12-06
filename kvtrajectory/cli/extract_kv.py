from __future__ import annotations

import argparse
import json

from kvtrajectory.kv import KVExtractionConfig, extract_kv


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract sharded, layer-addressable KV representations")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--layers",
        nargs="+",
        type=int,
        help="Optional zero-based model layers to retain; defaults to every layer",
    )
    args = parser.parse_args()
    config = KVExtractionConfig.from_yaml(args.config)
    if args.layers is not None:
        config.layers = args.layers
    manifest = extract_kv(config)
    print(json.dumps({"output": manifest["config"]["output_dir"], "tokens": manifest["total_tokens"]}, indent=2))


if __name__ == "__main__":
    main()
