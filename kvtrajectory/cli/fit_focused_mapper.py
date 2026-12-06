from __future__ import annotations

import argparse
import json

from kvtrajectory.focused_mapping import FocusedMapperConfig, fit_focused_mapper


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit top-k small-to-large projections for selected large-model layers"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--target-layers", nargs="+", type=int)
    parser.add_argument("--fixed-selection-manifest")
    args = parser.parse_args()
    config = FocusedMapperConfig.from_yaml(args.config)
    if args.target_layers is not None:
        config.target_layers = args.target_layers
    if args.fixed_selection_manifest is not None:
        config.fixed_selection_manifest = args.fixed_selection_manifest
    manifest = fit_focused_mapper(config)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
