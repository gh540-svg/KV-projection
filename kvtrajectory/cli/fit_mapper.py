from __future__ import annotations

import argparse
import json

from kvtrajectory.mapping import MapperConfig, fit_mapper


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit content-space cross-model KV ridge maps")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    manifest = fit_mapper(MapperConfig.from_yaml(args.config))
    mean_r2 = {
        kind: sum(layer["metrics"][f"{kind}_heldout_r2"] for layer in manifest["layers"])
        / len(manifest["layers"])
        for kind in ("k", "v")
    }
    print(json.dumps({"output": manifest["config"]["output_dir"], "mean_heldout_r2": mean_r2}, indent=2))


if __name__ == "__main__":
    main()
