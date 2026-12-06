from __future__ import annotations

import argparse
import json

from kvtrajectory.editing.experiment import EditExperimentConfig, run_edit_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run guarded cross-model or self weight editing")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(run_edit_experiment(EditExperimentConfig.from_yaml(args.config)), indent=2))


if __name__ == "__main__":
    main()
