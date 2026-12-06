from __future__ import annotations

import argparse

from kvtrajectory.sft import SFTExperimentConfig, run_sft


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3 and retain Trainer checkpoints")
    parser.add_argument("--config", required=True, help="SFT YAML configuration")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_sft(SFTExperimentConfig.from_yaml(args.config))


if __name__ == "__main__":
    main()
