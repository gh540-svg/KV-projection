from __future__ import annotations

import argparse
import json

from kvtrajectory.editing.editor import apply_edit_artifact
from kvtrajectory.evaluation import evaluate_file
from kvtrajectory.modeling import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a base or edited model by conditional NLL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--edit-artifact")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    loaded = load_model(args.model, dtype=args.dtype, device_map=args.device_map)
    if args.edit_artifact:
        apply_edit_artifact(loaded.model, args.edit_artifact)
    print(
        json.dumps(
            evaluate_file(
                loaded.model,
                loaded.tokenizer,
                args.data,
                max_length=args.max_length,
                max_samples=args.max_samples,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
