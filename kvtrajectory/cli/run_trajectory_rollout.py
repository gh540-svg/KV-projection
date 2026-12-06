from __future__ import annotations

import argparse
import json

from kvtrajectory.editing.editor import EditSafety
from kvtrajectory.editing.trajectory_rollout import run_trajectory_rollout


def main() -> None:
    parser = argparse.ArgumentParser(description="Run autoregressive 14B weight-edit rollout")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--small-base-model", required=True)
    parser.add_argument("--small-previous-checkpoints", nargs="+", required=True)
    parser.add_argument("--small-current-checkpoints", nargs="+", required=True)
    parser.add_argument("--teacher-result-dirs", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-development-samples", type=int, default=32)
    parser.add_argument("--max-test-samples", type=int, default=32)
    parser.add_argument(
        "--controls",
        nargs="+",
        default=["no_op", "random_matched", "row_permuted", "sign_flipped"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-operations", type=int, default=8)
    parser.add_argument("--max-rows-per-operation", type=int, default=8192)
    parser.add_argument("--max-abs-coefficient", type=float, default=0.05)
    parser.add_argument("--max-relative-delta-norm", type=float, default=0.02)
    parser.add_argument("--controller-enable-thinking", action="store_true")
    parser.add_argument("--controller-do-sample", action="store_true")
    parser.add_argument("--controller-temperature", type=float, default=0.6)
    parser.add_argument("--controller-top-p", type=float, default=0.95)
    parser.add_argument("--controller-top-k", type=int, default=20)
    parser.add_argument("--controller-min-p", type=float, default=0.0)
    parser.add_argument("--controller-max-new-tokens", type=int, default=4096)
    parser.add_argument("--controller-full-dense-inspection", action="store_true")
    parser.add_argument("--controller-max-inspection-rounds", type=int, default=4)
    parser.add_argument("--controller-max-queries-per-round", type=int, default=8)
    parser.add_argument("--dense-inspection-dtype", default="float32")
    parser.add_argument("--candidate-layers", nargs="+", default=["19", "39"])
    parser.add_argument(
        "--candidate-modules",
        nargs="+",
        default=[
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
        ],
    )
    args = parser.parse_args()
    if args.candidate_layers == ["all"]:
        candidate_layers: list[int] | str = "all"
    else:
        candidate_layers = [int(layer) for layer in args.candidate_layers]
    result = run_trajectory_rollout(
        base_model=args.base_model,
        small_base_model=args.small_base_model,
        small_previous_checkpoints=args.small_previous_checkpoints,
        small_current_checkpoints=args.small_current_checkpoints,
        teacher_result_dirs=args.teacher_result_dirs,
        labels=args.labels,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        dtype=args.dtype,
        device_map=args.device_map,
        max_length=args.max_length,
        max_development_samples=args.max_development_samples,
        max_test_samples=args.max_test_samples,
        controls=args.controls,
        safety=EditSafety(
            max_operations=args.max_operations,
            max_rows_per_operation=args.max_rows_per_operation,
            max_abs_coefficient=args.max_abs_coefficient,
            max_relative_delta_norm=args.max_relative_delta_norm,
        ),
        seed=args.seed,
        controller_enable_thinking=args.controller_enable_thinking,
        controller_do_sample=args.controller_do_sample,
        controller_temperature=args.controller_temperature,
        controller_top_p=args.controller_top_p,
        controller_top_k=args.controller_top_k,
        controller_min_p=args.controller_min_p,
        controller_max_new_tokens=args.controller_max_new_tokens,
        controller_full_dense_inspection=args.controller_full_dense_inspection,
        controller_max_inspection_rounds=args.controller_max_inspection_rounds,
        controller_max_queries_per_round=args.controller_max_queries_per_round,
        dense_inspection_dtype=args.dense_inspection_dtype,
        candidate_layers=candidate_layers,
        candidate_modules=args.candidate_modules,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
