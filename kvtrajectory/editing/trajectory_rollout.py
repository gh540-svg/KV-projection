from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from kvtrajectory.editing.controller import generate_validated_proposal, make_controller_prompt
from kvtrajectory.editing.dense_inspector import DenseCheckpointInspector
from kvtrajectory.editing.editor import (
    EditSafety,
    apply_precomputed,
    apply_proposal,
    make_control,
    rollback,
    restore_precomputed,
    save_edit_artifact,
)
from kvtrajectory.editing.experiment import (
    _candidate_parameters,
    _release_model,
    _validate_splits,
)
from kvtrajectory.editing.inspect import inspect_adapter_transition, inspect_loaded_parameters
from kvtrajectory.evaluation import evaluate_file
from kvtrajectory.io import atomic_json_dump
from kvtrajectory.modeling import load_model


def _evaluate(
    model: Any,
    tokenizer: Any,
    splits: dict[str, Path],
    *,
    max_length: int,
    max_development_samples: int | None,
    max_test_samples: int | None,
) -> dict[str, Any]:
    return {
        "development": evaluate_file(
            model,
            tokenizer,
            splits["development"],
            max_length=max_length,
            max_samples=max_development_samples,
        ),
        "test": evaluate_file(
            model,
            tokenizer,
            splits["test"],
            max_length=max_length,
            max_samples=max_test_samples,
        ),
    }


def run_trajectory_rollout(
    *,
    base_model: str,
    small_base_model: str,
    small_previous_checkpoints: list[str],
    small_current_checkpoints: list[str],
    teacher_result_dirs: list[str],
    labels: list[str],
    split_dir: str,
    output_dir: str,
    dtype: str = "bfloat16",
    device_map: str = "auto",
    attn_implementation: str = "sdpa",
    max_length: int = 1024,
    max_development_samples: int | None = 32,
    max_test_samples: int | None = 32,
    controls: list[str] | None = None,
    safety: EditSafety | None = None,
    seed: int = 42,
    controller_enable_thinking: bool = False,
    controller_do_sample: bool = False,
    controller_temperature: float = 0.6,
    controller_top_p: float = 0.95,
    controller_top_k: int = 20,
    controller_min_p: float = 0.0,
    controller_max_new_tokens: int = 768,
    controller_full_dense_inspection: bool = False,
    controller_max_inspection_rounds: int = 0,
    controller_max_queries_per_round: int = 8,
    dense_inspection_dtype: str = "float32",
    candidate_layers: list[int] | str | None = None,
    candidate_modules: list[str] | None = None,
) -> dict[str, Any]:
    lengths = {
        len(labels),
        len(small_previous_checkpoints),
        len(small_current_checkpoints),
        len(teacher_result_dirs),
    }
    if len(lengths) != 1 or not labels:
        raise ValueError("All rollout checkpoint/result lists must be non-empty and equal length")
    roots = [Path(path) for path in teacher_result_dirs]
    for root in roots:
        if not (root / "results.json").exists():
            raise FileNotFoundError(f"Missing one-step result: {root}")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    splits = _validate_splits(Path(split_dir))
    controls = controls or ["no_op", "random_matched", "row_permuted", "sign_flipped"]
    safety = safety or EditSafety()
    candidate_config = SimpleNamespace(
        target_model=base_model,
        target_base_model_override=base_model,
        candidate_layers=candidate_layers or [19, 39],
        candidate_modules=candidate_modules or [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
        ],
    )
    candidates = _candidate_parameters(candidate_config)

    target = load_model(
        base_model,
        dtype=dtype,
        quantization_bits=None,
        device_map=device_map,
        attn_implementation=attn_implementation,
        base_model_override=base_model,
        tokenizer_source=base_model,
    )
    base_metrics = _evaluate(
        target.model,
        target.tokenizer,
        splits,
        max_length=max_length,
        max_development_samples=max_development_samples,
        max_test_samples=max_test_samples,
    )

    proposed_steps: list[dict[str, Any]] = []
    applied_by_step = []
    visible_trajectory: list[dict[str, Any]] = []
    for index, (label, small_previous, small_current) in enumerate(
        zip(labels, small_previous_checkpoints, small_current_checkpoints, strict=True)
    ):
        transition = inspect_adapter_transition(
            small_previous,
            small_current,
            max_tensors=8 if candidate_layers == "all" else 48,
        )
        visible_trajectory.append(
            {
                "from": "base" if index == 0 else labels[index - 1],
                "to": label,
                "inspection": transition,
            }
        )
        canonical_names = [item["parameter"] for item in candidates]
        current_target_summary = (
            {}
            if candidate_layers == "all"
            else inspect_loaded_parameters(target.model, canonical_names)
        )
        controller_metric = evaluate_file(
            target.model,
            target.tokenizer,
            splits["controller"],
            max_length=max_length,
            max_samples=16,
        )
        dense_inspector = None
        checkpoint_summaries = [
            {
                "kind": "small_model_sft_trajectory_visible_so_far",
                "transitions": visible_trajectory,
            },
            {
                "kind": "current_predicted_14b_behavior",
                "controller_split_metric": controller_metric,
            },
        ]
        if controller_full_dense_inspection:
            dense_inspector = DenseCheckpointInspector.load(
                small_previous,
                small_current,
                base_model_override=small_base_model,
                tokenizer_source=small_base_model,
                dtype=dense_inspection_dtype,
                max_queries_per_round=controller_max_queries_per_round,
            )
            checkpoint_summaries.append(
                {
                    "kind": "complete_merged_dense_weight_manifest",
                    "inspection": dense_inspector.manifest(),
                }
            )
        prompt = make_controller_prompt(
            mode="cross_model",
            checkpoint_summaries=checkpoint_summaries,
            candidates=candidates,
            self_parameter_summaries=current_target_summary,
            safety={
                "max_operations": safety.max_operations,
                "max_rows_per_operation": safety.max_rows_per_operation,
                "max_abs_coefficient": safety.max_abs_coefficient,
                "max_relative_delta_norm": safety.max_relative_delta_norm,
            },
            dense_weight_tools_enabled=dense_inspector is not None,
        )
        try:
            proposal, generation_record = generate_validated_proposal(
                target.model,
                target.tokenizer,
                prompt,
                candidates=candidates,
                safety={
                    "max_operations": safety.max_operations,
                    "max_rows_per_operation": safety.max_rows_per_operation,
                    "max_abs_coefficient": safety.max_abs_coefficient,
                },
                max_new_tokens=controller_max_new_tokens,
                audit_path=output / "controller_attempts" / f"{label}.json",
                enable_thinking=controller_enable_thinking,
                do_sample=controller_do_sample,
                temperature=controller_temperature,
                top_p=controller_top_p,
                top_k=controller_top_k,
                min_p=controller_min_p,
                inspection_callback=(
                    dense_inspector.execute_queries
                    if dense_inspector is not None
                    else None
                ),
                max_inspection_rounds=controller_max_inspection_rounds,
            )
        finally:
            if dense_inspector is not None:
                dense_inspector.close()
        proposal_path = output / "controller_proposals" / f"{label}.json"
        atomic_json_dump(
            {
                "proposal": proposal.to_dict(),
                **generation_record,
                "protocol": "autoregressive_rollout",
                "large_model_observer": "current predicted 14B state before this edit",
                "real_large_intermediate_accessed": False,
            },
            proposal_path,
        )
        edits = apply_proposal(target.model, proposal, safety)
        applied_by_step.append(edits)
        artifact = output / "proposed_edits" / label
        save_edit_artifact(
            edits,
            proposal,
            str(artifact),
            {
                "protocol": "autoregressive_rollout",
                "step_index": index,
                "label": label,
                "teacher_accessed_during_edit": False,
            },
        )
        proposed_steps.append(
            {
                "label": label,
                "metrics": _evaluate(
                    target.model,
                    target.tokenizer,
                    splits,
                    max_length=max_length,
                    max_development_samples=max_development_samples,
                    max_test_samples=max_test_samples,
                ),
                "operation_count": len(edits),
                "artifact": str(artifact.resolve()),
                "controller_proposal": str(proposal_path.resolve()),
                "controller_output_status": generation_record["status"],
                "controller_fallback_no_op": generation_record["fallback_no_op"],
            }
        )
        atomic_json_dump(
            {"base": base_metrics, "completed_proposed_steps": proposed_steps},
            output / "progress.json",
        )

    for edits in reversed(applied_by_step):
        rollback(target.model, edits)

    control_results: dict[str, list[dict[str, Any]]] = {}
    for control_offset, control in enumerate(controls):
        controlled_by_step = [
            make_control(edits, control, seed + control_offset * 1000 + step_index)
            for step_index, edits in enumerate(applied_by_step)
        ]
        rows: list[dict[str, Any]] = []
        snapshots_by_step = []
        for label, edits in zip(labels, controlled_by_step, strict=True):
            snapshots_by_step.append(apply_precomputed(target.model, edits))
            rows.append(
                {
                    "label": label,
                    "metrics": _evaluate(
                        target.model,
                        target.tokenizer,
                        splits,
                        max_length=max_length,
                        max_development_samples=max_development_samples,
                        max_test_samples=max_test_samples,
                    ),
                }
            )
        control_results[control] = rows
        for snapshots in reversed(snapshots_by_step):
            restore_precomputed(target.model, snapshots)

    target_model_object = target.model
    target.model = None
    _release_model(target_model_object)

    # Hidden teacher metrics were created by the one-step jobs only after their
    # controller and editable target had been released.  Read them after the
    # entire rollout is over so they cannot influence any rollout edit.
    teacher_steps: list[dict[str, Any]] = []
    for label, root in zip(labels, roots, strict=True):
        one_step = json.loads((root / "results.json").read_text(encoding="utf-8"))
        if "hidden_teacher" not in one_step:
            raise ValueError(f"One-step result lacks hidden teacher metrics: {root}")
        teacher_steps.append({"label": label, "metrics": one_step["hidden_teacher"]})

    results = {
        "protocol": "autoregressive_rollout",
        "base_model": base_model,
        "labels": labels,
        "base": base_metrics,
        "proposed_edit": proposed_steps,
        "controls": control_results,
        "hidden_teacher": teacher_steps,
        "teacher_accessed_during_edit": False,
        "real_large_intermediate_accessed_during_edit": False,
        "projection_or_cross_model_layer_mapping_provided": False,
        "candidate_layers": candidate_layers or [19, 39],
        "candidate_modules": candidate_modules or [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
        ],
        "controller_thinking_enabled": controller_enable_thinking,
        "controller_do_sample": controller_do_sample,
        "controller_decoding": (
            "qwen3_thinking_sampling"
            if controller_do_sample
            else "deterministic_greedy"
        ),
        "controller_sampling_parameters": {
            "temperature": controller_temperature,
            "top_p": controller_top_p,
            "top_k": controller_top_k,
            "min_p": controller_min_p,
        },
        "controller_full_dense_inspection": controller_full_dense_inspection,
        "scope": (
            "Direct dense-row edits proposed from small-model LoRA transitions; evaluation "
            "measures trajectory imitation on an SFT-training-distribution subset."
        ),
    }
    atomic_json_dump(results, output / "results.json")
    return results
