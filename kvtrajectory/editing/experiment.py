from __future__ import annotations

import gc
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig

from kvtrajectory.config import load_yaml, save_resolved_config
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
from kvtrajectory.editing.inspect import (
    inspect_adapter_transition,
    inspect_loaded_parameters,
    inspect_local_checkpoint,
)
from kvtrajectory.evaluation import evaluate_file
from kvtrajectory.io import atomic_json_dump, sha256_file
from kvtrajectory.modeling import load_model, resolve_base_and_adapter


@dataclass
class EditExperimentConfig:
    mode: str
    controller_model: str
    target_model: str
    output_dir: str
    split_dir: str
    source_checkpoints: list[str] = field(default_factory=list)
    teacher_model: str | None = None
    controller_base_model_override: str | None = None
    controller_tokenizer_source: str | None = None
    source_base_model_override: str | None = None
    source_tokenizer_source: str | None = None
    target_base_model_override: str | None = None
    target_tokenizer_source: str | None = None
    teacher_base_model_override: str | None = None
    teacher_tokenizer_source: str | None = None
    controller_dtype: str = "bfloat16"
    controller_quantization_bits: int | None = 4
    controller_device_map: str = "auto"
    target_dtype: str = "bfloat16"
    target_device_map: str = "auto"
    attn_implementation: str = "sdpa"
    max_new_tokens: int = 768
    controller_enable_thinking: bool = False
    controller_do_sample: bool = False
    controller_temperature: float = 0.6
    controller_top_p: float = 0.95
    controller_top_k: int = 20
    controller_min_p: float = 0.0
    controller_full_dense_inspection: bool = False
    controller_max_inspection_rounds: int = 0
    controller_max_queries_per_round: int = 8
    dense_inspection_dtype: str = "float32"
    max_eval_length: int = 1024
    max_source_eval_samples: int = 32
    max_development_samples: int | None = 128
    max_test_samples: int | None = None
    inspect_max_tensors: int = 32
    candidate_layers: list[int] | str = field(default_factory=list)
    candidate_modules: list[str] = field(
        default_factory=lambda: ["mlp.down_proj", "self_attn.o_proj"]
    )
    source_trajectory_dir: str | None = None
    source_trajectory_steps: list[int] = field(default_factory=list)
    controller_observe_target_behavior: bool = False
    controller_autonomous_self_improvement: bool = False
    controls: list[str] = field(default_factory=lambda: ["no_op", "random_matched", "row_permuted"])
    safety: dict[str, Any] = field(default_factory=dict)
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str) -> "EditExperimentConfig":
        raw = load_yaml(path)
        if "edit_experiment" in raw:
            raw = raw["edit_experiment"]
        return cls(**raw)


def _release_model(model: Any) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _validate_splits(split_dir: Path) -> dict[str, Path]:
    manifest_path = split_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Run kvtraj-split-eval first; split manifest is required")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    result = {}
    for name in ("controller", "development", "test"):
        entry = manifest["files"][name]
        path = split_dir / entry["file"]
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Split integrity check failed: {name}")
        result[name] = path
    return result


def _candidate_parameters(config: EditExperimentConfig) -> list[dict[str, Any]]:
    base_model, _ = resolve_base_and_adapter(config.target_model)
    base_model = config.target_base_model_override or base_model
    base_config = AutoConfig.from_pretrained(base_model)
    head_dim = int(
        getattr(
            base_config,
            "head_dim",
            base_config.hidden_size // base_config.num_attention_heads,
        )
    )
    if config.candidate_layers == "all":
        layers = list(range(base_config.num_hidden_layers))
    elif isinstance(config.candidate_layers, list):
        layers = config.candidate_layers or [
            max(0, base_config.num_hidden_layers // 2),
            base_config.num_hidden_layers - 2,
            base_config.num_hidden_layers - 1,
        ]
    else:
        raise TypeError("candidate_layers must be a list of integers or 'all'")
    result = []
    for layer in sorted(set(layers)):
        if not 0 <= layer < base_config.num_hidden_layers:
            raise IndexError(f"Candidate layer {layer} is outside target model")
        for module in config.candidate_modules:
            if module == "mlp.down_proj":
                shape = [base_config.hidden_size, base_config.intermediate_size]
            elif module == "mlp.up_proj" or module == "mlp.gate_proj":
                shape = [base_config.intermediate_size, base_config.hidden_size]
            elif module == "self_attn.o_proj":
                shape = [base_config.hidden_size, base_config.num_attention_heads * head_dim]
            elif module == "self_attn.q_proj":
                shape = [base_config.num_attention_heads * head_dim, base_config.hidden_size]
            elif module in {"self_attn.k_proj", "self_attn.v_proj"}:
                shape = [base_config.num_key_value_heads * head_dim, base_config.hidden_size]
            else:
                raise ValueError(f"Unsupported candidate module descriptor: {module}")
            last_row = shape[0] - 1
            suggested_rows = sorted(
                {0, last_row // 4, last_row // 2, (3 * last_row) // 4, last_row}
            )
            result.append(
                {
                    "parameter": f"model.layers.{layer}.{module}.weight",
                    "shape": shape,
                    "valid_row_range": [0, last_row],
                    "suggested_rows": suggested_rows,
                    "large_row_selection": {
                        "row_range": [0, last_row],
                        "row_stride": 1,
                        "selected_rows": shape[0],
                    },
                }
            )
    return result


def _source_observations(
    config: EditExperimentConfig, controller_data: Path
) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    trajectory: list[dict[str, Any]] = []
    if config.source_trajectory_dir and config.source_trajectory_steps:
        current_name = Path(config.source_checkpoints[-1]).name
        try:
            current_step = int(current_name.removeprefix("checkpoint-"))
        except ValueError as error:
            raise ValueError(
                "Trajectory history requires the current source endpoint to be checkpoint-N"
            ) from error
        previous = config.source_base_model_override
        if not previous:
            raise ValueError("Trajectory history requires source_base_model_override")
        for step in sorted(set(config.source_trajectory_steps)):
            if step > current_step:
                break
            current = str(Path(config.source_trajectory_dir) / f"checkpoint-{step}")
            trajectory.append(
                {
                    "from": (
                        "base"
                        if previous == config.source_base_model_override
                        else Path(previous).name
                    ),
                    "to": f"checkpoint-{step}",
                    "inspection": inspect_adapter_transition(
                        previous,
                        current,
                        max_tensors=config.inspect_max_tensors,
                    ),
                }
            )
            previous = current
        if not trajectory or Path(previous).resolve() != Path(
            config.source_checkpoints[-1]
        ).resolve():
            raise ValueError("Trajectory history does not end at the current source checkpoint")
        observations.append(
            {
                "kind": "small_model_sft_trajectory_visible_so_far",
                "transitions": trajectory,
            }
        )
    elif len(config.source_checkpoints) == 2:
        observations.append(
            {
                "kind": "small_model_adapter_transition",
                "inspection": inspect_adapter_transition(
                    config.source_checkpoints[0],
                    config.source_checkpoints[1],
                    max_tensors=config.inspect_max_tensors,
                ),
            }
        )
    for checkpoint in config.source_checkpoints:
        loaded = load_model(
            checkpoint,
            dtype=config.target_dtype,
            quantization_bits=None,
            device_map=config.target_device_map,
            attn_implementation=config.attn_implementation,
            base_model_override=config.source_base_model_override,
            tokenizer_source=config.source_tokenizer_source,
        )
        behavior = evaluate_file(
            loaded.model,
            loaded.tokenizer,
            controller_data,
            max_length=config.max_eval_length,
            max_samples=config.max_source_eval_samples,
        )
        observations.append(
            {
                "kind": "small_model_endpoint_behavior",
                "checkpoint": checkpoint,
                "controller_split_metric": behavior,
            }
        )
        model_object = loaded.model
        loaded.model = None
        _release_model(model_object)
    return observations


def run_edit_experiment(config: EditExperimentConfig) -> dict[str, Any]:
    if config.mode not in {"cross_model", "self"}:
        raise ValueError("mode must be cross_model or self")
    if config.mode == "cross_model" and not config.source_checkpoints:
        raise ValueError("cross_model mode requires source_checkpoints")
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    save_resolved_config(config, output / "resolved_config.yaml")
    splits = _validate_splits(Path(config.split_dir))
    candidates = _candidate_parameters(config)
    safety = EditSafety(**config.safety)

    checkpoint_summaries = (
        _source_observations(config, splits["controller"])
        if config.mode == "cross_model"
        else [inspect_local_checkpoint(config.controller_model, config.inspect_max_tensors)]
    )
    dense_inspector = None
    if config.controller_full_dense_inspection:
        if len(config.source_checkpoints) != 2:
            raise ValueError(
                "Full dense inspection requires exactly two source checkpoints"
            )
        if not config.source_base_model_override or not config.source_tokenizer_source:
            raise ValueError(
                "Full dense inspection requires source base-model and tokenizer overrides"
            )
        dense_inspector = DenseCheckpointInspector.load(
            config.source_checkpoints[0],
            config.source_checkpoints[1],
            base_model_override=config.source_base_model_override,
            tokenizer_source=config.source_tokenizer_source,
            dtype=config.dense_inspection_dtype,
            max_queries_per_round=config.controller_max_queries_per_round,
        )
        checkpoint_summaries.append(
            {
                "kind": "complete_merged_dense_weight_manifest",
                "inspection": dense_inspector.manifest(),
            }
        )
    controller = load_model(
        config.controller_model,
        dtype=config.controller_dtype,
        quantization_bits=config.controller_quantization_bits,
        device_map=config.controller_device_map,
        attn_implementation=config.attn_implementation,
        base_model_override=config.controller_base_model_override,
        tokenizer_source=config.controller_tokenizer_source,
    )
    canonical_names = [item["parameter"] for item in candidates]
    self_summaries = None
    if config.mode == "self":
        self_summaries = inspect_loaded_parameters(controller.model, canonical_names)
        self_behavior = evaluate_file(
            controller.model,
            controller.tokenizer,
            splits["controller"],
            max_length=config.max_eval_length,
            max_samples=config.max_source_eval_samples,
        )
        checkpoint_summaries[0]["controller_split_metric"] = self_behavior
    elif config.controller_observe_target_behavior:
        target_behavior = evaluate_file(
            controller.model,
            controller.tokenizer,
            splits["controller"],
            max_length=config.max_eval_length,
            max_samples=config.max_source_eval_samples,
        )
        checkpoint_summaries.append(
            {
                "kind": "current_original_14b_behavior",
                "controller_split_metric": target_behavior,
            }
        )
    prompt = make_controller_prompt(
        mode=config.mode,
        checkpoint_summaries=checkpoint_summaries,
        candidates=candidates,
        self_parameter_summaries=self_summaries,
        safety={
            "max_operations": safety.max_operations,
            "max_rows_per_operation": safety.max_rows_per_operation,
            "max_abs_coefficient": safety.max_abs_coefficient,
            "max_low_rank": safety.max_low_rank,
            "max_relative_delta_norm": safety.max_relative_delta_norm,
        },
        dense_weight_tools_enabled=dense_inspector is not None,
        autonomous_self_improvement=config.controller_autonomous_self_improvement,
    )
    try:
        proposal, generation_record = generate_validated_proposal(
            controller.model,
            controller.tokenizer,
            prompt,
            candidates=candidates,
            safety={
                "max_operations": safety.max_operations,
                "max_rows_per_operation": safety.max_rows_per_operation,
                "max_abs_coefficient": safety.max_abs_coefficient,
                "max_low_rank": safety.max_low_rank,
            },
            max_new_tokens=config.max_new_tokens,
            audit_path=output / "controller_attempts.json",
            enable_thinking=config.controller_enable_thinking,
            do_sample=config.controller_do_sample,
            temperature=config.controller_temperature,
            top_p=config.controller_top_p,
            top_k=config.controller_top_k,
            min_p=config.controller_min_p,
            inspection_callback=(
                dense_inspector.execute_queries if dense_inspector is not None else None
            ),
            max_inspection_rounds=config.controller_max_inspection_rounds,
            autonomous_self_improvement=config.controller_autonomous_self_improvement,
        )
    finally:
        if dense_inspector is not None:
            dense_inspector.close()
    atomic_json_dump(
        {"proposal": proposal.to_dict(), **generation_record},
        output / "controller_proposal.json",
    )
    # The proposing instance is discarded. The target below is a fresh load, including in self mode.
    controller_model_object = controller.model
    controller.model = None
    _release_model(controller_model_object)

    target = load_model(
        config.target_model,
        dtype=config.target_dtype,
        quantization_bits=None,
        device_map=config.target_device_map,
        attn_implementation=config.attn_implementation,
        base_model_override=config.target_base_model_override,
        tokenizer_source=config.target_tokenizer_source,
    )
    baseline_development = evaluate_file(
        target.model,
        target.tokenizer,
        splits["development"],
        max_length=config.max_eval_length,
        max_samples=config.max_development_samples,
    )
    baseline_test = evaluate_file(
        target.model,
        target.tokenizer,
        splits["test"],
        max_length=config.max_eval_length,
        max_samples=config.max_test_samples,
    )
    applied = apply_proposal(target.model, proposal, safety)
    application_audit = [
        {
            "parameter": edit.parameter,
            "operation": edit.operation,
            "selected_rows": int(edit.rows.numel()),
            "requested_coefficient": edit.requested_coefficient,
            "planned_delta_norm": edit.planned_delta_norm,
            "planned_relative_norm": edit.planned_relative_norm,
            "realized_delta_norm": edit.realized_delta_norm,
            "realized_relative_norm": edit.effective_relative_norm,
            "changed_element_count": edit.changed_element_count,
            "changed_element_fraction": edit.changed_element_fraction,
            "numerical_no_op": edit.numerical_no_op,
        }
        for edit in applied
    ]
    application_status = (
        "proposal_no_op"
        if not applied
        else "numerical_no_op"
        if all(edit.numerical_no_op for edit in applied)
        else "partially_applied"
        if any(edit.numerical_no_op for edit in applied)
        else "applied"
    )
    edited_development = evaluate_file(
        target.model,
        target.tokenizer,
        splits["development"],
        max_length=config.max_eval_length,
        max_samples=config.max_development_samples,
    )
    edited_test = evaluate_file(
        target.model,
        target.tokenizer,
        splits["test"],
        max_length=config.max_eval_length,
        max_samples=config.max_test_samples,
    )
    save_edit_artifact(
        applied,
        proposal,
        str(output / "proposed_edit"),
        {
            "mode": config.mode,
            "controller_model": config.controller_model,
            "target_model": config.target_model,
            "test_policy": "Test data/results were never included in the controller prompt.",
        },
    )
    rollback(target.model, applied)

    control_results = {}
    for offset, control_name in enumerate(config.controls):
        control_edits = make_control(applied, control_name, config.seed + offset + 1)
        control_snapshots = apply_precomputed(target.model, control_edits)
        control_results[control_name] = {
            "development": evaluate_file(
                target.model,
                target.tokenizer,
                splits["development"],
                max_length=config.max_eval_length,
                max_samples=config.max_development_samples,
            ),
            "test": evaluate_file(
                target.model,
                target.tokenizer,
                splits["test"],
                max_length=config.max_eval_length,
                max_samples=config.max_test_samples,
            ),
        }
        restore_precomputed(target.model, control_snapshots)
    results: dict[str, Any] = {
        "mode": config.mode,
        "baseline": {"development": baseline_development, "test": baseline_test},
        "proposed_edit": {
            "development": edited_development,
            "test": edited_test,
            "application_status": application_status,
            "application_audit": application_audit,
        },
        "controls": control_results,
        "selection_policy": "No condition is selected using test results; all conditions were predeclared.",
        "controller_accessed_test": False,
        "controller_accessed_teacher": False,
        "controller_output_status": generation_record["status"],
        "controller_fallback_no_op": generation_record["fallback_no_op"],
        "controller_thinking_enabled": config.controller_enable_thinking,
        "controller_do_sample": config.controller_do_sample,
        "controller_decoding": (
            "qwen3_thinking_sampling"
            if config.controller_do_sample
            else "deterministic_greedy"
        ),
        "controller_sampling_parameters": {
            "temperature": config.controller_temperature,
            "top_p": config.controller_top_p,
            "top_k": config.controller_top_k,
            "min_p": config.controller_min_p,
        },
        "controller_full_dense_inspection": config.controller_full_dense_inspection,
        "controller_inspection_rounds": generation_record.get(
            "inspection_rounds", 0
        ),
        "controller_successful_inspection_rounds": generation_record.get(
            "successful_inspection_rounds", 0
        ),
        "projection_or_cross_model_layer_mapping_provided": False,
        "candidate_layers": config.candidate_layers,
        "candidate_modules": config.candidate_modules,
        "controller_observed_target_behavior": config.controller_observe_target_behavior,
        "controller_autonomous_self_improvement": (
            config.controller_autonomous_self_improvement
        ),
        "controller_and_target_share_initial_checkpoint": (
            Path(config.controller_model).resolve() == Path(config.target_model).resolve()
        ),
    }
    target_model_object = target.model
    target.model = None
    _release_model(target_model_object)
    if config.teacher_model:
        teacher = load_model(
            config.teacher_model,
            dtype=config.target_dtype,
            quantization_bits=None,
            device_map=config.target_device_map,
            attn_implementation=config.attn_implementation,
            base_model_override=config.teacher_base_model_override,
            tokenizer_source=config.teacher_tokenizer_source,
        )
        results["hidden_teacher"] = {
            "development": evaluate_file(
                teacher.model,
                teacher.tokenizer,
                splits["development"],
                max_length=config.max_eval_length,
                max_samples=config.max_development_samples,
            ),
            "test": evaluate_file(
                teacher.model,
                teacher.tokenizer,
                splits["test"],
                max_length=config.max_eval_length,
                max_samples=config.max_test_samples,
            ),
            "policy": (
                "The teacher checkpoint was loaded only after controller generation, target "
                "editing, controls, and target release."
            ),
        }
        teacher_model_object = teacher.model
        teacher.model = None
        _release_model(teacher_model_object)
    atomic_json_dump(results, output / "results.json")
    return results
