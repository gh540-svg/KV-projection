from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from kvtrajectory.editing.editor import expand_operation_rows
from kvtrajectory.editing.schema import EditProposal
from kvtrajectory.io import atomic_json_dump


SYSTEM_PROMPT = """You are a frozen 14B neural-weight trajectory controller. Infer a candidate
large-model SFT update from the supplied transition between two small-model checkpoints. You may
propose a bounded, reversible large-block edit to a separate 14B target. The real next 14B checkpoint is
hidden and will be loaded only after your proposal and edit have completed. Never claim an edit is
beneficial without evaluation.
When full dense inspection is enabled, you may first request bounded computations over the complete
merged 0.6B dense checkpoint tensors. Each tool result is computed from all values in the requested
tensor. Do not claim that a manifest or summary contains every scalar value.

Inspection JSON schema (no prose after the thinking block):
{"action":"inspect_weights","queries":[{"operation":"summary|top_entries|slice",
"parameter":"exact manifest name"}]}

Final proposal JSON schema (no prose after the thinking block):
{"action":"propose_edit","hypothesis":"...","operations":[{"parameter":"...",
"operation":"scale_rows|mean_direction|low_rank_svd","row_range":[0,5119],"row_stride":1,
"coefficient":0.001,"rationale":"..."}],"expected_effect":"..."}

Supported edit operations are scale_rows, mean_direction, and low_rank_svd. low_rank_svd also
accepts an integer rank.
Use only candidate parameter names and rows inside each valid_row_range. Select rows with either an
explicit "rows" list or an inclusive "row_range":[start,end] plus optional positive "row_stride".
For broad edits prefer row_range; do not provide both forms. The INPUT safety_bounds are mandatory.
"""

AUTONOMOUS_SELF_IMPROVEMENT_PROMPT = """You are the original Qwen3-14B model acting as a
neural-weight controller. Observe the complete supplied Qwen3-0.6B SFT checkpoint history and decide
how to improve your own weights. Choose the target layers, modules, rows, edit operations, and edit
magnitudes yourself. Your proposal will be applied to a separately loaded copy of your original
weights and evaluated after your decision is complete. Do not claim improvement before evaluation.

When dense inspection is available, you may request read-only computations over a named 0.6B dense
parameter. An inspection request must be one JSON object with action "inspect_weights" and a
nonempty queries array. Each query contains an operation chosen from summary, top_entries, or slice
and an exact 0.6B manifest parameter name.
When dense inspection is enabled, you MUST complete at least one inspection round before returning
any nonempty edit proposal. If you cannot identify a useful tensor to inspect, return an empty
operations array instead of an unsupported edit.

Your final response after the thinking block must be one JSON object with action "propose_edit",
a hypothesis, an operations array, and an expected_effect. Each operation contains an exact target
parameter, an operation chosen from scale_rows, mean_direction, or low_rank_svd, a coefficient you
select, a rationale, and exactly one row selection expressed as rows or row_range with optional
row_stride.
The operation fields parameter, rows or row_range, and row_stride must be direct fields of the same
operation object. Never emit the aliases target_parameter or row_selection. Do not wrap rows or
row_range in another object. The rows field must be a JSON array of integers. The row_range field
must be a two-integer JSON array [start,end]. Never use the string "all" and never emit a null rows
or row_range field. For low_rank_svd, explicitly provide an integer rank.
An empty operations array is allowed when the observed history does not support a specific edit.
Respect the supplied candidate space and safety limits.

Operation semantics are exact: scale_rows applies W_rows <- W_rows + coefficient * W_rows, so a
positive coefficient increases magnitude and a negative coefficient decreases it. mean_direction
is a rank-one edit that adds the normalized mean direction of the selected current 14B rows, scaled
by each row norm and your coefficient. low_rank_svd adds your coefficient times a rank-k truncated
SVD of the selected current 14B rows; you select k within the supplied safety limit. The trajectory
summaries describe effective merged LoRA updates B@A, not isolated factor norms.

The 0.6B model has 28 transformer blocks indexed 0 through 27, while the 14B model has 40 indexed 0
through 39. They also have different widths and internal representations. A source layer number is
not a target-layer mapping: in particular, 0.6B layer 25 is NOT thereby 14B layer 25.
Never choose a 14B layer merely because it has the same numerical index as an active 0.6B layer. If
you choose the same index anyway, the rationale must give independent target-side or relative-depth
evidence; index equality itself is not evidence. When no defensible cross-model layer hypothesis is
available, prefer a distributed relative-depth hypothesis or an empty operations array.
If relative depth is used as a hypothesis, compare normalized block positions rather than raw layer
numbers, state explicitly that it is only a heuristic, and do not call the selected layers
"corresponding" without independent evidence.

An increase in the norm of a small-model update says only that its magnitude increased. It does not
show that the corresponding original 14B weight should be scaled positively, and it does not identify
the update direction. Likewise, initial rows such as 0 through 7 have no special status without
row-specific evidence. Use dense inspection when row-level evidence is needed. Keep expected effects
qualitative; do not invent a numerical perplexity improvement that is absent from the input evidence.
"""

REPAIR_PROMPT = """Your previous controller output failed mechanical validation. Perform one
format-and-constraint repair only. Do not introduce a new hypothesis and do not infer from any
evaluation or teacher result; none are provided. Preserve the original intent where possible.
Return exactly one corrected JSON object and no prose. Supported operations are scale_rows,
mean_direction, and low_rank_svd. Use an exact listed parameter, or instantiate the supplied legal parameter template,
with rows inside its valid_row_range and the supplied safety bounds. Select rows with either "rows"
or an inclusive "row_range" plus optional positive "row_stride", never both.

JSON schema:
{"hypothesis":"...","operations":[{"parameter":"...","operation":"scale_rows|mean_direction|low_rank_svd",
"row_range":[0,5119],"row_stride":1,"coefficient":0.001,"rationale":"..."}],"expected_effect":"..."}
"""

AUTONOMOUS_REPAIR_PROMPT = """Repair only the mechanical format or constraint errors in your
previous proposal. Preserve its hypothesis, selected target parameters, row choices, operations, and
coefficients wherever they are legal. Use the supplied candidate space and safety limits. Return one
corrected final proposal JSON object with no prose and no new experimental claim.
Each operation must use the direct field "parameter", not "target_parameter". Put exactly one of
"rows" or "row_range" directly in the operation object, with optional direct "row_stride". Never use
or preserve a nested "row_selection" wrapper. rows must be an integer JSON array and row_range must
be exactly [start,end] with integer bounds; the string "all" and null row fields are invalid. Use the
candidate shape and max_rows_per_operation to choose a legal numeric range and stride. Every
low_rank_svd operation must include an explicit integer rank.
"""


def _candidate_space(
    candidates: list[dict[str, Any]], *, autonomous_self_improvement: bool = False
) -> Any:
    """Keep broad all-layer candidate spaces compact enough for the controller context."""
    if len(candidates) <= 64:
        return candidates
    grouped: dict[str, dict[str, Any]] = {}
    layers: set[int] = set()
    prefix = "model.layers."
    for candidate in candidates:
        parameter = str(candidate["parameter"])
        if not parameter.startswith(prefix) or not parameter.endswith(".weight"):
            return candidates
        remainder = parameter[len(prefix) : -len(".weight")]
        layer_text, separator, module = remainder.partition(".")
        if not separator or not layer_text.isdigit():
            return candidates
        layers.add(int(layer_text))
        descriptor = {"shape": candidate["shape"]}
        if not autonomous_self_improvement:
            descriptor.update(
                valid_row_range=candidate["valid_row_range"],
                suggested_rows=candidate.get("suggested_rows", []),
            )
        previous = grouped.setdefault(module, descriptor)
        if previous != descriptor:
            return candidates
    return {
        "parameter_template": "model.layers.{layer}.{module}.weight",
        "layers": sorted(layers),
        "modules": grouped,
        "candidate_count": len(candidates),
        "selection_policy": (
            "These are editable 14B layers and modules. A 0.6B source layer number is not a mapping "
            "to the same-numbered 14B layer; choose a target from independent target-side evidence "
            "or an explicitly uncertain relative-depth hypothesis."
            if autonomous_self_improvement
            else "Choose any listed layer and module from the observed small-model SFT trajectory."
        ),
    }


class GeneratedCompletion(str):
    """Final content as a string plus the separately decoded Qwen3 reasoning trace."""

    def __new__(
        cls,
        final_content: str,
        *,
        raw_generation: str,
        thinking_content: str,
        generated_tokens: int,
        thinking_tokens: int,
    ) -> "GeneratedCompletion":
        value = super().__new__(cls, final_content)
        value.raw_generation = raw_generation
        value.thinking_content = thinking_content
        value.generated_tokens = generated_tokens
        value.thinking_tokens = thinking_tokens
        return value


def make_controller_prompt(
    *,
    mode: str,
    checkpoint_summaries: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    self_parameter_summaries: dict[str, Any] | None = None,
    safety: dict[str, Any] | None = None,
    dense_weight_tools_enabled: bool = False,
    autonomous_self_improvement: bool = False,
) -> str:
    safety = safety or {}
    payload = {
        "experiment_mode": (
            "original_14b_observes_complete_0.6b_sft_history"
            if autonomous_self_improvement
            else mode
        ),
        "checkpoint_trajectory_summaries": checkpoint_summaries,
        "target_candidates": _candidate_space(
            candidates,
            autonomous_self_improvement=autonomous_self_improvement,
        ),
        "self_parameter_summaries": self_parameter_summaries or {},
        "safety_bounds": {
            "max_operations": int(safety.get("max_operations", 4)),
            "max_rows_per_operation": int(safety.get("max_rows_per_operation", 64)),
            "max_abs_coefficient": float(safety.get("max_abs_coefficient", 0.05)),
            "max_low_rank": int(safety.get("max_low_rank", 8)),
            "max_relative_delta_norm": float(
                safety.get("max_relative_delta_norm", 0.005)
            ),
        },
        "dense_weight_tools": {
            "enabled": dense_weight_tools_enabled,
            "maximum_queries_per_round": 8,
            "operations": {
                "summary": "exact full-tensor stats and top delta rows/columns",
                "top_entries": "largest exact elementwise dense-weight changes",
                "slice": "bounded exact previous/current/delta values",
            },
        },
        "instruction": (
            "Observe the complete visible 0.6B SFT history and decide how to improve your own "
            "original 14B weights. Select every edit choice yourself."
            if autonomous_self_improvement
            else
            "Treat the visible source checkpoints as an ordered SFT trajectory ending at t. "
            "Form one falsifiable hypothesis about the corresponding 14B update and propose a "
            "direct weight edit. "
            "Infer the layer, module, operation, and magnitude only from the visible small-model "
            "SFT trajectory and the current editable 14B state. "
            "Use broad row ranges when the evidence supports a distributed update. Prefer a "
            "no-op operations list if the small-model delta does not support a "
            "specific edit. You will never see the real 14B checkpoint t, test examples, or test "
            "results while proposing the edit."
        ),
    }
    system_prompt = (
        AUTONOMOUS_SELF_IMPROVEMENT_PROMPT
        if autonomous_self_improvement
        else SYSTEM_PROMPT
    )
    return system_prompt + "\nINPUT:\n" + json.dumps(payload, ensure_ascii=False)


def _generate_completion(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 768,
    enable_thinking: bool = False,
    do_sample: bool = False,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
) -> str:
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tokenizer(text, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs.update(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
        )
    with torch.inference_mode():
        generated = model.generate(**inputs, **generation_kwargs)
    output_ids = generated[0, inputs["input_ids"].shape[1] :].tolist()
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    split_index = 0
    if enable_thinking and isinstance(think_end_id, int):
        positions = [index for index, token in enumerate(output_ids) if token == think_end_id]
        if positions:
            split_index = positions[-1] + 1
    thinking_ids = output_ids[:split_index]
    final_ids = output_ids[split_index:]
    thinking_content = tokenizer.decode(
        thinking_ids, skip_special_tokens=True
    ).strip()
    final_content = tokenizer.decode(final_ids, skip_special_tokens=True).strip()
    raw_generation = tokenizer.decode(output_ids, skip_special_tokens=False)
    return GeneratedCompletion(
        final_content,
        raw_generation=raw_generation,
        thinking_content=thinking_content,
        generated_tokens=len(output_ids),
        thinking_tokens=len(thinking_ids),
    )


def _completion_audit(completion: str) -> dict[str, Any]:
    return {
        "raw_completion": str(completion),
        "raw_generation": str(getattr(completion, "raw_generation", completion)),
        "thinking_content": str(getattr(completion, "thinking_content", "")),
        "final_content": str(completion),
        "generated_tokens": int(getattr(completion, "generated_tokens", 0)),
        "thinking_tokens": int(getattr(completion, "thinking_tokens", 0)),
    }


def _json_object(completion: str) -> dict[str, Any]:
    start, end = completion.find("{"), completion.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Controller output did not contain a JSON object")
    value = json.loads(completion[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Controller JSON must be an object")
    return value


def _canonicalize_proposal_object(
    value: dict[str, Any],
    candidates: list[dict[str, Any]],
    safety: dict[str, Any],
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Normalize mechanical controller aliases without changing edit semantics.

    The model occasionally emits intuitive but non-canonical fields such as
    ``target_parameter`` and a nested ``row_selection`` object. Promoting those
    fields is safe because it preserves the exact parameter and row choices. Any
    conflict with an already-present canonical field remains a validation error
    rather than being resolved silently.
    """
    normalized = json.loads(json.dumps(value))
    actions: list[str] = []
    errors: list[str] = []
    by_parameter = {str(item["parameter"]): item for item in candidates}
    maximum_rows = int(safety.get("max_rows_per_operation", 64))
    operations = normalized.get("operations")
    if not isinstance(operations, list):
        return normalized, actions, errors

    for index, operation in enumerate(operations):
        if not isinstance(operation, dict):
            continue
        prefix = f"operations[{index}]"

        if "target_parameter" in operation:
            alias_value = operation.pop("target_parameter")
            if "parameter" not in operation:
                operation["parameter"] = alias_value
                actions.append(f"{prefix}.target_parameter -> parameter")
            elif operation["parameter"] == alias_value:
                actions.append(f"{prefix}.target_parameter duplicate removed")
            else:
                errors.append(
                    f"{prefix} has conflicting parameter and target_parameter values"
                )

        if "row_selection" in operation:
            selection = operation.pop("row_selection")
            if not isinstance(selection, dict):
                errors.append(f"{prefix}.row_selection must be an object")
            else:
                for field in ("rows", "row_range", "row_stride"):
                    if field not in selection:
                        continue
                    alias_value = selection[field]
                    if field not in operation:
                        operation[field] = alias_value
                        actions.append(f"{prefix}.row_selection.{field} -> {field}")
                    elif operation[field] == alias_value:
                        actions.append(
                            f"{prefix}.row_selection.{field} duplicate removed"
                        )
                    else:
                        errors.append(
                            f"{prefix} has conflicting {field} and "
                            f"row_selection.{field} values"
                        )
                unknown = sorted(
                    set(selection) - {"rows", "row_range", "row_stride"}
                )
                if unknown:
                    errors.append(
                        f"{prefix}.row_selection has unsupported fields: {unknown}"
                    )

        # Null row aliases carry no selection information and commonly accompany
        # a real rows field in generated JSON. Removing them is semantics-preserving.
        for field in ("rows", "row_range"):
            if field in operation and operation[field] is None:
                operation.pop(field)
                actions.append(f"{prefix}.{field}=null removed")

        all_fields = [
            field
            for field in ("rows", "row_range")
            if isinstance(operation.get(field), str)
            and operation[field].strip().lower() == "all"
        ]
        if all_fields:
            if len(all_fields) > 1 or any(
                field in operation for field in ({"rows", "row_range"} - set(all_fields))
            ):
                errors.append(
                    f"{prefix} uses ambiguous 'all' together with another row selection"
                )
            parameter = str(operation.get("parameter", ""))
            candidate = by_parameter.get(parameter)
            if candidate is None:
                errors.append(
                    f"{prefix} cannot expand 'all' before a legal parameter is selected"
                )
            else:
                first, last = [int(item) for item in candidate["valid_row_range"]]
                operation.pop("rows", None)
                operation.pop("row_range", None)
                operation["row_range"] = [first, last]
                operation.setdefault("row_stride", 1)
                actions.append(
                    f"{prefix}.'all' -> row_range [{first}, {last}]"
                )
                try:
                    stride = int(operation["row_stride"])
                except (TypeError, ValueError):
                    stride = 1
                    errors.append(f"{prefix}.row_stride must be a positive integer")
                if stride <= 0:
                    errors.append(f"{prefix}.row_stride must be a positive integer")
                    stride = 1
                count = ((last - first) // stride) + 1
                if count > maximum_rows:
                    errors.append(
                        f"{prefix} requested all {count} rows, exceeding "
                        f"max_rows_per_operation={maximum_rows}; choose an explicit numeric "
                        "row_range and row_stride selecting no more than the limit"
                    )

        if operation.get("operation") == "low_rank_svd" and "rank" not in operation:
            errors.append(
                f"{prefix}.low_rank_svd requires an explicit integer rank"
            )

    return normalized, actions, errors


def validate_proposal(
    proposal: EditProposal,
    candidates: list[dict[str, Any]],
    safety: dict[str, Any],
) -> list[str]:
    """Validate a proposal without touching the target model."""
    errors: list[str] = []
    maximum_operations = int(safety.get("max_operations", 4))
    maximum_rows = int(safety.get("max_rows_per_operation", 64))
    maximum_coefficient = float(safety.get("max_abs_coefficient", 0.05))
    maximum_rank = int(safety.get("max_low_rank", 8))
    by_parameter = {str(item["parameter"]): item for item in candidates}
    if len(proposal.operations) > maximum_operations:
        errors.append(
            f"operation_count={len(proposal.operations)} exceeds max_operations={maximum_operations}"
        )
    for index, operation in enumerate(proposal.operations):
        prefix = f"operations[{index}]"
        candidate = by_parameter.get(operation.parameter)
        if candidate is None:
            errors.append(
                f"{prefix}.parameter is not an exact legal candidate: {operation.parameter}"
            )
            continue
        if operation.operation not in {"scale_rows", "mean_direction", "low_rank_svd"}:
            errors.append(f"{prefix}.operation is unsupported: {operation.operation}")
        if operation.rank < 1 or operation.rank > maximum_rank:
            errors.append(
                f"{prefix}.rank={operation.rank} is outside 1..{maximum_rank}"
            )
        first, last = [int(value) for value in candidate["valid_row_range"]]
        try:
            selected_rows = expand_operation_rows(
                operation,
                parameter_rows=last + 1,
                maximum_rows=maximum_rows,
            )
            if operation.operation == "low_rank_svd" and operation.rank > min(
                len(selected_rows), int(candidate["shape"][1])
            ):
                errors.append(
                    f"{prefix}.rank={operation.rank} exceeds selected matrix dimensions"
                )
        except (IndexError, ValueError) as error:
            errors.append(f"{prefix} row selection is invalid: {error}")
        if not math.isfinite(operation.coefficient):
            errors.append(f"{prefix}.coefficient must be finite")
        elif abs(operation.coefficient) > maximum_coefficient:
            errors.append(
                f"{prefix}.coefficient={operation.coefficient} exceeds "
                f"max_abs_coefficient={maximum_coefficient}"
            )
    return errors


def _parse_and_validate(
    completion: str,
    candidates: list[dict[str, Any]],
    safety: dict[str, Any],
) -> tuple[EditProposal | None, str | None, list[str], list[str]]:
    try:
        value = _json_object(completion)
    except (json.JSONDecodeError, TypeError, ValueError, KeyError) as error:
        return None, f"{type(error).__name__}: {error}", [], []
    normalized, normalization_actions, normalization_errors = (
        _canonicalize_proposal_object(value, candidates, safety)
    )
    try:
        proposal = EditProposal.from_json(json.dumps(normalized))
    except (json.JSONDecodeError, TypeError, ValueError, KeyError) as error:
        return (
            None,
            f"{type(error).__name__}: {error}",
            normalization_errors,
            normalization_actions,
        )
    errors = normalization_errors + validate_proposal(proposal, candidates, safety)
    return proposal, None, errors, normalization_actions


def generate_validated_proposal(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    candidates: list[dict[str, Any]],
    safety: dict[str, Any],
    max_new_tokens: int = 768,
    audit_path: str | Path | None = None,
    enable_thinking: bool = False,
    do_sample: bool = False,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
    inspection_callback: Any | None = None,
    max_inspection_rounds: int = 0,
    autonomous_self_improvement: bool = False,
) -> tuple[EditProposal, dict[str, Any]]:
    """Allow bounded dense inspection, one repair, then an audited no-op."""
    attempts: list[dict[str, Any]] = []

    def persist(status: str) -> None:
        if audit_path is not None:
            atomic_json_dump(
                {
                    "status": status,
                    "fallback_no_op": False,
                    "attempts": attempts,
                    "repair_count": 0,
                    "inspection_rounds": inspection_rounds,
                    "successful_inspection_rounds": successful_inspection_rounds,
                },
                audit_path,
            )

    messages = [{"role": "user", "content": prompt}]
    inspection_rounds = 0
    successful_inspection_rounds = 0
    inspection_requirement_reminded = False
    missing_required_inspection = False
    while True:
        first = _generate_completion(
            model,
            tokenizer,
            messages,
            max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
        )
        audit = {
            "attempt": len(attempts) + 1,
            "kind": "controller_generation",
            **_completion_audit(first),
        }
        try:
            value = _json_object(str(first))
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            value = None
            audit["action_parse_error"] = f"{type(error).__name__}: {error}"
        action = str(value.get("action", "propose_edit")) if value else "propose_edit"
        audit["action"] = action
        if action != "inspect_weights":
            proposed_operations = value.get("operations") if value else None
            requires_inspection = (
                autonomous_self_improvement
                and inspection_callback is not None
                and max_inspection_rounds > 0
                and isinstance(proposed_operations, list)
                and len(proposed_operations) > 0
                and successful_inspection_rounds == 0
            )
            if requires_inspection and not inspection_requirement_reminded:
                audit["inspection_requirement_error"] = (
                    "A nonempty autonomous proposal requires at least one dense "
                    "weight inspection round"
                )
                attempts.append(audit)
                persist("inspection_required_before_nonempty_proposal")
                messages.extend(
                    [
                        {"role": "assistant", "content": str(first)},
                        {
                            "role": "user",
                            "content": (
                                "Your nonempty proposal cannot be finalized because you have not "
                                "inspected any dense 0.6B tensor. Request inspect_weights now. If "
                                "the available evidence does not justify a query, return a final "
                                "proposal with an empty operations array. Do not repeat the same "
                                "nonempty proposal before inspection."
                            ),
                        },
                    ]
                )
                inspection_requirement_reminded = True
                continue
            if requires_inspection:
                missing_required_inspection = True
                audit["inspection_requirement_error"] = (
                    "Controller repeated a nonempty proposal without the mandatory dense "
                    "inspection"
                )
            attempts.append(audit)
            persist("proposal_pending_validation")
            break
        if inspection_callback is None:
            audit["inspection_error"] = "Dense weight inspection is not enabled"
            attempts.append(audit)
            persist("proposal_pending_validation")
            break
        if inspection_rounds >= max_inspection_rounds:
            audit["inspection_error"] = "Dense inspection round budget exhausted"
            attempts.append(audit)
            persist("inspection_budget_exhausted")
            messages.extend(
                [
                    {"role": "assistant", "content": str(first)},
                    {
                        "role": "user",
                        "content": (
                            "The inspection budget is exhausted. Return the final "
                            "propose_edit JSON now; do not request another inspection."
                        ),
                    },
                ]
            )
            first = _generate_completion(
                model,
                tokenizer,
                messages,
                max_new_tokens=max_new_tokens,
                enable_thinking=enable_thinking,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
            )
            attempts.append(
                {
                    "attempt": len(attempts) + 1,
                    "kind": "forced_final_after_inspection_budget",
                    **_completion_audit(first),
                }
            )
            persist("proposal_pending_validation")
            break
        try:
            inspection_result = inspection_callback(value.get("queries"))
            audit["inspection_result"] = inspection_result
            successful_inspection_rounds += 1
        except (KeyError, TypeError, ValueError) as error:
            inspection_result = {"error": f"{type(error).__name__}: {error}"}
            audit["inspection_error"] = inspection_result["error"]
        attempts.append(audit)
        inspection_rounds += 1
        persist("inspection_in_progress")
        messages.extend(
            [
                {"role": "assistant", "content": str(first)},
                {
                    "role": "user",
                    "content": "WEIGHT_INSPECTION_RESULT:\n"
                    + json.dumps(inspection_result, ensure_ascii=False)
                    + "\nRequest another inspection or return the final propose_edit JSON.",
                },
            ]
        )

    proposal, parse_error, validation_errors, normalization_actions = _parse_and_validate(
        first, candidates, safety
    )
    if missing_required_inspection and proposal is not None and proposal.operations:
        validation_errors.append(
            "Nonempty autonomous proposal is invalid because no dense inspection round completed"
        )
    attempts[-1]["parse_error"] = parse_error
    attempts[-1]["validation_errors"] = validation_errors
    attempts[-1]["mechanical_normalizations"] = normalization_actions
    valid_status = (
        "valid_after_dense_inspection_and_mechanical_normalization"
        if successful_inspection_rounds and normalization_actions
        else "valid_after_dense_inspection"
        if successful_inspection_rounds
        else "valid_after_mechanical_normalization"
        if normalization_actions
        else "valid_first_attempt"
    )
    persist(
        (
            valid_status
            if proposal is not None and not validation_errors
            else "repair_pending"
        )
    )
    if proposal is not None and not validation_errors:
        record = {
            "status": valid_status,
            "fallback_no_op": False,
            "attempts": attempts,
            "repair_count": 0,
            "inspection_rounds": inspection_rounds,
            "successful_inspection_rounds": successful_inspection_rounds,
        }
        return proposal, record

    mechanical_errors = ([parse_error] if parse_error else []) + validation_errors
    repair_payload = {
        "PREVIOUS_OUTPUT": first,
        "MECHANICAL_ERRORS": mechanical_errors,
        "LEGAL_CANDIDATES": _candidate_space(
            candidates,
            autonomous_self_improvement=autonomous_self_improvement,
        ),
        "SAFETY_BOUNDS": {
            "max_operations": int(safety.get("max_operations", 4)),
            "max_rows_per_operation": int(safety.get("max_rows_per_operation", 64)),
            "max_abs_coefficient": float(safety.get("max_abs_coefficient", 0.05)),
            "max_low_rank": int(safety.get("max_low_rank", 8)),
        },
    }
    repair = _generate_completion(
        model,
        tokenizer,
        [
            {
                "role": "user",
                "content": (
                    AUTONOMOUS_REPAIR_PROMPT
                    if autonomous_self_improvement
                    else REPAIR_PROMPT
                )
                + "\nREPAIR_INPUT:\n"
                + json.dumps(repair_payload, ensure_ascii=False),
            }
        ],
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
    )
    (
        repaired,
        repair_parse_error,
        repair_validation_errors,
        repair_normalization_actions,
    ) = _parse_and_validate(repair, candidates, safety)
    if missing_required_inspection and repaired is not None and repaired.operations:
        repair_validation_errors.append(
            "Nonempty autonomous proposal is invalid because no dense inspection round completed"
        )
    attempts.append(
        {
            "attempt": len(attempts) + 1,
            "kind": "single_mechanical_repair",
            **_completion_audit(repair),
            "parse_error": repair_parse_error,
            "validation_errors": repair_validation_errors,
            "mechanical_normalizations": repair_normalization_actions,
        }
    )
    if repaired is not None and not repair_validation_errors:
        record = {
            "status": "valid_after_single_repair",
            "fallback_no_op": False,
            "attempts": attempts,
            "repair_count": 1,
            "inspection_rounds": inspection_rounds,
            "successful_inspection_rounds": successful_inspection_rounds,
        }
        if audit_path is not None:
            atomic_json_dump(record, audit_path)
        return repaired, record

    fallback = EditProposal(
        hypothesis="Controller output remained invalid after one mechanical repair.",
        operations=[],
        expected_effect="Explicit audited no-op fallback; no target parameters are changed.",
    )
    record = {
        "status": "invalid_controller_output",
        "fallback_no_op": True,
        "attempts": attempts,
        "repair_count": 1,
        "inspection_rounds": inspection_rounds,
        "successful_inspection_rounds": successful_inspection_rounds,
        "final_errors": (
            ([repair_parse_error] if repair_parse_error else [])
            + repair_validation_errors
        ),
    }
    if audit_path is not None:
        atomic_json_dump(record, audit_path)
    return fallback, record


def generate_proposal(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int = 768,
    enable_thinking: bool = False,
) -> tuple[EditProposal, str]:
    """Backward-compatible unvalidated generation for legacy callers."""
    completion = _generate_completion(
        model,
        tokenizer,
        [{"role": "user", "content": prompt}],
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
    )
    return EditProposal.from_json(completion), completion
