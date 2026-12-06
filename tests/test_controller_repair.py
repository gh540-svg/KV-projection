from __future__ import annotations

import json

from kvtrajectory.editing import controller
from kvtrajectory.editing.schema import EditOperation, EditProposal


CANDIDATES = [
    {
        "parameter": "model.layers.19.self_attn.q_proj.weight",
        "shape": [16, 16],
        "valid_row_range": [0, 15],
        "suggested_rows": [0, 7, 15],
    }
]
SAFETY = {
    "max_operations": 4,
    "max_rows_per_operation": 64,
    "max_abs_coefficient": 0.05,
}


def _completion(parameter: str) -> str:
    return json.dumps(
        {
            "hypothesis": "test",
            "operations": [
                {
                    "parameter": parameter,
                    "operation": "scale_rows",
                    "rows": [0],
                    "coefficient": 0.001,
                }
            ],
            "expected_effect": "test",
        }
    )


def test_validator_rejects_non_candidate_lora_parameter():
    proposal = EditProposal(
        hypothesis="test",
        operations=[
            EditOperation(
                parameter="model.layers.19.mlp.down_proj.lora_A.weight",
                operation="scale_rows",
                rows=[0],
                coefficient=0.001,
            )
        ],
    )
    errors = controller.validate_proposal(proposal, CANDIDATES, SAFETY)
    assert len(errors) == 1
    assert "not an exact legal candidate" in errors[0]


def test_single_repair_preserves_both_raw_outputs(monkeypatch, tmp_path):
    completions = iter(
        [
            _completion("model.layers.19.mlp.down_proj.lora_A.weight"),
            _completion("model.layers.19.self_attn.q_proj.weight"),
        ]
    )
    calls = []

    def fake_generate(*args, **kwargs):
        calls.append((args, kwargs))
        return next(completions)

    monkeypatch.setattr(controller, "_generate_completion", fake_generate)
    proposal, record = controller.generate_validated_proposal(
        None,
        None,
        "original prompt",
        candidates=CANDIDATES,
        safety=SAFETY,
        audit_path=tmp_path / "attempts.json",
    )
    assert len(calls) == 2
    assert record["status"] == "valid_after_single_repair"
    assert record["repair_count"] == 1
    assert len(record["attempts"]) == 2
    assert record["attempts"][0]["raw_completion"]
    assert record["attempts"][1]["raw_completion"]
    assert proposal.operations[0].parameter == CANDIDATES[0]["parameter"]
    persisted = json.loads((tmp_path / "attempts.json").read_text(encoding="utf-8"))
    assert persisted["status"] == "valid_after_single_repair"
    assert len(persisted["attempts"]) == 2


def test_invalid_repair_becomes_explicit_noop(monkeypatch):
    completions = iter(["{broken json", "still not json"])
    call_count = 0

    def fake_generate(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return next(completions)

    monkeypatch.setattr(controller, "_generate_completion", fake_generate)
    proposal, record = controller.generate_validated_proposal(
        None,
        None,
        "original prompt",
        candidates=CANDIDATES,
        safety=SAFETY,
    )
    assert call_count == 2
    assert record["status"] == "invalid_controller_output"
    assert record["fallback_no_op"] is True
    assert proposal.operations == []


def test_mechanical_aliases_are_normalized_without_regeneration(monkeypatch):
    completion = json.dumps(
        {
            "action": "propose_edit",
            "hypothesis": "preserve semantic choices",
            "operations": [
                {
                    "target_parameter": CANDIDATES[0]["parameter"],
                    "operation": "low_rank_svd",
                    "coefficient": 0.01,
                    "rank": 2,
                    "row_selection": {
                        "rows": [0, 1],
                        "row_stride": 1,
                    },
                    "rationale": "same proposal, canonical fields",
                }
            ],
            "expected_effect": "test",
        }
    )
    call_count = 0

    def fake_generate(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return completion

    monkeypatch.setattr(controller, "_generate_completion", fake_generate)
    proposal, record = controller.generate_validated_proposal(
        None,
        None,
        "original prompt",
        candidates=CANDIDATES,
        safety={**SAFETY, "max_low_rank": 8},
    )

    assert call_count == 1
    assert record["status"] == "valid_after_mechanical_normalization"
    assert record["fallback_no_op"] is False
    assert record["repair_count"] == 0
    assert proposal.operations[0].parameter == CANDIDATES[0]["parameter"]
    assert proposal.operations[0].rows == [0, 1]
    assert proposal.operations[0].rank == 2
    normalizations = record["attempts"][0]["mechanical_normalizations"]
    assert any("target_parameter -> parameter" in item for item in normalizations)
    assert any("row_selection.rows -> rows" in item for item in normalizations)


def test_all_rows_is_safely_expanded_when_within_limit(monkeypatch):
    completion = json.dumps(
        {
            "action": "propose_edit",
            "hypothesis": "all rows literally means the full legal range",
            "operations": [
                {
                    "parameter": CANDIDATES[0]["parameter"],
                    "operation": "scale_rows",
                    "coefficient": 0.01,
                    "rows": "all",
                    "row_range": None,
                }
            ],
            "expected_effect": "test",
        }
    )
    monkeypatch.setattr(
        controller, "_generate_completion", lambda *args, **kwargs: completion
    )

    proposal, record = controller.generate_validated_proposal(
        None,
        None,
        "prompt",
        candidates=CANDIDATES,
        safety=SAFETY,
    )

    assert record["status"] == "valid_after_mechanical_normalization"
    assert proposal.operations[0].rows == []
    assert proposal.operations[0].row_range == [0, 15]
    normalizations = record["attempts"][0]["mechanical_normalizations"]
    assert any("row_range=null removed" in item for item in normalizations)
    assert any("'all' -> row_range [0, 15]" in item for item in normalizations)


def test_all_rows_over_limit_produces_actionable_repair_error(monkeypatch):
    first = json.dumps(
        {
            "hypothesis": "large block",
            "operations": [
                {
                    "parameter": CANDIDATES[0]["parameter"],
                    "operation": "scale_rows",
                    "coefficient": 0.01,
                    "rows": "all",
                }
            ],
        }
    )
    repaired = json.dumps(
        {
            "hypothesis": "large block",
            "operations": [
                {
                    "parameter": CANDIDATES[0]["parameter"],
                    "operation": "scale_rows",
                    "coefficient": 0.01,
                    "row_range": [0, 7],
                }
            ],
        }
    )
    completions = iter([first, repaired])
    monkeypatch.setattr(
        controller, "_generate_completion", lambda *args, **kwargs: next(completions)
    )

    proposal, record = controller.generate_validated_proposal(
        None,
        None,
        "prompt",
        candidates=CANDIDATES,
        safety={**SAFETY, "max_rows_per_operation": 8},
    )

    assert record["status"] == "valid_after_single_repair"
    assert proposal.operations[0].row_range == [0, 7]
    assert any(
        "requested all 16 rows" in error
        for error in record["attempts"][0]["validation_errors"]
    )


def test_conflicting_alias_is_not_silently_selected():
    value = {
        "hypothesis": "conflict",
        "operations": [
            {
                "parameter": CANDIDATES[0]["parameter"],
                "target_parameter": "model.layers.18.self_attn.q_proj.weight",
                "operation": "scale_rows",
                "rows": [0],
                "coefficient": 0.01,
            }
        ],
    }
    _, _, errors, _ = controller._parse_and_validate(
        json.dumps(value), CANDIDATES, SAFETY
    )
    assert any("conflicting parameter" in error for error in errors)


def test_validator_accepts_large_row_range():
    proposal = EditProposal(
        hypothesis="large block",
        operations=[
            EditOperation(
                parameter=CANDIDATES[0]["parameter"],
                operation="mean_direction",
                coefficient=0.01,
                row_range=[0, 15],
            )
        ],
    )
    safety = {**SAFETY, "max_rows_per_operation": 16}
    assert controller.validate_proposal(proposal, CANDIDATES, safety) == []


def test_validator_accepts_bounded_low_rank_and_rejects_excess_rank():
    valid = EditProposal(
        hypothesis="low rank",
        operations=[
            EditOperation(
                parameter=CANDIDATES[0]["parameter"],
                operation="low_rank_svd",
                coefficient=0.01,
                rows=[0, 1],
                rank=2,
            )
        ],
    )
    safety = {**SAFETY, "max_low_rank": 2}
    assert controller.validate_proposal(valid, CANDIDATES, safety) == []

    valid.operations[0].rank = 3
    errors = controller.validate_proposal(valid, CANDIDATES, safety)
    assert any("rank=3" in error for error in errors)


def test_generated_low_rank_operation_requires_explicit_rank():
    completion = json.dumps(
        {
            "hypothesis": "low rank",
            "operations": [
                {
                    "parameter": CANDIDATES[0]["parameter"],
                    "operation": "low_rank_svd",
                    "coefficient": 0.01,
                    "rows": [0, 1],
                }
            ],
        }
    )
    _, _, errors, _ = controller._parse_and_validate(
        completion, CANDIDATES, {**SAFETY, "max_low_rank": 8}
    )
    assert any("requires an explicit integer rank" in error for error in errors)


def test_broad_candidate_space_is_compact_and_does_not_encode_layer_mapping():
    candidates = []
    for layer in range(40):
        for module in ("self_attn.q_proj", "mlp.down_proj"):
            candidates.append(
                {
                    "parameter": f"model.layers.{layer}.{module}.weight",
                    "shape": [16, 16],
                    "valid_row_range": [0, 15],
                    "suggested_rows": [0, 7, 15],
                }
            )

    prompt = controller.make_controller_prompt(
        mode="cross_model",
        checkpoint_summaries=[{"kind": "small_model_sft_trajectory_visible_so_far"}],
        candidates=candidates,
    )

    assert '"parameter_template": "model.layers.{layer}.{module}.weight"' in prompt
    assert '"candidate_count": 80' in prompt
    assert "projection" not in prompt.lower()
    assert "layer correspondence" not in prompt.lower()


def test_autonomous_prompt_leaves_rows_and_coefficient_to_controller():
    candidates = []
    for layer in range(40):
        for module in ("self_attn.q_proj", "mlp.down_proj"):
            candidates.append(
                {
                    "parameter": f"model.layers.{layer}.{module}.weight",
                    "shape": [5120, 5120],
                    "valid_row_range": [0, 5119],
                    "suggested_rows": [0, 1279, 2559, 3839, 5119],
                }
            )

    prompt = controller.make_controller_prompt(
        mode="cross_model",
        checkpoint_summaries=[
            {
                "kind": "small_model_sft_trajectory_visible_so_far",
                "transitions": [{"from": "base", "to": "checkpoint-50"}],
            }
        ],
        candidates=candidates,
        safety={
            "max_operations": 8,
            "max_rows_per_operation": 8192,
            "max_abs_coefficient": 0.05,
            "max_relative_delta_norm": 0.02,
        },
        dense_weight_tools_enabled=True,
        autonomous_self_improvement=True,
    )

    lowered = prompt.lower()
    assert "complete supplied qwen3-0.6b sft checkpoint history" in lowered
    assert "teacher" not in lowered
    assert "projection" not in lowered
    assert "suggested_rows" not in prompt
    assert "valid_row_range" not in prompt
    assert '"coefficient": 0.001' not in prompt
    assert '"row_range": [0, 5119]' not in prompt
    assert '"candidate_count": 80' in prompt
    assert "0.6b layer 25 is not thereby 14b layer 25" in lowered
    assert "never choose a 14b layer merely because" in lowered
    assert "index equality itself is not evidence" in lowered
    assert "never emit the aliases target_parameter or row_selection" in lowered
    assert "norm of a small-model update says only" in lowered
    assert "must complete at least one inspection round" in lowered
    assert "28 transformer blocks" in lowered
    assert "40 indexed 0" in lowered
    assert 'never use the string "all"' in lowered


def test_dense_inspection_round_is_audited_before_final_proposal(monkeypatch):
    completions = iter(
        [
            json.dumps(
                {
                    "action": "inspect_weights",
                    "queries": [
                        {
                            "operation": "summary",
                            "parameter": "model.layers.0.self_attn.q_proj.weight",
                        }
                    ],
                }
            ),
            json.dumps(
                {
                    "action": "propose_edit",
                    "hypothesis": "dense evidence",
                    "operations": [
                        {
                            "parameter": CANDIDATES[0]["parameter"],
                            "operation": "scale_rows",
                            "rows": [0],
                            "coefficient": 0.001,
                        }
                    ],
                    "expected_effect": "test",
                }
            ),
        ]
    )
    monkeypatch.setattr(
        controller, "_generate_completion", lambda *args, **kwargs: next(completions)
    )
    queries_seen = []

    def inspect(queries):
        queries_seen.extend(queries)
        return {"results": [{"ok": True}]}

    proposal, record = controller.generate_validated_proposal(
        None,
        None,
        "prompt",
        candidates=CANDIDATES,
        safety=SAFETY,
        inspection_callback=inspect,
        max_inspection_rounds=2,
        enable_thinking=True,
    )
    assert queries_seen[0]["operation"] == "summary"
    assert proposal.hypothesis == "dense evidence"
    assert record["status"] == "valid_after_dense_inspection"
    assert record["inspection_rounds"] == 1
    assert record["successful_inspection_rounds"] == 1
    assert record["attempts"][0]["inspection_result"]
    assert len(record["attempts"]) == 2


def test_autonomous_nonempty_proposal_is_forced_to_inspect_first(monkeypatch):
    completions = iter(
        [
            _completion(CANDIDATES[0]["parameter"]),
            json.dumps(
                {
                    "action": "inspect_weights",
                    "queries": [
                        {
                            "operation": "summary",
                            "parameter": "model.layers.0.self_attn.q_proj.weight",
                        }
                    ],
                }
            ),
            _completion(CANDIDATES[0]["parameter"]),
        ]
    )
    monkeypatch.setattr(
        controller, "_generate_completion", lambda *args, **kwargs: next(completions)
    )
    queries_seen = []

    def inspect(queries):
        queries_seen.extend(queries)
        return {"results": [{"ok": True}]}

    proposal, record = controller.generate_validated_proposal(
        None,
        None,
        "prompt",
        candidates=CANDIDATES,
        safety=SAFETY,
        inspection_callback=inspect,
        max_inspection_rounds=2,
        autonomous_self_improvement=True,
    )

    assert proposal.operations
    assert queries_seen
    assert record["status"] == "valid_after_dense_inspection"
    assert record["inspection_rounds"] == 1
    assert record["successful_inspection_rounds"] == 1
    assert len(record["attempts"]) == 3
    assert record["attempts"][0]["inspection_requirement_error"]
