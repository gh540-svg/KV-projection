import torch
from torch import nn

from kvtrajectory.editing.editor import (
    EditSafety,
    apply_precomputed,
    apply_proposal,
    make_control,
    restore_precomputed,
    rollback,
)
from kvtrajectory.editing.schema import EditOperation, EditProposal


class ToyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = nn.Linear(5, 4, bias=False)


class ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = ToyMLP()


class ToyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([ToyLayer()])


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ToyBackbone()


def test_bounded_edit_is_exactly_reversible_and_controls_match_norm():
    model = ToyModel()
    original = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    proposal = EditProposal(
        hypothesis="tiny scale test",
        operations=[
            EditOperation(
                parameter="model.layers.0.mlp.down_proj.weight",
                operation="scale_rows",
                rows=[0, 2],
                coefficient=0.01,
            )
        ],
    )
    edits = apply_proposal(model, proposal, EditSafety())
    assert not torch.equal(model.model.layers[0].mlp.down_proj.weight, original)
    assert edits[0].numerical_no_op is False
    assert edits[0].changed_element_count > 0
    assert edits[0].realized_delta_norm > 0
    assert edits[0].effective_relative_norm > 0
    random_control = make_control(edits, "random_matched", seed=3)
    torch.testing.assert_close(
        torch.linalg.vector_norm(random_control[0].delta.float()),
        torch.linalg.vector_norm(edits[0].delta.float()),
    )
    rollback(model, edits)
    torch.testing.assert_close(model.model.layers[0].mlp.down_proj.weight, original)


def test_peft_base_layer_name_and_sign_flipped_control_are_supported():
    class Wrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base_model = torch.nn.Module()
            self.base_model.model = torch.nn.Module()
            self.base_model.model.model = torch.nn.Module()
            self.base_model.model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
            layer = self.base_model.model.model.layers[0]
            layer.self_attn = torch.nn.Module()
            layer.self_attn.q_proj = torch.nn.Module()
            layer.self_attn.q_proj.base_layer = torch.nn.Linear(4, 4, bias=False)

    model = Wrapped()
    proposal = EditProposal(
        hypothesis="test",
        operations=[
            EditOperation(
                parameter="model.layers.0.self_attn.q_proj.weight",
                operation="scale_rows",
                rows=[0],
                coefficient=0.01,
            )
        ],
    )
    edits = apply_proposal(model, proposal, EditSafety())
    flipped = make_control(edits, "sign_flipped", seed=1)
    assert edits[0].parameter.endswith("q_proj.base_layer.weight")
    assert torch.allclose(flipped[0].delta, -edits[0].delta)
    rollback(model, edits)


def test_large_inclusive_row_range_edits_every_row_and_rolls_back():
    model = ToyModel()
    original = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    proposal = EditProposal(
        hypothesis="distributed update",
        operations=[
            EditOperation(
                parameter="model.layers.0.mlp.down_proj.weight",
                operation="scale_rows",
                coefficient=0.01,
                row_range=[0, 3],
            )
        ],
    )
    edits = apply_proposal(
        model,
        proposal,
        EditSafety(max_rows_per_operation=4, max_relative_delta_norm=0.02),
    )
    assert edits[0].rows.tolist() == [0, 1, 2, 3]
    assert torch.count_nonzero(model.model.layers[0].mlp.down_proj.weight - original) > 0
    rollback(model, edits)
    torch.testing.assert_close(model.model.layers[0].mlp.down_proj.weight, original)


def test_bfloat16_rollback_and_control_restore_are_bit_exact():
    model = ToyModel().to(torch.bfloat16)
    original = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    proposal = EditProposal(
        hypothesis="bf16 exact restore",
        operations=[
            EditOperation(
                parameter="model.layers.0.mlp.down_proj.weight",
                operation="scale_rows",
                rows=[0, 1, 2, 3],
                coefficient=0.03,
            )
        ],
    )
    edits = apply_proposal(
        model,
        proposal,
        EditSafety(max_rows_per_operation=4, max_relative_delta_norm=0.05),
    )
    rollback(model, edits)
    assert torch.equal(model.model.layers[0].mlp.down_proj.weight, original)

    control = make_control(edits, "random_matched", seed=3)
    snapshots = apply_precomputed(model, control)
    restore_precomputed(model, snapshots)
    assert torch.equal(model.model.layers[0].mlp.down_proj.weight, original)


def test_subpercent_bfloat16_edit_is_reported_as_numerical_noop():
    model = ToyModel().to(torch.bfloat16)
    original = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    proposal = EditProposal(
        hypothesis="detect bf16 rounding",
        operations=[
            EditOperation(
                parameter="model.layers.0.mlp.down_proj.weight",
                operation="scale_rows",
                rows=[0, 1, 2, 3],
                coefficient=0.001,
            )
        ],
    )

    edit = apply_proposal(
        model,
        proposal,
        EditSafety(max_rows_per_operation=4, max_relative_delta_norm=0.05),
    )[0]

    assert torch.equal(model.model.layers[0].mlp.down_proj.weight, original)
    assert edit.planned_delta_norm > 0
    assert edit.realized_delta_norm == 0
    assert edit.changed_element_count == 0
    assert edit.changed_element_fraction == 0
    assert edit.numerical_no_op is True


def test_low_rank_svd_edit_respects_requested_rank():
    torch.manual_seed(7)
    model = ToyModel()
    proposal = EditProposal(
        hypothesis="structured low-rank self edit",
        operations=[
            EditOperation(
                parameter="model.layers.0.mlp.down_proj.weight",
                operation="low_rank_svd",
                rows=[0, 1, 2, 3],
                coefficient=0.01,
                rank=2,
            )
        ],
    )

    edit = apply_proposal(
        model,
        proposal,
        EditSafety(
            max_rows_per_operation=4,
            max_relative_delta_norm=0.05,
            max_low_rank=2,
        ),
    )[0]

    assert edit.numerical_no_op is False
    assert torch.linalg.matrix_rank(edit.delta.float(), tol=1e-6) <= 2

