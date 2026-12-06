from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from kvtrajectory.editing.schema import EditOperation, EditProposal
from kvtrajectory.io import atomic_json_dump


DEFAULT_PARAMETER_PATTERN = (
    r"^(?:base_model\.model\.)?model\.layers\.\d+\."
    r"(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight$"
)


@dataclass
class EditSafety:
    max_operations: int = 4
    max_rows_per_operation: int = 64
    max_abs_coefficient: float = 0.05
    max_relative_delta_norm: float = 0.005
    max_low_rank: int = 8
    allowed_parameter_pattern: str = DEFAULT_PARAMETER_PATTERN


@dataclass
class AppliedEdit:
    parameter: str
    rows: torch.Tensor
    delta: torch.Tensor
    requested_coefficient: float
    planned_delta_norm: float
    planned_relative_norm: float
    realized_delta_norm: float
    effective_relative_norm: float
    changed_element_count: int
    changed_element_fraction: float
    numerical_no_op: bool
    operation: str
    original_rows: torch.Tensor | None = None


@dataclass
class AppliedSnapshot:
    parameter: str
    rows: torch.Tensor
    original_rows: torch.Tensor


def expand_operation_rows(
    operation: EditOperation,
    *,
    parameter_rows: int,
    maximum_rows: int,
) -> list[int]:
    """Resolve an explicit row list or an inclusive range without ambiguity."""
    has_rows = bool(operation.rows)
    has_range = operation.row_range is not None
    if has_rows == has_range:
        raise ValueError("Operation must specify exactly one of rows or row_range")
    if operation.row_stride < 1:
        raise ValueError("row_stride must be positive")
    if has_range:
        assert operation.row_range is not None
        if len(operation.row_range) != 2:
            raise ValueError("row_range must contain exactly [start, end]")
        start, end = operation.row_range
        if start > end:
            raise ValueError("row_range start must not exceed end")
        unique_rows = list(range(start, end + 1, operation.row_stride))
    else:
        unique_rows = sorted(set(operation.rows))
    if not unique_rows or len(unique_rows) > maximum_rows:
        raise ValueError(
            f"Operation selects {len(unique_rows)} rows; allowed range is "
            f"1..{maximum_rows}"
        )
    if unique_rows[0] < 0 or unique_rows[-1] >= parameter_rows:
        raise IndexError("Edit row is outside parameter shape")
    return unique_rows


def _canonical_parameter_name(name: str) -> str:
    return name.replace(".base_layer", "")


def _resolve_parameter_name(parameters: dict[str, torch.Tensor], requested: str) -> str:
    if requested in parameters:
        return requested
    canonical_requested = _canonical_parameter_name(requested)
    matches = [
        name
        for name in parameters
        if _canonical_parameter_name(name).endswith(canonical_requested)
    ]
    if len(matches) != 1:
        raise KeyError(f"Target parameter not found uniquely: {requested}; matches={matches}")
    return matches[0]


def _compute_delta(rows: torch.Tensor, operation: EditOperation) -> torch.Tensor:
    coefficient = operation.coefficient
    if operation.operation == "scale_rows":
        return rows.float() * coefficient
    if operation.operation == "mean_direction":
        direction = rows.float().mean(dim=0)
        direction_norm = torch.linalg.vector_norm(direction).clamp_min(1e-12)
        direction = direction / direction_norm
        row_scale = torch.linalg.vector_norm(rows.float(), dim=1, keepdim=True)
        return coefficient * row_scale * direction.unsqueeze(0)
    if operation.operation == "low_rank_svd":
        rank = operation.rank
        # This is a structured self-edit derived from the current 14B matrix,
        # not an attempted copy of incompatible 0.6B coordinates. The global
        # experiment seed makes the randomized low-rank solver reproducible.
        u, singular_values, v = torch.svd_lowrank(
            rows.float(), q=rank, niter=2
        )
        return coefficient * ((u * singular_values.unsqueeze(0)) @ v.T)
    raise ValueError(f"Unsupported edit operation: {operation.operation}")


def apply_proposal(model: Any, proposal: EditProposal, safety: EditSafety) -> list[AppliedEdit]:
    if len(proposal.operations) > safety.max_operations:
        raise ValueError("Proposal exceeds max_operations")
    parameters = dict(model.named_parameters())
    applied: list[AppliedEdit] = []
    pattern = re.compile(safety.allowed_parameter_pattern)
    with torch.no_grad():
        for operation in proposal.operations:
            if not pattern.match(operation.parameter):
                raise ValueError(f"Parameter is not allowlisted: {operation.parameter}")
            parameter_name = _resolve_parameter_name(parameters, operation.parameter)
            parameter = parameters[parameter_name]
            if parameter.ndim != 2 or not parameter.is_floating_point():
                raise TypeError("Edits require a floating-point rank-2 weight")
            unique_rows = expand_operation_rows(
                operation,
                parameter_rows=parameter.shape[0],
                maximum_rows=safety.max_rows_per_operation,
            )
            if abs(operation.coefficient) > safety.max_abs_coefficient:
                raise ValueError("Edit coefficient exceeds safety bound")
            if operation.rank < 1 or operation.rank > safety.max_low_rank:
                raise ValueError("Edit rank exceeds safety bound")
            if operation.operation == "low_rank_svd" and operation.rank > min(
                len(unique_rows), parameter.shape[1]
            ):
                raise ValueError("Low-rank edit rank exceeds selected matrix dimensions")
            row_indices = torch.tensor(unique_rows, device=parameter.device, dtype=torch.long)
            original_rows = parameter.index_select(0, row_indices).detach().clone()
            planned_delta = _compute_delta(original_rows, operation)
            parameter_norm = torch.linalg.vector_norm(parameter.float()).clamp_min(1e-12)
            planned_delta_norm = torch.linalg.vector_norm(planned_delta.float())
            limit = safety.max_relative_delta_norm * parameter_norm
            if planned_delta_norm > limit:
                planned_delta.mul_(limit / planned_delta_norm)
                planned_delta_norm = limit
            parameter.index_add_(0, row_indices, planned_delta.to(parameter.dtype))
            updated_rows = parameter.index_select(0, row_indices)
            realized_delta = updated_rows.float() - original_rows.float()
            realized_delta_norm = torch.linalg.vector_norm(realized_delta)
            changed_element_count = int(
                torch.count_nonzero(updated_rows != original_rows).item()
            )
            selected_element_count = original_rows.numel()
            applied.append(
                AppliedEdit(
                    parameter=parameter_name,
                    rows=row_indices.cpu(),
                    # Persist what was actually represented by the target dtype, not
                    # merely the higher-precision requested update.
                    delta=realized_delta.detach().cpu(),
                    requested_coefficient=operation.coefficient,
                    planned_delta_norm=float(planned_delta_norm.item()),
                    planned_relative_norm=float(
                        (planned_delta_norm / parameter_norm).item()
                    ),
                    realized_delta_norm=float(realized_delta_norm.item()),
                    effective_relative_norm=float(
                        (realized_delta_norm / parameter_norm).item()
                    ),
                    changed_element_count=changed_element_count,
                    changed_element_fraction=(
                        changed_element_count / selected_element_count
                    ),
                    numerical_no_op=changed_element_count == 0,
                    operation=operation.operation,
                    original_rows=original_rows.cpu(),
                )
            )
    return applied


def rollback(model: Any, edits: list[AppliedEdit]) -> None:
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for edit in reversed(edits):
            parameter = parameters[edit.parameter]
            rows = edit.rows.to(parameter.device)
            if edit.original_rows is not None:
                parameter.index_copy_(
                    0,
                    rows,
                    edit.original_rows.to(device=parameter.device, dtype=parameter.dtype),
                )
            else:
                # Backward compatibility for edit objects created before exact snapshots.
                parameter.index_add_(
                    0,
                    rows,
                    -edit.delta.to(device=parameter.device, dtype=parameter.dtype),
                )


def save_edit_artifact(
    edits: list[AppliedEdit], proposal: EditProposal, output_dir: str, metadata: dict[str, Any]
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    operations = []
    for index, edit in enumerate(edits):
        tensors[f"op_{index:03d}_rows"] = edit.rows
        tensors[f"op_{index:03d}_delta"] = edit.delta
        operations.append(
            {
                "parameter": edit.parameter,
                "operation": edit.operation,
                "requested_coefficient": edit.requested_coefficient,
                "planned_delta_norm": edit.planned_delta_norm,
                "planned_relative_norm": edit.planned_relative_norm,
                "realized_delta_norm": edit.realized_delta_norm,
                "effective_relative_norm": edit.effective_relative_norm,
                "changed_element_count": edit.changed_element_count,
                "changed_element_fraction": edit.changed_element_fraction,
                "numerical_no_op": edit.numerical_no_op,
                "rows_key": f"op_{index:03d}_rows",
                "delta_key": f"op_{index:03d}_delta",
            }
        )
    # safetensors requires at least one tensor on some supported versions.  A
    # controller no-op is a valid preregistered outcome, so store an ignored
    # zero-length marker while keeping the operation list empty.
    if not tensors:
        tensors["_empty"] = torch.empty(0, dtype=torch.float32)
    save_file(tensors, output / "deltas.safetensors")
    atomic_json_dump(
        {"format_version": 1, "proposal": proposal.to_dict(), "operations": operations, **metadata},
        output / "manifest.json",
    )


def apply_edit_artifact(model: Any, artifact_dir: str, sign: float = 1.0) -> None:
    root = Path(artifact_dir)
    with (root / "manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    tensors = load_file(root / "deltas.safetensors", device="cpu")
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for operation in manifest["operations"]:
            parameter = parameters[
                _resolve_parameter_name(parameters, operation["parameter"])
            ]
            rows = tensors[operation["rows_key"]].to(parameter.device)
            delta = tensors[operation["delta_key"]].to(parameter.device, parameter.dtype)
            parameter.index_add_(0, rows, delta, alpha=sign)


def make_control(edits: list[AppliedEdit], control: str, seed: int) -> list[AppliedEdit]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    controlled: list[AppliedEdit] = []
    for edit in edits:
        if control == "no_op":
            delta = torch.zeros_like(edit.delta)
        elif control == "random_matched":
            delta = torch.randn(edit.delta.shape, generator=generator, dtype=torch.float32)
            delta *= torch.linalg.vector_norm(edit.delta.float()) / torch.linalg.vector_norm(delta).clamp_min(1e-12)
            delta = delta.to(edit.delta.dtype)
        elif control == "row_permuted":
            permutation = torch.randperm(edit.delta.shape[0], generator=generator)
            delta = edit.delta[permutation]
        elif control == "sign_flipped":
            delta = -edit.delta
        else:
            raise ValueError(f"Unknown control: {control}")
        controlled.append(
            AppliedEdit(
                parameter=edit.parameter,
                rows=edit.rows.clone(),
                delta=delta,
                requested_coefficient=edit.requested_coefficient,
                planned_delta_norm=float(torch.linalg.vector_norm(delta.float()).item()),
                planned_relative_norm=edit.planned_relative_norm,
                realized_delta_norm=float(torch.linalg.vector_norm(delta.float()).item()),
                effective_relative_norm=edit.effective_relative_norm,
                changed_element_count=int(torch.count_nonzero(delta).item()),
                changed_element_fraction=(
                    float(torch.count_nonzero(delta).item()) / delta.numel()
                    if delta.numel()
                    else 0.0
                ),
                numerical_no_op=not bool(torch.count_nonzero(delta).item()),
                operation=f"control:{control}",
                original_rows=(
                    edit.original_rows.clone() if edit.original_rows is not None else None
                ),
            )
        )
    return controlled


def apply_precomputed(model: Any, edits: list[AppliedEdit]) -> list[AppliedSnapshot]:
    parameters = dict(model.named_parameters())
    snapshots: list[AppliedSnapshot] = []
    with torch.no_grad():
        for edit in edits:
            parameter = parameters[edit.parameter]
            rows = edit.rows.to(parameter.device)
            snapshots.append(
                AppliedSnapshot(
                    parameter=edit.parameter,
                    rows=edit.rows.clone(),
                    original_rows=parameter.index_select(0, rows).detach().cpu().clone(),
                )
            )
            parameter.index_add_(
                0,
                rows,
                edit.delta.to(parameter.device, parameter.dtype),
            )
    return snapshots


def restore_precomputed(model: Any, snapshots: list[AppliedSnapshot]) -> None:
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for snapshot in reversed(snapshots):
            parameter = parameters[snapshot.parameter]
            parameter.index_copy_(
                0,
                snapshot.rows.to(parameter.device),
                snapshot.original_rows.to(parameter.device, parameter.dtype),
            )
