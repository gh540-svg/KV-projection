from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EditOperation:
    parameter: str
    operation: str
    coefficient: float
    rows: list[int] = field(default_factory=list)
    row_range: list[int] | None = None
    row_stride: int = 1
    rank: int = 1
    rationale: str = ""

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EditOperation":
        required = {"parameter", "operation", "coefficient"}
        missing = required - set(value)
        if missing:
            raise ValueError(f"Missing edit fields: {sorted(missing)}")
        has_rows = "rows" in value and value["rows"] is not None
        has_range = "row_range" in value and value["row_range"] is not None
        if has_rows == has_range:
            raise ValueError("Specify exactly one of rows or row_range")
        row_range = None
        if has_range:
            if not isinstance(value["row_range"], list):
                raise ValueError(
                    "row_range must be a JSON array of two integers; strings such as 'all' "
                    "are not valid"
                )
            row_range = [int(row) for row in value["row_range"]]
            if len(row_range) != 2:
                raise ValueError("row_range must contain exactly [start, end]")
        rows = value.get("rows", [])
        if has_rows and not isinstance(rows, list):
            raise ValueError(
                "rows must be a JSON array of integers; strings such as 'all' are not valid"
            )
        return cls(
            parameter=str(value["parameter"]),
            operation=str(value["operation"]),
            coefficient=float(value["coefficient"]),
            rows=[int(row) for row in rows],
            row_range=row_range,
            row_stride=int(value.get("row_stride", 1)),
            rank=int(value.get("rank", 1)),
            rationale=str(value.get("rationale", "")),
        )


@dataclass
class EditProposal:
    hypothesis: str
    operations: list[EditOperation] = field(default_factory=list)
    expected_effect: str = ""

    @classmethod
    def from_json(cls, text: str) -> "EditProposal":
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Controller output did not contain a JSON object")
        value = json.loads(text[start : end + 1])
        return cls(
            hypothesis=str(value.get("hypothesis", "")),
            operations=[EditOperation.from_dict(item) for item in value.get("operations", [])],
            expected_effect=str(value.get("expected_effect", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis": self.hypothesis,
            "operations": [operation.__dict__ for operation in self.operations],
            "expected_effect": self.expected_effect,
        }

