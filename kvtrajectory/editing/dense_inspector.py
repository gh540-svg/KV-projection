from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from typing import Any

import torch

from kvtrajectory.modeling import load_model


def _canonical_name(name: str) -> str:
    while name.startswith("base_model.model."):
        name = name[len("base_model.model.") :]
    if name.startswith("model.model."):
        name = name[len("model.") :]
    return name.replace(".base_layer", "")


def _full_stats(tensor: torch.Tensor) -> dict[str, Any]:
    values = tensor.detach().float().cpu()
    return {
        "shape": list(values.shape),
        "mean": float(values.mean().item()),
        "std": float(values.std().item()) if values.numel() > 1 else 0.0,
        "min": float(values.min().item()),
        "max": float(values.max().item()),
        "abs_max": float(values.abs().max().item()),
        "l2": float(torch.linalg.vector_norm(values).item()),
        "numel": values.numel(),
    }


@dataclass
class DenseCheckpointInspector:
    """Bounded queries backed by every value in two merged dense checkpoints.

    The language model receives bounded JSON results, but every statistic and
    ranking is computed over the complete tensors rather than sampled values.
    """

    previous: dict[str, torch.Tensor]
    current: dict[str, torch.Tensor]
    previous_model: Any | None = None
    current_model: Any | None = None
    max_queries_per_round: int = 8
    max_slice_values: int = 1024
    max_top_entries: int = 128

    @classmethod
    def load(
        cls,
        previous_checkpoint: str,
        current_checkpoint: str,
        *,
        base_model_override: str,
        tokenizer_source: str,
        dtype: str = "float32",
        max_queries_per_round: int = 8,
    ) -> "DenseCheckpointInspector":
        def load_dense(checkpoint: str) -> Any:
            loaded = load_model(
                checkpoint,
                dtype=dtype,
                quantization_bits=None,
                device_map={"": "cpu"},
                attn_implementation="sdpa",
                base_model_override=base_model_override,
                tokenizer_source=tokenizer_source,
            )
            model = loaded.model
            if hasattr(model, "merge_and_unload"):
                model = model.merge_and_unload(safe_merge=True)
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            return model

        previous_model = load_dense(previous_checkpoint)
        current_model = load_dense(current_checkpoint)
        previous = {
            _canonical_name(name): parameter.detach().cpu()
            for name, parameter in previous_model.named_parameters()
        }
        current = {
            _canonical_name(name): parameter.detach().cpu()
            for name, parameter in current_model.named_parameters()
        }
        return cls(
            previous=previous,
            current=current,
            previous_model=previous_model,
            current_model=current_model,
            max_queries_per_round=max_queries_per_round,
        )

    def _pair(self, parameter: str) -> tuple[torch.Tensor, torch.Tensor]:
        name = _canonical_name(parameter)
        if name not in self.previous or name not in self.current:
            raise KeyError(f"Dense parameter is unavailable at both endpoints: {parameter}")
        before, after = self.previous[name], self.current[name]
        if before.shape != after.shape:
            raise ValueError(f"Dense parameter shape changed: {name}")
        return before, after

    def manifest(self) -> dict[str, Any]:
        names = sorted(set(self.previous) | set(self.current))
        entries: list[dict[str, Any]] = []
        total_parameters = 0
        global_delta_sq = 0.0
        missing: list[str] = []
        for name in names:
            before = self.previous.get(name)
            after = self.current.get(name)
            if before is None or after is None or before.shape != after.shape:
                missing.append(name)
                continue
            before_values = before.detach().float()
            after_values = after.detach().float()
            delta_norm = float(
                torch.linalg.vector_norm(after_values - before_values).item()
            )
            before_norm = float(torch.linalg.vector_norm(before_values).item())
            after_norm = float(torch.linalg.vector_norm(after_values).item())
            total_parameters += before.numel()
            global_delta_sq += delta_norm**2
            entries.append(
                {
                    "parameter": name,
                    "shape": list(before.shape),
                    "numel": before.numel(),
                    "previous_l2": before_norm,
                    "current_l2": after_norm,
                    "delta_l2": delta_norm,
                    "relative_delta_l2": delta_norm / max(before_norm, 1e-12),
                }
            )
        return {
            "access_mode": (
                "All merged dense parameter values are available to a bounded external "
                "inspection tool. The manifest covers every named parameter; values are "
                "returned only through explicit bounded queries."
            ),
            "tensor_count": len(entries),
            "total_parameters": total_parameters,
            "global_delta_l2": math.sqrt(global_delta_sq),
            "unmatched_parameters": missing,
            "tensors": entries,
        }

    def _summary(self, parameter: str, top_k: int) -> dict[str, Any]:
        before, after = self._pair(parameter)
        before_values = before.float()
        after_values = after.float()
        delta = after_values - before_values
        result: dict[str, Any] = {
            "parameter": _canonical_name(parameter),
            "previous": _full_stats(before_values),
            "current": _full_stats(after_values),
            "delta": _full_stats(delta),
        }
        if before_values.ndim == 2:
            row_norms = torch.linalg.vector_norm(delta, dim=1)
            column_norms = torch.linalg.vector_norm(delta, dim=0)
            row_k = min(top_k, row_norms.numel())
            column_k = min(top_k, column_norms.numel())
            row_values, row_indices = torch.topk(row_norms, row_k)
            column_values, column_indices = torch.topk(column_norms, column_k)
            result["top_delta_rows"] = [
                {"index": int(index), "l2": float(value)}
                for value, index in zip(row_values, row_indices, strict=True)
            ]
            result["top_delta_columns"] = [
                {"index": int(index), "l2": float(value)}
                for value, index in zip(column_values, column_indices, strict=True)
            ]
        return result

    def _top_entries(self, parameter: str, count: int) -> dict[str, Any]:
        before, after = self._pair(parameter)
        delta = after.float() - before.float()
        count = min(max(1, count), self.max_top_entries, delta.numel())
        values, flat_indices = torch.topk(delta.abs().reshape(-1), count)
        entries = []
        for absolute, flat_index in zip(values, flat_indices, strict=True):
            flat = int(flat_index)
            coordinates = []
            remainder = flat
            for size in reversed(delta.shape):
                coordinates.append(remainder % size)
                remainder //= size
            coordinates.reverse()
            index = tuple(coordinates)
            entries.append(
                {
                    "index": coordinates,
                    "previous": float(before[index].float().item()),
                    "current": float(after[index].float().item()),
                    "delta": float(delta[index].item()),
                    "abs_delta": float(absolute.item()),
                }
            )
        return {"parameter": _canonical_name(parameter), "entries": entries}

    def _slice(self, query: dict[str, Any]) -> dict[str, Any]:
        parameter = str(query["parameter"])
        before, after = self._pair(parameter)
        endpoint = str(query.get("endpoint", "delta"))
        if endpoint == "previous":
            tensor = before.float()
        elif endpoint == "current":
            tensor = after.float()
        elif endpoint == "delta":
            tensor = after.float() - before.float()
        else:
            raise ValueError("endpoint must be previous, current, or delta")
        if tensor.ndim == 1:
            start = int(query.get("start", 0))
            end = int(query.get("end", min(tensor.shape[0], start + 64)))
            selected = tensor[start:end]
            selection = {"start": start, "end_exclusive": end}
        elif tensor.ndim == 2:
            row_start = int(query.get("row_start", 0))
            row_end = int(query.get("row_end", min(tensor.shape[0], row_start + 16)))
            column_start = int(query.get("column_start", 0))
            column_end = int(
                query.get("column_end", min(tensor.shape[1], column_start + 16))
            )
            selected = tensor[row_start:row_end, column_start:column_end]
            selection = {
                "row_start": row_start,
                "row_end_exclusive": row_end,
                "column_start": column_start,
                "column_end_exclusive": column_end,
            }
        else:
            raise ValueError("slice supports only rank-1 or rank-2 tensors")
        if selected.numel() > self.max_slice_values:
            raise ValueError(
                f"slice contains {selected.numel()} values; maximum is {self.max_slice_values}"
            )
        return {
            "parameter": _canonical_name(parameter),
            "endpoint": endpoint,
            "selection": selection,
            "values": selected.cpu().tolist(),
        }

    def execute_queries(self, queries: Any) -> dict[str, Any]:
        if not isinstance(queries, list) or not queries:
            raise ValueError("queries must be a non-empty list")
        if len(queries) > self.max_queries_per_round:
            raise ValueError(
                f"query count {len(queries)} exceeds {self.max_queries_per_round}"
            )
        results = []
        for index, query in enumerate(queries):
            if not isinstance(query, dict):
                results.append({"query_index": index, "error": "query must be an object"})
                continue
            try:
                operation = str(query.get("operation", "summary"))
                parameter = str(query["parameter"])
                if operation == "summary":
                    result = self._summary(
                        parameter, min(max(int(query.get("top_k", 8)), 1), 32)
                    )
                elif operation == "top_entries":
                    result = self._top_entries(parameter, int(query.get("count", 32)))
                elif operation == "slice":
                    result = self._slice(query)
                else:
                    raise ValueError(
                        "operation must be summary, top_entries, or slice"
                    )
                results.append({"query_index": index, "result": result})
            except (KeyError, TypeError, ValueError) as error:
                results.append(
                    {"query_index": index, "error": f"{type(error).__name__}: {error}"}
                )
        return {"results": results}

    def close(self) -> None:
        self.previous.clear()
        self.current.clear()
        self.previous_model = None
        self.current_model = None
        gc.collect()

