from __future__ import annotations

import torch

from kvtrajectory.editing.dense_inspector import DenseCheckpointInspector


def test_manifest_and_queries_use_complete_dense_tensors():
    before = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    after = before.clone()
    after[2, 3] += 5
    inspector = DenseCheckpointInspector(
        previous={"model.layers.0.self_attn.q_proj.weight": before},
        current={"model.layers.0.self_attn.q_proj.weight": after},
    )
    manifest = inspector.manifest()
    assert manifest["tensor_count"] == 1
    assert manifest["total_parameters"] == 12
    assert manifest["global_delta_l2"] == 5.0

    result = inspector.execute_queries(
        [
            {
                "operation": "summary",
                "parameter": "model.layers.0.self_attn.q_proj.weight",
                "top_k": 1,
            },
            {
                "operation": "top_entries",
                "parameter": "model.layers.0.self_attn.q_proj.weight",
                "count": 1,
            },
        ]
    )
    summary = result["results"][0]["result"]
    top_entry = result["results"][1]["result"]["entries"][0]
    assert summary["delta"]["l2"] == 5.0
    assert summary["top_delta_rows"][0]["index"] == 2
    assert top_entry["index"] == [2, 3]
    assert top_entry["delta"] == 5.0

