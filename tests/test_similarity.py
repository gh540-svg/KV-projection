import pytest
import torch

from kvtrajectory.similarity import (
    align_layer_block_rows,
    cosine_similarity,
    normalized_frobenius_drift,
    output_gram_similarity,
)


def test_projection_similarity_and_alignment():
    weight = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    aligned = align_layer_block_rows(weight, [2, 0], total_source_layers=3, block_width=3)
    torch.testing.assert_close(aligned[6:9], weight[:3])
    torch.testing.assert_close(aligned[:3], weight[3:])
    assert cosine_similarity(aligned, aligned) == 1.0
    assert normalized_frobenius_drift(aligned, aligned) == 0.0
    assert output_gram_similarity(weight, weight) == pytest.approx(1.0)

