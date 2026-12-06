from __future__ import annotations

import torch


def cosine_similarity(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    a = a.to(torch.float64).reshape(-1)
    b = b.to(torch.float64).reshape(-1)
    if a.numel() != b.numel():
        raise ValueError("Cosine similarity requires equal-sized tensors")
    denominator = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if denominator <= eps:
        return float("nan")
    return float(torch.dot(a, b).div(denominator).item())


def normalized_frobenius_drift(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    a = a.to(torch.float64)
    b = b.to(torch.float64)
    if a.shape != b.shape:
        raise ValueError("Drift requires equal shapes")
    scale = 0.5 * (torch.linalg.vector_norm(a) + torch.linalg.vector_norm(b))
    if scale <= eps:
        return float("nan")
    return float((torch.linalg.vector_norm(a - b) / scale).item())


def output_gram_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compare maps through output-space Gram matrices, invariant to input row rotations."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Expected [input, output] matrices with equal output dimension")
    a = a.to(torch.float64)
    b = b.to(torch.float64)
    return cosine_similarity(a.T @ a, b.T @ b)


def align_layer_block_rows(
    weight: torch.Tensor,
    selected_layers: list[int],
    total_source_layers: int,
    block_width: int,
) -> torch.Tensor:
    """Place selected source-layer feature blocks in a common zero-filled coordinate space."""
    if weight.shape[0] != len(selected_layers) * block_width:
        raise ValueError("Weight rows do not match selected layer blocks")
    aligned = torch.zeros(
        (total_source_layers * block_width, weight.shape[1]), dtype=weight.dtype
    )
    for block_index, layer_index in enumerate(selected_layers):
        if not 0 <= layer_index < total_source_layers:
            raise IndexError(f"Source layer {layer_index} is outside trajectory architecture")
        source = slice(block_index * block_width, (block_index + 1) * block_width)
        target = slice(layer_index * block_width, (layer_index + 1) * block_width)
        aligned[target] = weight[source]
    return aligned
