from __future__ import annotations

import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] % 2:
        raise ValueError("RoPE head dimension must be even")
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def rope_cos_sin(
    position_ids: torch.Tensor,
    head_dim: int,
    theta: float,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen/Llama-style non-interleaved RoPE factors, shaped [tokens, head_dim]."""
    if head_dim % 2:
        raise ValueError("head_dim must be even")
    device = device or position_ids.device
    positions = position_ids.to(device=device, dtype=torch.float32).reshape(-1)
    indices = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (indices / head_dim))
    frequencies = torch.outer(positions, inv_freq)
    embedding = torch.cat((frequencies, frequencies), dim=-1)
    return embedding.cos().to(dtype), embedding.sin().to(dtype)


def apply_rope(
    x: torch.Tensor, position_ids: torch.Tensor, theta: float = 1_000_000.0
) -> torch.Tensor:
    cos, sin = rope_cos_sin(
        position_ids, x.shape[-1], theta, device=x.device, dtype=x.dtype
    )
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    return x * cos + rotate_half(x) * sin


def remove_rope(
    x: torch.Tensor, position_ids: torch.Tensor, theta: float = 1_000_000.0
) -> torch.Tensor:
    """Invert orthogonal RoPE for tensors shaped [..., tokens, heads, head_dim]."""
    cos, sin = rope_cos_sin(
        position_ids, x.shape[-1], theta, device=x.device, dtype=x.dtype
    )
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    return x * cos - rotate_half(x) * sin

