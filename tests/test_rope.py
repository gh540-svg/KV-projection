import torch

from kvtrajectory.rope import apply_rope, remove_rope


def test_rope_round_trip_qwen_layout():
    generator = torch.Generator().manual_seed(7)
    content = torch.randn(13, 3, 8, generator=generator)
    positions = torch.arange(13)
    rotated = apply_rope(content, positions, theta=1_000_000.0)
    recovered = remove_rope(rotated, positions, theta=1_000_000.0)
    torch.testing.assert_close(recovered, content, rtol=1e-5, atol=1e-5)

