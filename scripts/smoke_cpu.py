"""Fast dependency/import and mathematical smoke check; does not download models."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kvtrajectory.ridge import fit_ridge, r2_score  # noqa: E402
from kvtrajectory.rope import apply_rope, remove_rope  # noqa: E402


def main() -> None:
    x = torch.randn(64, 4, generator=torch.Generator().manual_seed(1))
    y = x @ torch.tensor([[1.0], [2.0], [-1.0], [0.5]]) + 0.3
    solution = fit_ridge(x, y, alpha=1e-6)
    assert r2_score(y, solution.predict(x.double())) > 0.999
    representation = torch.randn(16, 2, 8)
    positions = torch.arange(16)
    assert torch.allclose(
        remove_rope(apply_rope(representation, positions), positions), representation, atol=1e-5
    )
    print("CPU smoke check passed")


if __name__ == "__main__":
    main()
