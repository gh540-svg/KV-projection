import torch

from kvtrajectory.ridge import fit_ridge, r2_score


def test_centered_ridge_recovers_affine_map():
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(500, 5, generator=generator)
    weight = torch.randn(5, 3, generator=generator)
    bias = torch.tensor([0.2, -1.5, 3.0])
    y = x @ weight + bias
    solution = fit_ridge(x, y, alpha=1e-8)
    assert r2_score(y, solution.predict(x.double()).float()) > 0.999999
    torch.testing.assert_close(solution.bias.float(), bias, rtol=1e-4, atol=1e-4)

