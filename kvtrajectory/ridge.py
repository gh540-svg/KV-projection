from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch


@dataclass
class RidgeSolution:
    weight: torch.Tensor
    bias: torch.Tensor
    n_samples: int
    alpha: float

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight + self.bias


@dataclass
class NormalEquations:
    n: int
    sum_x: torch.Tensor
    sum_y: torch.Tensor
    xtx: torch.Tensor
    xty: torch.Tensor


def accumulate_normal_equations(
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> NormalEquations:
    total: NormalEquations | None = None
    for x, y in batches:
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError("Expected aligned rank-2 X and Y batches")
        x = x.to(device=device, dtype=dtype)
        y = y.to(device=device, dtype=dtype)
        if total is None:
            total = NormalEquations(
                n=0,
                sum_x=torch.zeros(x.shape[1], dtype=dtype, device=device),
                sum_y=torch.zeros(y.shape[1], dtype=dtype, device=device),
                xtx=torch.zeros((x.shape[1], x.shape[1]), dtype=dtype, device=device),
                xty=torch.zeros((x.shape[1], y.shape[1]), dtype=dtype, device=device),
            )
        total.n += x.shape[0]
        total.sum_x += x.sum(dim=0)
        total.sum_y += y.sum(dim=0)
        total.xtx += x.T @ x
        total.xty += x.T @ y
    if total is None or total.n == 0:
        raise ValueError("Cannot fit ridge regression from zero samples")
    return total


def solve_normal_equations(stats: NormalEquations, alpha: float = 0.01) -> RidgeSolution:
    if alpha < 0:
        raise ValueError("alpha must be nonnegative")
    mean_x = stats.sum_x / stats.n
    mean_y = stats.sum_y / stats.n
    centered_xtx = stats.xtx - stats.n * torch.outer(mean_x, mean_x)
    centered_xty = stats.xty - stats.n * torch.outer(mean_x, mean_y)
    identity = torch.eye(centered_xtx.shape[0], dtype=centered_xtx.dtype, device=centered_xtx.device)
    try:
        weight = torch.linalg.solve(centered_xtx + alpha * identity, centered_xty)
    except torch.linalg.LinAlgError:
        weight = torch.linalg.lstsq(centered_xtx + alpha * identity, centered_xty).solution
    bias = mean_y - mean_x @ weight
    return RidgeSolution(weight=weight, bias=bias, n_samples=stats.n, alpha=alpha)


def fit_ridge(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.01,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> RidgeSolution:
    return solve_normal_equations(
        accumulate_normal_equations([(x, y)], dtype=dtype, device=device), alpha=alpha
    )


def r2_score(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    y_true = y_true.to(torch.float64)
    y_pred = y_pred.to(torch.float64)
    residual = torch.sum((y_true - y_pred) ** 2)
    centered = torch.sum((y_true - y_true.mean(dim=0, keepdim=True)) ** 2)
    if centered <= torch.finfo(centered.dtype).eps:
        return float("nan")
    return float((1.0 - residual / centered).item())

