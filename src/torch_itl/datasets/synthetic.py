"""Synthetic datasets."""

from __future__ import annotations

import math

import torch


def _generator(seed):
    return torch.Generator().manual_seed(seed)


def _sine_mean(x):
    return -torch.sin(2 * math.pi * x) * (1 + torch.sin(2 * math.pi * x / 3))


def _sine_std(x):
    return 0.2 + (1.5 - x) / 1.5


def sine_quantile(n: int, seed: int = 0, dtype=torch.float64):
    """Sine benchmark of Sangnier et al. (2016), used in the ITL paper.

    ``x`` uniform on ``[0, 1.5]`` and
    ``y = -sin(2 pi x) (1 + sin(2 pi x / 3)) + eps`` with Gaussian noise whose
    standard deviation decreases linearly from 1.2 at ``x = 0`` to 0.2 at
    ``x = 1.5``.

    Returns:
        ``X`` of shape ``(n, 1)`` (sorted) and ``y`` of shape ``(n,)``.
    """
    gen = _generator(seed)
    x = torch.sort(1.5 * torch.rand(n, generator=gen, dtype=dtype)).values
    eps = torch.randn(n, generator=gen, dtype=dtype)
    y = _sine_mean(x) + _sine_std(x) * eps
    return x[:, None], y


def sine_quantile_truth(X, thetas) -> torch.Tensor:
    """True conditional quantiles of :func:`sine_quantile`, ``(n, m)``."""
    x = X.reshape(-1)[:, None]
    tau = torch.as_tensor(thetas, dtype=x.dtype).reshape(-1)[None, :]
    z = math.sqrt(2) * torch.erfinv(2 * tau - 1)
    return _sine_mean(x) + _sine_std(x) * z


def two_moons(n: int, noise: float = 0.4, seed: int = 0, dtype=torch.float64):
    """Two interleaving half circles, labels in {-1, 1}.

    Same construction as scikit-learn's ``make_moons``.
    """
    gen = _generator(seed)
    n_out = n // 2
    n_in = n - n_out
    t_out = torch.linspace(0, math.pi, n_out, dtype=dtype)
    t_in = torch.linspace(0, math.pi, n_in, dtype=dtype)
    outer = torch.stack([torch.cos(t_out), torch.sin(t_out)], 1)
    inner = torch.stack([1 - torch.cos(t_in), 0.5 - torch.sin(t_in)], 1)
    X = torch.cat([outer, inner])
    X = X + noise * torch.randn(n, 2, generator=gen, dtype=dtype)
    y = torch.cat(
        [-torch.ones(n_out, dtype=dtype), torch.ones(n_in, dtype=dtype)]
    )
    perm = torch.randperm(n, generator=gen)
    return X[perm], y[perm]


def circles(
    n: int,
    noise: float = 0.1,
    factor: float = 0.5,
    seed: int = 0,
    dtype=torch.float64,
):
    """Two concentric circles, labels in {-1, 1} (outer is -1)."""
    gen = _generator(seed)
    n_out = n // 2
    n_in = n - n_out
    t_out = torch.linspace(0, 2 * math.pi, n_out + 1, dtype=dtype)[:-1]
    t_in = torch.linspace(0, 2 * math.pi, n_in + 1, dtype=dtype)[:-1]
    outer = torch.stack([torch.cos(t_out), torch.sin(t_out)], 1)
    inner = factor * torch.stack([torch.cos(t_in), torch.sin(t_in)], 1)
    X = torch.cat([outer, inner])
    X = X + noise * torch.randn(n, 2, generator=gen, dtype=dtype)
    y = torch.cat(
        [-torch.ones(n_out, dtype=dtype), torch.ones(n_in, dtype=dtype)]
    )
    perm = torch.randperm(n, generator=gen)
    return X[perm], y[perm]


def gaussian_mixture(n: int, seed: int = 0, dtype=torch.float64):
    """Two-dimensional mixture of three Gaussians, for level set estimation."""
    gen = _generator(seed)
    means = torch.tensor([[0.0, 0.0], [3.0, 3.0], [-2.0, 3.0]], dtype=dtype)
    scales = torch.tensor([1.0, 0.6, 0.4], dtype=dtype)
    probs = torch.tensor([0.5, 0.3, 0.2], dtype=dtype)
    comp = torch.multinomial(probs, n, replacement=True, generator=gen)
    eps = torch.randn(n, 2, generator=gen, dtype=dtype)
    return means[comp] + scales[comp][:, None] * eps
