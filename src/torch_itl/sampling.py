"""Quadrature rules on the hyperparameter space.

ITL replaces the integral over the tasks, ``int L(theta, y, h(x)(theta))
dmu(theta)``, by the weighted sum ``sum_j w_j L(theta_j, y, h(x)(theta_j))``.
A sampler returns the anchors ``theta_j`` (shape ``(m, p)``) and the weights
``w_j`` (shape ``(m,)``, summing to one). All samplers here target the uniform
measure on a box ``[low, high]^p``.
"""

from __future__ import annotations

import math

import torch


class Sampler:
    """Base class: ``sample()`` returns ``(thetas, weights)``."""

    def sample(
        self, dtype: torch.dtype = torch.float64, device=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class _Box(Sampler):
    def __init__(self, low, high, m: int) -> None:
        if m < 1:
            raise ValueError(f"m must be positive, got {m}")
        self.low = low
        self.high = high
        self.m = int(m)

    def _bounds(self, dtype, device):
        low = torch.as_tensor(self.low, dtype=dtype, device=device).reshape(-1)
        high = torch.as_tensor(self.high, dtype=dtype, device=device)
        high = high.reshape(-1)
        if low.shape != high.shape:
            raise ValueError("low and high must have the same shape")
        if (high <= low).any():
            raise ValueError("high must be larger than low")
        return low, high

    def _uniform_weights(self, dtype, device):
        return torch.full((self.m,), 1.0 / self.m, dtype=dtype, device=device)


class Grid(_Box):
    """Midpoint rule on ``[low, high]``: ``m`` equispaced anchors.

    Midpoints keep the anchors away from the boundary, where losses such as
    the pinball loss at levels 0 and 1 degenerate.
    """

    def sample(self, dtype=torch.float64, device=None):
        low, high = self._bounds(dtype, device)
        if low.numel() != 1:
            raise ValueError("Grid is one-dimensional; use Sobol instead")
        j = torch.arange(self.m, dtype=dtype, device=device)
        thetas = low + (j + 0.5) * (high - low) / self.m
        return thetas[:, None], self._uniform_weights(dtype, device)

    def __repr__(self) -> str:
        return f"Grid({self.low}, {self.high}, m={self.m})"


class GaussLegendre(_Box):
    """Gauss-Legendre quadrature on ``[low, high]``.

    Exact for polynomials of degree ``2m - 1``; nodes and weights come from the
    Golub-Welsch eigenvalue method.
    """

    def sample(self, dtype=torch.float64, device=None):
        low, high = self._bounds(dtype, device)
        if low.numel() != 1:
            raise ValueError("GaussLegendre is one-dimensional")
        k = torch.arange(1, self.m, dtype=torch.float64)
        off = k / torch.sqrt(4 * k**2 - 1)
        jacobi = torch.diag(off, 1) + torch.diag(off, -1)
        nodes, vecs = torch.linalg.eigh(jacobi)
        weights = vecs[0] ** 2  # sums to one: normalized measure on [-1, 1]
        nodes = nodes.to(dtype=dtype, device=device)
        weights = weights.to(dtype=dtype, device=device)
        thetas = low + (nodes + 1) / 2 * (high - low)
        return thetas[:, None], weights

    def __repr__(self) -> str:
        return f"GaussLegendre({self.low}, {self.high}, m={self.m})"


class Sobol(_Box):
    """Quasi Monte Carlo with a Sobol sequence on ``[low, high]^p``.

    Args:
        low, high: Bounds of the box; scalars or sequences of length ``p``.
        m: Number of anchors.
        scramble: Owen scrambling; unscrambled sequences start at ``low``.
        seed: Seed of the scrambling.
        skip: Number of initial points to drop (``1`` drops ``low`` when not
            scrambling).
    """

    def __init__(self, low, high, m, scramble=True, seed=0, skip=0) -> None:
        super().__init__(low, high, m)
        self.scramble = scramble
        self.seed = seed
        self.skip = skip

    def sample(self, dtype=torch.float64, device=None):
        low, high = self._bounds(dtype, device)
        engine = torch.quasirandom.SobolEngine(
            low.numel(), scramble=self.scramble, seed=self.seed
        )
        if self.skip:
            engine.fast_forward(self.skip)
        u = engine.draw(self.m, dtype=torch.float64).to(dtype=dtype)
        thetas = low + u.to(device) * (high - low)
        return thetas, self._uniform_weights(dtype, device)

    def __repr__(self) -> str:
        return f"Sobol({self.low}, {self.high}, m={self.m})"


class MonteCarlo(_Box):
    """Independent uniform draws on ``[low, high]^p``."""

    def __init__(self, low, high, m, seed=0) -> None:
        super().__init__(low, high, m)
        self.seed = seed

    def sample(self, dtype=torch.float64, device=None):
        low, high = self._bounds(dtype, device)
        gen = torch.Generator().manual_seed(self.seed)
        u = torch.rand(self.m, low.numel(), generator=gen, dtype=dtype)
        thetas = low + u.to(device) * (high - low)
        return thetas, self._uniform_weights(dtype, device)

    def __repr__(self) -> str:
        return f"MonteCarlo({self.low}, {self.high}, m={self.m})"


class Fixed(Sampler):
    """User-given anchors and weights (uniform weights by default).

    A discrete measure ``mu = sum_j w_j delta_{theta_j}`` turns ITL into
    multi-task learning on the anchors, as in Joint Quantile Regression.
    """

    def __init__(self, thetas, weights=None) -> None:
        self.thetas = thetas
        self.weights = weights

    def sample(self, dtype=torch.float64, device=None):
        thetas = torch.as_tensor(self.thetas, dtype=dtype, device=device)
        if thetas.ndim == 1:
            thetas = thetas[:, None]
        m = thetas.shape[0]
        if self.weights is None:
            weights = torch.full((m,), 1.0 / m, dtype=dtype, device=device)
        else:
            weights = torch.as_tensor(self.weights, dtype=dtype, device=device)
            if weights.shape != (m,):
                raise ValueError("weights must have shape (m,)")
            if not bool((weights > 0).all()):
                raise ValueError(
                    "weights must be positive (drop the anchors of weight 0)"
                )
            if not math.isclose(float(weights.sum()), 1.0, rel_tol=1e-9):
                raise ValueError("weights must sum to one")
        return thetas, weights

    def __repr__(self) -> str:
        return f"Fixed(m={len(self.thetas)})"


def as_sampler(sampler: Sampler | torch.Tensor) -> Sampler:
    """Accept a tensor of anchors wherever a sampler is expected."""
    if isinstance(sampler, Sampler):
        return sampler
    return Fixed(sampler)


def draw(sampler: Sampler | torch.Tensor, dtype=torch.float64, device=None):
    """Sample anchors and check that their weights are positive."""
    thetas, weights = as_sampler(sampler).sample(dtype, device)
    if not bool(((weights > 0) & torch.isfinite(weights)).all()):
        raise ValueError("the sampler returned non-positive weights")
    return thetas, weights
