"""Parameterized losses ``L(theta, y, h(x)(theta))``.

A loss is any callable ``loss(thetas, y, pred)`` with

- ``thetas``: anchors, shape ``(m, p)``,
- ``y``: targets, shape ``(n, d_y)`` (or ``(n, m, d_y)`` for targets that
  depend on the task),
- ``pred``: predictions ``h(x_i)(theta_j)``, shape ``(n, m, d)``,

returning the matrix of local losses ``L(theta_j, y_i, pred_ij)``, shape
``(n, m)``. The estimators apply the quadrature weights and the ``1/n``
average, so a user-defined loss needs no knowledge of the sampler. Any
differentiable PyTorch expression works with the primal solver.

The smoothed losses are Moreau envelopes: for a loss written as
``max_{a in [lo, hi]} a r``, its ``kappa``-smoothing is
``max_{a in [lo, hi]} a r - kappa a^2 / 2``. This keeps them exactly in step
with the dual solvers, and ``kappa -> 0`` gives back the non-smooth loss.
"""

from __future__ import annotations

import torch


def box_envelope(r, lo, hi, kappa: float) -> torch.Tensor:
    """``max_{a in [lo, hi]} a r - kappa a^2 / 2``, elementwise."""
    if kappa == 0:
        return torch.maximum(lo * r, hi * r)
    a = torch.minimum(torch.maximum(r / kappa, lo), hi)
    return a * r - kappa * a**2 / 2


def _scalar(y: torch.Tensor, pred: torch.Tensor):
    if pred.shape[-1] != 1 or y.shape[-1] != 1:
        raise ValueError("this loss is defined for scalar outputs")
    return y[:, 0][:, None], pred[..., 0]


class Pinball:
    """Pinball loss of quantile regression, ``theta`` in ``(0, 1)``.

    ``L(theta, y, h) = max(theta r, (theta - 1) r)`` with ``r = y - h``.
    With ``kappa > 0``, its Moreau envelope: quadratic for ``r`` in
    ``[kappa (theta - 1), kappa theta]``, which interpolates between
    quantiles (``kappa -> 0``) and expectile-like fits.
    """

    def __init__(self, kappa: float = 0.0) -> None:
        if kappa < 0:
            raise ValueError("kappa must be non-negative")
        self.kappa = float(kappa)

    def __call__(self, thetas, y, pred):
        y, pred = _scalar(y, pred)
        tau = thetas[:, 0][None, :]
        return box_envelope(y - pred, tau - 1, tau, self.kappa)

    def __repr__(self) -> str:
        return f"Pinball(kappa={self.kappa})"


class Expectile:
    """Asymmetric square loss ``|theta - 1{r < 0}| r^2``, ``r = y - h``."""

    def __call__(self, thetas, y, pred):
        y, pred = _scalar(y, pred)
        tau = thetas[:, 0][None, :]
        r = y - pred
        return torch.where(r >= 0, tau, 1 - tau) * r**2

    def __repr__(self) -> str:
        return "Expectile()"


def cost_sensitive_weights(thetas, y) -> torch.Tensor:
    """``|(theta + 1)/2 - 1{y = -1}|``, shape ``(n, m)``, labels in {-1, 1}."""
    tau = (thetas[:, 0][None, :] + 1) / 2
    return torch.where(y[:, 0][:, None] > 0, tau, 1 - tau)


class CostSensitiveHinge:
    """Cost-sensitive hinge loss, ``theta`` in ``[-1, 1]``, labels in {-1, 1}.

    ``L(theta, y, h) = |(theta + 1)/2 - 1{y = -1}| |1 - y h|_+``: ``theta``
    close to ``-1`` puts the weight on class ``-1``, close to ``1`` on class
    ``1``. With ``kappa > 0``, its Moreau envelope.
    """

    def __init__(self, kappa: float = 0.0) -> None:
        if kappa < 0:
            raise ValueError("kappa must be non-negative")
        self.kappa = float(kappa)

    def __call__(self, thetas, y, pred):
        c = cost_sensitive_weights(thetas, y)
        y, pred = _scalar(y, pred)
        return box_envelope(1 - y * pred, torch.zeros_like(c), c, self.kappa)

    def __repr__(self) -> str:
        return f"CostSensitiveHinge(kappa={self.kappa})"


class Square:
    """Square loss ``||y - h||^2 / 2``, for any output dimension.

    Targets may depend on the task: ``y`` of shape ``(n, m, d)`` holds
    ``y_i(theta_j)`` (as in vector-valued ITL), while ``(n, d)`` targets are
    shared by all tasks.
    """

    def __call__(self, thetas, y, pred):
        if y.ndim == 2:
            y = y[:, None, :]
        return ((y - pred) ** 2).sum(-1) / 2

    def __repr__(self) -> str:
        return "Square()"
