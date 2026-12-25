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

The built-in losses are written as ``max_{a in [lo, hi]} a r`` with ``r``
linear in the prediction, and their ``kappa``-smoothing as in Brault et al.
(2019, App. "Smoothifying the cost function"): the absolute value and the
positive part become the Huber-like functions ``psi_1^kappa`` and
``psi_+^kappa``, while the asymmetric weights are kept. In conjugate form,
this is ``max_{a in [lo, hi]} a r - k(a) a^2 / 2`` with a curvature ``k(a)``
that may differ on each side of zero (see :func:`envelope`), which keeps the
losses exactly in step with the dual solvers. ``kappa -> 0`` gives back the
non-smooth loss.
"""

from __future__ import annotations

import torch


def envelope(r, lo, hi, k_neg, k_pos) -> torch.Tensor:
    """``max_{a in [lo, hi]} a r - (k_pos a_+^2 + k_neg a_-^2) / 2``.

    Elementwise, for ``lo <= 0 <= hi`` and curvatures ``k_neg, k_pos >= 0``
    (zero: no smoothing on that side; ``inf``: allowed where the bound on
    that side is zero).
    """
    r = torch.as_tensor(r)
    as_t = lambda v: torch.as_tensor(v, dtype=r.dtype, device=r.device)  # noqa: E731
    lo, hi, k_neg, k_pos = map(as_t, (lo, hi, k_neg, k_pos))
    pos = r >= 0
    k = torch.where(pos, k_pos, k_neg)
    bound = torch.where(pos, hi, lo)
    free = r / torch.where(k > 0, k, torch.ones_like(k))
    a = torch.where((k == 0) | (free.abs() >= bound.abs()), bound, free)
    penalty = torch.where(a != 0, k * a**2 / 2, torch.zeros_like(a))
    return a * r - penalty


def box_envelope(r, lo, hi, kappa: float) -> torch.Tensor:
    """:func:`envelope` with the same curvature ``kappa`` on both sides.

    For ``[lo, hi] = [0, 1]`` this is ``psi_+^kappa``, the positive part
    smoothed into ``r^2 / (2 kappa)`` on ``[0, kappa]``.
    """
    return envelope(r, lo, hi, kappa, kappa)


def pinball_curvatures(thetas, kappa: float):
    """``(k_neg, k_pos) = (kappa / (1 - theta), kappa / theta)``, ``(1, m)``.

    The conjugate form of ``|theta - 1{r < 0}| psi_1^kappa(r)``.
    """
    tau = thetas[:, 0][None, :]
    if kappa == 0:
        zero = torch.zeros_like(tau)
        return zero, zero
    return kappa / (1 - tau), kappa / tau


def _scalar(y: torch.Tensor, pred: torch.Tensor):
    """Targets as ``(n, 1)`` or ``(n, m)`` and predictions as ``(n, m)``."""
    if pred.shape[-1] != 1 or y.shape[-1] != 1:
        raise ValueError("this loss is defined for scalar outputs")
    if y.ndim == 3:
        if y.shape[:2] != pred.shape[:2]:
            raise ValueError(
                f"targets of shape {tuple(y.shape)} do not match predictions "
                f"of shape {tuple(pred.shape)}"
            )
        return y[..., 0], pred[..., 0]
    if y.ndim != 2:
        raise ValueError(f"targets must be 2D or 3D, got {tuple(y.shape)}")
    return y, pred[..., 0]


class Pinball:
    """Pinball loss of quantile regression, ``theta`` in ``(0, 1)``.

    ``L(theta, y, h) = max(theta r, (theta - 1) r)`` with ``r = y - h``.
    With ``kappa > 0``, the paper's smoothing
    ``|theta - 1{r < 0}| psi_1^kappa(r)``, quadratic for ``|r| <= kappa``:
    its minimizers are M-quantiles, which go from the quantiles
    (``kappa -> 0``) to the expectiles (``kappa -> inf``).
    """

    def __init__(self, kappa: float = 0.0) -> None:
        if kappa < 0:
            raise ValueError("kappa must be non-negative")
        self.kappa = float(kappa)

    def __call__(self, thetas, y, pred):
        y, pred = _scalar(y, pred)
        tau = thetas[:, 0][None, :]
        k_neg, k_pos = pinball_curvatures(thetas, self.kappa)
        return envelope(y - pred, tau - 1, tau, k_neg, k_pos)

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
    """``|(theta + 1)/2 - 1{y = -1}|``, shape ``(n, m)``, labels in {-1, 1}.

    ``y`` has shape ``(n, 1)``, ``(n, m)`` or ``(n, m, 1)``.
    """
    tau = (thetas[:, 0][None, :] + 1) / 2
    if y.ndim == 3:
        y = y[..., 0]
    return torch.where(y > 0, tau, 1 - tau)


class CostSensitiveHinge:
    """Cost-sensitive hinge loss, ``theta`` in ``[-1, 1]``, labels in {-1, 1}.

    ``L(theta, y, h) = |(theta + 1)/2 - 1{y = -1}| |1 - y h|_+``: ``theta``
    close to ``-1`` puts the weight on class ``-1``, close to ``1`` on class
    ``1``. With ``kappa > 0``, the paper's smoothing
    ``c psi_+^kappa(1 - y h)`` (``c`` the weight above).
    """

    def __init__(self, kappa: float = 0.0) -> None:
        if kappa < 0:
            raise ValueError("kappa must be non-negative")
        self.kappa = float(kappa)

    def __call__(self, thetas, y, pred):
        c = cost_sensitive_weights(thetas, y)
        y, pred = _scalar(y, pred)
        return envelope(1 - y * pred, 0, c, 0, self.kappa / c)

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
