"""Infinite cost-sensitive classification."""

from __future__ import annotations

import torch

from torch_itl._scalar import ScalarITL
from torch_itl.kernels import Gaussian, Kernel
from torch_itl.losses import CostSensitiveHinge, cost_sensitive_weights
from torch_itl.sampling import Grid, Sampler


class CostSensitiveClassifier(ScalarITL):
    """Binary classifiers for a continuum of class trade-offs.

    Solves

        min_h 1/n sum_{i,j} w_j c_{theta_j}(y_i) |1 - y_i h(x_i)(theta_j)|_+
              + lbda/2 ||f||^2 + lbda_b/2 ||b||^2,

    with ``c_theta(y) = |(theta + 1)/2 - 1{y = -1}|``, ``theta`` in
    ``[-1, 1]`` and labels in {-1, 1}. ``theta`` close to ``-1`` favors the
    correct classification of class ``-1``, close to ``1`` of class ``1``.
    The dual is a box-constrained quadratic program, as for quantiles.

    Args:
        kernel_x: Kernel on inputs.
        kernel_theta: Kernel on the trade-off parameter.
        lbda: Weight of the RKHS norm.
        sampler: Quadrature on ``[-1, 1]``; ``Grid(-1, 1, 32)`` by default.
        kernel_b: Kernel of the bias ``b(theta)``; no bias if ``None``.
        lbda_b: Weight of the bias norm; defaults to ``lbda``.
        kappa: Smoothing of the hinge loss.
        solver: ``"dual"`` (default) or ``"primal"``.
        max_iter: Maximum number of iterations.
        tol: Relative duality gap (dual, default ``1e-8``) or gradient
            tolerance (primal, default ``1e-9``).
    """

    def __init__(
        self,
        kernel_x: Kernel,
        kernel_theta: Kernel | None = None,
        lbda: float = 1e-3,
        sampler: Sampler | torch.Tensor | None = None,
        kernel_b: Kernel | None = None,
        lbda_b: float | None = None,
        kappa: float = 0.0,
        solver: str = "dual",
        max_iter: int = 20_000,
        tol: float | None = None,
    ) -> None:
        super().__init__(
            kernel_x=kernel_x,
            kernel_theta=Gaussian(1.0)
            if kernel_theta is None
            else kernel_theta,
            lbda=lbda,
            sampler=Grid(-1.0, 1.0, 32) if sampler is None else sampler,
            kernel_b=kernel_b,
            lbda_b=lbda_b,
            monotone=None,
            lbda_nc=0.0,
            constraint_sampler=None,
            constraint_inputs=None,
            kappa=kappa,
            kappa_nc=0.0,
            solver=solver,
            max_iter=max_iter,
            tol=tol,
        )

    def _loss(self):
        return CostSensitiveHinge(self.kappa)

    def _check_targets(self, y):
        if not bool(((y == 1) | (y == -1)).all()):
            raise ValueError("labels must be -1 or 1")

    def _value_box(self, y, thetas, weights):
        n = y.shape[0]
        cap = cost_sensitive_weights(thetas, y) * weights[None, :] / n
        pos = y > 0
        zero = torch.zeros_like(cap)
        return torch.where(pos, zero, -cap), torch.where(pos, cap, zero)

    def _value_curvature(self, y, thetas, weights):
        # |C| = (w / n) a with a in [0, c], smoothed by kappa a^2 / (2 c)
        c = cost_sensitive_weights(thetas, y)
        if self.kappa == 0:
            return torch.zeros_like(c), torch.zeros_like(c)
        d = self.kappa * y.shape[0] / (c * weights[None, :])
        return d, d

    def predict(self, X, thetas=None) -> torch.Tensor:
        """Labels in {-1, 1}, shape ``(n', m'')``."""
        scores = self.decision_function(X, thetas)
        return torch.where(scores >= 0, 1.0, -1.0).to(scores.dtype)
