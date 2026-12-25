"""Infinite density level set estimation (a continuum of one-class SVMs)."""

from __future__ import annotations

import torch

from torch_itl._design import Design, as_inputs
from torch_itl._dual import solve_box_dual
from torch_itl.kernels import Gaussian, Kernel
from torch_itl.losses import box_envelope
from torch_itl.model import ITLModel
from torch_itl.sampling import Grid, Sampler, as_sampler


class LevelSetEstimator:
    """Density level sets for every outlier proportion ``theta`` in (0, 1].

    Learns a score ``h(x)(theta)`` in the vv-RKHS of ``k_X k_Theta`` and an
    offset ``t(theta)`` in the RKHS of ``k_b`` (Brault et al., AISTATS 2019,
    Prop. 3.2) by solving

        min_{h, t} 1/n sum_{i,j} w_j (|t(theta_j) - h(x_i)(theta_j)|_+
                                      / theta_j - t(theta_j))
                   + 1/2 sum_j w_j ||h(.)(theta_j)||^2_{H_{k_X}}
                   + lbda/2 ||t||^2_{H_{k_b}}.

    For each ``theta_j`` this is the one-class SVM with ``nu = theta_j``: the
    fraction of training points with ``h(x)(theta) < t(theta)`` (outliers) is
    at most ``theta``, and the fraction with ``h <= t`` at least ``theta``.
    This nu-property is exact for a free offset; the penalty on ``t`` (which
    ties the tasks together) perturbs it by an amount that vanishes with
    ``lbda``.
    ``kernel_theta=Constant()`` with ``kernel_b=Indicator()`` gives back
    q-OCSVM (Glazer et al., 2013).

    The problem is solved through its dual, a box-constrained quadratic
    program over multipliers ``s_ij`` in ``[0, w_j / (n theta_j)]`` with
    quadratic form ``K_X (x) M + (1 1^T) (x) K_b / lbda``, where
    ``M = V (V^T W V)^{-1} V^T``, ``V`` spans the range of
    ``[k_Theta(theta_j, theta_l)]`` and ``W = diag(w)``. When that Gram matrix
    is invertible, ``M = W^{-1}`` does not depend on ``k_Theta``: the tasks
    are then tied only through ``t``, and ``k_Theta`` sets how ``h``
    interpolates between the anchors (the objective sees ``h`` only at the
    anchors; the solution is the one of minimal norm in ``H_K``).

    Args:
        kernel_x: Kernel on inputs.
        kernel_theta: Kernel on outlier proportions.
        kernel_b: Kernel of the offset ``t``.
        lbda: Weight of the norm of ``t``.
        sampler: Quadrature on the proportions; ``Grid(0, 1, 20)`` by default
            (midpoints, so that ``theta > 0``).
        kappa: Smoothing of the positive part (Moreau envelope); with
            ``kappa > 0``, margin points get scores in ``[-kappa, 0]``.
        max_iter: Maximum number of iterations of the dual solver.
        tol: Relative duality gap at which the solver stops.
        eig_tol: Relative threshold under which eigenvalues of the Gram
            matrix of ``k_Theta`` are dropped.

    Attributes:
        model_: The fitted score ``h``, an :class:`torch_itl.ITLModel`.
        coef_t_: Coefficients of ``t`` on ``k_b(., theta_j)``.
        dual_coef_: The dual multipliers ``s``, shape ``(n, m)``.
        duality_gap_, n_iter_, converged_: Solver diagnostics.
    """

    def __init__(
        self,
        kernel_x: Kernel,
        kernel_theta: Kernel | None = None,
        kernel_b: Kernel | None = None,
        lbda: float = 1e-3,
        sampler: Sampler | torch.Tensor | None = None,
        kappa: float = 0.0,
        max_iter: int = 20_000,
        tol: float = 1e-6,
        eig_tol: float = 1e-10,
    ) -> None:
        self.kernel_x = kernel_x
        self.kernel_theta = kernel_theta
        self.kernel_b = kernel_b
        self.lbda = lbda
        self.sampler = sampler
        self.kappa = kappa
        self.max_iter = max_iter
        self.tol = tol
        self.eig_tol = eig_tol

    def fit(self, X: torch.Tensor) -> LevelSetEstimator:
        """Fit on inputs ``X`` of shape ``(n, p)``."""
        if self.lbda <= 0:
            raise ValueError("lbda must be positive")
        if self.kappa < 0:
            raise ValueError("kappa must be non-negative")
        X = as_inputs(X)
        dtype, device = X.dtype, X.device
        n = X.shape[0]
        kernel_theta = self.kernel_theta or Gaussian(10.0)
        kernel_b = self.kernel_b or Gaussian(10.0)
        sampler = Grid(0.0, 1.0, 20) if self.sampler is None else self.sampler
        thetas, w = as_sampler(sampler).sample(dtype, device)
        if thetas.shape[1] != 1 or (thetas <= 0).any() or (thetas > 1).any():
            raise ValueError("anchors must be scalars in (0, 1]")
        tau = thetas[:, 0]

        k_theta = kernel_theta(thetas)
        vals, vecs = torch.linalg.eigh((k_theta + k_theta.T) / 2)
        keep = vals > self.eig_tol * vals.max()
        v, vals = vecs[:, keep], vals[keep]
        m_theta = v @ torch.linalg.solve((v.T * w) @ v, v.T)
        k_b = kernel_b(thetas)
        design = Design.from_grams(self.kernel_x(X), m_theta, k_b)

        lin_row = k_b @ w / self.lbda
        linear = lin_row[None, :].expand(n, -1)
        cap = (w / (n * tau))[None, :].expand(n, -1)
        lo = torch.zeros_like(cap)
        diag = (self.kappa * n * tau / w)[None, :].expand(n, -1)
        constant = float(w @ k_b @ w) / (2 * self.lbda)

        def primal_terms(outputs, s):
            # G(S) = h + K_b 1^T S / lbda, and t = lin_row - K_b 1^T S / lbda
            bias = k_b @ s.sum(0) / self.lbda
            h, t = outputs - bias[None, :], lin_row - bias
            zero = torch.zeros_like(h)
            slack = box_envelope(t[None, :] - h, zero, zero + 1, self.kappa)
            loss = ((slack.mean(0) / tau - t) * w).sum()
            data = loss - (lin_row * s.sum(0)).sum() + constant
            return data, 0.0

        res = solve_box_dual(
            design,
            1.0,
            self.lbda,
            linear,
            lo,
            cap,
            diag,
            primal_terms,
            max_iter=self.max_iter,
            tol=self.tol,
            constant=constant,
        )
        s = res.coef
        # h(.)(theta_j) = sum_i k_X(., x_i) P_ij with P = S M; the
        # representer coefficients of minimal norm are P k_Theta^+.
        alpha = s @ m_theta @ (v / vals) @ v.T
        self.model_ = ITLModel(
            self.kernel_x, kernel_theta, X, thetas, alpha[:, :, None]
        )
        self._kernel_b = kernel_b
        self.coef_t_ = -(s.sum(0) - w) / self.lbda
        self.thetas_, self.weights_ = thetas, w
        self.dual_coef_ = s
        self.objective_ = res.primal
        self.duality_gap_ = res.gap
        self.n_iter_ = res.n_iter
        self.converged_ = res.converged
        return self

    def _check_fitted(self):
        if not hasattr(self, "model_"):
            raise RuntimeError("call fit before predict")

    def offset(self, thetas=None) -> torch.Tensor:
        """The offset ``t(theta)``, shape ``(m'',)``."""
        self._check_fitted()
        thetas = self.thetas_ if thetas is None else thetas
        thetas = thetas if thetas.ndim == 2 else thetas[:, None]
        return self._kernel_b(thetas, self.thetas_) @ self.coef_t_

    def decision_function(self, X, thetas=None) -> torch.Tensor:
        """``h(x)(theta) - t(theta)``, shape ``(n', m'')``; >= 0: inlier."""
        self._check_fitted()
        thetas = self.thetas_ if thetas is None else thetas
        with torch.no_grad():
            h = self.model_(as_inputs(X), thetas)[..., 0]
        return h - self.offset(thetas)[None, :]

    def predict(self, X, thetas=None) -> torch.Tensor:
        """``1`` for inliers and ``-1`` for outliers, shape ``(n', m'')``."""
        scores = self.decision_function(X, thetas)
        return torch.where(scores >= 0, 1.0, -1.0).to(scores.dtype)
