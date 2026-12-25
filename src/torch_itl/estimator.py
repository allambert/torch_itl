"""Generic ITL estimator, solved in the primal by automatic differentiation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import warnings

import torch

from torch_itl._design import (
    Design,
    as_inputs,
    as_targets,
    coef_from_whitened,
    factor,
)
from torch_itl.kernels import Kernel
from torch_itl.model import ITLModel, psd_sqrt
from torch_itl.sampling import Sampler, draw

Loss = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


class ConvergenceWarning(UserWarning):
    """The solver stopped before reaching its tolerance."""


def lbfgs(params, objective, max_iter: int, tol: float) -> int:
    """Minimize ``objective()`` over ``params`` with L-BFGS (strong Wolfe).

    Stops on a gradient below ``tol`` (sup norm), when the objective stalls
    at machine precision, or after ``max_iter`` iterations. Returns the number
    of iterations.
    """
    eps = torch.finfo(params[0].dtype).eps
    optimizer = torch.optim.LBFGS(
        params,
        lr=1,
        max_iter=max_iter,
        max_eval=2 * max_iter,
        tolerance_grad=tol,
        tolerance_change=eps,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        obj = objective()
        obj.backward()
        return obj

    optimizer.step(closure)
    return int(optimizer.state[params[0]].get("n_iter", 0))


def derivative_anchors(penalties, thetas, weights, dtype, device):
    """The derivative anchors shared by all derivative penalties."""
    samplers = {id(p.sampler): p.sampler for p in penalties}
    if not samplers:
        return None, None
    if len(samplers) > 1:
        raise ValueError("all derivative penalties must share one sampler")
    (sampler,) = samplers.values()
    if sampler is None:
        return thetas, weights
    thetas_d, weights_d = draw(sampler, dtype, device)
    if thetas_d.shape[1] != 1:
        raise ValueError("derivative penalties need a 1D hyperparameter space")
    return thetas_d, weights_d


class ITLEstimator:
    """Infinite Task Learning with a user-supplied loss.

    Solves, over the vv-RKHS of ``K = k_X k_Theta A`` (plus an optional bias
    ``b`` in the RKHS of ``k_b``),

        min_h 1/n sum_{i,j} w_j L(theta_j, y_i, h(x_i)(theta_j))
              + sum_p penalty_p(h) + lbda/2 ||f||^2 + lbda_b/2 ||b||^2,

    where ``(theta_j, w_j)`` comes from ``sampler``. The representer theorem
    reduces it to a finite problem, solved with L-BFGS in whitened
    coordinates (the RKHS norm is the Euclidean norm of the variables, which
    keeps the problem well conditioned). The loss only has to be
    differentiable almost everywhere; smoothed losses converge faster.

    Args:
        kernel_x: Kernel on inputs.
        kernel_theta: Kernel on the hyperparameter space.
        loss: Callable ``loss(thetas, y, pred) -> (n, m)``, see
            :mod:`torch_itl.losses`.
        sampler: Quadrature rule on the hyperparameter space, or a tensor of
            anchors.
        lbda: Weight of the RKHS norm.
        A: Output matrix, ``(d, d)`` positive semi-definite; identity if
            ``None``.
        kernel_b: Kernel of the bias ``b(theta)``; no bias if ``None``.
        lbda_b: Weight of the bias norm; defaults to ``lbda``.
        penalties: Derivative penalties such as
            :class:`torch_itl.penalties.NonCrossing`.
        output_dim: Dimension of ``h(x)(theta)``; defaults to the last
            dimension of ``y``.
        max_iter: Maximum number of L-BFGS iterations.
        tol: Tolerance on the gradient (sup norm). L-BFGS also stops when the
            objective stalls at machine precision.
        eig_tol: Relative threshold under which Gram eigenvalues are dropped.

    Attributes:
        model_: The fitted :class:`torch_itl.model.ITLModel`.
        objective_: Final value of the objective.
        n_iter_: Number of L-BFGS iterations.
    """

    def __init__(
        self,
        kernel_x: Kernel,
        kernel_theta: Kernel,
        loss: Loss,
        sampler: Sampler | torch.Tensor,
        lbda: float = 1e-3,
        A: torch.Tensor | None = None,
        kernel_b: Kernel | None = None,
        lbda_b: float | None = None,
        penalties: Sequence = (),
        output_dim: int | None = None,
        max_iter: int = 2000,
        tol: float = 1e-9,
        eig_tol: float = 1e-12,
    ) -> None:
        self.kernel_x = kernel_x
        self.kernel_theta = kernel_theta
        self.loss = loss
        self.sampler = sampler
        self.lbda = lbda
        self.A = A
        self.kernel_b = kernel_b
        self.lbda_b = lbda_b
        self.penalties = penalties
        self.output_dim = output_dim
        self.max_iter = max_iter
        self.tol = tol
        self.eig_tol = eig_tol

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> ITLEstimator:
        """Fit on inputs ``X`` ``(n, p_x)`` and targets ``y``.

        ``y`` has shape ``(n,)``, ``(n, d_y)``, or ``(n, m, d_y)`` for
        targets observed at each anchor.
        """
        if self.lbda <= 0:
            raise ValueError("lbda must be positive")
        X = as_inputs(X)
        y, self._flat = as_targets(y, X.shape[0])
        dtype, device = X.dtype, X.device
        n = X.shape[0]
        d = self.output_dim or y.shape[-1]
        lbda_b = self.lbda if self.lbda_b is None else self.lbda_b

        thetas, weights = draw(self.sampler, dtype, device)
        if y.ndim == 3 and y.shape[1] != thetas.shape[0]:
            raise ValueError("y of shape (n, m, d) needs m anchors")
        thetas_d, weights_d = derivative_anchors(
            self.penalties, thetas, weights, dtype, device
        )
        design = Design(
            self.kernel_x,
            self.kernel_theta,
            X,
            thetas,
            thetas_d,
            self.kernel_b,
        )
        m = design.m
        left = factor(design.k_x, self.eig_tol)
        right = factor(design.m_theta, self.eig_tol)
        right_b = None
        if self.kernel_b is not None:
            right_b = factor(design.m_b, self.eig_tol)
        sqrt_a = None
        if self.A is not None:
            sqrt_a = psd_sqrt(self.A.to(dtype=dtype, device=device))

        z = torch.zeros(
            left.shape[1], right.shape[1], d, dtype=dtype, device=device
        )
        params = [z.requires_grad_(True)]
        z_b = None
        if right_b is not None:
            z_b = torch.zeros(right_b.shape[1], d, dtype=dtype, device=device)
            params.append(z_b.requires_grad_(True))

        def outputs():
            full = torch.einsum("ia,abd,qb->iqd", left, z, right)
            if right_b is not None:
                full = full + (right_b @ z_b)[None]
            if sqrt_a is not None:
                full = full @ sqrt_a
            return full[:, :m], full[:, m:]

        def objective():
            pred, dpred = outputs()
            local = self.loss(thetas, y, pred)
            if local.shape != (n, m):
                raise ValueError(
                    f"the loss returned shape {tuple(local.shape)}, expected "
                    f"(n, m) = {(n, m)}"
                )
            risk = (local * weights[None, :]).sum() / n
            obj = risk + self.lbda / 2 * (z**2).sum()
            if right_b is not None:
                obj = obj + lbda_b / 2 * (z_b**2).sum()
            for penalty in self.penalties:
                obj = obj + penalty(thetas_d, weights_d, dpred)
            return obj

        self.n_iter_ = lbfgs(params, objective, self.max_iter, self.tol)
        if self.n_iter_ >= self.max_iter:
            warnings.warn(
                f"L-BFGS reached max_iter={self.max_iter}",
                ConvergenceWarning,
                stacklevel=2,
            )
        with torch.no_grad():
            self.objective_ = float(objective())
            coef = coef_from_whitened(left, right, z.detach())
            coef_b = None
            if right_b is not None:
                coef_b = right_b.detach() / (right_b**2).sum(0) @ z_b.detach()
        self.model_ = ITLModel(
            self.kernel_x,
            self.kernel_theta,
            X,
            thetas,
            coef,
            thetas_d=thetas_d,
            kernel_b=self.kernel_b,
            coef_b=coef_b,
            A=self.A,
        )
        self.thetas_, self.weights_ = thetas, weights
        return self

    def _check_fitted(self):
        if not hasattr(self, "model_"):
            raise RuntimeError("call fit before predict")

    def _out(self, out: torch.Tensor) -> torch.Tensor:
        return out[..., 0] if self._flat else out

    def predict(
        self, X: torch.Tensor, thetas: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``h(x)(theta)`` for each input and task.

        Args:
            X: Inputs, shape ``(n', p_x)``.
            thetas: Tasks, shape ``(m'',)`` or ``(m'', p)``; the training
                anchors if ``None``.

        Returns:
            Shape ``(n', m'')`` for 1D training targets, else
            ``(n', m'', d)``.
        """
        self._check_fitted()
        thetas = self.thetas_ if thetas is None else thetas
        with torch.no_grad():
            return self._out(self.model_(as_inputs(X), thetas))

    def predict_dtheta(
        self, X: torch.Tensor, thetas: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``(d/dtheta) h(x)(theta)``, with the shapes of :meth:`predict`."""
        self._check_fitted()
        thetas = self.thetas_ if thetas is None else thetas
        with torch.no_grad():
            return self._out(self.model_.dtheta(as_inputs(X), thetas))
