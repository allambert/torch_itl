"""Infinite quantile regression, with optional monotonicity in the level."""

from __future__ import annotations

import torch

from torch_itl._scalar import ScalarITL
from torch_itl.kernels import Gaussian, Kernel
from torch_itl.losses import Pinball, pinball_curvatures
from torch_itl.sampling import Grid, Sampler


class QuantileRegressor(ScalarITL):
    """Learn the whole conditional quantile function ``(x, tau) -> q(x, tau)``.

    Solves (Brault et al., AISTATS 2019, Sec. 3)

        min_h 1/n sum_{i,j} w_j rho_{tau_j}(y_i - h(x_i)(tau_j))
              + lbda/2 ||f||^2 + lbda_b/2 ||b||^2 + monotonicity term,

    with ``rho_tau`` the pinball loss (``kappa``-smoothed if ``kappa > 0``).
    Monotonicity in ``tau`` (non-crossing quantiles) is handled at the
    training inputs (and optional extra inputs) and at derivative anchors
    ``s_l``, either

    - ``monotone="penalty"``: the paper's penalty
      ``lbda_nc / n sum_{i,l} w'_l |-(d/dtau) h(x_i)(s_l)|_+``, or
    - ``monotone="hard"``: the constraints ``(d/dtau) h(x_i)(s_l) >= 0``.

    Either way, the solution expands on ``k_Theta(., tau_j)`` and on
    ``(d2 k_Theta)(., s_l)``. In the dual, the penalty bounds the multipliers
    of the derivative terms by ``lbda_nc w'_l / n`` and the hard constraint
    leaves them unbounded above: both are box-constrained quadratic programs.

    Special cases: ``kernel_theta=Indicator()`` gives independent quantile
    regressions at the anchors; ``kernel_b=Indicator()`` with
    ``sampler=Fixed(levels)`` approximates Joint Quantile Regression
    (Sangnier et al., 2016), whose offsets are free while here they are
    penalized by ``lbda_b`` (take it small).

    Args:
        kernel_x: Kernel on inputs.
        kernel_theta: Kernel on quantile levels.
        lbda: Weight of the RKHS norm.
        sampler: Quadrature on the levels; ``Grid(0, 1, 32)`` by default.
        kernel_b: Kernel of the bias ``b(tau)``; no bias if ``None``.
        lbda_b: Weight of the bias norm; defaults to ``lbda``.
        monotone: ``None``, ``"penalty"`` or ``"hard"``.
        lbda_nc: Weight of the non-crossing penalty.
        constraint_sampler: Derivative anchors; ``None`` reuses the loss
            anchors.
        constraint_inputs: Extra inputs ``(n_c, p)`` where monotonicity is
            also imposed (dual solver, with ``monotone`` set), e.g. a grid
            covering the input domain: without them, quantiles may still
            cross away from the training inputs. The penalty is then
            averaged over the ``n + n_c`` constraint inputs.
        kappa: Smoothing of the pinball loss, as in the paper:
            ``|tau - 1{r < 0}| psi_1^kappa(r)``. Its minimizers go from the
            quantiles (``kappa -> 0``) to the expectiles (large ``kappa``).
        kappa_nc: Smoothing of the non-crossing penalty.
        solver: ``"dual"`` (default) or ``"primal"`` (L-BFGS, no hard
            constraints).
        max_iter: Maximum number of iterations. With hard constraints, the
            solver stops once ``(d/dtau) h >= -1e-5 max(|y|, 1)`` at the
            constraint points (and the gap is reached); very small ``lbda``
            may need more iterations than the default.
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
        monotone: str | None = None,
        lbda_nc: float = 1.0,
        constraint_sampler: Sampler | torch.Tensor | None = None,
        constraint_inputs: torch.Tensor | None = None,
        kappa: float = 0.0,
        kappa_nc: float = 0.0,
        solver: str = "dual",
        max_iter: int = 20_000,
        tol: float | None = None,
    ) -> None:
        super().__init__(
            kernel_x=kernel_x,
            kernel_theta=Gaussian(10.0)
            if kernel_theta is None
            else kernel_theta,
            lbda=lbda,
            sampler=Grid(0.0, 1.0, 32) if sampler is None else sampler,
            kernel_b=kernel_b,
            lbda_b=lbda_b,
            monotone=monotone,
            lbda_nc=lbda_nc,
            constraint_sampler=constraint_sampler,
            constraint_inputs=constraint_inputs,
            kappa=kappa,
            kappa_nc=kappa_nc,
            solver=solver,
            max_iter=max_iter,
            tol=tol,
        )

    def _loss(self):
        return Pinball(self.kappa)

    def _check_targets(self, y):
        pass

    def _value_box(self, y, thetas, weights):
        n = y.shape[0]
        tau = thetas[:, 0][None, :].expand(n, -1)
        scale = weights[None, :] / n
        return scale * (tau - 1), scale * tau

    def _value_curvature(self, y, thetas, weights):
        # dual variables C = (w / n) a, with a the multipliers of the loss
        k_neg, k_pos = pinball_curvatures(thetas, self.kappa)
        scale = weights[None, :] / y.shape[0]
        return k_neg / scale, k_pos / scale

    def predict(self, X, thetas=None) -> torch.Tensor:
        """Conditional quantiles ``q(x, tau)``, shape ``(n', m'')``.

        Args:
            X: Inputs, shape ``(n', p)``.
            thetas: Levels, shape ``(m'',)``; the training anchors if
                ``None``. Any level in ``(0, 1)`` works, not only the
                anchors (unless ``kernel_theta`` is ``Indicator()``).
        """
        return self.decision_function(X, thetas)
