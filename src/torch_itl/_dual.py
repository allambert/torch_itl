"""Dual solver shared by quantile regression and cost-sensitive classification.

Both problems, for scalar outputs, with the representer coefficients ``C``
(``n x q``) and the Gram operator

    G(C) = K_X C M / lbda + 1 (1^T C) M_b / lbda_b,

have a dual of the form

    max_{lo <= C <= hi}  <Y, C> - 1/2 <C, G(C)> - 1/2 <D, C^2>,

where ``Y`` holds the targets on the value columns (zero on the derivative
columns), the box comes from the loss (and from the derivative penalty or
constraint), and ``D`` from the smoothing. ``G(C)`` is exactly the matrix of
the primal model's values ``h(x_i)(theta_j)`` (first ``m`` columns) and
derivatives ``(d/dtheta) h(x_i)(s_l)`` (last ``m'`` columns), with primal
coefficients ``C / lbda`` and bias coefficients ``(1^T C) / lbda_b``. This
gives the duality gap at no extra cost.

The solver is ADMM, splitting the quadratic form from the box and the
smoothing. The step ``(G + rho I)^{-1}`` is exact and cheap thanks to the
eigendecompositions of ``K_X`` and ``M`` (plus a ``q x q`` Woodbury correction
for the bias), so ``rho`` can be adapted for free: this is OSQP's scheme
specialized to Kronecker structure. Unlike first-order methods on the dual
(FISTA, even with diagonal rescaling), it is robust to the conditioning of
``G``, hence to small ``lbda`` and to hard constraints.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import warnings

import torch

from torch_itl._design import Design
from torch_itl.estimator import ConvergenceWarning


@dataclass
class DualResult:
    coef: torch.Tensor
    outputs: torch.Tensor
    n_iter: int
    gap: float
    primal: float
    violation: float
    converged: bool


def gram_operator(design: Design, lbda: float, lbda_b: float | None):
    """The map ``C -> G(C)``."""
    kx, mt, mb = design.k_x, design.m_theta, design.m_b

    def apply(c: torch.Tensor) -> torch.Tensor:
        out = kx @ c @ mt / lbda
        if mb is not None:
            out = out + (c.sum(0, keepdim=True) @ mb) / lbda_b
        return out

    return apply


class KroneckerSolver:
    """Solve ``(G + rho I) X = R`` from eigendecompositions of the Grams."""

    def __init__(self, design: Design, lbda: float, lbda_b: float | None):
        s, self.u = torch.linalg.eigh(design.k_x)
        t, self.v = torch.linalg.eigh(design.m_theta)
        self.lam = s.clamp_min(0)[:, None] * t.clamp_min(0)[None, :] / lbda
        self.bias = None
        if design.m_b is not None:
            self.bias = design.m_b / lbda_b
            self.e2 = (self.u.sum(0) ** 2)[:, None]  # (U^T 1)^2

    def set_rho(self, rho: float) -> None:
        self.denom = self.lam + rho
        if self.bias is not None:
            phi = (self.e2 / self.denom).sum(0)
            gram = (self.v * phi) @ self.v.T  # B^T A^{-1} B
            eye = torch.eye(
                gram.shape[0], dtype=gram.dtype, device=gram.device
            )
            self.lu = torch.linalg.lu_factor(eye + gram @ self.bias)

    def _ainv(self, r: torch.Tensor) -> torch.Tensor:
        return self.u @ ((self.u.T @ r @ self.v) / self.denom) @ self.v.T

    def solve(self, r: torch.Tensor) -> torch.Tensor:
        x = self._ainv(r)
        if self.bias is not None:
            # Woodbury: (A + B C B^T)^{-1} with B c = 1 c^T, B^T X = 1^T X.
            w = torch.linalg.lu_solve(*self.lu, x.sum(0)[:, None])[:, 0]
            x = x - self._ainv(torch.ones_like(x[:, :1]) * (self.bias @ w))
        return x


def _quadratic(diag, x: torch.Tensor) -> torch.Tensor:
    """``sum_k D_k(x_k) x_k^2`` with ``D`` depending on the sign of ``x``."""
    d_neg, d_pos = diag
    d = torch.where(x > 0, d_pos, d_neg)
    return torch.where(x != 0, d * x**2, torch.zeros_like(x)).sum()


def _prox_step(v, rho, diag, lo, hi):
    """``argmin_{lo <= z <= hi} D(z) z^2 / 2 + rho (z - v)^2 / 2``."""
    d_neg, d_pos = diag
    d = torch.where(v > 0, d_pos, d_neg)
    return (rho * v / (rho + d)).clamp(lo, hi)


def tolerance_floor(dtype: torch.dtype) -> float:
    """The smallest relative gap that the dtype can certify reliably."""
    return 1e3 * torch.finfo(dtype).eps


class _Certificate:
    """Duality gap and constraint violation at a feasible dual point."""

    def __init__(
        self, apply, linear, diag, primal, dual, tol, constraint_tol, constant
    ):
        self.apply = apply
        self.linear = linear
        self.diag = diag
        self.primal_fn = primal
        self.dual_fn = dual
        self.tol = tol
        self.constraint_tol = constraint_tol
        self.constant = constant
        self.gap = self.primal = self.dual = self.violation = math.inf
        self.outputs = None

    def check(self, x: torch.Tensor) -> bool:
        outputs = self.apply(x)
        if self.dual_fn is None:
            dual = (
                float((self.linear * x).sum())
                - float((x * outputs).sum()) / 2
                - float(_quadratic(self.diag, x)) / 2
                - self.constant
            )
        else:
            dual = float(self.dual_fn(outputs, x))
        primal, violation = self.primal_fn(outputs, x)
        self.outputs = outputs
        self.primal, self.dual = float(primal), dual
        self.gap = self.primal - dual
        self.violation = violation
        scale = max(abs(self.primal), abs(dual), 1e-12)
        return (
            abs(self.gap) <= self.tol * scale
            and violation <= self.constraint_tol
        )


def _admm(solver, linear, lo, hi, diag, cert, max_iter, every):
    rho = float(solver.lam.max()) * 1e-3 + 1e-12
    solver.set_rho(rho)
    alpha = 1.6  # over-relaxation
    z = torch.zeros_like(linear).clamp(lo, hi)
    u = torch.zeros_like(linear)
    for n_iter in range(1, max_iter + 1):
        x = solver.solve(linear + rho * (z - u))
        x_hat = alpha * x + (1 - alpha) * z
        z_prev = z
        z = _prox_step(x_hat + u, rho, diag, lo, hi)
        u = u + x_hat - z
        if n_iter % every == 0 or n_iter == max_iter:
            if cert.check(z):
                return z, n_iter, True
            # Balance the residuals (Stellato et al., 2020, Sec. 5.2).
            r_prim = float((x - z).abs().max()) / max(
                float(x.abs().max()), float(z.abs().max()), 1e-30
            )
            r_dual = float((z - z_prev).abs().max()) / max(
                float(u.abs().max()), 1e-30
            )
            if r_prim > 0 and r_dual > 0:
                new_rho = rho * math.sqrt(r_prim / r_dual)
                if not 0.5 < new_rho / rho < 2:
                    u = u * rho / new_rho
                    rho = new_rho
                    solver.set_rho(rho)
    return z, max_iter, False


def solve_box_dual(
    design: Design,
    lbda: float,
    lbda_b: float | None,
    linear: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    diag: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    primal: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, float]],
    max_iter: int,
    tol: float,
    constraint_tol: float = math.inf,
    check_every: int = 10,
    constant: float = 0.0,
    dual: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> DualResult:
    """Maximize the dual ``<Y, C> - <C, G(C)>/2 - <D(C), C^2>/2 - constant``.

    ``diag`` is ``D``, or a pair ``(D_neg, D_pos)`` applied where ``C < 0``
    and ``C > 0`` (asymmetric smoothing). ``primal(G(C), C)`` returns the
    primal objective at the point associated to ``C`` and the violation of
    hard constraints there; ``dual(G(C), C)``, if given, replaces the generic
    formula of the dual objective (to avoid cancellations).

    Stops when the relative duality gap is below ``tol`` (raised to what the
    dtype can certify) and the violation of hard constraints is below
    ``constraint_tol``. At an infeasible primal point the gap is not a bound,
    which is why the violation is checked separately.
    """
    if isinstance(diag, torch.Tensor):
        diag = (diag, diag)
    tol = max(tol, tolerance_floor(linear.dtype))
    apply = gram_operator(design, lbda, lbda_b)
    cert = _Certificate(
        apply, linear, diag, primal, dual, tol, constraint_tol, constant
    )
    solver = KroneckerSolver(design, lbda, lbda_b)
    x, n_iter, converged = _admm(
        solver, linear, lo, hi, diag, cert, max_iter, check_every
    )
    if not converged:
        warnings.warn(
            f"dual solver stopped at max_iter={max_iter} with "
            f"relative gap {cert.gap / max(abs(cert.primal), 1e-12):.2e} "
            f"(target {tol:.0e}) and constraint violation "
            f"{cert.violation:.2e} (target {constraint_tol:.0e}); increase "
            "max_iter, or lbda",
            ConvergenceWarning,
            stacklevel=3,
        )
    return DualResult(
        coef=x,
        outputs=cert.outputs,
        n_iter=n_iter,
        gap=cert.gap,
        primal=cert.primal,
        violation=cert.violation,
        converged=converged,
    )
