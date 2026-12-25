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

Two solvers are available:

- ``"admm"`` (default): ADMM splitting the quadratic form from the box and the
  smoothing. The step ``(G + rho I)^{-1}`` is exact and cheap thanks to the
  eigendecompositions of ``K_X`` and ``M`` (plus a ``q x q`` Woodbury
  correction for the bias), so ``rho`` can be adapted for free; this is
  OSQP's scheme specialized to Kronecker structure.
- ``"fista"``: FISTA with adaptive restart after a diagonal (Jacobi)
  rescaling, with the step from the exact Lipschitz constant. Cheaper per
  iteration but sensitive to the conditioning of ``G``, hence to small
  ``lbda``.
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


def _jacobi(gram: torch.Tensor) -> torch.Tensor:
    """``diag(gram)^{-1/2}``, guarded against zero diagonal entries."""
    d = torch.diagonal(gram)
    return d.clamp_min(1e-12 * float(d.max())).rsqrt()


def gram_operator(design: Design, lbda: float, lbda_b: float | None):
    """``G`` and the Jacobi scaling ``s`` (``n x q``) of the dual variables.

    The scaling is a Kronecker product ``s_x s_M^T`` of the inverse square
    roots of the diagonals of ``K_X`` and ``M``: it equalizes the blocks of
    value and derivative anchors, whose scales differ (``(d12 k)(s, s)`` is
    ``2 gamma`` for a Gaussian kernel), while keeping a box constraint a box
    and the Lipschitz constant of the scaled problem exactly computable.
    """
    kx, mt, mb = design.k_x, design.m_theta, design.m_b
    sx, sm = _jacobi(kx), _jacobi(mt)

    def apply(c: torch.Tensor) -> torch.Tensor:
        out = kx @ c @ mt / lbda
        if mb is not None:
            out = out + (c.sum(0, keepdim=True) @ mb) / lbda_b
        return out

    def top(a: torch.Tensor, s: torch.Tensor) -> float:
        return float(torch.linalg.eigvalsh(s[:, None] * a * s[None, :]).max())

    lip = top(kx, sx) * top(mt, sm) / lbda
    if mb is not None:
        lip += float((sx**2).sum()) * top(mb, sm) / lbda_b
    return apply, sx[:, None] * sm[None, :], lip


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


class _Certificate:
    """Duality gap and constraint violation at a feasible dual point."""

    def __init__(self, apply, linear, diag, primal_terms, tol, constant):
        self.constant = constant
        self.apply = apply
        self.linear = linear
        self.diag = diag
        self.primal_terms = primal_terms
        self.tol = tol
        self.gap = self.primal = self.violation = math.inf
        self.outputs = None

    def check(self, x: torch.Tensor) -> bool:
        outputs = self.apply(x)
        quad = float((x * outputs).sum())
        dual = (
            float((self.linear * x).sum())
            - quad / 2
            - float((self.diag * x**2).sum()) / 2
            - self.constant
        )
        data, violation = self.primal_terms(outputs, x)
        self.outputs = outputs
        self.primal = float(data) + quad / 2
        self.gap = self.primal - dual
        self.violation = violation
        scale = max(abs(self.primal), abs(dual), 1e-12)
        out_scale = max(float(outputs.abs().max()), 1.0)
        return (
            abs(self.gap) <= self.tol * scale
            and violation <= math.sqrt(self.tol) * out_scale
        )


def _fista(apply, scale, lip, linear, lo, hi, diag, cert, max_iter, every):
    step = 1.0 / (lip + float((diag * scale**2).max()))
    # Projected gradient in the scaled variables, written in the original
    # ones, with restarts measured in the metric of the scaled problem.
    metric = step * scale**2
    x = torch.zeros_like(linear).clamp(lo, hi)
    y, t = x, 1.0
    for n_iter in range(1, max_iter + 1):
        grad = apply(y) + diag * y - linear
        x_new = (y - metric * grad).clamp(lo, hi)
        if ((y - x_new) * (x_new - x) / scale**2).sum() > 0:
            # Adaptive restart (O'Donoghue and Candes, 2015).
            t, y = 1.0, x
            grad = apply(y) + diag * y - linear
            x_new = (y - metric * grad).clamp(lo, hi)
        t_new = (1 + math.sqrt(1 + 4 * t**2)) / 2
        y = x_new + (t - 1) / t_new * (x_new - x)
        x, t = x_new, t_new
        if (n_iter % every == 0 or n_iter == max_iter) and cert.check(x):
            return x, n_iter, True
    return x, max_iter, False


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
        z = (rho * (x_hat + u) / (rho + diag)).clamp(lo, hi)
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
    diag: torch.Tensor,
    primal_terms: Callable[
        [torch.Tensor, torch.Tensor], tuple[torch.Tensor, float]
    ],
    max_iter: int,
    tol: float,
    method: str = "admm",
    check_every: int = 10,
    constant: float = 0.0,
) -> DualResult:
    """Maximize the dual ``<Y, C> - <C, G(C)>/2 - <D, C^2>/2 - constant``.

    ``primal_terms(G(C), C)`` returns ``(P - <C, G(C)>/2, violation)``: the
    primal objective at the point associated to ``C`` minus the quadratic
    part, and the violation of hard constraints there.

    Stops when the relative duality gap is below ``tol`` and the violation of
    hard constraints is below ``sqrt(tol)`` times the scale of the outputs.
    """
    apply, scale, lip = gram_operator(design, lbda, lbda_b)
    cert = _Certificate(apply, linear, diag, primal_terms, tol, constant)
    if method == "fista":
        x, n_iter, converged = _fista(
            apply,
            scale,
            lip,
            linear,
            lo,
            hi,
            diag,
            cert,
            max_iter,
            check_every,
        )
    elif method == "admm":
        solver = KroneckerSolver(design, lbda, lbda_b)
        x, n_iter, converged = _admm(
            solver, linear, lo, hi, diag, cert, max_iter, check_every
        )
    else:
        raise ValueError(f"unknown dual method {method!r}")
    if not converged:
        warnings.warn(
            f"dual solver ({method}) stopped at max_iter={max_iter} with "
            f"relative gap {cert.gap / max(abs(cert.primal), 1e-12):.2e} and "
            f"constraint violation {cert.violation:.2e}",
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
