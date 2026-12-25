"""Shared machinery of the scalar-output estimators with a dual solver."""

from __future__ import annotations

import math
import warnings

import torch

from torch_itl._design import Design, as_inputs, evaluate, working
from torch_itl._dual import solve_box_dual
from torch_itl.estimator import ITLEstimator, derivative_anchors
from torch_itl.model import ITLModel
from torch_itl.penalties import NonCrossing
from torch_itl.sampling import draw

MONOTONE = (None, "penalty", "hard")


class ScalarITL:
    """Base class: ITL with a scalar output, a loss written as
    ``max_{a in box} a (y - h)``-like form, and an optional monotonicity
    term in ``theta``.

    Subclasses define ``_loss`` (the loss object, used by both solvers),
    ``_value_box`` and ``_value_curvature`` (the dual box of the loss
    multipliers and the curvatures of the smoothing, on each side of zero),
    and ``_check_targets``.
    """

    def __init__(
        self,
        kernel_x,
        kernel_theta,
        lbda,
        sampler,
        kernel_b,
        lbda_b,
        monotone,
        lbda_nc,
        constraint_sampler,
        constraint_inputs,
        kappa,
        kappa_nc,
        solver,
        max_iter,
        tol,
    ) -> None:
        self.kernel_x = kernel_x
        self.kernel_theta = kernel_theta
        self.lbda = lbda
        self.sampler = sampler
        self.kernel_b = kernel_b
        self.lbda_b = lbda_b
        self.monotone = monotone
        self.lbda_nc = lbda_nc
        self.constraint_sampler = constraint_sampler
        self.constraint_inputs = constraint_inputs
        self.kappa = kappa
        self.kappa_nc = kappa_nc
        self.solver = solver
        self.max_iter = max_iter
        self.tol = tol

    # -- to be defined by subclasses ---------------------------------------
    def _loss(self):
        raise NotImplementedError

    def _value_box(self, y, thetas, weights):
        raise NotImplementedError

    def _value_curvature(self, y, thetas, weights):
        raise NotImplementedError

    def _check_targets(self, y):
        raise NotImplementedError

    # ----------------------------------------------------------------------
    def _validate(self):
        if self.monotone not in MONOTONE:
            raise ValueError(f"monotone must be one of {MONOTONE}")
        if self.solver not in ("dual", "primal"):
            raise ValueError("solver must be 'dual' or 'primal'")
        if self.lbda <= 0:
            raise ValueError("lbda must be positive")
        if self.kappa < 0 or self.kappa_nc < 0 or self.lbda_nc < 0:
            raise ValueError("kappa, kappa_nc and lbda_nc must be >= 0")
        if self.solver == "primal" and self.monotone == "hard":
            raise ValueError(
                "hard monotonicity constraints need solver='dual'"
            )
        if self.solver == "primal" and self.constraint_inputs is not None:
            raise ValueError("constraint_inputs need solver='dual'")
        if self.constraint_inputs is not None and not self._penalties():
            raise ValueError(
                "constraint_inputs only carry monotonicity terms: they need "
                "monotone='hard', or monotone='penalty' with lbda_nc > 0"
            )

    @property
    def _tol(self):
        if self.tol is not None:
            return self.tol
        return 1e-8 if self.solver == "dual" else 1e-9

    @property
    def _lbda_b(self):
        return self.lbda if self.lbda_b is None else self.lbda_b

    def _penalties(self):
        if self.monotone == "penalty" and self.lbda_nc > 0:
            return [
                NonCrossing(
                    self.lbda_nc, self.constraint_sampler, self.kappa_nc
                )
            ]
        if self.monotone == "hard":
            return [NonCrossing(1.0, self.constraint_sampler)]
        return []

    def fit(self, X: torch.Tensor, y: torch.Tensor):
        """Fit on inputs ``X`` ``(n, p)`` and scalar targets ``y`` ``(n,)``."""
        self._validate()
        X = as_inputs(X)
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError("y must have shape (n,)")
        self._check_targets(y)
        if self.solver == "primal":
            return self._fit_primal(X, y)
        return self._fit_dual(working(X), working(y)[:, None])

    def _fit_primal(self, X, y):
        if self.kappa == 0 or (self.monotone and self.kappa_nc == 0):
            warnings.warn(
                "the primal solver (L-BFGS) can stop early on a non-smooth "
                "objective without noticing; use kappa > 0 (and "
                "kappa_nc > 0), or solver='dual'",
                UserWarning,
                stacklevel=3,
            )
        est = ITLEstimator(
            self.kernel_x,
            self.kernel_theta,
            self._loss(),
            self.sampler,
            lbda=self.lbda,
            kernel_b=self.kernel_b,
            lbda_b=self.lbda_b,
            penalties=self._penalties(),
            max_iter=self.max_iter,
            tol=self._tol,
        ).fit(X, y)
        self.model_ = est.model_
        self.thetas_, self.weights_ = est.thetas_, est.weights_
        self.objective_ = est.objective_
        self.n_iter_ = est.n_iter_
        return self

    def _dual_problem(self, y, thetas, weights, thetas_d, weights_d, n_extra):
        """Linear term, box and smoothing of the dual, and the primal.

        Rows ``n:`` of the design are extra constraint inputs: they carry no
        loss (their value multipliers are boxed to zero), only derivative
        terms.
        """
        n, m = y.shape[0], thetas.shape[0]
        lo_v, hi_v = self._value_box(y, thetas, weights)
        d_neg, d_pos = (
            d.expand(n, m) for d in self._value_curvature(y, thetas, weights)
        )
        pad = y.new_zeros(n_extra, m)
        lin = [torch.cat([y.expand(n, m), pad])]
        lo = [torch.cat([lo_v, pad])]
        hi = [torch.cat([hi_v, pad])]
        diag_neg = [torch.cat([d_neg, pad])]
        diag_pos = [torch.cat([d_pos, pad])]
        n_c = n + n_extra  # rows carrying derivative terms
        penalties = self._penalties()
        if penalties:
            md = thetas_d.shape[0]
            zero = y.new_zeros(n_c, md)
            lo.append(zero)
            lin.append(zero)
            diag_neg.append(zero)
            if self.monotone == "hard":
                hi.append(torch.full_like(zero, torch.inf))
                diag_pos.append(zero)
            else:
                cap = self.lbda_nc * weights_d[None, :] / n_c
                hi.append(cap.expand(n_c, md))
                diag_pos.append((self.kappa_nc / cap).expand(n_c, md))
        loss = self._loss()

        def primal(outputs, coef):
            values, deriv = outputs[:n, :m], outputs[:, m:]
            local = loss(thetas, y, values[..., None])
            obj = (local * weights[None, :]).sum() / n
            obj = obj + (outputs * coef).sum() / 2  # the RKHS norms
            violation = 0.0
            if penalties and self.monotone == "penalty":
                # averaged over the n_c rows carrying derivative terms
                obj = obj + penalties[0](thetas_d, weights_d, deriv[..., None])
            elif penalties:
                violation = float((-deriv).clamp_min(0).max())
            return obj, violation

        cat = lambda parts: torch.cat(parts, dim=1)  # noqa: E731
        diag = (cat(diag_neg), cat(diag_pos))
        return cat(lin), cat(lo), cat(hi), diag, primal

    def _fit_dual(self, X, y):
        dtype, device = X.dtype, X.device
        thetas, weights = draw(self.sampler, dtype, device)
        if thetas.shape[1] != 1:
            raise ValueError("the dual solver needs a 1D hyperparameter space")
        thetas_d, weights_d = derivative_anchors(
            self._penalties(), thetas, weights, dtype, device
        )
        X_all, n_extra = X, 0
        if thetas_d is not None and self.constraint_inputs is not None:
            X_c = as_inputs(self.constraint_inputs).to(X)
            X_all, n_extra = torch.cat([X, X_c]), X_c.shape[0]
        design = Design(
            self.kernel_x,
            self.kernel_theta,
            X_all,
            thetas,
            thetas_d,
            self.kernel_b,
        )
        lin, lo, hi, diag, primal = self._dual_problem(
            y, thetas, weights, thetas_d, weights_d, n_extra
        )
        constraint_tol = math.inf
        if self.monotone == "hard":
            # (d/dtheta) h >= -constraint_tol, in units of y per unit theta.
            constraint_tol = 1e-5 * max(float(y.abs().max()), 1.0)
        res = solve_box_dual(
            design,
            self.lbda,
            self._lbda_b,
            lin,
            lo,
            hi,
            diag,
            primal,
            max_iter=self.max_iter,
            tol=self._tol,
            constraint_tol=constraint_tol,
        )
        coef_b = None
        if self.kernel_b is not None:
            coef_b = res.coef.sum(0)[:, None] / self._lbda_b
        self.model_ = ITLModel(
            self.kernel_x,
            self.kernel_theta,
            X_all,
            thetas,
            (res.coef / self.lbda)[:, :, None],
            thetas_d=thetas_d,
            kernel_b=self.kernel_b,
            coef_b=coef_b,
        )
        self.thetas_, self.weights_ = thetas, weights
        self.dual_coef_ = res.coef
        self.objective_ = res.primal
        self.duality_gap_ = res.gap
        self.constraint_violation_ = res.violation
        self.n_iter_ = res.n_iter
        self.converged_ = res.converged
        return self

    def _check_fitted(self):
        if not hasattr(self, "model_"):
            raise RuntimeError("call fit before predict")

    def decision_function(self, X, thetas=None) -> torch.Tensor:
        """``h(x)(theta)``, shape ``(n', m'')``; anchors by default.

        Returned in the dtype and on the device of ``X``.
        """
        self._check_fitted()
        thetas = self.thetas_ if thetas is None else thetas
        ref = self.model_.x_train
        return evaluate(self.model_, ref, X, thetas)[..., 0]

    def predict_dtheta(self, X, thetas=None) -> torch.Tensor:
        """``(d/dtheta) h(x)(theta)``, shape ``(n', m'')``."""
        self._check_fitted()
        thetas = self.thetas_ if thetas is None else thetas
        ref = self.model_.x_train
        return evaluate(self.model_.dtheta, ref, X, thetas)[..., 0]
