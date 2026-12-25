"""The ITL model given by the representer theorem.

The hypothesis space is the vector-valued RKHS of the decomposable kernel
``K(x, x') = k_X(x, x') k_Theta A``: ``h(x)`` is a function from the
hyperparameter space to ``R^d``. The representer theorems of Brault et al.
(AISTATS 2019) give solutions of the form

    h(x)(theta) = [ sum_i k_X(x, x_i) ( sum_j alpha_ij k_Theta(theta, t_j)
                      + sum_l beta_il (d2 k_Theta)(theta, s_l) ) + b(theta) ]
                  A^{1/2},

with value anchors ``t_j`` (where the loss is evaluated), derivative anchors
``s_l`` (where constraints on ``dh/dtheta`` are imposed) and an optional bias
``b`` in the RKHS of a kernel ``k_b``, expanded on the same anchors.

Coefficients are stored as one tensor of shape ``(n, q, d)`` with
``q = m + m'``: the first ``m`` columns are the ``alpha``, the last ``m'`` the
``beta``. In the anchor basis, Gram matrices are Kronecker products, so that
nothing of size ``nq x nq`` is ever formed.
"""

from __future__ import annotations

import torch

from torch_itl.kernels import Kernel


def anchor_gram(
    kernel: Kernel, thetas: torch.Tensor, thetas_d: torch.Tensor | None
) -> torch.Tensor:
    """Gram matrix of the anchor features ``k(., t_j)`` and ``(d2 k)(., s_l)``.

    Returns the ``(q, q)`` symmetric matrix
    ``[[k(t, t), (d2 k)(t, s)], [(d1 k)(s, t), (d12 k)(s, s)]]``. Its first
    ``m`` rows also give the anchor features evaluated at the value anchors,
    and its last ``m'`` rows their derivatives at the derivative anchors.
    """
    k = kernel(thetas, thetas)
    if thetas_d is None or thetas_d.shape[0] == 0:
        return k
    top = torch.cat([k, kernel.d2(thetas, thetas_d)], dim=1)
    bottom = torch.cat(
        [kernel.d1(thetas_d, thetas), kernel.d12(thetas_d, thetas_d)], dim=1
    )
    gram = torch.cat([top, bottom], dim=0)
    return (gram + gram.T) / 2


def anchor_features(
    kernel: Kernel,
    at: torch.Tensor,
    thetas: torch.Tensor,
    thetas_d: torch.Tensor | None,
    derivative: bool = False,
) -> torch.Tensor:
    """Anchor features evaluated at ``at`` (or their theta-derivatives).

    Returns a ``(len(at), q)`` matrix.
    """
    if not derivative:
        blocks = [kernel(at, thetas)]
        if thetas_d is not None and thetas_d.shape[0] > 0:
            blocks.append(kernel.d2(at, thetas_d))
    else:
        blocks = [kernel.d1(at, thetas)]
        if thetas_d is not None and thetas_d.shape[0] > 0:
            blocks.append(kernel.d12(at, thetas_d))
    return torch.cat(blocks, dim=1)


def psd_sqrt(a: torch.Tensor) -> torch.Tensor:
    """Symmetric square root of a positive semi-definite matrix."""
    a = (a + a.T) / 2
    vals, vecs = torch.linalg.eigh(a)
    if vals.min() < -1e-10 * max(1.0, float(vals.abs().max())):
        raise ValueError("A must be positive semi-definite")
    return (vecs * vals.clamp_min(0).sqrt()) @ vecs.T


class ITLModel:
    """A fitted function ``h: X -> (Theta -> R^d)`` in representer form.

    Args:
        kernel_x: Kernel on inputs.
        kernel_theta: Kernel on hyperparameters.
        x_train: Training inputs, shape ``(n, p_x)``.
        thetas: Value anchors, shape ``(m, p)``.
        coef: Coefficients, shape ``(n, q, d)``.
        thetas_d: Derivative anchors, shape ``(m', 1)``, or ``None``.
        kernel_b: Kernel of the bias ``b(theta)``, or ``None`` for no bias.
        coef_b: Bias coefficients, shape ``(q, d)``.
        A: Positive semi-definite ``(d, d)`` output matrix; identity if
            ``None``.
    """

    def __init__(
        self,
        kernel_x: Kernel,
        kernel_theta: Kernel,
        x_train: torch.Tensor,
        thetas: torch.Tensor,
        coef: torch.Tensor,
        thetas_d: torch.Tensor | None = None,
        kernel_b: Kernel | None = None,
        coef_b: torch.Tensor | None = None,
        A: torch.Tensor | None = None,
    ) -> None:
        self.kernel_x = kernel_x
        self.kernel_theta = kernel_theta
        self.x_train = x_train
        self.thetas = thetas
        self.thetas_d = thetas_d
        self.coef = coef
        self.kernel_b = kernel_b
        self.coef_b = coef_b
        self.A = A
        self._sqrt_a = None if A is None else psd_sqrt(A)
        q = thetas.shape[0] + (0 if thetas_d is None else thetas_d.shape[0])
        if coef.ndim != 3 or coef.shape[:2] != (x_train.shape[0], q):
            raise ValueError(
                f"coef must have shape (n, q, d) = ({x_train.shape[0]}, {q}, "
                f"d), got {tuple(coef.shape)}"
            )
        if (kernel_b is None) != (coef_b is None):
            raise ValueError("give both kernel_b and coef_b, or neither")

    @property
    def output_dim(self) -> int:
        return self.coef.shape[2]

    def _mix(self, raw: torch.Tensor) -> torch.Tensor:
        return raw if self._sqrt_a is None else raw @ self._sqrt_a

    def _raw(self, x, at, derivative):
        at = at if at.ndim == 2 else at[:, None]
        gx = self.kernel_x(x, self.x_train)
        feats = anchor_features(
            self.kernel_theta, at, self.thetas, self.thetas_d, derivative
        )
        raw = torch.einsum("ai,iqd,bq->abd", gx, self.coef, feats)
        if self.kernel_b is not None:
            feats_b = anchor_features(
                self.kernel_b, at, self.thetas, self.thetas_d, derivative
            )
            raw = raw + (feats_b @ self.coef_b)[None]
        return raw

    def __call__(self, x: torch.Tensor, thetas: torch.Tensor) -> torch.Tensor:
        """Values ``h(x_a)(theta_b)``, shape ``(n', m'', d)``."""
        return self._mix(self._raw(x, thetas, derivative=False))

    def dtheta(self, x: torch.Tensor, thetas: torch.Tensor) -> torch.Tensor:
        """Derivatives ``(d/dtheta) h(x_a)(theta_b)``, shape ``(n', m'', d)``.

        Only for a one-dimensional hyperparameter space.
        """
        return self._mix(self._raw(x, thetas, derivative=True))

    def bias(self, thetas: torch.Tensor) -> torch.Tensor:
        """The bias ``b(theta_b)``, shape ``(m'', d)`` (zero without bias)."""
        thetas = thetas if thetas.ndim == 2 else thetas[:, None]
        if self.kernel_b is None:
            return thetas.new_zeros(thetas.shape[0], self.output_dim)
        feats = anchor_features(
            self.kernel_b, thetas, self.thetas, self.thetas_d
        )
        out = feats @ self.coef_b
        return out if self._sqrt_a is None else out @ self._sqrt_a

    def sq_norm(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Squared RKHS norms ``(||f||^2, ||b||^2)`` of the two parts of ``h``.

        ``f`` is the part in ``H_K`` (norm taken with ``A``), ``b`` the bias.
        """
        kx = self.kernel_x(self.x_train)
        m = anchor_gram(self.kernel_theta, self.thetas, self.thetas_d)
        f = torch.einsum("ik,kld,ql,iqd->", kx, self.coef, m, self.coef)
        if self.kernel_b is None:
            return f, f.new_zeros(())
        mb = anchor_gram(self.kernel_b, self.thetas, self.thetas_d)
        b = torch.einsum("qd,ql,ld->", self.coef_b, mb, self.coef_b)
        return f, b
