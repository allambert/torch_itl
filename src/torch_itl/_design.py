"""Gram matrices of a training design, and their whitened factors."""

from __future__ import annotations

import torch

from torch_itl.kernels import Kernel
from torch_itl.model import anchor_gram


def as_inputs(X: torch.Tensor) -> torch.Tensor:
    if not isinstance(X, torch.Tensor):
        raise TypeError("inputs must be torch tensors")
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError(f"X must be 1D or 2D, got shape {tuple(X.shape)}")
    return X


def working(t: torch.Tensor) -> torch.Tensor:
    """``t`` in the working precision of the dual solvers: float64.

    Their problems are conditioned like ``1 / lbda``, which float32 cannot
    resolve at the usual ``lbda``. Devices without float64 (MPS) fall back to
    the CPU.
    """
    device = t.device if t.device.type != "mps" else torch.device("cpu")
    return t.to(device=device, dtype=torch.float64)


def evaluate(fn, reference: torch.Tensor, X, thetas):
    """``fn(X, thetas)`` in the dtype and device of ``reference``, the result
    returned in those of ``X``."""
    X = as_inputs(X)
    to_ref = dict(dtype=reference.dtype, device=reference.device)
    thetas = torch.as_tensor(thetas).to(**to_ref)
    with torch.no_grad():
        out = fn(X.to(**to_ref), thetas)
    return out.to(dtype=X.dtype, device=X.device)


def as_targets(y: torch.Tensor, n: int) -> tuple[torch.Tensor, bool]:
    """Targets as ``(n, d)`` or ``(n, m, d)``; flag for originally 1D ``y``."""
    if not isinstance(y, torch.Tensor):
        raise TypeError("targets must be torch tensors")
    if y.shape[0] != n:
        raise ValueError(f"X has {n} samples but y has {y.shape[0]}")
    if y.ndim == 1:
        return y[:, None], True
    if y.ndim not in (2, 3):
        raise ValueError(f"y must be 1D, 2D or 3D, got {tuple(y.shape)}")
    return y, False


def factor(gram: torch.Tensor, eig_tol: float) -> torch.Tensor:
    """``F`` with ``gram ~= F F^T``, dropping eigenvalues below ``eig_tol``.

    The threshold is relative to the largest eigenvalue. Returns ``U S^{1/2}``,
    shape ``(q, r)``.
    """
    vals, vecs = torch.linalg.eigh((gram + gram.T) / 2)
    keep = vals > eig_tol * vals.max().clamp_min(torch.finfo(vals.dtype).tiny)
    return vecs[:, keep] * vals[keep].sqrt()


def coef_from_whitened(
    left: torch.Tensor, right: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Map whitened coefficients back to the representer coefficients.

    With ``K = L L^T`` and ``M = R R^T`` (``L = U S^{1/2}``), the coefficients
    ``C = U S^{-1/2} Z S^{-1/2} V^T`` give ``K C M = L Z R^T`` and
    ``<C, K C M> = ||Z||^2``. Here ``U S^{-1/2} = L (L^T L)^{-1}``.
    """
    lpinv = left / (left**2).sum(0)
    rpinv = right / (right**2).sum(0)
    return torch.einsum("ia,abd,qb->iqd", lpinv, z, rpinv)


class Design:
    """The Gram matrices of one fit: ``K_X``, ``M_Theta`` and ``M_b``."""

    def __init__(
        self,
        kernel_x: Kernel,
        kernel_theta: Kernel,
        X: torch.Tensor,
        thetas: torch.Tensor,
        thetas_d: torch.Tensor | None,
        kernel_b: Kernel | None,
    ) -> None:
        self.X = X
        self.thetas = thetas
        self.thetas_d = thetas_d
        self.m = thetas.shape[0]
        self.k_x = kernel_x(X)
        self.m_theta = anchor_gram(kernel_theta, thetas, thetas_d)
        self.m_b = (
            None
            if kernel_b is None
            else anchor_gram(kernel_b, thetas, thetas_d)
        )

    @classmethod
    def from_grams(cls, k_x, m_theta, m_b=None) -> Design:
        """A design given directly by its Gram matrices."""
        design = cls.__new__(cls)
        design.k_x, design.m_theta, design.m_b = k_x, m_theta, m_b
        design.m = m_theta.shape[0]
        return design
