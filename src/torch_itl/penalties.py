"""Penalties on the derivative of ``theta -> h(x)(theta)``.

A derivative penalty is evaluated at the training inputs and at its own
derivative anchors ``(s_l, w'_l)``. By the representer theorem, the solution
then carries terms ``beta_il (d2 k_Theta)(., s_l)``; the estimators add them
automatically.

A penalty is a callable ``penalty(thetas_d, weights_d, dpred)`` with
``dpred[i, l] = (d/dtheta) h(x_i)(s_l)`` of shape ``(n, m', d)``, returning a
scalar. It has a ``sampler`` attribute (``None`` to reuse the loss anchors).
"""

from __future__ import annotations

import torch

from torch_itl.losses import box_envelope
from torch_itl.sampling import Sampler


class NonCrossing:
    """Penalty for decreasing ``theta -> h(x)(theta)`` (paper, Eq. 10).

    ``lbda_nc / n sum_{i, l} w'_l |-(d/dtheta) h(x_i)(s_l)|_+``, summed over
    output coordinates. With ``kappa > 0``, the positive part is replaced by
    the paper's ``psi_+^kappa``, quadratic on ``[0, kappa]``.

    Args:
        lbda_nc: Weight of the penalty.
        sampler: Derivative anchors; ``None`` reuses the loss anchors.
        kappa: Smoothing parameter.
    """

    def __init__(
        self,
        lbda_nc: float = 1.0,
        sampler: Sampler | None = None,
        kappa: float = 0.0,
    ) -> None:
        if lbda_nc < 0 or kappa < 0:
            raise ValueError("lbda_nc and kappa must be non-negative")
        self.lbda_nc = float(lbda_nc)
        self.sampler = sampler
        self.kappa = float(kappa)

    def __call__(self, thetas_d, weights_d, dpred):
        zero = torch.zeros_like(dpred)
        local = box_envelope(-dpred, zero, zero + 1, self.kappa)
        n = dpred.shape[0]
        return self.lbda_nc * (local.sum(-1) * weights_d[None, :]).sum() / n

    def __repr__(self) -> str:
        return f"NonCrossing(lbda_nc={self.lbda_nc}, kappa={self.kappa})"
