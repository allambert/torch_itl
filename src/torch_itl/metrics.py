"""Evaluation metrics for the ITL tasks."""

from __future__ import annotations

import torch


def pinball_loss(y, pred, thetas, weights=None) -> torch.Tensor:
    """Average pinball loss of quantile predictions.

    Args:
        y: Targets, shape ``(n,)``.
        pred: Predicted quantiles, shape ``(n, m)``.
        thetas: Levels, shape ``(m,)`` or ``(m, 1)``.
        weights: Weights of the levels (uniform if ``None``).
    """
    tau = thetas.reshape(-1)[None, :]
    r = y[:, None] - pred
    local = torch.maximum(tau * r, (tau - 1) * r)
    if weights is None:
        return local.mean()
    return (local.mean(0) * weights).sum() / weights.sum()


def crossing_loss(pred) -> torch.Tensor:
    """Average amount of quantile crossing.

    ``1/n sum_i sum_j |pred_ij - pred_i(j+1)|_+`` for levels sorted in
    increasing order: zero when every predicted quantile curve is
    non-decreasing in the level (Sangnier et al., 2016).
    """
    return (pred[:, :-1] - pred[:, 1:]).clamp_min(0).sum(1).mean()


def crossing_rate(pred) -> torch.Tensor:
    """Fraction of consecutive level pairs whose quantiles cross."""
    return (pred[:, :-1] > pred[:, 1:]).to(pred.dtype).mean()


def outlier_fraction(scores, tol: float = 0.0) -> torch.Tensor:
    """Fraction of scores below ``-tol`` per task, shape ``(m,)``.

    For :class:`torch_itl.LevelSetEstimator` on its training data, with
    ``tol=model.margin_tol_`` (margin points have scores that are noise
    around zero), this is at most the requested proportions ``theta``, up
    to ``O(lbda)``.
    """
    return (scores < -tol).to(scores.dtype).mean(0)


def cost_sensitive_errors(y, pred) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-task error rates on each class.

    Args:
        y: Labels in {-1, 1}, shape ``(n,)``.
        pred: Predicted labels, shape ``(n, m)``.

    Returns:
        ``(error on class -1, error on class 1)``, each of shape ``(m,)``.
    """
    neg, pos = y < 0, y > 0
    err = (pred != y[:, None]).to(pred.dtype)
    return err[neg].mean(0), err[pos].mean(0)
