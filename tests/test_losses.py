import pytest
import torch

from torch_itl.losses import (
    CostSensitiveHinge,
    Expectile,
    Pinball,
    Square,
    box_envelope,
)

D = torch.float64
THETAS = torch.tensor([[0.2], [0.7]], dtype=D)


def test_pinball():
    y = torch.tensor([[1.0], [-1.0]], dtype=D)
    pred = torch.zeros(2, 2, 1, dtype=D)
    expected = torch.tensor([[0.2, 0.7], [0.8, 0.3]], dtype=D)
    torch.testing.assert_close(Pinball()(THETAS, y, pred), expected)


def test_smoothing_is_a_moreau_envelope():
    """box_envelope(r) = min_s max(lo s, hi s) + (r - s)^2 / (2 kappa)."""
    r = torch.linspace(-2, 2, 41, dtype=D)
    lo, hi, kappa = (
        torch.tensor(-0.3, dtype=D),
        torch.tensor(0.7, dtype=D),
        0.5,
    )
    s = torch.linspace(-5, 5, 200_001, dtype=D)
    brute = (
        (
            torch.maximum(lo * s, hi * s)[None, :]
            + (r[:, None] - s[None, :]) ** 2 / (2 * kappa)
        )
        .min(1)
        .values
    )
    torch.testing.assert_close(
        box_envelope(r, lo, hi, kappa), brute, atol=1e-8, rtol=0
    )


def test_expectile():
    y = torch.tensor([[2.0], [-1.0]], dtype=D)
    pred = torch.zeros(2, 2, 1, dtype=D)
    expected = torch.tensor([[0.8, 2.8], [0.8, 0.3]], dtype=D)
    torch.testing.assert_close(Expectile()(THETAS, y, pred), expected)


def test_cost_sensitive_hinge():
    thetas = torch.tensor([[-0.5], [0.5]], dtype=D)
    y = torch.tensor([[1.0], [-1.0]], dtype=D)
    pred = torch.zeros(2, 2, 1, dtype=D)
    # weights (theta + 1) / 2 for y = 1 and (1 - theta) / 2 for y = -1
    expected = torch.tensor([[0.25, 0.75], [0.75, 0.25]], dtype=D)
    torch.testing.assert_close(CostSensitiveHinge()(thetas, y, pred), expected)


def test_square_with_shared_and_task_dependent_targets():
    pred = torch.zeros(3, 2, 2, dtype=D)
    shared = torch.ones(3, 2, dtype=D)
    torch.testing.assert_close(
        Square()(THETAS, shared, pred), torch.ones(3, 2, dtype=D)
    )
    per_task = torch.ones(3, 2, 2, dtype=D)
    torch.testing.assert_close(
        Square()(THETAS, per_task, pred), torch.ones(3, 2, dtype=D)
    )


def test_validation():
    with pytest.raises(ValueError):
        Pinball(kappa=-1.0)
    with pytest.raises(ValueError):
        CostSensitiveHinge(kappa=-1.0)
    with pytest.raises(ValueError, match="scalar"):
        Pinball()(THETAS, torch.zeros(2, 2), torch.zeros(2, 2, 2))
