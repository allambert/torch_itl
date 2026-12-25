import pytest
import torch

from torch_itl.losses import (
    CostSensitiveHinge,
    Expectile,
    Pinball,
    Square,
    box_envelope,
    envelope,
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


def huber(r, kappa):
    """The paper's psi_1^kappa."""
    return torch.where(
        r.abs() <= kappa, r**2 / (2 * kappa), r.abs() - kappa / 2
    )


def test_asymmetric_envelope_against_brute_force():
    r = torch.linspace(-2, 2, 41, dtype=D)
    lo, hi, k_neg, k_pos = -0.3, 0.7, 0.4, 1.5
    a = torch.linspace(lo, hi, 100_001, dtype=D)
    curv = torch.where(a > 0, k_pos, k_neg)
    brute = (r[:, None] * a[None, :] - curv * a**2 / 2).max(1).values
    torch.testing.assert_close(
        envelope(r, lo, hi, k_neg, k_pos), brute, atol=1e-8, rtol=0
    )


@pytest.mark.parametrize("kappa", [0.0, 0.3, 50.0])
def test_smoothed_pinball_is_the_papers(kappa):
    thetas = torch.tensor([[0.1], [0.5], [0.8]], dtype=D)
    y = torch.linspace(-3, 3, 31, dtype=D)[:, None]
    pred = torch.zeros(31, 3, 1, dtype=D)
    r, tau = y, thetas[:, 0][None, :]
    weight = torch.where(r < 0, 1 - tau, tau)
    expected = weight * (huber(r, kappa) if kappa else r.abs())
    torch.testing.assert_close(Pinball(kappa)(thetas, y, pred), expected)


@pytest.mark.parametrize("kappa", [0.0, 0.3])
def test_smoothed_hinge_is_the_papers(kappa):
    thetas = torch.tensor([[-0.5], [0.5]], dtype=D)
    y = torch.tensor([1.0, -1.0] * 10, dtype=D)[:, None]
    pred = torch.linspace(-2, 2, 20, dtype=D)[:, None, None].expand(-1, 2, 1)
    p = 1 - y * pred[..., 0]
    tau = (thetas[:, 0][None, :] + 1) / 2
    c = torch.where(y > 0, tau, 1 - tau)
    if kappa:
        psi = torch.where(
            p <= kappa, p.clamp_min(0) ** 2 / (2 * kappa), p - kappa / 2
        )
    else:
        psi = p.clamp_min(0)
    torch.testing.assert_close(
        CostSensitiveHinge(kappa)(thetas, y, pred), c * psi
    )


@pytest.mark.parametrize(
    "loss", [Pinball(0.1), Expectile(), CostSensitiveHinge()]
)
def test_task_dependent_targets(loss):
    y = torch.tensor([[1.0], [-1.0], [1.0]], dtype=D)
    per_task = y[:, None, :].expand(3, 2, 1).clone()
    per_task[:, 1] *= -1
    pred = torch.full((3, 2, 1), 0.2, dtype=D)
    out = loss(THETAS, per_task, pred)
    assert out.shape == (3, 2)
    torch.testing.assert_close(out[:, :1], loss(THETAS[:1], y, pred[:, :1]))
    torch.testing.assert_close(out[:, 1:], loss(THETAS[1:], -y, pred[:, 1:]))
    with pytest.raises(ValueError, match="do not match"):
        loss(THETAS, per_task[:, :1], pred)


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
