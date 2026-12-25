import torch

from torch_itl.metrics import (
    crossing_loss,
    crossing_rate,
    outlier_fraction,
    pinball_loss,
)


def test_pinball_loss():
    y = torch.tensor([1.0, 2.0])
    pred = torch.tensor([[0.0], [3.0]])
    # residuals 1 and -1 at level 0.25: 0.25 * 1 and 0.75 * 1
    assert pinball_loss(y, pred, torch.tensor([0.25])) == 0.5


def test_crossing_loss():
    assert crossing_loss(torch.tensor([[0.0, 1.0, 2.0]])) == 0
    assert crossing_loss(torch.tensor([[0.0, 2.0, 1.5]])) == 0.5


def test_outlier_fraction():
    scores = torch.tensor([[-1.0, 1.0], [1.0, 1.0]])
    torch.testing.assert_close(
        outlier_fraction(scores), torch.tensor([0.5, 0.0])
    )


def test_weighted_pinball_loss():
    y = torch.tensor([1.0, 2.0])
    pred = torch.tensor([[0.0, 0.0], [3.0, 3.0]])
    thetas = torch.tensor([0.25, 0.75])
    # level 0.25: (0.25 + 0.75) / 2 = 0.5; level 0.75: (0.75 + 0.25) / 2 = 0.5
    weights = torch.tensor([0.9, 0.1])
    assert pinball_loss(y, pred, thetas, weights) == 0.5


def test_crossing_rate():
    pred = torch.tensor([[0.0, 2.0, 1.5], [0.0, 1.0, 2.0]])
    assert crossing_rate(pred) == 0.25
