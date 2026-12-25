import torch

from torch_itl.datasets import (
    circles,
    gaussian_mixture,
    sine_quantile,
    sine_quantile_truth,
    two_moons,
)


def test_sine_quantile_and_truth():
    X, y = sine_quantile(5000, seed=0)
    assert X.shape == (5000, 1) and y.shape == (5000,)
    assert (X[1:] >= X[:-1]).all()
    levels = torch.tensor([0.1, 0.5, 0.9])
    coverage = (y[:, None] <= sine_quantile_truth(X, levels)).double()
    torch.testing.assert_close(
        coverage.mean(0), levels.double(), atol=0.02, rtol=0
    )


def test_classification_datasets():
    for make in (two_moons, circles):
        X, y = make(101, seed=0)
        assert X.shape == (101, 2)
        assert set(y.tolist()) == {-1.0, 1.0}
        assert abs(int((y > 0).sum()) - 50) <= 1
    X, y = circles(400, noise=0.0, seed=0)
    radius = X.norm(dim=1)
    torch.testing.assert_close(radius[y < 0], torch.ones(200).double())
    torch.testing.assert_close(radius[y > 0], torch.full((200,), 0.5).double())


def test_seeds_make_datasets_reproducible():
    torch.testing.assert_close(
        gaussian_mixture(10, seed=3), gaussian_mixture(10, seed=3)
    )
    assert not torch.equal(
        gaussian_mixture(10, seed=3), gaussian_mixture(10, seed=4)
    )
