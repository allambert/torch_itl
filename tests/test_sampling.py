import pytest
import torch

from torch_itl.sampling import Fixed, GaussLegendre, Grid, MonteCarlo, Sobol


@pytest.mark.parametrize(
    "sampler",
    [
        Grid(0, 1, 10),
        GaussLegendre(0, 1, 10),
        Sobol(0, 1, 16),
        MonteCarlo(0, 1, 16),
        Sobol([0, -1], [1, 1], 16),
    ],
)
def test_weights_and_bounds(sampler):
    thetas, weights = sampler.sample()
    assert thetas.ndim == 2 and weights.shape == (thetas.shape[0],)
    torch.testing.assert_close(weights.sum(), torch.tensor(1.0).double())
    low = torch.as_tensor(sampler.low).double()
    high = torch.as_tensor(sampler.high).double()
    assert ((thetas >= low) & (thetas <= high)).all()


def test_grid_midpoints():
    thetas, _ = Grid(0, 1, 4).sample()
    torch.testing.assert_close(
        thetas[:, 0], torch.tensor([0.125, 0.375, 0.625, 0.875]).double()
    )


def test_gauss_legendre_is_exact_for_polynomials():
    thetas, weights = GaussLegendre(0, 2, 5).sample()
    for degree in range(10):
        integral = (weights * thetas[:, 0] ** degree).sum() * 2
        torch.testing.assert_close(
            integral, torch.tensor(2.0 ** (degree + 1) / (degree + 1)).double()
        )


def test_fixed():
    thetas, weights = Fixed([0.1, 0.5, 0.9]).sample()
    assert thetas.shape == (3, 1)
    torch.testing.assert_close(weights, torch.full((3,), 1 / 3).double())
    with pytest.raises(ValueError):
        Fixed([0.1, 0.5], weights=[0.2, 0.2]).sample()
