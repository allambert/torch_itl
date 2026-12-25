import pytest
import torch

from torch_itl import ITLEstimator
from torch_itl.kernels import Gaussian
from torch_itl.losses import Square
from torch_itl.sampling import Grid

D = torch.float64


def ridge_closed_form(kx, kt, y, lbda):
    """Square loss with targets y (n, m) and uniform weights, in closed form.

    Stationarity: K C M / (n m) + lbda C = Y / (n m).
    """
    n, m = y.shape
    s, u = torch.linalg.eigh(kx)
    t, v = torch.linalg.eigh(kt)
    rhs = u.T @ y @ v / (n * m)
    c = u @ (rhs / (s[:, None] * t[None, :] / (n * m) + lbda)) @ v.T
    return kx @ c @ kt


def test_square_loss_matches_closed_form():
    n, m = 30, 8
    X = torch.rand(n, 1, dtype=D)
    sampler = Grid(0, 1, m)
    thetas, _ = sampler.sample()
    Y = torch.sin(4 * X + 3 * thetas.T)
    est = ITLEstimator(
        Gaussian(2.0), Gaussian(3.0), Square(), sampler, lbda=1e-3
    )
    est.fit(X, Y[..., None])
    expected = ridge_closed_form(
        Gaussian(2.0)(X), Gaussian(3.0)(thetas), Y, 1e-3
    )
    torch.testing.assert_close(
        est.predict(X)[..., 0], expected, atol=1e-6, rtol=0
    )


def test_vector_outputs_and_output_matrix():
    n, m = 25, 6
    X = torch.rand(n, 2, dtype=D)
    sampler = Grid(0, 1, m)
    thetas, _ = sampler.sample()
    Y = torch.stack(
        [torch.sin(3 * X[:, :1] + thetas.T), X[:, 1:] * thetas.T], -1
    )
    A = torch.tensor([[1.0, 0.4], [0.4, 1.0]], dtype=D)
    est = ITLEstimator(
        Gaussian(1.0), Gaussian(5.0), Square(), sampler, lbda=1e-4, A=A
    ).fit(X, Y)
    pred = est.predict(X)
    assert pred.shape == (n, m, 2)
    assert ((pred - Y) ** 2).mean() < 1e-2


def test_user_defined_loss():
    def log_cosh(thetas, y, pred):
        return torch.log(torch.cosh(y[:, None, :] - pred)).sum(-1)

    X = torch.rand(40, 1, dtype=D)
    y = torch.sin(6 * X[:, 0])
    est = ITLEstimator(
        Gaussian(5.0), Gaussian(1.0), log_cosh, Grid(0, 1, 5), lbda=1e-4
    ).fit(X, y)
    pred = est.predict(X)
    assert pred.shape == (40, 5)
    assert ((pred - y[:, None]) ** 2).mean() < 1e-2


def test_predict_before_fit():
    est = ITLEstimator(Gaussian(1.0), Gaussian(1.0), Square(), Grid(0, 1, 3))
    with pytest.raises(RuntimeError):
        est.predict(torch.rand(2, 1, dtype=D))
