"""Argument checks and the small utilities around the estimators."""

import pytest
import torch

from torch_itl import (
    ConvergenceWarning,
    CostSensitiveClassifier,
    ITLEstimator,
    LevelSetEstimator,
    QuantileRegressor,
)
from torch_itl.kernels import (
    Constant,
    Gaussian,
    Indicator,
    Kernel,
    Laplacian,
    Linear,
)
from torch_itl.losses import CostSensitiveHinge, Expectile, Pinball, Square
from torch_itl.penalties import NonCrossing
from torch_itl.sampling import (
    Fixed,
    GaussLegendre,
    Grid,
    MonteCarlo,
    Sampler,
    Sobol,
)

D = torch.float64
X = torch.rand(20, 1, dtype=D)
Y = torch.rand(20, dtype=D)


@pytest.mark.parametrize(
    "obj",
    [
        Gaussian(1.0),
        Laplacian(1.0),
        Linear(),
        Constant(),
        Indicator(),
        Grid(0, 1, 3),
        GaussLegendre(0, 1, 3),
        Sobol(0, 1, 3),
        MonteCarlo(0, 1, 3),
        Fixed([0.5]),
        Pinball(),
        Expectile(),
        CostSensitiveHinge(),
        Square(),
        NonCrossing(),
    ],
)
def test_repr(obj):
    assert type(obj).__name__ in repr(obj)


def test_kernel_validation():
    for cls in (Gaussian, Laplacian):
        with pytest.raises(ValueError):
            cls(0.0)
    with pytest.raises(ValueError):
        Constant(0.0)
    with pytest.raises(ValueError, match="1D or 2D"):
        Gaussian(1.0)(torch.rand(2, 2, 2))
    with pytest.raises(ValueError, match="dimensions"):
        Gaussian(1.0)(torch.rand(2, 2), torch.rand(2, 3))
    with pytest.raises(NotImplementedError):
        Kernel()(torch.rand(2))
    with pytest.raises(NotImplementedError):
        Kernel().d1(torch.rand(2))


def test_other_kernels():
    x = torch.rand(4, 2, dtype=D)
    k = Laplacian(2.0)(x)
    torch.testing.assert_close(k, torch.exp(-2.0 * torch.cdist(x, x)))
    torch.testing.assert_close(Linear(1.0)(x), x @ x.T + 1)
    t = torch.rand(3, dtype=D)
    for name in ("d1", "d2", "d12"):
        assert (getattr(Constant(2.0), name)(t, t) == 0).all()


def test_sampler_validation():
    with pytest.raises(ValueError):
        Grid(0, 1, 0)
    with pytest.raises(ValueError, match="same shape"):
        Sobol([0, 0], [1], 3).sample()
    with pytest.raises(ValueError, match="larger"):
        Grid(1, 0, 3).sample()
    with pytest.raises(ValueError, match="one-dimensional"):
        Grid([0, 0], [1, 1], 3).sample()
    with pytest.raises(ValueError, match="one-dimensional"):
        GaussLegendre([0, 0], [1, 1], 3).sample()
    with pytest.raises(ValueError, match="shape"):
        Fixed([0.1, 0.5], weights=[1.0]).sample()
    with pytest.raises(ValueError, match="positive"):
        Fixed([0.1, 0.5, 0.9], weights=[0.5, 0.5, 0.0]).sample()
    with pytest.raises(NotImplementedError):
        Sampler().sample()


def test_sampler_options():
    first, _ = Sobol(0, 1, 4, scramble=False).sample()
    skipped, _ = Sobol(0, 1, 4, scramble=False, skip=1).sample()
    assert first[0, 0] == 0 and skipped[0, 0] > 0
    thetas, weights = Fixed([0.2, 0.8], weights=[0.25, 0.75]).sample()
    torch.testing.assert_close(weights, torch.tensor([0.25, 0.75], dtype=D))


def test_sampler_given_as_tensor():
    est = ITLEstimator(
        Gaussian(1.0), Gaussian(1.0), Square(), torch.tensor([0.2, 0.8])
    ).fit(X, Y)
    assert est.predict(X).shape == (20, 2)
    assert est.predict_dtheta(X, torch.rand(5, dtype=D)).shape == (20, 5)


def test_estimator_validation():
    kw = dict(kernel_x=Gaussian(1.0), kernel_theta=Gaussian(1.0))
    with pytest.raises(ValueError, match="lbda"):
        ITLEstimator(**kw, loss=Square(), sampler=Grid(0, 1, 3), lbda=0).fit(
            X, Y
        )
    with pytest.raises(ValueError, match="m anchors"):
        ITLEstimator(**kw, loss=Square(), sampler=Grid(0, 1, 3)).fit(
            X, torch.rand(20, 4, 1, dtype=D)
        )
    with pytest.raises(ValueError, match="one sampler"):
        ITLEstimator(
            **kw,
            loss=Pinball(1e-2),
            sampler=Grid(0, 1, 3),
            penalties=[NonCrossing(1.0, Grid(0, 1, 4)), NonCrossing(1.0)],
        ).fit(X, Y)
    with pytest.raises(ValueError, match="1D"):
        ITLEstimator(
            **kw,
            loss=Pinball(1e-2),
            sampler=Grid(0, 1, 3),
            penalties=[NonCrossing(1.0, Sobol([0, 0], [1, 1], 4))],
        ).fit(X, Y)
    with pytest.raises(TypeError):
        ITLEstimator(**kw, loss=Square(), sampler=Grid(0, 1, 3)).fit(
            X.numpy(), Y
        )
    with pytest.raises(TypeError):
        ITLEstimator(**kw, loss=Square(), sampler=Grid(0, 1, 3)).fit(
            X, Y.numpy()
        )
    with pytest.raises(ValueError, match="samples"):
        ITLEstimator(**kw, loss=Square(), sampler=Grid(0, 1, 3)).fit(X, Y[:5])
    with pytest.raises(ValueError, match="1D or 2D"):
        ITLEstimator(**kw, loss=Square(), sampler=Grid(0, 1, 3)).fit(
            X[None], Y
        )
    with pytest.raises(ValueError, match="1D, 2D or 3D"):
        ITLEstimator(**kw, loss=Square(), sampler=Grid(0, 1, 3)).fit(
            X, torch.rand(20, 1, 1, 1, dtype=D)
        )
    with pytest.raises(ValueError):
        NonCrossing(-1.0)


class ZeroWeight(Sampler):
    def sample(self, dtype=torch.float64, device=None):
        thetas = torch.tensor([[0.2], [0.8]], dtype=dtype, device=device)
        return thetas, torch.tensor([1.0, 0.0], dtype=dtype, device=device)


def test_zero_weights_are_rejected():
    for est in (
        QuantileRegressor(Gaussian(1.0), sampler=ZeroWeight()),
        CostSensitiveClassifier(Gaussian(1.0), sampler=ZeroWeight()),
        ITLEstimator(Gaussian(1.0), Gaussian(1.0), Square(), ZeroWeight()),
    ):
        with pytest.raises(ValueError, match="non-positive"):
            est.fit(X, torch.sign(Y - 0.5))
    with pytest.raises(ValueError, match="non-positive"):
        LevelSetEstimator(Gaussian(1.0), sampler=ZeroWeight()).fit(X)


def test_loss_with_wrong_shape_is_rejected():
    def broadcasting(thetas, y, pred):
        return y[:, :, None] - pred[..., 0]  # (n, n, m)

    with pytest.raises(ValueError, match="expected"):
        ITLEstimator(
            Gaussian(1.0), Gaussian(1.0), broadcasting, Grid(0, 1, 3)
        ).fit(X, Y)


def test_estimator_warns_when_out_of_iterations():
    with pytest.warns(ConvergenceWarning):
        ITLEstimator(
            Gaussian(10.0),
            Gaussian(1.0),
            Pinball(),
            Grid(0, 1, 3),
            lbda=1e-6,
            max_iter=2,
        ).fit(X, Y)


def test_dual_warns_when_out_of_iterations():
    with pytest.warns(ConvergenceWarning):
        QuantileRegressor(Gaussian(10.0), lbda=1e-6, max_iter=10).fit(X, Y)


def test_scalar_estimator_validation():
    for bad in [
        dict(solver="newton"),
        dict(lbda=0.0),
        dict(kappa=-1.0),
        dict(lbda_nc=-1.0),
    ]:
        with pytest.raises(ValueError):
            QuantileRegressor(Gaussian(1.0), **bad).fit(X, Y)
    with pytest.raises(ValueError, match="shape"):
        QuantileRegressor(Gaussian(1.0)).fit(X, Y[:, None])
    with pytest.raises(ValueError, match="1D hyperparameter"):
        QuantileRegressor(Gaussian(1.0), sampler=Sobol([0, 0], [1, 1], 4)).fit(
            X, Y
        )
    with pytest.raises(RuntimeError, match="fit"):
        QuantileRegressor(Gaussian(1.0)).predict(X)
    with pytest.raises(RuntimeError, match="fit"):
        CostSensitiveClassifier(Gaussian(1.0)).predict_dtheta(X)


def test_level_set_validation():
    with pytest.raises(ValueError, match="lbda"):
        LevelSetEstimator(Gaussian(1.0), lbda=0.0).fit(X)
    with pytest.raises(ValueError, match="kappa"):
        LevelSetEstimator(Gaussian(1.0), kappa=-1.0).fit(X)
    with pytest.raises(ValueError, match="anchors"):
        LevelSetEstimator(Gaussian(1.0), sampler=Grid(-1, 1, 4)).fit(X)
    with pytest.raises(RuntimeError, match="fit"):
        LevelSetEstimator(Gaussian(1.0)).predict(X)
