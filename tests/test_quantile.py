import pytest
import torch

from torch_itl import QuantileRegressor
from torch_itl.datasets import sine_quantile, sine_quantile_truth
from torch_itl.kernels import Gaussian, Indicator
from torch_itl.metrics import crossing_loss, pinball_loss
from torch_itl.sampling import Fixed, Grid

D = torch.float64


@pytest.fixture(scope="module")
def data():
    return sine_quantile(80, seed=0)


def kwargs(**extra):
    base = dict(
        kernel_x=Gaussian(5.0),
        kernel_theta=Gaussian(10.0),
        lbda=1e-3,
        sampler=Grid(0, 1, 16),
        kernel_b=Gaussian(10.0),
        kappa=1e-2,
    )
    base.update(extra)
    return base


@pytest.mark.parametrize("monotone", [None, "penalty"])
def test_primal_and_dual_agree(data, monotone):
    X, y = data
    kw = kwargs(monotone=monotone, kappa_nc=1e-2)
    dual = QuantileRegressor(**kw, tol=1e-12, max_iter=100_000).fit(X, y)
    primal = QuantileRegressor(**kw, solver="primal").fit(X, y)
    assert dual.converged_
    assert dual.objective_ == pytest.approx(primal.objective_, rel=1e-8)
    torch.testing.assert_close(
        dual.predict(X), primal.predict(X), atol=1e-4, rtol=0
    )


def test_hard_constraints_hold_at_anchors(data):
    X, y = data
    model = QuantileRegressor(
        **kwargs(monotone="hard", constraint_sampler=Grid(0, 1, 32))
    ).fit(X, y)
    assert model.converged_
    anchors = Grid(0, 1, 32).sample()[0]
    assert model.predict_dtheta(X, anchors).min() > -1e-3


def test_monotonicity_reduces_crossings(data):
    X, y = data
    levels = torch.linspace(0.02, 0.98, 49, dtype=D)
    free = QuantileRegressor(**kwargs(lbda=1e-5)).fit(X, y)
    hard = QuantileRegressor(**kwargs(lbda=1e-5, monotone="hard")).fit(X, y)
    assert crossing_loss(hard.predict(X, levels)) < 0.1 * crossing_loss(
        free.predict(X, levels)
    )


def test_quantiles_are_calibrated():
    X, y = sine_quantile(400, seed=1)
    model = QuantileRegressor(
        **kwargs(kappa=1e-3, monotone="penalty", sampler=Grid(0, 1, 20))
    ).fit(X, y)
    levels = torch.tensor([0.1, 0.5, 0.9], dtype=D)
    X_test, y_test = sine_quantile(2000, seed=2)
    coverage = (y_test[:, None] <= model.predict(X_test, levels)).double()
    torch.testing.assert_close(coverage.mean(0), levels, atol=0.05, rtol=0)
    truth = sine_quantile_truth(X_test, levels)
    assert pinball_loss(y_test, model.predict(X_test, levels), levels) < (
        1.1 * pinball_loss(y_test, truth, levels)
    )


def test_joint_quantile_regression_special_case(data):
    X, y = data
    levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    jqr = QuantileRegressor(
        Gaussian(5.0),
        Gaussian(10.0),
        lbda=1e-3,
        sampler=Fixed(levels),
        kernel_b=Indicator(),
    ).fit(X, y)
    assert jqr.converged_
    assert jqr.predict(X).shape == (80, 5)


def test_independent_quantiles(data):
    X, y = data
    ind = QuantileRegressor(
        Gaussian(5.0), Indicator(), lbda=1e-3, sampler=Fixed([0.25, 0.75])
    ).fit(X, y)
    assert (ind.predict(X)[:, 1] >= ind.predict(X)[:, 0]).double().mean() > 0.9


def test_invalid_configurations(data):
    X, y = data
    with pytest.raises(ValueError):
        QuantileRegressor(**kwargs(monotone="hard", solver="primal")).fit(X, y)
    with pytest.raises(ValueError):
        QuantileRegressor(**kwargs(monotone="yes")).fit(X, y)
    with pytest.raises(NotImplementedError):
        QuantileRegressor(Gaussian(1.0), Indicator(), monotone="penalty").fit(
            X, y
        )


def test_constraint_inputs_extend_monotonicity(data):
    X, y = data
    X_c = torch.linspace(0, 1.5, 40, dtype=D)
    anchors = Grid(0, 1, 32)
    model = QuantileRegressor(
        **kwargs(
            lbda=1e-4,
            monotone="hard",
            constraint_sampler=anchors,
            constraint_inputs=X_c,
        ),
        max_iter=100_000,
    ).fit(X, y)
    assert model.converged_
    dtheta = model.predict_dtheta(X_c, anchors.sample()[0])
    assert dtheta.min() > -1e-3
    with pytest.raises(ValueError):
        QuantileRegressor(
            **kwargs(monotone="penalty", constraint_inputs=X_c),
            solver="primal",
        ).fit(X, y)
