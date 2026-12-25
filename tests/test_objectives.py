"""The reported objectives, recomputed from the fitted models alone, and
primal and dual solvers compared beyond the default configurations."""

import pytest
import torch

from torch_itl import CostSensitiveClassifier, QuantileRegressor
from torch_itl.datasets import sine_quantile, two_moons
from torch_itl.kernels import Gaussian, Indicator
from torch_itl.losses import CostSensitiveHinge, Pinball
from torch_itl.penalties import NonCrossing
from torch_itl.sampling import GaussLegendre, Grid

D = torch.float64


@pytest.fixture(scope="module")
def quantile_data():
    return sine_quantile(60, seed=3)


def objective(est, X, y, loss, X_c=None, lbda_nc=0.0, kappa_nc=0.0):
    """Primal objective of a fitted estimator, from its model only."""
    model = est.model_
    pred = model(X, est.thetas_)
    risk = (loss(est.thetas_, y[:, None], pred) * est.weights_).sum() / len(y)
    norm_f, norm_b = model.sq_norm()
    lbda_b = est.lbda if est.lbda_b is None else est.lbda_b
    obj = risk + est.lbda / 2 * norm_f + lbda_b / 2 * norm_b
    if lbda_nc > 0:
        X_all = X if X_c is None else torch.cat([X, X_c[:, None]])
        thetas_d = model.thetas_d
        sampler = est.constraint_sampler
        weights_d = est.weights_ if sampler is None else sampler.sample()[1]
        dpred = model.dtheta(X_all, thetas_d)
        obj = obj + NonCrossing(lbda_nc, kappa=kappa_nc)(
            thetas_d, weights_d, dpred
        )
    return float(obj)


QUANTILE_CONFIGS = {
    "gauss-legendre, bias, penalty": dict(
        sampler=GaussLegendre(0.02, 0.98, 12),
        kernel_b=Gaussian(5.0),
        lbda_b=1e-3,
        monotone="penalty",
        lbda_nc=3.0,
    ),
    "separate constraint anchors": dict(
        monotone="penalty",
        lbda_nc=3.0,
        constraint_sampler=Grid(0, 1, 7),
    ),
    "independent tasks": dict(kernel_theta=Indicator()),
}


@pytest.mark.parametrize("name", QUANTILE_CONFIGS)
def test_quantile_primal_and_dual_agree(quantile_data, name):
    X, y = quantile_data
    kw = dict(
        kernel_x=Gaussian(5.0),
        lbda=1e-3,
        sampler=Grid(0, 1, 10),
        kappa=1e-2,
        kappa_nc=1e-2,
    )
    kw.update(QUANTILE_CONFIGS[name])
    dual = QuantileRegressor(**kw, tol=1e-12, max_iter=200_000).fit(X, y)
    primal = QuantileRegressor(**kw, solver="primal").fit(X, y)
    assert dual.converged_
    loss = Pinball(kw["kappa"])
    nc = kw.get("lbda_nc", 0.0) if kw.get("monotone") else 0.0
    for est in (dual, primal):
        assert est.objective_ == pytest.approx(
            objective(est, X, y, loss, lbda_nc=nc, kappa_nc=1e-2), rel=1e-10
        )
    assert dual.objective_ == pytest.approx(primal.objective_, rel=1e-7)
    torch.testing.assert_close(
        dual.predict(X), primal.predict(X), atol=1e-4, rtol=0
    )


@pytest.mark.parametrize("kappa", [0.0, 0.05])
def test_quantile_dual_objective_with_constraint_inputs(quantile_data, kappa):
    X, y = quantile_data
    X_c = torch.linspace(0, 1.5, 25, dtype=D)
    est = QuantileRegressor(
        Gaussian(5.0),
        lbda=1e-3,
        sampler=Grid(0, 1, 10),
        kernel_b=Gaussian(10.0),
        monotone="penalty",
        lbda_nc=2.0,
        constraint_inputs=X_c,
        kappa=kappa,
        kappa_nc=kappa,
    ).fit(X, y)
    assert est.converged_
    reference = objective(
        est, X, y, Pinball(kappa), X_c=X_c, lbda_nc=2.0, kappa_nc=kappa
    )
    assert est.objective_ == pytest.approx(reference, rel=1e-10)
    assert est.duality_gap_ <= 1e-8 * abs(reference)


@pytest.mark.parametrize("kappa", [0.0, 0.1])
def test_cost_sensitive_objective(kappa):
    X, y = two_moons(80, seed=4)
    kw = dict(
        kernel_x=Gaussian(1.0),
        lbda=1e-3,
        sampler=GaussLegendre(-0.9, 0.9, 8),
        kernel_b=Gaussian(1.0),
        lbda_b=1e-2,
        kappa=kappa,
    )
    dual = CostSensitiveClassifier(**kw, tol=1e-12, max_iter=100_000).fit(X, y)
    assert dual.converged_
    assert dual.objective_ == pytest.approx(
        objective(dual, X, y, CostSensitiveHinge(kappa)), rel=1e-10
    )
    if kappa > 0:
        primal = CostSensitiveClassifier(**kw, solver="primal").fit(X, y)
        assert dual.objective_ == pytest.approx(primal.objective_, rel=1e-7)
