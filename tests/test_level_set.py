import torch

from torch_itl import LevelSetEstimator
from torch_itl.datasets import gaussian_mixture
from torch_itl.kernels import Constant, Gaussian, Indicator
from torch_itl.metrics import outlier_fraction


def check_nu_property(model, X, slack):
    """Fraction of outliers <= theta <= fraction of non-inliers.

    Exact for decoupled offsets; the ridge penalty on ``t`` perturbs it by
    O(lbda). Margin points are told apart by ``margin_tol_`` only.
    """
    scores = model.decision_function(X)
    thetas = model.thetas_[:, 0]
    tol = model.margin_tol_
    assert tol < 1e-4 + 2 * model.kappa
    outliers = outlier_fraction(scores, tol)
    torch.testing.assert_close(
        outliers, (model.predict(X) < 0).double().mean(0)
    )
    loose = (scores <= tol).double().mean(0)
    assert (outliers <= thetas + slack).all()
    assert (loose >= thetas - slack).all()


def test_nu_property():
    X = gaussian_mixture(300, seed=0)
    model = LevelSetEstimator(Gaussian(0.5), lbda=1e-3).fit(X)
    check_nu_property(model, X, slack=0.01)


def test_smoothed_nu_property():
    X = gaussian_mixture(200, seed=1)
    model = LevelSetEstimator(Gaussian(0.5), lbda=1e-3, kappa=1e-3).fit(X)
    check_nu_property(model, X, slack=0.02)


def test_q_ocsvm_special_case_gives_nested_sets():
    X = gaussian_mixture(300, seed=0)
    model = LevelSetEstimator(
        Gaussian(0.5), Constant(), Indicator(), lbda=1e-3
    ).fit(X)
    check_nu_property(model, X, slack=1 / X.shape[0])
    inliers = model.predict(X) > 0
    # With a constant k_Theta, h does not depend on theta: the level sets
    # are nested as soon as the offsets increase with theta.
    offsets = model.offset()
    assert (offsets[1:] >= offsets[:-1] - 1e-6).all()
    assert (inliers[:, 1:] <= inliers[:, :-1]).all()


def test_float32_inputs():
    X = gaussian_mixture(200, seed=0)
    ref = LevelSetEstimator(Gaussian(0.5), lbda=1e-3).fit(X)
    single = LevelSetEstimator(Gaussian(0.5), lbda=1e-3).fit(X.float())
    assert single.converged_
    scores = single.decision_function(X.float())
    assert scores.dtype == torch.float32
    torch.testing.assert_close(
        scores.double(), ref.decision_function(X), atol=1e-5, rtol=0
    )
