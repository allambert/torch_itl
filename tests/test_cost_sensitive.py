import pytest
import torch

from torch_itl import CostSensitiveClassifier
from torch_itl.datasets import two_moons
from torch_itl.kernels import Gaussian
from torch_itl.metrics import cost_sensitive_errors


@pytest.fixture(scope="module")
def data():
    return two_moons(200, seed=0)


def test_primal_and_dual_agree(data):
    X, y = data
    kw = dict(
        kernel_x=Gaussian(1.0), lbda=1e-3, kernel_b=Gaussian(1.0), kappa=1e-2
    )
    dual = CostSensitiveClassifier(**kw, tol=1e-12, max_iter=100_000).fit(X, y)
    primal = CostSensitiveClassifier(**kw, solver="primal").fit(X, y)
    assert dual.objective_ == pytest.approx(primal.objective_, rel=1e-8)
    torch.testing.assert_close(
        dual.decision_function(X),
        primal.decision_function(X),
        atol=1e-4,
        rtol=0,
    )


def test_tradeoff_moves_errors_between_classes(data):
    X, y = data
    model = CostSensitiveClassifier(
        Gaussian(1.0), lbda=1e-3, kernel_b=Gaussian(1.0)
    ).fit(X, y)
    thetas = torch.tensor([-0.95, 0.0, 0.95], dtype=torch.float64)
    err_neg, err_pos = cost_sensitive_errors(y, model.predict(X, thetas))
    assert err_neg[0] < err_neg[2] and err_pos[0] > err_pos[2]


def test_labels_are_checked(data):
    X, y = data
    with pytest.raises(ValueError):
        CostSensitiveClassifier(Gaussian(1.0)).fit(X, (y + 1) / 2)
