import pytest
import torch

from torch_itl.kernels import Gaussian
from torch_itl.model import ITLModel, anchor_gram

D = torch.float64


def make_model(d=1, A=None, bias=True):
    n, m, md = 5, 4, 3
    kx, kt, kb = Gaussian(1.0), Gaussian(4.0), Gaussian(2.0)
    x = torch.randn(n, 2, dtype=D)
    thetas = torch.rand(m, 1, dtype=D)
    thetas_d = torch.rand(md, 1, dtype=D)
    coef = torch.randn(n, m + md, d, dtype=D)
    coef_b = torch.randn(m + md, d, dtype=D) if bias else None
    return ITLModel(
        kx,
        kt,
        x,
        thetas,
        coef,
        thetas_d=thetas_d,
        kernel_b=kb if bias else None,
        coef_b=coef_b,
        A=A,
    )


def explicit(model, x, theta):
    """h(x)(theta) from the representer formula, one point at a time."""
    m = model.thetas.shape[0]
    t = theta.reshape(1, 1)
    out = torch.zeros(model.output_dim, dtype=D)
    gx = model.kernel_x(x[None], model.x_train)[0]
    for i in range(model.x_train.shape[0]):
        for j in range(m):
            k = model.kernel_theta(t, model.thetas[j : j + 1])[0, 0]
            out += gx[i] * k * model.coef[i, j]
        for l_ in range(model.thetas_d.shape[0]):
            dk = model.kernel_theta.d2(t, model.thetas_d[l_ : l_ + 1])[0, 0]
            out += gx[i] * dk * model.coef[i, m + l_]
    if model.kernel_b is not None:
        for j in range(m):
            out += (
                model.kernel_b(t, model.thetas[j : j + 1])[0, 0]
                * (model.coef_b[j])
            )
        for l_ in range(model.thetas_d.shape[0]):
            out += (
                model.kernel_b.d2(t, model.thetas_d[l_ : l_ + 1])[0, 0]
                * (model.coef_b[m + l_])
            )
    return out


def test_prediction_matches_representer_formula():
    model = make_model(d=2)
    x = torch.randn(3, 2, dtype=D)
    thetas = torch.rand(6, dtype=D)
    pred = model(x, thetas)
    assert pred.shape == (3, 6, 2)
    for a in range(3):
        for b in range(6):
            torch.testing.assert_close(
                pred[a, b], explicit(model, x[a], thetas[b])
            )


def test_dtheta_matches_autograd():
    model = make_model()
    x = torch.randn(3, 2, dtype=D)
    thetas = torch.rand(6, 1, dtype=D, requires_grad=True)
    pred = model(x, thetas)
    auto = torch.stack(
        [
            torch.autograd.grad(
                pred[a, :, 0].sum(), thetas, retain_graph=True
            )[0][:, 0]
            for a in range(3)
        ]
    )
    torch.testing.assert_close(model.dtheta(x, thetas.detach())[..., 0], auto)


def test_sq_norm_matches_gram():
    model = make_model(bias=False)
    kx = model.kernel_x(model.x_train)
    mt = anchor_gram(model.kernel_theta, model.thetas, model.thetas_d)
    c = model.coef[..., 0].reshape(-1)
    expected = c @ torch.kron(kx, mt) @ c
    torch.testing.assert_close(model.sq_norm()[0], expected)


def test_output_matrix_mixes_coordinates():
    A = torch.tensor([[2.0, 0.5], [0.5, 1.0]], dtype=D)
    model = make_model(d=2, A=A)
    plain = make_model(d=2)
    plain.coef, plain.coef_b = model.coef, model.coef_b
    plain.x_train, plain.thetas, plain.thetas_d = (
        model.x_train,
        model.thetas,
        model.thetas_d,
    )
    x, thetas = torch.randn(3, 2, dtype=D), torch.rand(4, dtype=D)
    sqrt_a = model._sqrt_a
    torch.testing.assert_close(sqrt_a @ sqrt_a, A)
    torch.testing.assert_close(model(x, thetas), plain(x, thetas) @ sqrt_a)


def test_bias_and_its_norm():
    model = make_model(d=2)
    thetas = torch.rand(6, dtype=D)
    m = model.thetas.shape[0]
    expected = torch.stack(
        [
            sum(
                model.kernel_b(t.reshape(1, 1), model.thetas[j : j + 1])[0, 0]
                * model.coef_b[j]
                for j in range(m)
            )
            + sum(
                model.kernel_b.d2(
                    t.reshape(1, 1), model.thetas_d[l_ : l_ + 1]
                )[0, 0]
                * model.coef_b[m + l_]
                for l_ in range(model.thetas_d.shape[0])
            )
            for t in thetas
        ]
    )
    torch.testing.assert_close(model.bias(thetas), expected)
    mb = anchor_gram(model.kernel_b, model.thetas, model.thetas_d)
    cb = model.coef_b
    expected_norm = sum(cb[:, k] @ mb @ cb[:, k] for k in range(2))
    torch.testing.assert_close(model.sq_norm()[1], expected_norm)


def test_bias_is_zero_without_bias_kernel():
    model = make_model(bias=False)
    assert (model.bias(torch.rand(3, dtype=D)) == 0).all()
    assert model.sq_norm()[1] == 0


def test_model_validation():
    with pytest.raises(ValueError, match="coef"):
        ITLModel(
            Gaussian(1.0),
            Gaussian(1.0),
            torch.rand(4, 1, dtype=D),
            torch.rand(3, 1, dtype=D),
            torch.rand(4, 2, 1, dtype=D),
        )
    with pytest.raises(ValueError, match="kernel_b"):
        ITLModel(
            Gaussian(1.0),
            Gaussian(1.0),
            torch.rand(4, 1, dtype=D),
            torch.rand(3, 1, dtype=D),
            torch.rand(4, 3, 1, dtype=D),
            kernel_b=Gaussian(1.0),
        )
    with pytest.raises(ValueError, match="semi-definite"):
        make_model(d=2, A=torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=D))
