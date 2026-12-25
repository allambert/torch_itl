import pytest
import torch

from torch_itl.kernels import (
    Constant,
    Gaussian,
    Indicator,
    Kernel,
    Laplacian,
    Linear,
)
from torch_itl.model import anchor_gram

D = torch.float64


@pytest.mark.parametrize("name", ["d1", "d2", "d12"])
def test_gaussian_derivatives_match_autograd(name):
    k = Gaussian(3.0)
    t1, t2 = torch.rand(7, dtype=D), torch.rand(5, dtype=D)
    closed = getattr(k, name)(t1, t2)
    auto = getattr(Kernel, name)(k, t1, t2)
    torch.testing.assert_close(closed, auto)


def test_linear_derivatives():
    k = Linear(c=2.0)
    t1, t2 = torch.rand(4, dtype=D), torch.rand(3, dtype=D)
    torch.testing.assert_close(k.d1(t1, t2), t2[None, :].expand(4, 3))
    torch.testing.assert_close(k.d2(t1, t2), t1[:, None].expand(4, 3))
    torch.testing.assert_close(k.d12(t1, t2), torch.ones(4, 3, dtype=D))


def test_gaussian_gram():
    x = torch.randn(6, 3, dtype=D)
    k = Gaussian(0.7)(x)
    expected = torch.exp(-0.7 * torch.cdist(x, x) ** 2)
    torch.testing.assert_close(k, expected)


def test_indicator_and_constant():
    t = torch.tensor([0.1, 0.2, 0.1], dtype=D)
    torch.testing.assert_close(
        Indicator()(t), torch.tensor([[1, 0, 1], [0, 1, 0], [1, 0, 1.0]]).to(D)
    )
    assert (Constant(2.0)(t, t[:2]) == 2.0).all()


@pytest.mark.parametrize("kernel", [Laplacian(1.0), Indicator()])
def test_non_differentiable_kernels_refuse_derivatives(kernel):
    with pytest.raises(NotImplementedError):
        kernel.d2(torch.rand(3, dtype=D), torch.rand(2, dtype=D))


def test_anchor_gram_is_psd():
    thetas = torch.rand(10, 1, dtype=D)
    thetas_d = torch.rand(15, 1, dtype=D)
    gram = anchor_gram(Gaussian(5.0), thetas, thetas_d)
    assert gram.shape == (25, 25)
    torch.testing.assert_close(gram, gram.T)
    assert torch.linalg.eigvalsh(gram).min() > -1e-10


def test_derivatives_need_scalar_hyperparameters():
    with pytest.raises(ValueError):
        Gaussian(1.0).d1(torch.rand(3, 2, dtype=D))
