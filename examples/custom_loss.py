"""ITL with a user-defined PyTorch loss and vector-valued outputs.

Any differentiable loss ``loss(thetas, y, pred) -> (n, m)`` works: here, a
Huber regression whose robustness threshold is the task parameter theta, with
two-dimensional outputs coupled by an output matrix A. The estimator handles
the quadrature over theta, the representer theorem and the RKHS norm; L-BFGS
does the rest by automatic differentiation.

    uv run python examples/custom_loss.py
"""

import matplotlib.pyplot as plt
import torch

from torch_itl import ITLEstimator
from torch_itl.kernels import Gaussian
from torch_itl.sampling import GaussLegendre

from _common import parse_args, save


def huber(thetas, y, pred):
    """Huber loss with threshold ``delta = theta``, summed over outputs."""
    delta = thetas[:, 0][None, :, None]
    r = (y[:, None, :] - pred).abs()
    local = torch.where(r <= delta, r**2 / 2, delta * (r - delta / 2))
    return local.sum(-1)


def main():
    args = parse_args(__doc__.splitlines()[0])
    gen = torch.Generator().manual_seed(0)
    n = 100 if args.quick else 300
    X = torch.rand(n, 1, generator=gen, dtype=torch.float64) * 4
    clean = torch.cat([torch.sin(2 * X), torch.cos(2 * X)], 1)
    noise = 0.1 * torch.randn(n, 2, generator=gen, dtype=torch.float64)
    outliers = torch.rand(n, 1, generator=gen, dtype=torch.float64) < 0.1
    Y = clean + noise + outliers * 3.0

    A = torch.tensor([[1.0, 0.5], [0.5, 1.0]], dtype=torch.float64)
    model = ITLEstimator(
        kernel_x=Gaussian(2.0),
        kernel_theta=Gaussian(5.0),
        loss=huber,
        sampler=GaussLegendre(0.05, 2.0, 16),
        lbda=1e-4,
        A=A,
    ).fit(X, Y)
    print(
        f"{model.n_iter_} L-BFGS iterations, objective {model.objective_:.4f}"
    )

    grid = torch.linspace(0, 4, 300, dtype=torch.float64)[:, None]
    deltas = torch.tensor([0.05, 0.3, 2.0], dtype=torch.float64)
    pred = model.predict(grid, deltas)  # (300, 3, 2)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for k, ax in enumerate(axes):
        ax.scatter(X[:, 0], Y[:, k], s=6, c="gray")
        for j, delta in enumerate(deltas.tolist()):
            ax.plot(grid[:, 0], pred[:, j, k], label=f"$\\delta = {delta}$")
        ax.set_title(f"output {k + 1}")
        ax.set_xlabel("$x$")
    axes[0].legend()
    fig.suptitle("Huber regression for a continuum of thresholds $\\delta$")
    save(fig, "custom_loss", show=not args.no_show)


if __name__ == "__main__":
    main()
