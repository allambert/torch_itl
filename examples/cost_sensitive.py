"""Infinite cost-sensitive classification on two moons (paper, appendix).

One model gives a classifier for every trade-off theta in [-1, 1] between the
two classes: theta close to -1 protects class -1, close to 1 protects class 1.

    uv run python examples/cost_sensitive.py
"""

import matplotlib.pyplot as plt
import torch

from torch_itl import CostSensitiveClassifier
from torch_itl.datasets import two_moons
from torch_itl.kernels import Gaussian
from torch_itl.metrics import cost_sensitive_errors

from _common import parse_args, save


def main():
    args = parse_args(__doc__.splitlines()[0])
    X, y = two_moons(200 if args.quick else 600, noise=0.4, seed=0)
    X_test, y_test = two_moons(2000, noise=0.4, seed=1)
    model = CostSensitiveClassifier(
        Gaussian(1.0), Gaussian(1.0), lbda=1e-3, kernel_b=Gaussian(1.0)
    ).fit(X, y)
    print(f"{model.n_iter_} iterations, converged: {model.converged_}")

    thetas = torch.linspace(-0.98, 0.98, 50, dtype=torch.float64)
    err_neg, err_pos = cost_sensitive_errors(
        y_test, model.predict(X_test, thetas)
    )

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    xx, yy = torch.meshgrid(
        torch.linspace(-2, 3, 200, dtype=torch.float64),
        torch.linspace(-1.5, 2, 200, dtype=torch.float64),
        indexing="xy",
    )
    grid = torch.stack([xx.reshape(-1), yy.reshape(-1)], 1)
    for ax, theta in zip(axes[:3], [-0.9, 0.0, 0.9], strict=True):
        score = model.decision_function(grid, torch.tensor([theta]).double())
        ax.contourf(xx, yy, score.reshape(xx.shape), levels=20, cmap="RdBu")
        ax.contour(xx, yy, score.reshape(xx.shape), levels=[0], colors="k")
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu", s=8, edgecolors="k")
        ax.set_title(f"$\\theta = {theta}$")
    axes[3].plot(thetas, err_neg, label="error on class -1")
    axes[3].plot(thetas, err_pos, label="error on class +1")
    axes[3].set_xlabel("$\\theta$")
    axes[3].set_title("test errors along the continuum")
    axes[3].legend()
    save(fig, "cost_sensitive", show=not args.no_show)


if __name__ == "__main__":
    main()
