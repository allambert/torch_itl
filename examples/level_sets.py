"""Infinite density level set estimation (paper, Figure 3).

One model gives the level sets of a density for every outlier proportion
theta in (0, 1]. The fraction of training points flagged as outliers follows
theta (the nu-property of one-class SVMs), across the whole continuum.

    uv run python examples/level_sets.py
"""

import matplotlib.pyplot as plt
import torch

from torch_itl import LevelSetEstimator
from torch_itl.datasets import gaussian_mixture
from torch_itl.kernels import Gaussian
from torch_itl.metrics import outlier_fraction

from _common import parse_args, save


def main():
    args = parse_args(__doc__.splitlines()[0])
    X = gaussian_mixture(200 if args.quick else 500, seed=0)
    X_test = gaussian_mixture(5000, seed=1)
    model = LevelSetEstimator(Gaussian(0.5), lbda=1e-3).fit(X)
    print(f"{model.n_iter_} iterations, converged: {model.converged_}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    xx, yy = torch.meshgrid(
        torch.linspace(-4, 5, 200, dtype=torch.float64),
        torch.linspace(-3, 5.5, 200, dtype=torch.float64),
        indexing="xy",
    )
    grid = torch.stack([xx.reshape(-1), yy.reshape(-1)], 1)
    levels = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9], dtype=torch.float64)
    scores = model.decision_function(grid, levels)
    axes[0].scatter(X[:, 0], X[:, 1], s=5, c="gray")
    for j, theta in enumerate(levels.tolist()):
        color = plt.cm.viridis(theta)
        axes[0].contour(
            xx, yy, scores[:, j].reshape(xx.shape), levels=[0], colors=[color]
        )
        axes[0].plot([], [], color=color, label=f"$\\theta = {theta}$")
    axes[0].legend(loc="lower right")
    axes[0].set_title("level sets for a few proportions $\\theta$")

    thetas = torch.linspace(0.02, 0.98, 49, dtype=torch.float64)
    axes[1].plot(thetas, thetas, "k--", label="$\\theta$")
    axes[1].plot(
        thetas,
        outlier_fraction(
            model.decision_function(X, thetas), model.margin_tol_
        ),
        label="train",
    )
    axes[1].plot(
        thetas,
        outlier_fraction(
            model.decision_function(X_test, thetas), model.margin_tol_
        ),
        label="test",
    )
    axes[1].set_xlabel("$\\theta$")
    axes[1].set_ylabel("fraction of outliers")
    axes[1].set_title("the $\\nu$-property along the continuum")
    axes[1].legend()
    save(fig, "level_sets", show=not args.no_show)


if __name__ == "__main__":
    main()
