"""Infinite quantile regression on the sine benchmark (paper, Figure 2).

Learns the whole conditional quantile function on the sine dataset of Sangnier
et al. (2016) with three treatments of monotonicity in the level: none, the
paper's non-crossing penalty, and hard constraints on the derivative
(d/dtau) h(x)(tau) >= 0 at derivative anchors, which the dual solver handles
exactly; first at the training inputs only (as the paper's penalty), then
also on a grid covering the input domain.

    uv run python examples/quantile_sine.py
"""

import time

import matplotlib.pyplot as plt
import torch

from torch_itl import QuantileRegressor
from torch_itl.datasets import sine_quantile, sine_quantile_truth
from torch_itl.kernels import Gaussian
from torch_itl.metrics import crossing_loss, pinball_loss
from torch_itl.sampling import Grid

from _common import parse_args, save


def main():
    args = parse_args(__doc__.splitlines()[0])
    n = 40
    X, y = sine_quantile(n, seed=0)
    X_test, y_test = sine_quantile(400 if args.quick else 4000, seed=1)
    grid = torch.linspace(0, 1.5, 300, dtype=torch.float64)[:, None]
    levels = torch.linspace(0.01, 0.99, 100, dtype=torch.float64)

    common = dict(
        kernel_x=Gaussian(10.0),
        kernel_theta=Gaussian(10.0),
        kernel_b=Gaussian(10.0),
        lbda=1e-4,
        sampler=Grid(0, 1, 20),
        kappa=1e-3,
        max_iter=100_000,
    )
    variants = {
        "no monotonicity": dict(monotone=None),
        "penalty, $\\lambda_{nc} = 10$": dict(
            monotone="penalty", lbda_nc=10.0
        ),
        "hard constraints": dict(
            monotone="hard", constraint_sampler=Grid(0, 1, 50)
        ),
        "hard constraints, on a grid of $x$": dict(
            monotone="hard",
            constraint_sampler=Grid(0, 1, 50),
            constraint_inputs=torch.linspace(0, 1.5, 60, dtype=torch.float64),
        ),
    }

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), sharey=True)
    colors = plt.cm.coolwarm(levels.numpy())
    for ax, (name, extra) in zip(axes, variants.items(), strict=True):
        t0 = time.perf_counter()
        model = QuantileRegressor(**common, **extra).fit(X, y)
        elapsed = time.perf_counter() - t0
        pred = model.predict(grid, levels)
        test_pred = model.predict(X_test, levels)
        print(
            f"{name:32s} {elapsed:5.2f}s  {model.n_iter_:6d} it  "
            f"gap {model.duality_gap_ / model.objective_:.1e}  "
            f"pinball {pinball_loss(y_test, test_pred, levels):.4f}  "
            f"crossing {crossing_loss(pred):.2e}"
        )
        for j in range(levels.shape[0]):
            ax.plot(grid[:, 0], pred[:, j], color=colors[j], lw=0.6)
        ax.scatter(X[:, 0], y, s=10, c="k", zorder=3)
        ax.set_title(f"{name}\ncrossing loss {crossing_loss(pred):.1e}")
        ax.set_xlabel("$x$")
    truth = pinball_loss(y_test, sine_quantile_truth(X_test, levels), levels)
    print(f"{'true quantiles':32s} pinball {truth:.4f}")
    axes[0].set_ylabel("$y$")
    fig.suptitle(
        "100 learned quantiles, from 0.01 (blue) to 0.99 (red), "
        f"n = {n}, m = 20",
        y=1.06,
    )
    save(fig, "quantile_sine", show=not args.no_show)


if __name__ == "__main__":
    main()
