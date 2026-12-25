# torch_itl

[![CI](https://github.com/allambert/torch_itl/actions/workflows/ci.yml/badge.svg)](https://github.com/allambert/torch_itl/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/allambert/torch_itl/branch/main/graph/badge.svg)](https://codecov.io/gh/allambert/torch_itl)

Infinite Task Learning in vector-valued RKHSs, in PyTorch.

`torch_itl` implements the methods of
[Infinite Task Learning in RKHSs](https://proceedings.mlr.press/v89/brault19a.html)
(Brault, Lambert, Szabó, Sangnier, d'Alché-Buc, AISTATS 2019). Instead of
solving a parameterized task (a quantile level, a class trade-off, an outlier
proportion) for a few values of its hyperparameter `θ`, it learns a single
function `h: X → (Θ → R^d)` that solves all of them at once:

    min_h  1/n Σ_i Σ_j w_j L(θ_j, y_i, h(x_i)(θ_j))  +  λ/2 ‖h‖²  (+ penalties)

The integral over `θ` is replaced by a quadrature `(θ_j, w_j)`, and `h` lives
in the vector-valued RKHS of the decomposable kernel `k_X(x, x') k_Θ(θ, θ') A`.
The representer theorem reduces the problem to a finite one, with Kronecker
structure that the solvers exploit (nothing of size `nm × nm` is ever formed).

## Installation

```bash
uv add git+https://github.com/allambert/torch_itl
# or: pip install git+https://github.com/allambert/torch_itl
```

The only dependency is `torch`; the examples also need `matplotlib`
(the `examples` extra).

## Quick start: the whole conditional quantile function

```python
import torch
from torch_itl import QuantileRegressor
from torch_itl.datasets import sine_quantile
from torch_itl.kernels import Gaussian
from torch_itl.sampling import Grid

X, y = sine_quantile(200, seed=0)  # X: (200, 1), y: (200,)
model = QuantileRegressor(
    kernel_x=Gaussian(10.0),
    kernel_theta=Gaussian(10.0),
    kernel_b=Gaussian(10.0),  # level-dependent bias b(τ)
    lbda=1e-4,
    sampler=Grid(0, 1, 20),  # quantile levels used in training
    monotone="hard",  # (d/dτ) h(x)(τ) >= 0: no crossing
    constraint_inputs=torch.linspace(0, 1.5, 60, dtype=torch.float64),
).fit(X, y)

levels = torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64)
q = model.predict(X, levels)  # (200, 3), at any level in (0, 1)
```

## What is implemented

| Task | Estimator | Solver |
|---|---|---|
| Any loss written in PyTorch, vector outputs, output matrix `A` | `ITLEstimator` | primal, L-BFGS by autodiff |
| Quantile regression (`θ` = level) | `QuantileRegressor` | dual (ADMM) or primal |
| Cost-sensitive classification (`θ` = class trade-off) | `CostSensitiveClassifier` | dual (ADMM) or primal |
| Density level sets (`θ` = outlier proportion) | `LevelSetEstimator` | dual (ADMM) |

Building blocks:

| Module | Contents |
|---|---|
| `torch_itl.kernels` | `Gaussian`, `Laplacian`, `Linear`, `Constant`, `Indicator`, with `d1`, `d2`, `d12` derivative Grams (closed form for `Gaussian`, autograd otherwise) |
| `torch_itl.sampling` | quadratures on `Θ`: `Grid` (midpoints), `GaussLegendre`, `Sobol`, `MonteCarlo`, `Fixed` |
| `torch_itl.losses` | `Pinball`, `Expectile`, `CostSensitiveHinge`, `Square`; `kappa > 0` smooths them as in the paper (`|θ − 1{r<0}| ψ₁^κ(r)` for the pinball loss: M-quantiles, from quantiles at `κ → 0` to expectiles at `κ → ∞`) |
| `torch_itl.penalties` | `NonCrossing`: the paper's penalty on `-(d/dθ) h` |
| `torch_itl.datasets` | `sine_quantile` (+ its true quantiles), `two_moons`, `circles`, `gaussian_mixture` |
| `torch_itl.metrics` | `pinball_loss`, `crossing_loss`, `cost_sensitive_errors`, `outlier_fraction` |

### A user-defined loss

A loss is any callable `loss(thetas, y, pred) -> (n, m)` returning the local
losses `L(θ_j, y_i, pred_ij)`; the estimator applies the quadrature weights.

```python
from torch_itl import ITLEstimator
from torch_itl.sampling import GaussLegendre


def huber(thetas, y, pred):  # threshold δ = θ
    delta = thetas[:, 0][None, :, None]
    r = (y[:, None, :] - pred).abs()
    return torch.where(r <= delta, r**2 / 2, delta * (r - delta / 2)).sum(-1)


model = ITLEstimator(
    Gaussian(2.0),
    Gaussian(5.0),
    huber,
    GaussLegendre(0.05, 2.0, 16),
    lbda=1e-4,
).fit(X, Y)  # Y: (n, d) or (n, m, d)
```

### Monotonicity and derivative constraints

Shape constraints on `θ ↦ h(x)(θ)` are imposed at derivative anchors `s_l`;
by the representer theorem the solution then expands on `k_Θ(·, θ_j)` *and*
on `(∂₂k_Θ)(·, s_l)`. In the dual, the paper's penalty
(`monotone="penalty"`) bounds the multipliers of the derivative terms by
`λ_nc w'_l / n`, and hard constraints (`monotone="hard"`) leave them
unbounded: both are box-constrained QPs. Constraints hold at the training
inputs, plus any `constraint_inputs` (a grid covering the input domain, for
instance): without those, quantiles may still cross where data is sparse or
outside the data range.

### Special cases

- Independent quantile regressions: `kernel_theta=Indicator()`.
- Joint Quantile Regression (Sangnier et al., 2016), approximately:
  `QuantileRegressor(..., sampler=Fixed(levels), kernel_b=Indicator())`.
- q-OCSVM (Glazer et al., 2013), approximately:
  `LevelSetEstimator(..., kernel_theta=Constant(), kernel_b=Indicator())`.

The last two are approximate because their offsets are free in the original
methods, while here they are penalized (by `lbda_b`, resp. `lbda`): a small
weight gets close to them.

## Solvers

- **Dual (default for the paper's tasks).** All three tasks have a
  box-constrained quadratic dual whose Hessian is `K_X ⊗ M / λ` plus a bias
  term. It is solved with ADMM, where the step `(G + ρI)⁻¹` is exact from the
  eigendecompositions of `K_X` and `M` (and a `q × q` Woodbury correction for
  the bias), so `ρ` adapts for free. Non-smooth losses (`kappa=0`) and hard
  constraints are handled exactly, and the duality gap certifies the
  solution (with hard constraints, the violation is checked separately,
  since the gap bounds nothing at an infeasible point). These problems are
  conditioned like `1/λ`, so the dual solvers work in float64 whatever the
  input dtype (on the CPU for MPS tensors), and return predictions in the
  dtype and on the device of their inputs.
- **Primal.** L-BFGS in whitened coordinates (the RKHS norm becomes the
  Euclidean norm of the variables), for any differentiable loss. It can stop
  early on a non-smooth objective without noticing, so the scalar
  estimators warn when it is used with `kappa=0`.

For smoothed quantile and cost-sensitive problems, both solvers reach the
same solution (tested).

## Examples

```bash
uv run python examples/quantile_sine.py    # paper, Figure 2, plus hard constraints
uv run python examples/cost_sensitive.py   # a continuum of classifiers on two moons
uv run python examples/level_sets.py       # level sets and the ν-property
uv run python examples/custom_loss.py      # user loss, vector outputs, matrix A
```

Figures are written to `examples/figures/`.

## Development

```bash
uv sync
uv run pytest --cov   # coverage report, fails below 95%
uv run ruff check && uv run ruff format
```

## Earlier versions

Version 0.1 of this repository accompanied
*Emotion Transfer Using Vector-Valued Infinite Task Learning* (Lambert,
Parekh, Szabó, d'Alché-Buc, 2021): its code, demos and video are kept at the
tag [`v0.1-emotion-transfer`](https://github.com/allambert/torch_itl/tree/v0.1-emotion-transfer).
Vector-valued ITL with the square loss (the model of that paper) remains
available through `ITLEstimator` with `Square()` and task-dependent targets
of shape `(n, m, d)`.

## Citation

```bibtex
@inproceedings{brault2019infinite,
  title     = {Infinite Task Learning in {RKHS}s},
  author    = {Brault, Romain and Lambert, Alex and Szab{\'o}, Zolt{\'a}n
               and Sangnier, Maxime and d'Alch{\'e}-Buc, Florence},
  booktitle = {Proceedings of the 22nd International Conference on
               Artificial Intelligence and Statistics},
  series    = {Proceedings of Machine Learning Research},
  volume    = {89},
  pages     = {1294--1302},
  year      = {2019},
  publisher = {PMLR},
}
```
