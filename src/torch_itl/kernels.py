"""Scalar kernels, with the derivative Gram matrices used by shape constraints.

Every kernel is called as ``kernel(x1, x2=None)`` and returns the Gram matrix
``K[a, b] = k(x1[a], x2[b])``. Inputs of shape ``(n,)`` are read as ``n``
points in dimension one.

Kernels on a one-dimensional hyperparameter space also provide

- ``d1(t1, t2)``: ``(d/ds) k(s, t)`` at ``(t1[a], t2[b])``,
- ``d2(t1, t2)``: ``(d/dt) k(s, t)``,
- ``d12(t1, t2)``: ``(d^2/ds dt) k(s, t)``.

They are what a representer expansion with kernel derivatives needs: for
``h = sum_l beta_l (d2 k)(., t_l)``, ``h'(s) = sum_l beta_l (d12 k)(s, t_l)``
and ``<k(., s), (d2 k)(., t)> = (d2 k)(s, t)``. The base class computes them
with automatic differentiation of :meth:`Kernel.pointwise`; subclasses with a
closed form override them.
"""

from __future__ import annotations

import torch


def _as_2d(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 1:
        return x.unsqueeze(-1)
    if x.ndim != 2:
        raise ValueError(f"expected a 1D or 2D tensor, got shape {x.shape}")
    return x


def _pair(
    x1: torch.Tensor, x2: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    x1 = _as_2d(x1)
    x2 = x1 if x2 is None else _as_2d(x2)
    if x1.shape[1] != x2.shape[1]:
        raise ValueError(
            f"feature dimensions differ: {x1.shape[1]} and {x2.shape[1]}"
        )
    return x1, x2


def _scalar_pair(
    t1: torch.Tensor, t2: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    t1, t2 = _pair(t1, t2)
    if t1.shape[1] != 1:
        raise ValueError(
            "kernel derivatives are defined for a one-dimensional "
            f"hyperparameter space, got dimension {t1.shape[1]}"
        )
    return t1[:, 0], t2[:, 0]


def squared_distances(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Pairwise squared Euclidean distances between the rows of 2D inputs."""
    sq = (
        (x1**2).sum(-1, keepdim=True)
        + (x2**2).sum(-1, keepdim=True).T
        - 2 * x1 @ x2.T
    )
    return sq.clamp_min(0.0)


class Kernel:
    """Base class of scalar kernels.

    Subclasses implement :meth:`__call__`. To get kernel derivatives for free,
    they also implement :meth:`pointwise`, the kernel evaluated elementwise on
    broadcast scalar inputs ``s`` and ``t``.
    """

    def __call__(
        self, x1: torch.Tensor, x2: torch.Tensor | None = None
    ) -> torch.Tensor:
        raise NotImplementedError

    def pointwise(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Elementwise ``k(s, t)`` for scalar (one-dimensional) inputs."""
        raise NotImplementedError(
            f"{type(self).__name__} does not define pointwise(), so its "
            "derivatives are not available"
        )

    def _autograd(
        self, t1: torch.Tensor, t2: torch.Tensor | None, order: str
    ) -> torch.Tensor:
        s, t = _scalar_pair(t1, t2)
        s = s[:, None].expand(-1, t.shape[0]).detach().requires_grad_(True)
        t = t[None, :].expand(s.shape[0], -1).detach().requires_grad_(True)
        zero = torch.zeros_like(s)

        def grad(out, wrt, create_graph=False):
            # A kernel that does not depend on an argument has zero derivative
            # there; autograd reports it as an unused input (or no graph).
            if not out.requires_grad:
                return zero
            (g,) = torch.autograd.grad(
                out.sum(), wrt, create_graph=create_graph, allow_unused=True
            )
            return zero if g is None else g

        with torch.enable_grad():
            k = self.pointwise(s, t)
            if order == "1":
                return grad(k, s).detach()
            if order == "2":
                return grad(k, t).detach()
            return grad(grad(k, t, create_graph=True), s).detach()

    def d1(
        self, t1: torch.Tensor, t2: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Derivative with respect to the first argument."""
        return self._autograd(t1, t2, "1")

    def d2(
        self, t1: torch.Tensor, t2: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Derivative with respect to the second argument."""
        return self._autograd(t1, t2, "2")

    def d12(
        self, t1: torch.Tensor, t2: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Mixed second derivative with respect to both arguments."""
        return self._autograd(t1, t2, "12")


class Gaussian(Kernel):
    """Gaussian kernel ``k(x, x') = exp(-gamma ||x - x'||^2)``.

    Args:
        gamma: Positive inverse squared length scale.
    """

    def __init__(self, gamma: float) -> None:
        if gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        self.gamma = float(gamma)

    def __call__(self, x1, x2=None):
        x1, x2 = _pair(x1, x2)
        return torch.exp(-self.gamma * squared_distances(x1, x2))

    def pointwise(self, s, t):
        return torch.exp(-self.gamma * (s - t) ** 2)

    def d1(self, t1, t2=None):
        s, t = _scalar_pair(t1, t2)
        diff = s[:, None] - t[None, :]
        return -2 * self.gamma * diff * torch.exp(-self.gamma * diff**2)

    def d2(self, t1, t2=None):
        return -self.d1(t1, t2)

    def d12(self, t1, t2=None):
        s, t = _scalar_pair(t1, t2)
        diff = s[:, None] - t[None, :]
        g = self.gamma
        return (2 * g - 4 * g**2 * diff**2) * torch.exp(-g * diff**2)

    def __repr__(self) -> str:
        return f"Gaussian(gamma={self.gamma})"


class Laplacian(Kernel):
    """Laplacian kernel ``k(x, x') = exp(-gamma ||x - x'||)``.

    Not differentiable on the diagonal, so it cannot carry derivative
    constraints.
    """

    def __init__(self, gamma: float) -> None:
        if gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        self.gamma = float(gamma)

    def __call__(self, x1, x2=None):
        x1, x2 = _pair(x1, x2)
        return torch.exp(-self.gamma * squared_distances(x1, x2).sqrt())

    def pointwise(self, s, t):
        raise NotImplementedError(
            "the Laplacian kernel is not differentiable on its diagonal"
        )

    def __repr__(self) -> str:
        return f"Laplacian(gamma={self.gamma})"


class Linear(Kernel):
    """Linear kernel ``k(x, x') = <x, x'> + c``."""

    def __init__(self, c: float = 0.0) -> None:
        self.c = float(c)

    def __call__(self, x1, x2=None):
        x1, x2 = _pair(x1, x2)
        return x1 @ x2.T + self.c

    def pointwise(self, s, t):
        return s * t + self.c

    def __repr__(self) -> str:
        return f"Linear(c={self.c})"


class Constant(Kernel):
    """Constant kernel ``k(x, x') = c``.

    On the hyperparameter space, it makes ``theta -> h(x)(theta)`` constant:
    combined with a bias ``b(theta)`` it gives back models where only the
    offset depends on the task (as in q-OCSVM).
    """

    def __init__(self, c: float = 1.0) -> None:
        if c <= 0:
            raise ValueError(f"c must be positive, got {c}")
        self.c = float(c)

    def __call__(self, x1, x2=None):
        x1, x2 = _pair(x1, x2)
        return torch.full(
            (x1.shape[0], x2.shape[0]),
            self.c,
            dtype=x1.dtype,
            device=x1.device,
        )

    def pointwise(self, s, t):
        return torch.full_like(s + t, self.c)

    def __repr__(self) -> str:
        return f"Constant(c={self.c})"


class Indicator(Kernel):
    """Indicator kernel ``k(x, x') = 1 if x == x' else 0``.

    On the hyperparameter space, it decouples the tasks: with the anchors as
    the only tasks, it gives back independent learning (``k_Theta``) or
    task-specific offsets as in Joint Quantile Regression (``k_b``). It does
    not generalize to tasks outside the anchors.
    """

    def __call__(self, x1, x2=None):
        x1, x2 = _pair(x1, x2)
        return (x1[:, None, :] == x2[None, :, :]).all(-1).to(x1.dtype)

    def pointwise(self, s, t):
        raise NotImplementedError("the indicator kernel is not differentiable")

    def __repr__(self) -> str:
        return "Indicator()"
