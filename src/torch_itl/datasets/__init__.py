"""Datasets of the AISTATS 2019 paper."""

from torch_itl.datasets.synthetic import (
    circles,
    gaussian_mixture,
    sine_quantile,
    sine_quantile_truth,
    two_moons,
)

__all__ = [
    "circles",
    "gaussian_mixture",
    "sine_quantile",
    "sine_quantile_truth",
    "two_moons",
]
