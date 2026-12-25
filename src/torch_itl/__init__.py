"""torch_itl: Infinite Task Learning in vector-valued RKHSs.

Implementation of Brault, Lambert, Szabo, Sangnier and d'Alche-Buc,
"Infinite Task Learning in RKHSs", AISTATS 2019.
"""

from torch_itl.cost_sensitive import CostSensitiveClassifier
from torch_itl.estimator import ConvergenceWarning, ITLEstimator
from torch_itl.level_set import LevelSetEstimator
from torch_itl.model import ITLModel
from torch_itl.quantile import QuantileRegressor

__version__ = "0.2.0.dev0"

__all__ = [
    "ConvergenceWarning",
    "CostSensitiveClassifier",
    "ITLEstimator",
    "ITLModel",
    "LevelSetEstimator",
    "QuantileRegressor",
]
