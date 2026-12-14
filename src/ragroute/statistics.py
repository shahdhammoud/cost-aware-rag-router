"""Descriptive statistics used to build fixed-width model features."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class FeatureStats:
    """Descriptive statistics for a sequence of numeric values.

    Empty input is represented by zeros, so requests with no retrieved
    documents still produce a complete, finite feature row.
    """

    maximum: float
    mean: float
    minimum: float
    std: float
    gap12: float

    @classmethod
    def from_values(cls, values: Iterable[float]) -> "FeatureStats":
        """Calculate max, mean, min, population std, and the top-two gap."""
        array = np.asarray(list(values), dtype=np.float64)

        if array.size == 0:
            return cls(maximum=0.0, mean=0.0, minimum=0.0, std=0.0, gap12=0.0)

        sorted_values = np.sort(array)
        return cls(
            maximum=float(sorted_values[-1]),
            mean=float(array.mean()),
            minimum=float(sorted_values[0]),
            std=float(array.std()),
            gap12=float(sorted_values[-1] - sorted_values[-2]) if array.size > 1 else 0.0,
        )
