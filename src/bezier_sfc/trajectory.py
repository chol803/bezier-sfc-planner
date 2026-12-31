"""Piecewise Bézier trajectory."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .bezier import bernstein_basis, derivative_matrix
from .search import Obstacle


@dataclass(frozen=True)
class PiecewiseBezier:
    """Bézier segments joined in time.

    Attributes:
        control_points: Array of shape ``(segments, degree + 1, dimension)``.
        durations: Duration of every segment [s].
    """

    control_points: NDArray
    durations: NDArray

    @property
    def degree(self) -> int:
        return self.control_points.shape[1] - 1

    @property
    def duration(self) -> float:
        return float(self.durations.sum())

    def evaluate(self, t: ArrayLike, order: int = 0) -> NDArray:
        """Position (``order`` 0) or a time derivative at times ``t`` [s]."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        knots = np.concatenate([[0.0], np.cumsum(self.durations)])
        index = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, len(self.durations) - 1)
        tau = np.clip((t - knots[index]) / self.durations[index], 0.0, 1.0)
        points = derivative_matrix(self.degree, order) @ self.control_points
        points = points / self.durations[:, None, None] ** order
        return np.einsum("ti,tid->td", bernstein_basis(self.degree - order, tau), points[index])

    def position(self, t: ArrayLike) -> NDArray:
        """Position [m]."""
        return self.evaluate(t, 0)

    def velocity(self, t: ArrayLike) -> NDArray:
        """Velocity [m/s]."""
        return self.evaluate(t, 1)

    def acceleration(self, t: ArrayLike) -> NDArray:
        """Acceleration [m/s^2]."""
        return self.evaluate(t, 2)

    def clearance(self, obstacles: Sequence[Obstacle], samples: int = 1000) -> float:
        """Smallest sampled distance to an obstacle [m]; negative means collision."""
        if not obstacles:
            return float("inf")
        points = self.position(np.linspace(0.0, self.duration, samples))
        return min(
            float(np.linalg.norm(points - o.center, axis=1).min() - o.radius) for o in obstacles
        )
