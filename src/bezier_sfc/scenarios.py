"""Random obstacle fields."""

from __future__ import annotations

import numpy as np

from .search import Circle, Sphere


def random_field(
    count: int = 70,
    seed: int = 0,
    lower: tuple[float, float] = (-6.0, -2.0),
    upper: tuple[float, float] = (6.0, 12.0),
    radius: float = 0.5,
    keep_clear: tuple[tuple[float, float], ...] = ((0.0, 0.0), (0.0, 10.0)),
    keep_clear_radius: float = 0.8,
) -> list[Circle]:
    """Uniformly random circles that leave room around the points in ``keep_clear``."""
    gap = keep_clear_radius + radius
    return [Circle(c, radius) for c in _centers(count, seed, lower, upper, keep_clear, gap)]


def random_volume(
    count: int = 400,
    seed: int = 0,
    lower: tuple[float, float, float] = (-6.0, -2.0, -6.0),
    upper: tuple[float, float, float] = (6.0, 12.0, 6.0),
    radius: float = 0.5,
    keep_clear: tuple[tuple[float, float, float], ...] = ((0.0, 0.0, 0.0), (0.0, 10.0, 0.0)),
    keep_clear_radius: float = 0.8,
) -> list[Sphere]:
    """Uniformly random spheres that leave room around the points in ``keep_clear``."""
    gap = keep_clear_radius + radius
    return [Sphere(c, radius) for c in _centers(count, seed, lower, upper, keep_clear, gap)]


def _centers(count, seed, lower, upper, keep_clear, gap) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    centers: list[np.ndarray] = []
    while len(centers) < count:
        center = rng.uniform(lower, upper)
        if all(np.linalg.norm(center - point) > gap for point in keep_clear):
            centers.append(center)
    return centers
