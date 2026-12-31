"""Random obstacle fields."""

from __future__ import annotations

import numpy as np

from .search import Circle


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
    rng = np.random.default_rng(seed)
    obstacles: list[Circle] = []
    while len(obstacles) < count:
        center = rng.uniform(lower, upper)
        if all(np.linalg.norm(center - p) > keep_clear_radius + radius for p in keep_clear):
            obstacles.append(Circle(center, radius))
    return obstacles
