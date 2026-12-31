"""Safe flight corridor: one convex polygon per waypoint segment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from .search import Circle


@dataclass(frozen=True)
class Corridor:
    """Convex polygon ``normals @ x <= offsets``."""

    normals: NDArray
    offsets: NDArray

    def vertices(self, tolerance: float = 1e-9) -> NDArray:
        """Corners in counter-clockwise order; empty if the polygon has no interior."""
        corners = []
        for i, j in combinations(range(len(self.offsets)), 2):
            pair = self.normals[[i, j]]
            if abs(np.linalg.det(pair)) < 1e-10:
                continue
            corner = np.linalg.solve(pair, self.offsets[[i, j]])
            if np.all(self.normals @ corner <= self.offsets + tolerance):
                corners.append(corner)
        if len(corners) < 3:
            return np.zeros((0, 2))
        points = np.unique(np.round(corners, 8), axis=0)
        angle = np.arctan2(*(points - points.mean(axis=0)).T[::-1])
        return points[np.argsort(angle)]


def build_corridor(
    segment_start: NDArray,
    segment_end: NDArray,
    obstacles: Sequence[Circle],
    radius: float,
    sides: int = 8,
    margin: float = 0.0,
) -> Corridor:
    """Corridor around one waypoint segment.

    A regular polygon of ``sides`` faces at distance ``radius`` from the segment midpoint
    is cut by the tangent line of every obstacle that reaches into it (Eqs. 2-6). Polygon
    faces are pushed outwards where needed so that they never cut off a waypoint.
    """
    seed = 0.5 * (segment_start + segment_end)
    angles = 2.0 * np.pi * np.arange(sides) / sides
    faces = np.column_stack([np.cos(angles), np.sin(angles)])
    limits = np.max([faces @ seed + radius, faces @ segment_start, faces @ segment_end], axis=0)

    normals, offsets = list(faces), list(limits + 1e-8)
    for obstacle in obstacles:
        inflated = obstacle.radius + margin
        outward = seed - obstacle.center
        distance = float(np.linalg.norm(outward))
        if distance < 1e-9 or distance > radius + inflated:
            continue
        outward = outward / distance
        normals.append(-outward)
        offsets.append(-float(outward @ obstacle.center) - inflated)
    return Corridor(np.array(normals), np.array(offsets))
