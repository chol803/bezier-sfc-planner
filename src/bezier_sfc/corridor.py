"""Safe flight corridor: one convex polygon or polyhedron per waypoint segment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from numpy.typing import NDArray

from .search import Obstacle


@dataclass(frozen=True)
class Corridor:
    """Convex set ``normals @ x <= offsets``: a polygon in 2D, a polyhedron in 3D."""

    normals: NDArray
    offsets: NDArray

    def vertices(self, tolerance: float = 1e-9) -> NDArray:
        """Corners, counter-clockwise in 2D; empty if there is no interior."""
        dimension = self.normals.shape[1]
        faces = np.array(list(combinations(range(len(self.offsets)), dimension)))
        faces = faces[np.abs(np.linalg.det(self.normals[faces])) > 1e-10]
        corners = np.linalg.solve(self.normals[faces], self.offsets[faces][..., None])[..., 0]
        corners = corners[np.all(corners @ self.normals.T <= self.offsets + tolerance, axis=1)]
        points = np.unique(np.round(corners, 8), axis=0)
        if len(points) <= dimension:
            return np.zeros((0, dimension))
        if dimension == 3:
            return points
        angle = np.arctan2(*(points - points.mean(axis=0)).T[::-1])
        return points[np.argsort(angle)]


def build_corridor(
    segment_start: NDArray,
    segment_end: NDArray,
    obstacles: Sequence[Obstacle],
    radius: float,
    sides: int = 8,
    margin: float = 0.0,
) -> Corridor:
    """Corridor around one waypoint segment.

    A regular polygon of ``sides`` faces, or a regular dodecahedron in 3D, at distance
    ``radius`` from the segment midpoint is cut by the tangent line or plane of every obstacle
    that reaches into it (Eqs. 2-6). The regular faces are pushed outwards where needed so
    that they never cut off a waypoint.
    """
    seed = 0.5 * (segment_start + segment_end)
    if len(seed) == 2:
        angles = 2.0 * np.pi * np.arange(sides) / sides
        faces = np.column_stack([np.cos(angles), np.sin(angles)])
    else:
        faces = _dodecahedron_normals()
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


def _dodecahedron_normals() -> NDArray:
    """Unit normals of the 12 faces of a regular dodecahedron."""
    golden = 0.5 * (1.0 + np.sqrt(5.0))
    normals = []
    for a, b in product((-1.0, 1.0), repeat=2):
        normals += [(0.0, a, b * golden), (a, b * golden, 0.0), (b * golden, 0.0, a)]
    return np.array(normals) / np.hypot(1.0, golden)
