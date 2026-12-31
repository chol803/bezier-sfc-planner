"""Grid A* that supplies the waypoints the corridor is built on."""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Circle:
    """Circular obstacle [m]."""

    center: ArrayLike
    radius: float

    def __post_init__(self) -> None:
        center = np.asarray(self.center, dtype=float)
        if center.shape != (2,) or not np.all(np.isfinite(center)):
            raise ValueError(f"center must be a finite 2-vector, got {self.center!r}")
        if not self.radius > 0.0:
            raise ValueError("radius must be positive")
        object.__setattr__(self, "center", center)


class _ObstacleMap:
    """Point collision checks against circles inflated by ``clearance``."""

    def __init__(self, obstacles: Sequence[Circle], clearance: float) -> None:
        self._reach = np.array([o.radius + clearance for o in obstacles])
        self._centers = np.array([o.center for o in obstacles]).reshape(-1, 2)
        self._tree = cKDTree(self._centers) if len(obstacles) else None

    def blocked(self, point: NDArray) -> bool:
        if self._tree is None:
            return False
        near = self._tree.query_ball_point(point, self._reach.max())
        return bool(
            np.any(np.linalg.norm(self._centers[near] - point, axis=1) <= self._reach[near])
        )


def find_path(
    start: NDArray,
    goal: NDArray,
    obstacles: Sequence[Circle],
    resolution: float,
    clearance: float,
    bounds: tuple[ArrayLike, ArrayLike] | None = None,
    max_expansions: int = 300_000,
) -> NDArray | None:
    """Shortest 8-connected grid path from ``start`` to ``goal``, or None if there is none.

    ``bounds`` is the (lower, upper) corner of the search area. By default it covers the
    end points and all obstacles.
    """
    if bounds is None:
        reach = [o.radius + clearance for o in obstacles]
        low = [start, goal, *(o.center - r for o, r in zip(obstacles, reach, strict=True))]
        high = [start, goal, *(o.center + r for o, r in zip(obstacles, reach, strict=True))]
        lower, upper = np.min(low, axis=0) - resolution, np.max(high, axis=0) + resolution
    else:
        lower, upper = (np.asarray(corner, dtype=float) for corner in bounds)
    shape = np.maximum(1, np.ceil((upper - lower) / resolution)).astype(int)
    obstacle_map = _ObstacleMap(obstacles, clearance)

    def to_cell(point: NDArray) -> tuple[int, int]:
        cell = np.clip(np.round((point - lower) / resolution).astype(int), 0, shape - 1)
        return int(cell[0]), int(cell[1])

    def to_point(cell: tuple[int, int]) -> NDArray:
        return lower + resolution * (np.array(cell) + 0.5)

    def nudge_out(cell: tuple[int, int], step: int) -> tuple[int, int]:
        """Move an end cell along x if rounding placed it inside an obstacle."""
        for _ in range(5):
            if not obstacle_map.blocked(to_point(cell)):
                break
            cell = (int(np.clip(cell[0] + step, 0, shape[0] - 1)), cell[1])
        return cell

    first, last = nudge_out(to_cell(start), 1), nudge_out(to_cell(goal), -1)
    target = to_point(last)
    moves = [move for move in product((-1, 0, 1), repeat=2) if move != (0, 0)]

    distance = {first: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    closed: set[tuple[int, int]] = set()
    guess = float(np.linalg.norm(to_point(first) - target))
    queue = [(guess, 0.0, guess, first)]
    while queue and len(closed) < max_expansions:
        *_, cell = heapq.heappop(queue)
        if cell in closed:
            continue
        closed.add(cell)
        if cell == last:
            cells = [cell]
            while cells[-1] in parent:
                cells.append(parent[cells[-1]])
            path = np.array([to_point(c) for c in reversed(cells)])
            path[0], path[-1] = start, goal
            return path
        point = to_point(cell)
        for dx, dy in moves:
            neighbour = (cell[0] + dx, cell[1] + dy)
            if neighbour in closed or not (
                0 <= neighbour[0] < shape[0] and 0 <= neighbour[1] < shape[1]
            ):
                continue
            position = to_point(neighbour)
            if obstacle_map.blocked(position):
                continue
            travelled = distance[cell] + float(np.linalg.norm(point - position))
            if travelled < distance.get(neighbour, np.inf):
                distance[neighbour] = travelled
                parent[neighbour] = cell
                remaining = float(np.linalg.norm(position - target))
                heapq.heappush(queue, (travelled + remaining, travelled, remaining, neighbour))
    return None


def thin_path(path: NDArray, count: int) -> NDArray:
    """Keep ``count`` evenly spaced points of the path, including both ends."""
    if len(path) <= count:
        return path
    return path[np.linspace(0, len(path) - 1, count).round().astype(int)]
