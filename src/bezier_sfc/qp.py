"""Single convex QP over the control points of all segments.

The decision vector holds all x coordinates, then all y (and z) coordinates, segment by
segment.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import osqp
from numpy.typing import NDArray
from scipy import sparse

from .bezier import derivative_matrix, jerk_cost_matrix
from .corridor import Corridor


def solve_trajectory_qp(
    corridors: Sequence[Corridor],
    durations: NDArray,
    degree: int,
    start: NDArray,
    goal: NDArray,
    start_velocity: NDArray | None = None,
    goal_velocity: NDArray | None = None,
    start_acceleration: NDArray | None = None,
    goal_acceleration: NDArray | None = None,
    osqp_options: dict | None = None,
) -> tuple[NDArray | None, str]:
    """Minimum-jerk control points inside the corridors, and the OSQP status."""
    segments, width, dimension = len(corridors), degree + 1, len(start)
    cost = sparse.block_diag([sparse.csc_matrix(jerk_cost_matrix(degree, t)) for t in durations])

    ends = [
        (0, 0, 0, start),
        (segments - 1, -1, 0, goal),
        (0, 0, 1, start_velocity),
        (segments - 1, -1, 1, goal_velocity),
        (0, 0, 2, start_acceleration),
        (segments - 1, -1, 2, goal_acceleration),
    ]
    a_eq, b_eq = _equalities(ends, durations, degree, dimension)
    a_in, b_in = _corridor_constraints(corridors, width)

    options = {"max_iter": 20_000, "eps_abs": 1e-4, "eps_rel": 1e-4, "verbose": False}
    solver = osqp.OSQP()
    solver.setup(
        P=sparse.kron(sparse.eye(dimension), cost, format="csc"),
        q=np.zeros(dimension * segments * width),
        A=sparse.vstack([a_eq, a_in], format="csc"),
        l=np.concatenate([b_eq, b_in]),
        u=np.concatenate([b_eq, np.full(len(b_in), np.inf)]),
        **(options | (osqp_options or {})),
    )
    result = solver.solve(raise_error=False)
    status = result.info.status
    if status not in ("solved", "solved inaccurate"):
        return None, status
    points = result.x.reshape(dimension, segments, width)
    return np.moveaxis(points, 0, -1), status


def _equalities(
    ends: list, durations: NDArray, degree: int, dimension: int
) -> tuple[sparse.csc_matrix, NDArray]:
    """Boundary conditions and C0, C1, C2 continuity (Eqs. 9-11)."""
    segments, width = len(durations), degree + 1

    def endpoint_row(segment: int, side: int, order: int) -> NDArray:
        """Row that extracts a tau-derivative at the first (0) or last (-1) point."""
        row = np.zeros(segments * width)
        row[segment * width : (segment + 1) * width] = derivative_matrix(degree, order)[side]
        return row

    rows, values = [], []
    for segment, side, order, value in ends:
        if value is None:
            continue
        for axis in range(dimension):
            rows.append(_on_axis(endpoint_row(segment, side, order), axis, dimension))
            values.append(value[axis] * durations[segment] ** order)
    for k in range(segments - 1):
        for axis in range(dimension):
            for order in range(3):
                left = endpoint_row(k, -1, order) / durations[k] ** order
                right = endpoint_row(k + 1, 0, order) / durations[k + 1] ** order
                rows.append(_on_axis(left - right, axis, dimension))
                values.append(0.0)
    return sparse.csc_matrix(np.array(rows)), np.array(values)


def _on_axis(row: NDArray, axis: int, dimension: int) -> NDArray:
    return np.kron(np.eye(dimension)[axis], row)


def _corridor_constraints(
    corridors: Sequence[Corridor], width: int
) -> tuple[sparse.csc_matrix, NDArray]:
    """Every control point inside its corridor (Eq. 12), written as ``A x >= b``.

    Bernstein weights are non-negative and sum to one, so the whole curve follows.
    """
    identity = sparse.eye(width)
    blocks = [
        sparse.block_diag([sparse.kron(-c.normals[:, [axis]], identity) for c in corridors])
        for axis in range(corridors[0].normals.shape[1])
    ]
    bounds = np.concatenate([np.repeat(-c.offsets, width) for c in corridors])
    return sparse.hstack(blocks, format="csc"), bounds
