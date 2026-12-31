"""Path search, corridor construction and trajectory optimisation in one call."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .corridor import Corridor, build_corridor
from .qp import solve_trajectory_qp
from .search import Obstacle, find_path, thin_path
from .trajectory import PiecewiseBezier


class PlanningError(RuntimeError):
    """No path or no trajectory was found. ``stage`` is ``"search"`` or ``"qp"``."""

    def __init__(self, message: str, stage: str) -> None:
        super().__init__(message)
        self.stage = stage


@dataclass(frozen=True)
class PlannerConfig:
    """Planner options.

    Attributes:
        degree: Bézier degree N of every segment.
        speed: Average speed used to allocate time to the segments [m/s].
        waypoint_spacing: Straight-line distance per waypoint kept from the path [m].
        grid_resolution: Cell size of the A* grid [m].
        path_clearance: Distance the A* path keeps from the obstacles [m].
        corridor_radius: Distance from the seed to the faces of the base shape [m].
        corridor_sides: Number of faces of the base polygon (2D only).
        margin: Distance the trajectory keeps from the obstacles [m].
        bounds: (lower, upper) corners of the search area; None derives them.
        osqp: Extra keyword arguments for ``osqp.OSQP.setup``.
    """

    degree: int = 8
    speed: float = 2.0
    waypoint_spacing: float = 1.0
    grid_resolution: float = 0.3
    path_clearance: float = 0.1
    corridor_radius: float = 1.0
    corridor_sides: int = 8
    margin: float = 0.0
    bounds: tuple[ArrayLike, ArrayLike] | None = None
    osqp: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.degree < 5:
            raise ValueError("degree must be at least 5 for C2 joints between free segments")
        if self.corridor_sides < 3:
            raise ValueError("corridor_sides must be at least 3")
        for name in ("speed", "waypoint_spacing", "grid_resolution", "corridor_radius"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class PlanResult:
    """Trajectory together with the intermediate results it was built from.

    ``timings`` holds the wall-clock seconds of the stages ``search``, ``corridor`` and
    ``qp``.
    """

    trajectory: PiecewiseBezier
    waypoints: NDArray
    corridors: list[Corridor]
    clearance: float
    solver_status: str
    timings: dict[str, float]


def plan(
    start: ArrayLike,
    goal: ArrayLike,
    obstacles: Sequence[Obstacle],
    config: PlannerConfig | None = None,
    *,
    start_velocity: ArrayLike | None = 0.0,
    goal_velocity: ArrayLike | None = None,
    start_acceleration: ArrayLike | None = None,
    goal_acceleration: ArrayLike | None = None,
) -> PlanResult:
    """Plan a minimum-jerk trajectory from ``start`` to ``goal``.

    Two coordinates plan in the plane around circles, three plan in space around spheres.
    End velocities and accelerations set to None are left free, and a single number applies to
    every axis.

    Raises:
        PlanningError: If A* finds no path or the QP has no solution.
    """
    config = config or PlannerConfig()
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    if start.shape != goal.shape or start.shape not in ((2,), (3,)):
        raise ValueError("start and goal must both be 2-vectors or both be 3-vectors")
    if any(obstacle.dimension != len(start) for obstacle in obstacles):
        raise ValueError("obstacles must be circles in 2D and spheres in 3D")

    clock = [time.perf_counter()]
    path = find_path(
        start,
        goal,
        obstacles,
        config.grid_resolution,
        config.path_clearance + config.margin,
        config.bounds,
    )
    if path is None:
        raise PlanningError("A* found no path between start and goal", stage="search")
    count = max(3, int(np.linalg.norm(goal - start) / config.waypoint_spacing))
    waypoints = thin_path(path, count)
    clock.append(time.perf_counter())

    corridors = [
        build_corridor(
            a, b, obstacles, config.corridor_radius, config.corridor_sides, config.margin
        )
        for a, b in zip(waypoints[:-1], waypoints[1:], strict=True)
    ]
    clock.append(time.perf_counter())

    durations = np.linalg.norm(np.diff(waypoints, axis=0), axis=1) / config.speed
    ends = (start_velocity, goal_velocity, start_acceleration, goal_acceleration)
    points, status = solve_trajectory_qp(
        corridors,
        durations,
        config.degree,
        start,
        goal,
        *(None if value is None else np.broadcast_to(value, start.shape) for value in ends),
        osqp_options=config.osqp,
    )
    clock.append(time.perf_counter())
    if points is None:
        raise PlanningError(f"no trajectory fits the corridor (OSQP: {status})", stage="qp")

    trajectory = PiecewiseBezier(points, durations)
    return PlanResult(
        trajectory=trajectory,
        waypoints=waypoints,
        corridors=corridors,
        clearance=trajectory.clearance(obstacles),
        solver_status=status,
        timings=dict(zip(("search", "corridor", "qp"), np.diff(clock).tolist(), strict=True)),
    )
