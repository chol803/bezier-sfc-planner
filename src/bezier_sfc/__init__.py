"""Collision-free trajectories from Bézier curves inside safe flight corridors."""

from .corridor import Corridor
from .planner import PlannerConfig, PlanningError, PlanResult, plan
from .search import Circle, Sphere
from .trajectory import PiecewiseBezier

__version__ = "1.1.0"

__all__ = [
    "Circle",
    "Corridor",
    "PiecewiseBezier",
    "PlanResult",
    "PlannerConfig",
    "PlanningError",
    "Sphere",
    "plan",
]
