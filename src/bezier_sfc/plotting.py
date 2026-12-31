"""Matplotlib figures of a planning result (install with the ``plot`` extra)."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle as CirclePatch
from matplotlib.patches import Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull

from .corridor import Corridor
from .planner import PlanResult
from .search import Circle, Sphere

BLUE, ORANGE, RED, TEAL = "#1f6fb4", "#e08214", "#d1495b", "#2a9d8f"


def draw_map(
    ax: Axes,
    result: PlanResult,
    obstacles: Sequence[Circle],
    *,
    waypoints: bool = True,
    corridors: bool = True,
    trajectory: bool = True,
) -> None:
    """Draw the obstacles and the selected planning stages."""
    for obstacle in obstacles:
        ax.add_patch(CirclePatch(obstacle.center, obstacle.radius, color=RED, alpha=0.45, lw=0))
    if corridors:
        for corridor in result.corridors:
            ax.add_patch(Polygon(corridor.vertices(), facecolor=TEAL, alpha=0.18, lw=0))
            ax.add_patch(Polygon(corridor.vertices(), fill=False, edgecolor=TEAL, lw=1.1))
    if waypoints:
        ax.plot(*result.waypoints.T, "--o", color=ORANGE, ms=4.5, lw=1.4)
    if trajectory:
        t = np.linspace(0.0, result.trajectory.duration, 600)
        ax.plot(*result.trajectory.position(t).T, color=BLUE, lw=2.8)
    ax.plot(*result.waypoints[0], "o", color="black", ms=8)
    ax.plot(*result.waypoints[-1], "s", color="black", ms=8)
    ax.set_aspect("equal")
    ax.set(xlim=(-6.8, 6.8), ylim=(-2.8, 12.8), xlabel="x [m]")
    ax.grid(alpha=0.2)


def plot_stages(result: PlanResult, obstacles: Sequence[Circle]) -> Figure:
    """Waypoints, corridor and trajectory side by side."""
    figure, axes = plt.subplots(1, 3, figsize=(12, 5.2), sharey=True, layout="constrained")
    stages = (
        ("1. A* waypoints", {"corridors": False, "trajectory": False}),
        ("2. Safe flight corridor", {"trajectory": False}),
        ("3. Minimum-jerk Bézier trajectory", {"waypoints": False}),
    )
    for ax, (title, shown) in zip(axes, stages, strict=True):
        draw_map(ax, result, obstacles, **shown)
        ax.set_title(title, fontsize=12)
    axes[0].set_ylabel("y [m]")
    return figure


def draw_volume(
    ax, result: PlanResult, obstacles: Sequence[Sphere], until: float | None = None
) -> None:
    """Draw a 3D result up to time ``until`` [s] on 3D axes.

    Only the spheres within a metre of the trajectory are shown.
    """
    curve = result.trajectory
    path = curve.position(np.linspace(0.0, curve.duration, 400))
    near = [o for o in obstacles if np.linalg.norm(path - o.center, axis=1).min() < o.radius + 1.0]
    draw_spheres(ax, near)
    for corridor in result.corridors:
        draw_polyhedron(ax, corridor)
    end = curve.duration if until is None else until
    ax.plot(*path.T, color=BLUE, lw=1, alpha=0.35, zorder=5)
    ax.plot(*curve.position(np.linspace(0.0, end, 400)).T, color=BLUE, lw=3, zorder=6)
    ax.plot(*result.waypoints.T, "--o", color=ORANGE, ms=3.5, lw=1.1, zorder=4)
    ax.plot(*path[:1].T, "o", color="black", ms=7, zorder=7)
    ax.plot(*path[-1:].T, "s", color="black", ms=7, zorder=7)
    ax.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]")
    ax.set_aspect("equal")


def draw_spheres(ax, spheres: Sequence[Sphere], color: str = RED, alpha: float = 0.35) -> None:
    """Draw spheres on 3D axes."""
    turn, tilt = np.mgrid[0 : 2 * np.pi : 17j, 0 : np.pi : 9j]
    ball = np.array([np.cos(turn) * np.sin(tilt), np.sin(turn) * np.sin(tilt), np.cos(tilt)])
    for sphere in spheres:
        surface = sphere.center[:, None, None] + sphere.radius * ball
        ax.plot_surface(*surface, color=color, alpha=alpha, lw=0, zorder=1)


def draw_polyhedron(
    ax, corridor: Corridor, color: str = TEAL, alpha: float = 0.05, lw: float = 0.7
) -> None:
    """Draw one 3D corridor cell, its faces filled and its edges outlined."""
    for polygon in _faces(corridor.vertices()):
        face = Poly3DCollection([polygon], zorder=2)
        face.set(facecolor=color, alpha=alpha)
        ax.add_collection3d(face)
        ax.plot(*np.vstack([polygon, polygon[:1]]).T, color=color, lw=lw, alpha=0.6, zorder=2)


def _faces(points: np.ndarray) -> list[np.ndarray]:
    """Polygons that bound the convex hull of ``points``, each in drawing order."""
    if len(points) == 0:
        return []
    hull = ConvexHull(points)
    faces = []
    for plane in np.unique(np.round(hull.equations, 6), axis=0):
        corners = points[np.abs(points @ plane[:3] + plane[3]) < 1e-5]
        if len(corners) < 3:
            continue
        spokes = corners - corners.mean(axis=0)
        across = np.cross(plane[:3], spokes[0])
        faces.append(corners[np.argsort(np.arctan2(spokes @ across, spokes @ spokes[0]))])
    return faces


def plot_profiles(result: PlanResult) -> Figure:
    """Velocity and acceleration over time, with dotted lines at the joints."""
    curve = result.trajectory
    t = np.linspace(0.0, curve.duration, 800)
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    for ax, values, label in (
        (axes[0], curve.velocity(t), "Velocity [m/s]"),
        (axes[1], curve.acceleration(t), "Acceleration [m/s²]"),
    ):
        for joint in np.cumsum(curve.durations)[:-1]:
            ax.axvline(joint, color="0.75", lw=0.8, ls=":")
        for axis, name, color in zip(values.T, "xyz", (ORANGE, BLUE, TEAL), strict=False):
            ax.plot(t, axis, color=color, lw=2, label=name)
        ax.set(xlabel="Time [s]", ylabel=label)
        ax.legend(frameon=False, ncols=3)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    return figure
