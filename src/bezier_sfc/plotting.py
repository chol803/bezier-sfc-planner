"""Matplotlib figures of a planning result (install with the ``plot`` extra)."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle as CirclePatch
from matplotlib.patches import Polygon

from .planner import PlanResult
from .search import Circle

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
        ax.plot(t, values[:, 0], color=ORANGE, lw=2, label="x")
        ax.plot(t, values[:, 1], color=BLUE, lw=2, label="y")
        ax.set(xlabel="Time [s]", ylabel=label)
        ax.legend(frameon=False, ncols=2)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    return figure
