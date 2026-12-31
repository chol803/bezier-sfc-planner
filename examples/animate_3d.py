"""Animate the planner in a random volume of spheres, one step after the other.

Start and goal, the A* waypoints, one regular dodecahedron per segment, the tangent planes that
cut them obstacle by obstacle, and the flight along the optimised trajectory.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from bezier_sfc import Corridor, plan
from bezier_sfc.plotting import BLUE, ORANGE, draw_polyhedron, draw_spheres
from bezier_sfc.scenarios import random_volume

BASE_FACES = 12  # a corridor lists the faces of its dodecahedron first, then one per obstacle
FRAME_MS, CUT_MS, LAST_MS = 80, 110, 2000
SWING = 28.0  # the camera turns this far to both sides [deg]


def corridor_cuts(corridor, seed, obstacles):
    """The dodecahedron, then (obstacle, removed piece, remaining shape) of every cut."""
    normals, offsets = corridor.normals, corridor.offsets
    base = shape = Corridor(normals[:BASE_FACES], offsets[:BASE_FACES])
    outward = np.array([seed - obstacle.center for obstacle in obstacles])
    outward /= np.linalg.norm(outward, axis=1, keepdims=True)
    cuts = []
    for face in range(BASE_FACES, len(offsets)):
        removed = Corridor(
            np.vstack([shape.normals, -normals[face]]), np.append(shape.offsets, -offsets[face])
        )
        shape = Corridor(normals[: face + 1], offsets[: face + 1])
        if len(removed.vertices()):
            obstacle = obstacles[int(np.argmax(outward @ -normals[face]))]
            cuts.append((obstacle, removed, shape))
    return base, cuts


def storyboard(result, obstacles, flight_frames):
    """Yield what to draw in every frame."""
    waypoints, segments = result.waypoints, len(result.corridors)
    seeds = 0.5 * (waypoints[:-1] + waypoints[1:])
    stages = [
        corridor_cuts(corridor, seed, obstacles)
        for corridor, seed in zip(result.corridors, seeds, strict=True)
    ]
    shapes = [base for base, _ in stages]

    yield from [{"title": "Start and goal"}] * 12
    for count in range(2, segments + 2):
        yield from [{"title": "1. A* waypoints", "waypoints": count}] * 3
    path = {"waypoints": segments + 1}
    yield from [{"title": "1. A* waypoints", **path}] * 4
    for count in range(1, segments + 1):
        frame = {"title": "2. One dodecahedron per segment", "shapes": shapes[:count], **path}
        yield from [{**frame, "active": count - 1}] * 3
    yield from [{"title": frame["title"], "shapes": list(shapes), **path}] * 4
    title = "3. Cut by the tangent plane of every obstacle"
    for index, (_, cuts) in enumerate(stages):
        for obstacle, removed, shape in cuts:
            frame = {"title": title, "active": index, "obstacle": obstacle, **path}
            yield {**frame, "shapes": list(shapes), "removed": removed}
            shapes[index] = shape
            yield {**frame, "shapes": list(shapes)}
    yield from [{"title": title, "shapes": list(shapes), **path}] * 6
    for progress in np.linspace(0.0, 1.0, flight_frames):
        now = progress * result.trajectory.duration
        yield {"title": "4. Minimum-jerk trajectory", "shapes": shapes, "now": now, **path}


def draw(ax, result, spheres, frame):
    waypoints, active = result.waypoints, frame.get("active")
    draw_spheres(ax, spheres)
    if "obstacle" in frame:
        draw_spheres(ax, [frame["obstacle"]], alpha=0.8)
    for index, shape in enumerate(frame.get("shapes", [])):
        style = {"alpha": 0.12, "lw": 1.5} if index == active else {}
        draw_polyhedron(ax, shape, **style)
    if "removed" in frame:
        draw_polyhedron(ax, frame["removed"], color=ORANGE, alpha=0.4, lw=1.5)
    if "waypoints" in frame:
        shown = waypoints[: frame["waypoints"]]
        ax.plot(*shown.T, "--o", color=ORANGE, ms=4, lw=1.4, zorder=4)
    if "now" in frame:
        curve, now = result.trajectory, frame["now"]
        ax.plot(*curve.position(np.linspace(0.0, now, 400)).T, color=BLUE, lw=3, zorder=6)
        ax.plot(*curve.position(now).T, "o", color=BLUE, ms=11, mec="white", mew=1.5, zorder=8)
    ax.plot(*waypoints[:1].T, "o", color="black", ms=7, zorder=7)
    ax.plot(*waypoints[-1:].T, "s", color="black", ms=7, zorder=7)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--obstacles", type=int, default=600)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--frames", type=int, default=60, help="frames of the flight")
    parser.add_argument("--output", type=Path, default=Path("flight.avif"))
    args = parser.parse_args()

    obstacles = random_volume(args.obstacles, args.seed)
    result = plan((0.0, 0.0, 0.0), (0.0, 10.0, 0.0), obstacles)
    curve = result.trajectory
    print(f"duration    {curve.duration:.2f} s")
    print(f"clearance   {result.clearance:.3f} m")
    print(f"planning    {1e3 * sum(result.timings.values()):.0f} ms")

    story = list(storyboard(result, obstacles, args.frames))
    path = curve.position(np.linspace(0.0, curve.duration, 400))
    # Show the spheres next to the flight and every sphere that cuts the corridor.
    cutting = {id(frame["obstacle"]) for frame in story if "obstacle" in frame}
    near = [
        obstacle
        for obstacle in obstacles
        if id(obstacle) in cutting
        or np.linalg.norm(path - obstacle.center, axis=1).min() < obstacle.radius + 1.0
    ]
    print(f"spheres     {len(near)} shown, {len(cutting)} of them cut the corridor")
    centers = np.array([o.center for o in near])
    lower, upper = centers.min(axis=0) - 0.5, centers.max(axis=0) + 0.5

    figure = plt.figure(figsize=(8.6, 3.9), dpi=180)
    ax = figure.add_axes((-0.25, -0.78, 1.5, 2.56), projection="3d", computed_zorder=False)
    label = figure.text(0.02, 0.93, "", fontsize=12, va="center", color="0.25")
    build = len(story) - args.frames
    # Back while the corridor is built, forth during the flight: the loop closes smoothly.
    azimuth = SWING * np.append(np.linspace(1, -1, build, False), np.linspace(-1, 1, args.frames))
    frames = []
    for frame, angle in zip(story, azimuth, strict=True):
        ax.clear()
        draw(ax, result, near, frame)
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), zlim=(lower[2], upper[2]))
        ax.set_box_aspect(upper - lower)
        ax.view_init(elev=24, azim=angle)
        ax.set_axis_off()
        label.set_text(frame["title"])
        figure.canvas.draw()
        frames.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3]))

    durations = [CUT_MS if "obstacle" in frame else FRAME_MS for frame in story]
    durations[-1] = LAST_MS
    options = {} if args.output.suffix == ".gif" else {"quality": 80}
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        **options,
    )
    print(f"{len(frames)} frames -> {args.output}")


if __name__ == "__main__":
    main()
