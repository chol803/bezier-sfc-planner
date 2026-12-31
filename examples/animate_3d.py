"""Fly through a random volume of spheres and save the flight as an animation."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from bezier_sfc import plan
from bezier_sfc.plotting import BLUE, draw_volume
from bezier_sfc.scenarios import random_volume


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obstacles", type=int, default=600)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--output", type=Path, default=Path("flight.gif"))
    args = parser.parse_args()

    obstacles = random_volume(args.obstacles, args.seed)
    result = plan((0.0, 0.0, 0.0), (0.0, 10.0, 0.0), obstacles)
    curve = result.trajectory
    print(f"duration    {curve.duration:.2f} s")
    print(f"clearance   {result.clearance:.3f} m")
    print(f"planning    {1e3 * sum(result.timings.values()):.0f} ms")

    figure = plt.figure(figsize=(8.6, 3.9), dpi=90)
    ax = figure.add_axes((-0.25, -0.78, 1.5, 2.56), projection="3d", computed_zorder=False)
    frames = []
    for progress in np.linspace(0.0, 1.0, args.frames):
        now = progress * curve.duration
        ax.clear()
        draw_volume(ax, result, obstacles, until=now)
        ax.plot(*curve.position(now).T, "o", color=BLUE, ms=11, mec="white", mew=1.5, zorder=8)
        ax.view_init(elev=24, azim=-28 + 56 * progress)
        ax.set_axis_off()
        figure.canvas.draw()
        frames.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3]))

    palette = frames[len(frames) // 2].quantize(96, dither=Image.Dither.NONE)
    colors = palette.getpalette()
    lightest = max(range(0, len(colors), 3), key=lambda i: sum(colors[i : i + 3]))
    colors[lightest : lightest + 3] = [255, 255, 255]
    palette.putpalette(colors)
    images = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    durations = [80] * (len(images) - 1) + [1500]
    images[0].save(args.output, save_all=True, append_images=images[1:], duration=durations, loop=0)
    print(f"{len(images)} frames -> {args.output}")


if __name__ == "__main__":
    main()
