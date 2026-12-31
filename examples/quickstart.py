"""Plan through a random field of 70 circles and plot every stage."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from bezier_sfc import plan
from bezier_sfc.plotting import plot_profiles, plot_stages
from bezier_sfc.scenarios import random_field


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obstacles", type=int, default=70)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=Path, help="write the figures to this folder")
    args = parser.parse_args()

    obstacles = random_field(args.obstacles, args.seed)
    result = plan((0.0, 0.0), (0.0, 10.0), obstacles)

    print(f"segments    {len(result.corridors)}")
    print(f"duration    {result.trajectory.duration:.2f} s")
    print(f"clearance   {result.clearance:.3f} m")
    for stage, seconds in result.timings.items():
        print(f"{stage:<11} {1e3 * seconds:.1f} ms")

    figures = {"stages": plot_stages(result, obstacles), "profiles": plot_profiles(result)}
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        for name, figure in figures.items():
            figure.savefig(args.save / f"{name}.png", dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    main()
