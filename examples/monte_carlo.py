"""Success rate and planning time over random obstacle fields."""

import argparse
from collections import Counter

import numpy as np

from bezier_sfc import PlanningError, plan
from bezier_sfc.scenarios import random_field, random_volume


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--obstacles", type=int, help="default 70, or 400 in 3D")
    parser.add_argument("--volume", action="store_true", help="plan in 3D around spheres")
    args = parser.parse_args()

    if args.volume:
        count, scenario = args.obstacles or 400, random_volume
        start, goal = (0.0, 0.0, 0.0), (0.0, 10.0, 0.0)
    else:
        count, scenario = args.obstacles or 70, random_field
        start, goal = (0.0, 0.0), (0.0, 10.0)

    outcomes: Counter[str] = Counter()
    times, clearances = [], []
    for seed in range(args.trials):
        try:
            result = plan(start, goal, scenario(count, seed))
        except PlanningError as error:
            outcomes[f"failed in {error.stage}"] += 1
            continue
        outcomes["solved"] += 1
        times.append(1e3 * sum(result.timings.values()))
        clearances.append(result.clearance)

    for outcome, count in outcomes.most_common():
        print(f"{outcome:<20} {100 * count / args.trials:.1f} %")
    if times:
        print(f"smallest clearance   {min(clearances):.3f} m")
        print(f"planning time        {np.median(times):.0f} ms median")


if __name__ == "__main__":
    main()
