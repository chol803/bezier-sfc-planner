"""Success rate and planning time over random obstacle fields."""

import argparse
from collections import Counter

import numpy as np

from bezier_sfc import PlanningError, plan
from bezier_sfc.scenarios import random_field


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--obstacles", type=int, default=70)
    args = parser.parse_args()

    outcomes: Counter[str] = Counter()
    times, clearances = [], []
    for seed in range(args.trials):
        try:
            result = plan((0.0, 0.0), (0.0, 10.0), random_field(args.obstacles, seed))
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
