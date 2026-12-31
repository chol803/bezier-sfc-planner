# bezier-sfc-planner

[![Paper](https://img.shields.io/badge/KSAS%202026%20Spring-DBpia-1f6fb4)](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12757819)
[![Python](https://img.shields.io/badge/python-3.10%2B-1f6fb4)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2a9d5c)](LICENSE)

Fly through clutter in 2D or 3D with one convex quadratic program. A* finds a way through the
obstacles, a safe flight corridor wraps it in convex polygons or polyhedra, and a minimum-jerk
Bézier trajectory is optimised inside the corridor.

<p align="center">
  <img src="docs/images/flight.webp" width="760" alt="A* waypoints, one dodecahedron per segment, the cuts made by the obstacles, and the flight through a volume of 600 spheres">
</p>

The same three steps in the plane:

<p align="center">
  <img src="docs/images/stages.png" width="860" alt="A* waypoints, safe flight corridor and final trajectory through 70 obstacles">
</p>

This is the reference implementation of
[*Safe Flight Corridor-Based Convex Trajectory Optimization for Collision Avoidance of
Unmanned Aerial Vehicles*](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12757819)
(KSAS Spring Conference, 2026).

## Install

```bash
git clone https://github.com/chol803/bezier-sfc-planner.git
cd bezier-sfc-planner
pip install -e ".[plot]"
```

The planner needs only NumPy, SciPy and [OSQP](https://osqp.org). The `plot` extra adds
Matplotlib for the examples.

## Use

```python
from bezier_sfc import Circle, PlanningError, plan

obstacles = [Circle((0.2, 3.0), 0.8), Circle((-0.6, 6.0), 0.8)]

try:
    result = plan(start=(0, 0), goal=(0, 10), obstacles=obstacles)
except PlanningError as error:
    print(error.stage, error)  # "search" or "qp"
else:
    result.trajectory.position(1.0)  # also velocity and acceleration
    result.clearance  # distance to the nearest obstacle [m]
```

For 3D, pass three coordinates and use `Sphere` instead of `Circle`:

```python
from bezier_sfc import Sphere, plan

result = plan((0, 0, 0), (0, 10, 0), [Sphere((1.0, 5.0, 0.5), 0.7)])
```

| Example | What it shows |
|---|---|
| `python examples/quickstart.py` | A random field of 70 obstacles, with plots of every stage |
| `python examples/animate_3d.py` | The 3D animation above, step by step |
| `python examples/monte_carlo.py` | Success rate and planning time over random fields |

## How it works

1. **Waypoints.** A* searches a grid with inflated obstacles. The path is thinned to about
   one waypoint per metre.

2. **Corridor.** Around the midpoint $p$ of each waypoint segment, a regular polygon
   (a dodecahedron in 3D) is cut by the tangent line or plane of every nearby obstacle with
   centre $c$ and radius $r$:

   $$n^\top x \ge n^\top c + r, \qquad n = \frac{p - c}{\lVert p - c \rVert}$$

   What remains is a convex region $A_k x \le b_k$ that touches no obstacle.

3. **Trajectory.** Each segment gets one Bézier curve. A Bézier curve lies in the convex hull
   of its control points, so keeping the control points in the region keeps the entire
   curve in it. All segments are solved together in a single QP:

   $$\min_x x^\top Q x \quad \text{s.t.} \quad A_k P_i^{(k)} \le b_k, \quad
   \text{end conditions}, \quad C^0, C^1, C^2 \text{ joints}$$

   where $Q$ is the exact integral of the squared jerk.

<p align="center">
  <img src="docs/images/profiles.png" width="760" alt="Velocity and acceleration are continuous across the joints">
</p>

## Results

200 random fields per row with the default settings and obstacles of 0.5 m radius.

| Space | Obstacles | Solved | Smallest clearance | Median time |
|---|:-:|:-:|:-:|:-:|
| 2D, 12 × 14 m | 30 | 98.5 % | 0.002 m | 44 ms |
| | 50 | 90.5 % | 0.004 m | 43 ms |
| | 70 | 80.0 % | 0.001 m | 46 ms |
| 3D, 12 × 14 × 12 m | 200 | 98.5 % | 0.010 m | 118 ms |
| | 400 | 99.0 % | 0.003 m | 169 ms |
| | 600 | 98.0 % | 0.008 m | 202 ms |

The rest were reported as infeasible; no returned trajectory hit an obstacle. Times are from
one CPU core. OSQP may take up to 20 000 iterations here. With the 4 000 of the original code,
between 66 and 79 % of the same fields were solved.

```bash
python examples/monte_carlo.py --obstacles 70
python examples/monte_carlo.py --volume --obstacles 400
```

## Options

| `PlannerConfig` | Default | Meaning |
|---|:-:|---|
| `degree` | 8 | Bézier degree of every segment |
| `speed` | 2.0 | Average speed used to allocate time [m/s] |
| `waypoint_spacing` | 1.0 | Straight-line distance per waypoint [m] |
| `path_clearance` | 0.1 | Distance the A* path keeps from obstacles [m] |
| `corridor_radius` | 1.0 | Size of the base polygon or dodecahedron [m] |
| `corridor_sides` | 8 | Faces of the base polygon (2D only) |
| `margin` | 0.0 | Distance the trajectory keeps from obstacles [m] |

## Limitations

- Neighbouring regions must overlap. In tight passages the tangents can separate them,
  and the planner raises `PlanningError` with stage `"qp"`. A different `waypoint_spacing` or
  `corridor_radius` may help.
- Time is allocated by distance at a constant average speed. Velocity and acceleration are
  smooth but not bounded.
- The environment is known and static, and all obstacles are circles or spheres.
- The paper presents the 2D case. The 3D version follows the same steps.

## Citation

```bibtex
@inproceedings{choi2026sfc,
  author    = {Choi, JiWoong and Lee, Suwon},
  title     = {Safe Flight Corridor-Based Convex Trajectory Optimization for Collision
               Avoidance of Unmanned Aerial Vehicles},
  booktitle = {Proceedings of the KSAS 2026 Spring Conference},
  pages     = {798--799},
  year      = {2026},
  note      = {In Korean}
}
```

## License

[MIT](LICENSE)
