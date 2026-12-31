import numpy as np
import pytest

from bezier_sfc import Circle, PlannerConfig, PlanningError, Sphere, plan
from bezier_sfc.scenarios import random_field, random_volume

START, GOAL = (0.0, 0.0), (0.0, 10.0)
FLAT = (START, GOAL, random_field(70, seed=0))
VOLUME = ((0.0, 0.0, 0.0), (0.0, 10.0, 0.0), random_volume(600, seed=25))


@pytest.fixture(scope="module", params=[FLAT, VOLUME], ids=["2D", "3D"])
def case(request):
    return request.param


@pytest.fixture(scope="module")
def obstacles(case):
    return case[2]


@pytest.fixture(scope="module")
def result(case):
    return plan(*case)


def test_trajectory_is_collision_free_and_meets_the_ends(case, result):
    curve = result.trajectory
    assert result.clearance > 0.0
    np.testing.assert_allclose(curve.position([0.0, curve.duration]), case[:2], atol=1e-3)
    np.testing.assert_allclose(curve.velocity(0.0), 0.0, atol=1e-2)


def test_control_points_stay_in_their_corridor(result):
    for corridor, points in zip(result.corridors, result.trajectory.control_points, strict=True):
        assert np.all(points @ corridor.normals.T <= corridor.offsets + 1e-3)


def test_joints_are_continuous_up_to_acceleration(result):
    curve = result.trajectory
    points, times = curve.control_points, curve.durations
    n = curve.degree
    end_v = n * (points[:, -1] - points[:, -2]) / times[:, None]
    start_v = n * (points[:, 1] - points[:, 0]) / times[:, None]
    end_a = n * (n - 1) * (points[:, -1] - 2 * points[:, -2] + points[:, -3])
    start_a = n * (n - 1) * (points[:, 2] - 2 * points[:, 1] + points[:, 0])
    np.testing.assert_allclose(points[:-1, -1], points[1:, 0], atol=1e-3)
    np.testing.assert_allclose(end_v[:-1], start_v[1:], atol=1e-2)
    np.testing.assert_allclose(
        end_a[:-1] / times[:-1, None] ** 2, start_a[1:] / times[1:, None] ** 2, atol=5e-2
    )


def test_corridors_exclude_every_obstacle(result, obstacles):
    for corridor in result.corridors:
        corners = corridor.vertices()
        weights = np.random.default_rng(0).dirichlet(np.ones(len(corners)), size=300)
        inside = weights @ corners
        for obstacle in obstacles:
            distance = np.linalg.norm(inside - obstacle.center, axis=1)
            assert distance.min() >= obstacle.radius - 1e-6


def test_margin_is_kept():
    obstacles = [Circle((0.0, 5.0), 1.0)]
    result = plan(START, GOAL, obstacles, PlannerConfig(margin=0.3))
    assert result.clearance >= 0.3 - 1e-3


def test_end_states_can_be_prescribed():
    result = plan(START, GOAL, [], goal_velocity=(0.0, 0.0), goal_acceleration=(0.0, 0.0))
    end = result.trajectory.duration
    np.testing.assert_allclose(result.trajectory.velocity(end), 0.0, atol=1e-2)
    np.testing.assert_allclose(result.trajectory.acceleration(end), 0.0, atol=5e-2)


def test_enclosed_goal_raises():
    ring = [
        Circle((1.5 * np.cos(a), 10.0 + 1.5 * np.sin(a)), 0.5)
        for a in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    ]
    with pytest.raises(PlanningError) as error:
        plan(START, GOAL, ring)
    assert error.value.stage == "search"


def test_margin_is_kept_in_space():
    ball = Sphere((1.0, 5.0, 0.5), 0.7)
    result = plan((*START, 0.0), (*GOAL, 0.0), [ball], PlannerConfig(margin=0.3))
    assert result.trajectory.control_points.shape[-1] == 3
    assert result.clearance >= 0.3 - 1e-3


def test_dimensions_must_match():
    with pytest.raises(ValueError, match="spheres in 3D"):
        plan((*START, 0.0), (*GOAL, 0.0), [Circle((0.0, 5.0), 1.0)])
    with pytest.raises(ValueError, match="3-vectors"):
        plan(START, (*GOAL, 0.0), [])
