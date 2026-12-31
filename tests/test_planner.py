import numpy as np
import pytest

from bezier_sfc import Circle, PlannerConfig, PlanningError, plan
from bezier_sfc.scenarios import random_field

START, GOAL = (0.0, 0.0), (0.0, 10.0)


@pytest.fixture(scope="module")
def obstacles():
    return random_field(70, seed=0)


@pytest.fixture(scope="module")
def result(obstacles):
    return plan(START, GOAL, obstacles)


def test_trajectory_is_collision_free_and_meets_the_ends(result):
    curve = result.trajectory
    assert result.clearance > 0.0
    np.testing.assert_allclose(curve.position([0.0, curve.duration]), [START, GOAL], atol=1e-3)
    np.testing.assert_allclose(curve.velocity(0.0), [[0.0, 0.0]], atol=1e-2)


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
