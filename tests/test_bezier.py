import numpy as np
import pytest

from bezier_sfc import bezier


@pytest.mark.parametrize("order", [1, 2, 3])
def test_derivatives_match_polynomials(order):
    """Compare with numpy after converting the curve to a power series by interpolation."""
    points = np.random.default_rng(2).normal(size=9)
    tau = np.linspace(0.0, 1.0, 9)
    power = np.polynomial.Polynomial.fit(tau, bezier.bernstein_basis(8, tau) @ points, 8)
    derived = bezier.derivative_matrix(8, order) @ points
    np.testing.assert_allclose(
        bezier.bernstein_basis(8 - order, tau) @ derived, power.deriv(order)(tau), rtol=1e-6
    )


def test_jerk_cost_matches_quadrature():
    points = np.random.default_rng(3).normal(size=9)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    duration = 1.7
    jerk = (
        bezier.bernstein_basis(5, 0.5 * (nodes + 1.0))
        @ bezier.derivative_matrix(8, 3)
        @ points
        / duration**3
    )
    expected = 0.5 * duration * weights @ jerk**2
    assert points @ bezier.jerk_cost_matrix(8, duration) @ points == pytest.approx(expected)
