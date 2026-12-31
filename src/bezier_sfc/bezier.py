"""Linear algebra of Bézier curves with N + 1 control points stacked as rows."""

from __future__ import annotations

from math import comb

import numpy as np
from numpy.typing import ArrayLike, NDArray


def bernstein_basis(degree: int, tau: ArrayLike) -> NDArray:
    """Bernstein polynomials evaluated at ``tau``, shape ``(len(tau), degree + 1)``."""
    tau = np.atleast_1d(np.asarray(tau, dtype=float))[:, None]
    i = np.arange(degree + 1)
    binomials = np.array([comb(degree, k) for k in i], dtype=float)
    return binomials * tau**i * (1.0 - tau) ** (degree - i)


def derivative_matrix(degree: int, order: int = 1) -> NDArray:
    """Matrix mapping control points to those of the ``order``-th derivative in tau."""
    matrix = np.eye(degree + 1)
    for n in range(degree, degree - order, -1):
        matrix = n * np.diff(np.eye(n + 1), axis=0) @ matrix
    return matrix


def gram_matrix(degree: int) -> NDArray:
    """Inner products of the Bernstein polynomials over [0, 1] in closed form."""
    return np.array(
        [
            [
                comb(degree, i) * comb(degree, j) / ((2 * degree + 1) * comb(2 * degree, i + j))
                for j in range(degree + 1)
            ]
            for i in range(degree + 1)
        ]
    )


def jerk_cost_matrix(degree: int, duration: float) -> NDArray:
    """Matrix Q such that ``p @ Q @ p`` is the squared jerk of one axis over the segment."""
    jerk = derivative_matrix(degree, order=3)
    return jerk.T @ gram_matrix(degree - 3) @ jerk / duration**5
