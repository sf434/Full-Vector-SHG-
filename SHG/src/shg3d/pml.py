"""Axis-aligned three-dimensional PML material transformation."""

from __future__ import annotations

import ufl


def _stretch_factor(
    coordinate: ufl.core.expr.Expr,
    lower: float,
    upper: float,
    thickness: float,
    k0: float,
    alpha: float,
    order: int,
):
    """Derivative of a polynomial complex-coordinate stretch.

    The mapped coordinate acquires a positive imaginary displacement in the
    outward direction. For the exp(-i omega t) convention, outgoing waves then
    decay inside the PML.
    """

    zero = 0.0
    eta_left = ufl.conditional(ufl.lt(coordinate, lower), (lower - coordinate) / thickness, zero)
    eta_right = ufl.conditional(ufl.gt(coordinate, upper), (coordinate - upper) / thickness, zero)
    eta = eta_left + eta_right
    sigma = alpha * order * eta ** (order - 1) / (k0 * thickness)
    return 1.0 + 1j * sigma


def pml_tensors(
    mesh,
    k0: float,
    physical_bounds: tuple[float, float, float, float, float, float],
    thickness: float,
    alpha: float,
    order: int,
):
    """Return transformed relative epsilon and mu tensors in the PML shell."""

    x = ufl.SpatialCoordinate(mesh)
    xmin, xmax, ymin, ymax, zmin, zmax = physical_bounds
    sx = _stretch_factor(x[0], xmin, xmax, thickness, k0, alpha, order)
    sy = _stretch_factor(x[1], ymin, ymax, thickness, k0, alpha, order)
    sz = _stretch_factor(x[2], zmin, zmax, thickness, k0, alpha, order)

    # det(J) J^{-1} I J^{-T} for J = diag(sx, sy, sz).
    transformed = ufl.as_matrix(
        (
            (sy * sz / sx, 0.0, 0.0),
            (0.0, sx * sz / sy, 0.0),
            (0.0, 0.0, sx * sy / sz),
        )
    )
    return transformed, transformed
