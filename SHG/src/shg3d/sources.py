"""Incident-field definitions."""

from __future__ import annotations

import numpy as np


def interpolate_plane_wave(
    function_space,
    k0: float,
    amplitude: float,
    direction: np.ndarray,
    polarization: np.ndarray,
    phase_origin: np.ndarray,
):
    """Interpolate an air plane wave into a Nedelec function space."""

    from dolfinx import fem

    direction = np.asarray(direction, dtype=float)
    polarization = np.asarray(polarization, dtype=complex)
    origin = np.asarray(phase_origin, dtype=float)

    field = fem.Function(function_space, name="E1_incident")

    def evaluator(x: np.ndarray) -> np.ndarray:
        displacement = x - origin[:, None]
        phase = np.exp(1j * k0 * np.einsum("i,ij->j", direction, displacement))
        return amplitude * polarization[:, None] * phase[None, :]

    field.interpolate(evaluator)
    field.x.scatter_forward()
    return field
