"""Crystal-frame and laboratory-frame optical tensors."""

from __future__ import annotations

import numpy as np


def relative_permittivity_uniaxial(n_o: complex, n_e: complex, rotation: np.ndarray) -> np.ndarray:
    """Return R diag(n_o^2, n_o^2, n_e^2) R^T in laboratory coordinates."""

    eps_crystal = np.diag([n_o**2, n_o**2, n_e**2]).astype(complex)
    return rotation @ eps_crystal @ rotation.T


def expand_contracted_d(d_contracted: np.ndarray) -> np.ndarray:
    """Expand a 3x6 optical d matrix into a 3x3x3 tensor.

    The contracted columns are ordered as ``xx, yy, zz, yz, xz, xy`` and
    multiply the quadratic vector ``(Ex^2, Ey^2, Ez^2, 2EyEz, 2ExEz,
    2ExEy)``. The returned tensor is symmetric in its final two indices.
    """

    matrix = np.asarray(d_contracted, dtype=float)
    if matrix.shape != (3, 6):
        raise ValueError("The contracted d matrix must have shape (3, 6).")

    tensor = np.zeros((3, 3, 3), dtype=float)
    tensor[:, 0, 0] = matrix[:, 0]
    tensor[:, 1, 1] = matrix[:, 1]
    tensor[:, 2, 2] = matrix[:, 2]

    tensor[:, 1, 2] = matrix[:, 3]
    tensor[:, 2, 1] = matrix[:, 3]
    tensor[:, 0, 2] = matrix[:, 4]
    tensor[:, 2, 0] = matrix[:, 4]
    tensor[:, 0, 1] = matrix[:, 5]
    tensor[:, 1, 0] = matrix[:, 5]
    return tensor


def rotate_rank3(tensor: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Rotate d_abc from crystal to laboratory coordinates."""

    return np.einsum("ia,jb,kc,abc->ijk", rotation, rotation, rotation, tensor, optimize=True)


def nonlinear_tensor_lab(d_contracted_pm_per_v: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Return the laboratory d tensor in SI units of m/V."""

    d_crystal = expand_contracted_d(d_contracted_pm_per_v * 1.0e-12)
    return rotate_rank3(d_crystal, rotation)


def contract_numpy(d_tensor: np.ndarray, field_a: np.ndarray, field_b: np.ndarray) -> np.ndarray:
    """Reference NumPy contraction used by tests and diagnostics."""

    return np.einsum("ijk,j,k->i", d_tensor, field_a, field_b, optimize=True)
