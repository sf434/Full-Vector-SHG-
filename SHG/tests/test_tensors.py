import numpy as np

from shg3d.tensors import (
    contract_numpy,
    expand_contracted_d,
    nonlinear_tensor_lab,
    relative_permittivity_uniaxial,
)


def test_contracted_cross_term_factor():
    matrix = np.zeros((3, 6))
    matrix[0, 5] = 3.0  # x output, xy input
    tensor = expand_contracted_d(matrix)
    field = np.array([2.0, 5.0, 0.0])
    result = contract_numpy(tensor, field, field)
    assert result[0] == 2.0 * 3.0 * 2.0 * 5.0


def test_identity_rotation_permittivity():
    eps = relative_permittivity_uniaxial(2.0, 3.0, np.eye(3))
    np.testing.assert_allclose(eps, np.diag([4.0, 4.0, 9.0]))


def test_d_si_conversion():
    matrix = np.zeros((3, 6))
    matrix[2, 2] = 25.0
    tensor = nonlinear_tensor_lab(matrix, np.eye(3))
    assert tensor[2, 2, 2] == 25.0e-12
