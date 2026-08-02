"""UFL forms for the two-frequency full-vector Maxwell system."""

from __future__ import annotations

import numpy as np
import ufl


def contract_d_ufl(d_tensor: np.ndarray, field_a, field_b):
    """Return the vector d_ijk a_j b_k as a UFL expression."""

    components = []
    for i in range(3):
        value = 0
        for j in range(3):
            for k in range(3):
                coefficient = float(d_tensor[i, j, k])
                if coefficient != 0.0:
                    value += coefficient * field_a[j] * field_b[k]
        components.append(value)
    return ufl.as_vector(components)


def maxwell_bilinear(
    trial,
    test,
    k0: float,
    eps_crystal,
    eps_pml,
    mu_pml,
    dx,
    crystal_tag: int,
    air_tag: int,
    pml_tag: int,
):
    """Curl-curl minus dielectric mass form over air, crystal and PML."""

    curl_trial = ufl.curl(trial)
    curl_test = ufl.curl(test)

    air = (
        ufl.inner(curl_trial, curl_test)
        - k0**2 * ufl.inner(trial, test)
    ) * dx(air_tag)

    crystal = (
        ufl.inner(curl_trial, curl_test)
        - k0**2 * ufl.inner(ufl.dot(eps_crystal, trial), test)
    ) * dx(crystal_tag)

    pml = (
        ufl.inner(ufl.dot(ufl.inv(mu_pml), curl_trial), curl_test)
        - k0**2 * ufl.inner(ufl.dot(eps_pml, trial), test)
    ) * dx(pml_tag)

    return air + crystal + pml


def pump_contrast_source(test, k0: float, eps_crystal, incident_field, dx, crystal_tag: int):
    """Scattered-field source k0^2 (epsilon_crystal-I) E_inc in the crystal."""

    identity = ufl.Identity(3)
    contrast_field = ufl.dot(eps_crystal - identity, incident_field)
    return k0**2 * ufl.inner(contrast_field, test) * dx(crystal_tag)


def second_harmonic_source(test, k0_second: float, d_tensor: np.ndarray, pump_total, dx, crystal_tag: int):
    """RHS k0(2w)^2 d:E(w)E(w), with d in m/V."""

    nonlinear_field = contract_d_ufl(d_tensor, pump_total, pump_total)
    return k0_second**2 * ufl.inner(nonlinear_field, test) * dx(crystal_tag)


def depletion_source(
    test,
    k0_fundamental: float,
    d_tensor: np.ndarray,
    pump_total,
    second_harmonic,
    dx,
    crystal_tag: int,
):
    """RHS 2 k0(w)^2 d:E(w)* E(2w) for Picard iteration."""

    nonlinear_field = 2.0 * contract_d_ufl(d_tensor, ufl.conj(pump_total), second_harmonic)
    return k0_fundamental**2 * ufl.inner(nonlinear_field, test) * dx(crystal_tag)
