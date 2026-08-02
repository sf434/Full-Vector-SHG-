"""Configuration loading and validation.

The material numbers in the example YAML are deliberately illustrative. Replace
all refractive indices and nonlinear coefficients with the values and sign
convention used by the COMSOL model being replicated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class GeometryConfig:
    crystal_width: float
    crystal_length: float
    air_width: float
    air_before: float
    air_after: float
    pml_thickness: float
    mesh_crystal: float
    mesh_air: float
    mesh_pml: float

    @property
    def physical_bounds(self) -> tuple[float, float, float, float, float, float]:
        half = self.air_width / 2.0
        return (-half, half, -half, half, -self.air_before, self.crystal_length + self.air_after)


@dataclass(frozen=True)
class OpticsConfig:
    fundamental_wavelength: float
    incident_amplitude: float
    propagation_direction: np.ndarray
    polarization: np.ndarray
    phase_origin: np.ndarray


@dataclass(frozen=True)
class MaterialConfig:
    n_o_fundamental: complex
    n_e_fundamental: complex
    n_o_second_harmonic: complex
    n_e_second_harmonic: complex
    rotation_crystal_to_lab: np.ndarray
    d_contracted_pm_per_v: np.ndarray


@dataclass(frozen=True)
class SolverConfig:
    element_degree: int
    mode: str
    factor_solver: str
    pml_alpha: float
    pml_order: int
    picard_max_iterations: int
    picard_relative_tolerance: float
    picard_relaxation: float


@dataclass(frozen=True)
class OutputConfig:
    directory: str
    write_fields: bool


@dataclass(frozen=True)
class SimulationConfig:
    geometry: GeometryConfig
    optics: OpticsConfig
    material: MaterialConfig
    solver: SolverConfig
    output: OutputConfig


def _complex_index(real_value: Any, extinction_value: Any) -> complex:
    return complex(float(real_value), float(extinction_value))


def _array3(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,):
        raise ValueError(f"{name} must have exactly three entries; got {array.shape}.")
    return array


def _normalise(vector: np.ndarray, name: str) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        raise ValueError(f"{name} cannot be the zero vector.")
    return vector / norm


def load_config(path: str | Path) -> SimulationConfig:
    """Load and validate a simulation YAML file."""

    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    g = raw["geometry"]
    geometry = GeometryConfig(**g)

    o = raw["optics"]
    direction = _normalise(_array3(o["propagation_direction"], "propagation_direction"), "propagation_direction")
    polarization = _normalise(_array3(o["polarization"], "polarization"), "polarization")
    if abs(float(np.dot(direction, polarization))) > 1.0e-10:
        raise ValueError("The incident plane-wave polarization must be perpendicular to its propagation direction.")
    optics = OpticsConfig(
        fundamental_wavelength=float(o["fundamental_wavelength"]),
        incident_amplitude=float(o["incident_amplitude"]),
        propagation_direction=direction,
        polarization=polarization,
        phase_origin=_array3(o.get("phase_origin", [0.0, 0.0, 0.0]), "phase_origin"),
    )

    m = raw["material"]
    rotation = np.asarray(m["rotation_crystal_to_lab"], dtype=float)
    if rotation.shape != (3, 3):
        raise ValueError("rotation_crystal_to_lab must be a 3x3 matrix.")
    orthogonality_error = np.linalg.norm(rotation.T @ rotation - np.eye(3))
    if orthogonality_error > 1.0e-10 or np.linalg.det(rotation) < 0.0:
        raise ValueError("rotation_crystal_to_lab must be a proper orthogonal rotation matrix.")

    d_matrix = np.asarray(m["d_contracted_pm_per_v"], dtype=float)
    if d_matrix.shape != (3, 6):
        raise ValueError("d_contracted_pm_per_v must be a 3x6 contracted d matrix.")

    material = MaterialConfig(
        n_o_fundamental=_complex_index(m["n_o_fundamental"], m.get("kappa_o_fundamental", 0.0)),
        n_e_fundamental=_complex_index(m["n_e_fundamental"], m.get("kappa_e_fundamental", 0.0)),
        n_o_second_harmonic=_complex_index(
            m["n_o_second_harmonic"], m.get("kappa_o_second_harmonic", 0.0)
        ),
        n_e_second_harmonic=_complex_index(
            m["n_e_second_harmonic"], m.get("kappa_e_second_harmonic", 0.0)
        ),
        rotation_crystal_to_lab=rotation,
        d_contracted_pm_per_v=d_matrix,
    )

    s = raw["solver"]
    solver = SolverConfig(
        element_degree=int(s.get("element_degree", 1)),
        mode=str(s.get("mode", "undepleted")).lower(),
        factor_solver=str(s.get("factor_solver", "auto")).lower(),
        pml_alpha=float(s.get("pml_alpha", 8.0)),
        pml_order=int(s.get("pml_order", 2)),
        picard_max_iterations=int(s.get("picard_max_iterations", 20)),
        picard_relative_tolerance=float(s.get("picard_relative_tolerance", 1.0e-6)),
        picard_relaxation=float(s.get("picard_relaxation", 0.25)),
    )

    out = raw.get("output", {})
    output = OutputConfig(
        directory=str(out.get("directory", "results")),
        write_fields=bool(out.get("write_fields", True)),
    )

    config = SimulationConfig(geometry=geometry, optics=optics, material=material, solver=solver, output=output)
    validate_config(config)
    return config


def validate_config(config: SimulationConfig) -> None:
    """Raise a useful error for physically or numerically invalid input."""

    g = config.geometry
    positive = {
        "crystal_width": g.crystal_width,
        "crystal_length": g.crystal_length,
        "air_width": g.air_width,
        "air_before": g.air_before,
        "air_after": g.air_after,
        "pml_thickness": g.pml_thickness,
        "mesh_crystal": g.mesh_crystal,
        "mesh_air": g.mesh_air,
        "mesh_pml": g.mesh_pml,
        "fundamental_wavelength": config.optics.fundamental_wavelength,
    }
    for name, value in positive.items():
        if value <= 0.0:
            raise ValueError(f"{name} must be positive.")
    if g.air_width <= g.crystal_width:
        raise ValueError("air_width must exceed crystal_width.")
    if config.solver.element_degree < 1:
        raise ValueError("Nedelec element_degree must be at least one.")
    if config.solver.mode not in {"undepleted", "picard"}:
        raise ValueError("solver.mode must be either 'undepleted' or 'picard'.")
    if config.solver.pml_order < 2:
        raise ValueError("pml_order should be at least 2 so that the stretch turns on smoothly.")
    if not 0.0 < config.solver.picard_relaxation <= 1.0:
        raise ValueError("picard_relaxation must lie in (0, 1].")
