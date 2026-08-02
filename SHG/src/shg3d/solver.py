"""Sequential undepleted and fixed-point depleted SHG solvers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mpi4py import MPI
import numpy as np
from petsc4py import PETSc
import ufl

from .config import SimulationConfig
from .constants import C0
from .forms import (
    depletion_source,
    maxwell_bilinear,
    pump_contrast_source,
    second_harmonic_source,
)
from .geometry import GeometryData, build_mesh
from .pml import pml_tensors
from .sources import interpolate_plane_wave
from .tensors import nonlinear_tensor_lab, relative_permittivity_uniaxial


@dataclass
class SHGSolution:
    mesh_data: object
    geometry_tags: object
    function_space: object
    incident_fundamental: object
    scattered_fundamental: object
    second_harmonic: object
    picard_iterations: int = 0
    picard_relative_update: float = 0.0


def _factor_backend(requested: str, comm: MPI.Comm) -> str | None:
    if requested not in {"auto", "mumps", "superlu_dist", "petsc"}:
        raise ValueError("factor_solver must be auto, mumps, superlu_dist or petsc.")
    if requested != "auto":
        return None if requested == "petsc" else requested

    system = PETSc.Sys()
    # MUMPS can be problematic in some 64-bit-index builds; prefer
    # SuperLU_DIST in that case, following the official DOLFINx demos.
    if system.hasExternalPackage("mumps") and PETSc.IntType != np.int64:  # type: ignore[attr-defined]
        return "mumps"
    if system.hasExternalPackage("superlu_dist"):  # type: ignore[attr-defined]
        return "superlu_dist"
    if comm.size > 1:
        raise RuntimeError("No parallel sparse direct factorisation package was found.")
    return None


def _linear_options(config: SimulationConfig, comm: MPI.Comm) -> dict[str, object]:
    backend = _factor_backend(config.solver.factor_solver, comm)
    options: dict[str, object] = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "ksp_error_if_not_converged": True,
    }
    if backend is not None:
        options["pc_factor_mat_solver_type"] = backend
    return options


def _zero_tangential_bc(function_space, facet_tags, boundary_tag: int):
    from dolfinx import fem

    mesh = function_space.mesh
    facets = facet_tags.find(boundary_tag)
    dofs = fem.locate_dofs_topological(function_space, mesh.topology.dim - 1, facets)
    zero = fem.Function(function_space)
    zero.x.array[:] = 0.0
    return fem.dirichletbc(zero, dofs)


def _owned_l2(function, values: np.ndarray | None = None) -> float:
    space = function.function_space
    count = space.dofmap.index_map.size_local * space.dofmap.index_map_bs
    array = function.x.array[:count] if values is None else values[:count]
    local = float(np.vdot(array, array).real)
    return float(np.sqrt(space.mesh.comm.allreduce(local, op=MPI.SUM)))


def _copy_function(source, name: str):
    from dolfinx import fem

    target = fem.Function(source.function_space, name=name)
    target.x.array[:] = source.x.array
    target.x.scatter_forward()
    return target


class SHGSolver:
    """Construct and solve the two-frequency finite-element model."""

    def __init__(self, config: SimulationConfig, comm: MPI.Comm = MPI.COMM_WORLD):
        from basix.ufl import element
        from dolfinx import default_real_type, default_scalar_type, fem

        if not np.issubdtype(default_scalar_type, np.complexfloating):
            raise RuntimeError(
                "This solver requires DOLFINx/PETSc complex mode. In the official Docker image, "
                "source /usr/local/bin/dolfinx-complex-mode before running it."
            )

        self.config = config
        self.comm = comm
        self.geometry: GeometryData = build_mesh(config.geometry, comm)
        self.mesh_data = self.geometry.mesh_data
        self.mesh = self.mesh_data.mesh
        self.tags = self.geometry.tags

        curl_element = element(
            "N1curl",
            self.mesh.basix_cell(),
            config.solver.element_degree,
            dtype=default_real_type,
        )
        self.V = fem.functionspace(self.mesh, curl_element)
        self.dx = ufl.Measure("dx", domain=self.mesh, subdomain_data=self.mesh_data.cell_tags)

        wavelength = config.optics.fundamental_wavelength
        self.k01 = 2.0 * np.pi / wavelength
        self.k02 = 2.0 * self.k01
        self.omega1 = C0 * self.k01
        self.omega2 = 2.0 * self.omega1

        rotation = config.material.rotation_crystal_to_lab
        eps1_np = relative_permittivity_uniaxial(
            config.material.n_o_fundamental,
            config.material.n_e_fundamental,
            rotation,
        )
        eps2_np = relative_permittivity_uniaxial(
            config.material.n_o_second_harmonic,
            config.material.n_e_second_harmonic,
            rotation,
        )
        self.eps1 = fem.Constant(self.mesh, np.asarray(eps1_np, dtype=default_scalar_type))
        self.eps2 = fem.Constant(self.mesh, np.asarray(eps2_np, dtype=default_scalar_type))
        self.d_lab = nonlinear_tensor_lab(config.material.d_contracted_pm_per_v, rotation)

        pml_args = (
            config.geometry.physical_bounds,
            config.geometry.pml_thickness,
            config.solver.pml_alpha,
            config.solver.pml_order,
        )
        self.eps_pml1, self.mu_pml1 = pml_tensors(self.mesh, self.k01, *pml_args)
        self.eps_pml2, self.mu_pml2 = pml_tensors(self.mesh, self.k02, *pml_args)

        self.E_inc = interpolate_plane_wave(
            self.V,
            self.k01,
            config.optics.incident_amplitude,
            config.optics.propagation_direction,
            config.optics.polarization,
            config.optics.phase_origin,
        )
        self.bc_outer = _zero_tangential_bc(
            self.V, self.mesh_data.facet_tags, self.tags.outer_boundary
        )
        self.linear_options = _linear_options(config, comm)

        global_dofs = self.V.dofmap.index_map.size_global * self.V.dofmap.index_map_bs
        PETSc.Sys.Print(f"Global H(curl) degrees of freedom per frequency: {global_dofs}")

    def _bilinear_forms(self):
        E1 = ufl.TrialFunction(self.V)
        v1 = ufl.TestFunction(self.V)
        E2 = ufl.TrialFunction(self.V)
        v2 = ufl.TestFunction(self.V)

        a1 = maxwell_bilinear(
            E1,
            v1,
            self.k01,
            self.eps1,
            self.eps_pml1,
            self.mu_pml1,
            self.dx,
            self.tags.crystal,
            self.tags.air,
            self.tags.pml,
        )
        a2 = maxwell_bilinear(
            E2,
            v2,
            self.k02,
            self.eps2,
            self.eps_pml2,
            self.mu_pml2,
            self.dx,
            self.tags.crystal,
            self.tags.air,
            self.tags.pml,
        )
        return a1, v1, a2, v2

    def run_undepleted(self) -> SHGSolution:
        """Solve the linear pump, then the driven second-harmonic field."""

        from dolfinx import fem
        from dolfinx.fem.petsc import LinearProblem

        a1, v1, a2, v2 = self._bilinear_forms()

        E1_scattered = fem.Function(self.V, name="E1_scattered")
        L1 = pump_contrast_source(
            v1, self.k01, self.eps1, self.E_inc, self.dx, self.tags.crystal
        )
        pump_problem = LinearProblem(
            a1,
            L1,
            u=E1_scattered,
            bcs=[self.bc_outer],
            petsc_options_prefix="shg3d_pump_",
            petsc_options=self.linear_options,
        )
        pump_problem.solve()
        if pump_problem.solver.getConvergedReason() <= 0:
            raise RuntimeError("The fundamental-frequency linear solve did not converge.")

        E2 = fem.Function(self.V, name="E2_generated")
        pump_total = self.E_inc + E1_scattered
        L2 = second_harmonic_source(
            v2, self.k02, self.d_lab, pump_total, self.dx, self.tags.crystal
        )
        harmonic_problem = LinearProblem(
            a2,
            L2,
            u=E2,
            bcs=[self.bc_outer],
            petsc_options_prefix="shg3d_harmonic_",
            petsc_options=self.linear_options,
        )
        harmonic_problem.solve()
        if harmonic_problem.solver.getConvergedReason() <= 0:
            raise RuntimeError("The second-harmonic linear solve did not converge.")

        PETSc.Sys.Print(f"||E1_scattered||_dof = {_owned_l2(E1_scattered):.6e}")
        PETSc.Sys.Print(f"||E2||_dof = {_owned_l2(E2):.6e}")
        return SHGSolution(
            mesh_data=self.mesh_data,
            geometry_tags=self.tags,
            function_space=self.V,
            incident_fundamental=self.E_inc,
            scattered_fundamental=E1_scattered,
            second_harmonic=E2,
        )

    def run_picard(self) -> SHGSolution:
        """Add pump depletion and back-conversion by under-relaxed Picard iteration."""

        from dolfinx import fem
        from dolfinx.fem.petsc import LinearProblem

        initial = self.run_undepleted()
        E1_state = _copy_function(initial.scattered_fundamental, "E1_scattered_state")
        E2_state = _copy_function(initial.second_harmonic, "E2_state")

        a1, v1, a2, v2 = self._bilinear_forms()
        pump_total_state = self.E_inc + E1_state

        L1 = pump_contrast_source(
            v1, self.k01, self.eps1, self.E_inc, self.dx, self.tags.crystal
        ) + depletion_source(
            v1,
            self.k01,
            self.d_lab,
            pump_total_state,
            E2_state,
            self.dx,
            self.tags.crystal,
        )
        L2 = second_harmonic_source(
            v2,
            self.k02,
            self.d_lab,
            pump_total_state,
            self.dx,
            self.tags.crystal,
        )

        E1_candidate = fem.Function(self.V, name="E1_candidate")
        E2_candidate = fem.Function(self.V, name="E2_candidate")
        problem1 = LinearProblem(
            a1,
            L1,
            u=E1_candidate,
            bcs=[self.bc_outer],
            petsc_options_prefix="shg3d_picard_pump_",
            petsc_options=self.linear_options,
        )
        problem2 = LinearProblem(
            a2,
            L2,
            u=E2_candidate,
            bcs=[self.bc_outer],
            petsc_options_prefix="shg3d_picard_harmonic_",
            petsc_options=self.linear_options,
        )

        relaxation = self.config.solver.picard_relaxation
        tolerance = self.config.solver.picard_relative_tolerance
        relative_update = np.inf
        iteration = 0

        for iteration in range(1, self.config.solver.picard_max_iterations + 1):
            old1 = E1_state.x.array.copy()
            old2 = E2_state.x.array.copy()

            problem1.solve()
            problem2.solve()
            if problem1.solver.getConvergedReason() <= 0 or problem2.solver.getConvergedReason() <= 0:
                raise RuntimeError(f"A linear solve failed during Picard iteration {iteration}.")

            E1_state.x.array[:] = (1.0 - relaxation) * old1 + relaxation * E1_candidate.x.array
            E2_state.x.array[:] = (1.0 - relaxation) * old2 + relaxation * E2_candidate.x.array
            E1_state.x.scatter_forward()
            E2_state.x.scatter_forward()

            delta1 = E1_state.x.array - old1
            delta2 = E2_state.x.array - old2
            update_norm = np.hypot(_owned_l2(E1_state, delta1), _owned_l2(E2_state, delta2))
            state_norm = max(np.hypot(_owned_l2(E1_state), _owned_l2(E2_state)), 1.0e-30)
            relative_update = update_norm / state_norm
            PETSc.Sys.Print(f"Picard {iteration:03d}: relative field update = {relative_update:.6e}")
            if relative_update < tolerance:
                break
        else:
            PETSc.Sys.Print(
                "WARNING: Picard iteration reached the maximum iteration count without convergence."
            )

        return SHGSolution(
            mesh_data=self.mesh_data,
            geometry_tags=self.tags,
            function_space=self.V,
            incident_fundamental=self.E_inc,
            scattered_fundamental=E1_state,
            second_harmonic=E2_state,
            picard_iterations=iteration,
            picard_relative_update=float(relative_update),
        )

    def run(self) -> SHGSolution:
        if self.config.solver.mode == "undepleted":
            return self.run_undepleted()
        return self.run_picard()
