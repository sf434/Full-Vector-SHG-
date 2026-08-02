"""Field output and lightweight run metadata."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from mpi4py import MPI


def _formal_total_field(solution):
    """Return E_inc + E_scattered.

    This sum is physically meaningful in the ordinary air and crystal domains.
    The pump unknown in the PML is the scattered field only, so values of this
    formal sum inside the PML should not be interpreted physically.
    """

    from dolfinx import fem

    total = fem.Function(solution.function_space, name="E1_total_formal")
    total.x.array[:] = (
        solution.incident_fundamental.x.array + solution.scattered_fundamental.x.array
    )
    total.x.scatter_forward()
    return total


def write_solution(solution, directory: str | Path, element_degree: int) -> None:
    """Write DG-interpolated vector fields using ADIOS2/VTX when available."""

    from dolfinx import fem

    output = Path(directory)
    if solution.function_space.mesh.comm.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    solution.function_space.mesh.comm.barrier()

    mesh = solution.function_space.mesh
    gdim = mesh.geometry.dim
    Vdg = fem.functionspace(mesh, ("DG", element_degree, (gdim,)))

    fields = [
        solution.incident_fundamental,
        solution.scattered_fundamental,
        _formal_total_field(solution),
        solution.second_harmonic,
    ]

    try:
        from dolfinx.io import VTXWriter
    except ImportError:
        if mesh.comm.rank == 0:
            print("VTXWriter is unavailable; fields were not written. Install DOLFINx with ADIOS2 support.")
        return

    for field in fields:
        dg_field = fem.Function(Vdg, name=field.name)
        dg_field.interpolate(field)
        with VTXWriter(mesh.comm, output / f"{field.name}.bp", dg_field) as writer:
            writer.write(0.0)

    if mesh.comm.rank == 0:
        metadata = {
            "picard_iterations": solution.picard_iterations,
            "picard_relative_update": solution.picard_relative_update,
            "note": "E1_total_formal is not physically meaningful inside the PML.",
        }
        (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
