"""Command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import load_config
from .tensors import nonlinear_tensor_lab, relative_permittivity_uniaxial


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Full-vector 3D lithium-niobate SHG scaffold")
    parser.add_argument("config", type=Path, help="YAML configuration file")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print derived tensors without importing DOLFINx.",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = load_config(args.config)

    if args.dry_run:
        rotation = config.material.rotation_crystal_to_lab
        eps1 = relative_permittivity_uniaxial(
            config.material.n_o_fundamental, config.material.n_e_fundamental, rotation
        )
        eps2 = relative_permittivity_uniaxial(
            config.material.n_o_second_harmonic,
            config.material.n_e_second_harmonic,
            rotation,
        )
        d_lab = nonlinear_tensor_lab(config.material.d_contracted_pm_per_v, rotation)
        np.set_printoptions(precision=6, suppress=False)
        print("Configuration is valid.")
        print("epsilon_r(omega) =\n", eps1)
        print("epsilon_r(2omega) =\n", eps2)
        print("max |d_lab| [m/V] =", np.max(np.abs(d_lab)))
        return

    from mpi4py import MPI

    from .output import write_solution
    from .solver import SHGSolver

    solver = SHGSolver(config, MPI.COMM_WORLD)
    solution = solver.run()
    if config.output.write_fields:
        write_solution(solution, config.output.directory, config.solver.element_degree)


if __name__ == "__main__":
    main()
