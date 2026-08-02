"""Gmsh geometry and physical-domain tags for the crystal, air and PML."""

from __future__ import annotations

from dataclasses import dataclass

from mpi4py import MPI

from .config import GeometryConfig


@dataclass(frozen=True)
class DomainTags:
    crystal: int = 1
    air: int = 2
    pml: int = 3
    outer_boundary: int = 10
    crystal_input: int = 11
    crystal_output: int = 12
    crystal_sides: int = 13


@dataclass(frozen=True)
class GeometryData:
    mesh_data: object
    tags: DomainTags


def build_mesh(config: GeometryConfig, comm: MPI.Comm = MPI.COMM_WORLD) -> GeometryData:
    """Build a conforming tetrahedral mesh and distribute it with DOLFINx.

    The outer box is a PML shell. The centered inner box is ordinary air, and
    the lithium-niobate prism occupies ``[-W/2,W/2]^2 x [0,L]``.
    """

    try:
        import gmsh
    except ModuleNotFoundError as exc:  # pragma: no cover - requires solver environment
        raise RuntimeError("The Gmsh Python module is required to generate the mesh.") from exc

    from dolfinx.io import gmsh as gmshio

    tags = DomainTags()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if comm.rank == 0 else 0)

    if comm.rank == 0:
        gmsh.model.add("ln_shg_3d")
        occ = gmsh.model.occ

        width = config.crystal_width
        length = config.crystal_length
        air_half = config.air_width / 2.0
        z_phys_min = -config.air_before
        z_phys_max = length + config.air_after
        physical_height = z_phys_max - z_phys_min
        pml = config.pml_thickness

        crystal = occ.addBox(-width / 2.0, -width / 2.0, 0.0, width, width, length)
        physical_box = occ.addBox(-air_half, -air_half, z_phys_min, config.air_width, config.air_width, physical_height)
        outer_box = occ.addBox(
            -air_half - pml,
            -air_half - pml,
            z_phys_min - pml,
            config.air_width + 2.0 * pml,
            config.air_width + 2.0 * pml,
            physical_height + 2.0 * pml,
        )

        # A single Boolean fragment operation is used so that the PML-air and
        # air-crystal interfaces share the same OCC entities and therefore mesh
        # conformingly. The map is ordered as: outer box, physical box, crystal.
        _, fragment_map = occ.fragment(
            [(3, outer_box)],
            [(3, physical_box), (3, crystal)],
            removeObject=True,
            removeTool=True,
        )
        occ.synchronize()

        def mapped_volumes(index: int) -> set[int]:
            return {tag for dim, tag in fragment_map[index] if dim == 3}

        outer_outputs = mapped_volumes(0)
        physical_outputs = mapped_volumes(1)
        crystal_outputs = mapped_volumes(2)
        pml_volumes = sorted(outer_outputs - physical_outputs)
        air_volumes = sorted(physical_outputs - crystal_outputs)
        crystal_volumes = sorted(crystal_outputs)
        if not pml_volumes or not air_volumes or not crystal_volumes:
            raise RuntimeError("The nested-box fragment did not produce crystal, air and PML volumes.")

        gmsh.model.addPhysicalGroup(3, crystal_volumes, tag=tags.crystal)
        gmsh.model.setPhysicalName(3, tags.crystal, "lithium_niobate")
        gmsh.model.addPhysicalGroup(3, air_volumes, tag=tags.air)
        gmsh.model.setPhysicalName(3, tags.air, "air")
        gmsh.model.addPhysicalGroup(3, pml_volumes, tag=tags.pml)
        gmsh.model.setPhysicalName(3, tags.pml, "pml")

        # Exterior PML surfaces have exactly one adjacent volume, and that
        # volume belongs to the PML shell.
        pml_set = set(pml_volumes)
        outer_surfaces: list[int] = []
        for _, surface in gmsh.model.getEntities(2):
            upward, _ = gmsh.model.getAdjacencies(2, surface)
            if len(upward) == 1 and int(upward[0]) in pml_set:
                outer_surfaces.append(surface)
        gmsh.model.addPhysicalGroup(2, outer_surfaces, tag=tags.outer_boundary)
        gmsh.model.setPhysicalName(2, tags.outer_boundary, "outer_pml_boundary")

        crystal_input: list[int] = []
        crystal_output: list[int] = []
        crystal_sides: list[int] = []
        crystal_boundary = gmsh.model.getBoundary(
            [(3, tag) for tag in crystal_volumes], oriented=False, recursive=False
        )
        tolerance = max(width, length) * 1.0e-8
        for dim, surface in crystal_boundary:
            if dim != 2:
                continue
            _, _, z_center = occ.getCenterOfMass(2, surface)
            if abs(z_center) <= tolerance:
                crystal_input.append(surface)
            elif abs(z_center - length) <= tolerance:
                crystal_output.append(surface)
            else:
                crystal_sides.append(surface)

        if crystal_input:
            gmsh.model.addPhysicalGroup(2, crystal_input, tag=tags.crystal_input)
            gmsh.model.setPhysicalName(2, tags.crystal_input, "crystal_input")
        if crystal_output:
            gmsh.model.addPhysicalGroup(2, crystal_output, tag=tags.crystal_output)
            gmsh.model.setPhysicalName(2, tags.crystal_output, "crystal_output")
        if crystal_sides:
            gmsh.model.addPhysicalGroup(2, crystal_sides, tag=tags.crystal_sides)
            gmsh.model.setPhysicalName(2, tags.crystal_sides, "crystal_sides")

        # Set a coarse global size, then refine the crystal boundary. Mesh size
        # convergence is still mandatory for production calculations.
        all_points = gmsh.model.getEntities(0)
        gmsh.model.mesh.setSize(all_points, config.mesh_air)

        pml_boundary_points = gmsh.model.getBoundary(
            [(2, s) for s in outer_surfaces], oriented=False, recursive=True
        )
        gmsh.model.mesh.setSize(
            [(dim, tag) for dim, tag in pml_boundary_points if dim == 0], config.mesh_pml
        )

        crystal_points = gmsh.model.getBoundary(
            [(3, tag) for tag in crystal_volumes], oriented=False, recursive=True
        )
        gmsh.model.mesh.setSize(
            [(dim, tag) for dim, tag in crystal_points if dim == 0], config.mesh_crystal
        )

        gmsh.model.mesh.generate(3)

    mesh_data = gmshio.model_to_mesh(gmsh.model, comm, rank=0, gdim=3)
    gmsh.finalize()

    if mesh_data.cell_tags is None or mesh_data.facet_tags is None:
        raise RuntimeError("Gmsh did not produce the required cell and facet tags.")

    mesh_data.mesh.name = "ln_shg_mesh"
    mesh_data.cell_tags.name = "domains"
    mesh_data.facet_tags.name = "boundaries"
    return GeometryData(mesh_data=mesh_data, tags=tags)
