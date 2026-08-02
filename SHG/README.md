# 3D lithium-niobate SHG finite-element 
The goal of this project is to recreate COMSOL performed simulations with Python, working from a 3D model up to a final SPDC model in a WGM. It is a work in progress

This project is a starting implementation of the two-frequency, full-vector
frequency-domain model

$$
\[
\nabla\times\nabla\times\mathbf E_\omega
-k_{0,\omega}^2\boldsymbol\varepsilon_r(\omega)\mathbf E_\omega
=2k_{0,\omega}^2\mathbf d:\mathbf E_\omega^*\mathbf E_{2\omega}
\],
$$

$$
\[
\nabla\times\nabla\times\mathbf E_{2\omega}
-k_{0,2\omega}^2\boldsymbol\varepsilon_r(2\omega)\mathbf E_{2\omega}
=k_{0,2\omega}^2\mathbf d:\mathbf E_\omega\mathbf E_\omega
\].
$$

It uses:

- a Gmsh model of a square-section lithium-niobate prism, an air box and a 3D
  PML shell;
- first-kind Nedelec elements for the electric fields;
- a scattered-field formulation for the incident fundamental plane wave;
- a sequential undepleted-pump solve;
- an optional under-relaxed Picard loop for pump depletion and back-conversion;
- a full rotated anisotropic permittivity tensor and full rotated rank-three
  nonlinear tensor.

The code targets the DOLFINx 0.11 API and requires PETSc complex mode.

## What is implemented

1. The fundamental scattered field is solved from

$$
   \[
   L_\omega\mathbf E_{\omega,s}
   =k_{0,\omega}^2(\boldsymbol\varepsilon_r-\mathbf I)\mathbf E_{\rm inc}
   \]
$$

   in the crystal, with the scattered field absorbed by a PML.

3. The total pump in the physical domains is

$$
   \[
   \mathbf E_\omega=\mathbf E_{\rm inc}+\mathbf E_{\omega,s}
   \].
$$

4. The generated harmonic is solved from

$$
   \[
   L_{2\omega}\mathbf E_{2\omega}
   =k_{0,2\omega}^2\mathbf d:\mathbf E_\omega\mathbf E_\omega
   \].
$$

5. In `picard` mode, the fundamental equation additionally receives

$$
   \[
   2k_{0,\omega}^2\mathbf d:\mathbf E_\omega^*\mathbf E_{2\omega}
   \].
$$

which models pump depletion in conversion from fundamental to 2nd harmonic. 
## Important limitations

This is a work in progress rather than a validated replacement for the COMSOL model.
Before comparing results, you must replace the illustrative refractive indices
and nonlinear coefficients with the exact COMSOL values and conventions.

The current source is a plane wave in air. Gaussian-beam injection, coatings,
periodic poling, temperature coupling, electro-optic effects, surface
nonlinearities, and calibrated power-flux monitors are extension points rather
than completed features.

A full-wave 3D optical FEM model becomes extremely large for a bulk crystal.
Use this carrier-resolved solver only when the modeled crystal dimensions are
computationally resolvable at the second-harmonic in-material wavelength.

## Run with the official DOLFINx Docker image

Build:

```bash
docker build -t shg3d-scaffold .
```

Run the example and mount the result directory:

```bash
docker run --rm \
  -v "$PWD/results:/work/results" \
  shg3d-scaffold
```

For multiple MPI ranks:

```bash
docker run --rm \
  -v "$PWD/results:/work/results" \
  shg3d-scaffold \
  mpirun -n 4 python -m shg3d.cli configs/example.yaml
```

Validate the YAML and tensor rotations without starting DOLFINx:

```bash
python -m shg3d.cli configs/example.yaml --dry-run
```

## First changes to make

Edit `configs/example.yaml` and set:

- the crystal width and length;
- the pump wavelength and electric-field amplitude;
- the ordinary and extraordinary complex indices at both frequencies;
- the crystal-to-laboratory rotation matrix;
- the exact 3x6 contracted `d` matrix used in COMSOL;
- a mesh fine enough for the shortest wavelength at `2 omega`.

Start with `mode: undepleted`. Only enable `mode: picard` after the two sequential
linear solves agree with COMSOL.

## File map

- `geometry.py`: crystal, air and PML mesh and tags;
- `pml.py`: polynomial complex-coordinate stretch;
- `tensors.py`: anisotropic epsilon and rotated nonlinear tensor;
- `forms.py`: Maxwell, contrast and nonlinear UFL forms;
- `solver.py`: undepleted and Picard solution workflows;
- `output.py`: DG interpolation and VTX/ADIOS2 field output.
