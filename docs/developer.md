# Developer guide

## Layout

Each layer only imports from the layers below it.

```
cli.py        the jaxrans command: mesh, run, sweep
simulation.py load a case, build the operator, iterate, write the result
sweep.py      chains of angles and Mach numbers, each point continued from the last, in one batch
derivatives.py  sensitivity: derivatives of the forces in the angle of attack and Mach number
case/         schema (every key, declared once), loader, domain (where the grid comes from),
              freestream (physical units: Reynolds number, temperature, standard atmosphere)
io/           CGNS and Tecplot writers, the result directory (write and read), the run
              monitor (console lines, history.csv), provenance
post/         forces: Cp, Cf, CL, CD, CM, per body (2D and 3D); fields written with a result
solvers/      explicit (Runge-Kutta), implicit (Newton-Krylov), krylov (GMRES),
              preconditioners (line-implicit), driver (the iteration loop, batches, GPUs),
              sensitivity (tangent derivatives of a converged solution)
numerics/     residual, reconstruction, limiters, Riemann solvers, gradients,
              boundary conditions, the turbulence rows (convection, diffusion, sources)
physics/      Euler, Navier-Stokes and turbulence-model pointwise functions
              (turbulence_model: the interface; turbulence_registry: the models)
mesh/         blocks and metrics (2D and 3D), meshes (patches, bodies, wall distance),
              the atlas (all blocks packed into one array; atlas3d in 3D),
              Plot3D and CGNS readers, assembly (interfaces and patch names; assemble3d),
              3D sides (block3d: rectangles, O seams, poles), grid generation, quality,
              coarsening (grid sequencing: every other node, the solution carried back)
geometry/     airfoil coordinates: file readers, NACA 4-digit, splines
core/         state, configuration, constants, linear algebra (block-tridiagonal:
              cyclic reduction, Thomas as its reference)
```

## Dimensions

One code for 2D and 3D: the dimension `d` is the grid's (`Grid.dim`). State
rows come from `core.state.Rows(d)`; physics takes a velocity vector and a
normal `(d, ...)`; the residual loops over the `d` face families
(`Grid.faces`). Write new numerics that way: never `u, v` or `sx, sy` outside
2D-only code (generators, plots). The 2D named views of a `Grid`
(`x_node`, `area`, `sx_i`, ...) exist for that 2D-only code.
`tests/verification/test_extruded.py` checks that the 3D operator contains
the 2D one.

## Adding a scheme, a boundary condition or a key

Interchangeable pieces live in registries: dictionaries from the name used in
the case files to a function. They are looked up before tracing, so jitted
code never branches on a string. To add one, write the function, add it to
the registry, and if it needs a new case key, add one line to
`case/schema.py`. Then regenerate the case reference with
`python -m jaxrans.case --write` (a test fails if you forget).

| registry | entries |
|---|---|
| fluxes, `numerics/riemann.py` | `hllc` (default), `roe` |
| limiters, `numerics/limiters.py` | `minmod` (default), `van_albada`, `none` |
| Runge-Kutta schemes, `solvers/explicit.py` | `euler`, `rk4_jameson`, `rk5_jameson` (default) |
| preconditioners, `solvers/preconditioners.py` | `line_j` (default), `none` |
| grid sources, `case/domain.py` | `o_grid`, `c_grid`, `file` |
| boundary conditions, `numerics/boundary.py` | `slip_wall`, `no_slip_wall`, `symmetry`, `far_field`, `inflow_total`, `outflow_static` |
| far-field models, `numerics/boundary.py` | `freestream` (default), `point_vortex` |
| turbulence models, `physics/turbulence_registry.py` | `sa_noft2`, `sa_noft2_qcr`, `sst`, `sst_1994`, `sst_1994_v` |

A turbulence model is a subclass of `physics.turbulence_model.TurbulenceModel`:
its rows after the mean flow (`core.state.Rows.turbulence`), their far-field
values and wall ghosts, the eddy viscosity, and per row a diffusion
coefficient, a source and the source's diagonal derivative for the line
preconditioner, and the names its rows and equations take in result files and
the history. Each method is pointwise, of a `Local` state, so the numerics
evaluate it at cells and at faces, in 2D and 3D; nothing outside `physics/`
names a model.

The reasons behind the defaults, and the alternatives that were tried and
dropped, are in the [design notes](dev/notes.md). Read them before changing
a default.

## Tests

```bash
JAX_PLATFORMS=cpu python -m pytest tests -q -m "not slow"   # about 400 tests, 5 minutes
JAX_PLATFORMS=cpu python -m pytest tests -q -m slow         # manufactured solutions, batched sweeps, 17 minutes
```

- `tests/unit/`: each piece on its own (fluxes, limiters, boundary
  conditions, grid generation and readers, viscous terms, SA and SST terms, the turbulence-model interface, GMRES,
  preconditioners, the driver, the schema).
- `tests/verification/`: metric identities, freestream preservation, the
  implicit path, the Navier-Stokes manufactured solution, batched sweeps
  against single runs.
- `tests/validation/`: the validation scripts.

Tests that need downloaded grids skip when `data/grids` is missing.

Comparisons with published data are in `validation/`
(`python validation/validate.py --suite rans`).
