# Setting up a case

A case is a directory with `case.json` (the problem) and `numerical.json`
(the method). Every key has a default unless marked required. Unknown keys
are errors, and an error always names the key. Any section may carry a
`"notes"` string for your own comments. The full list of keys is the
[case reference](case_reference.md).

```
my_case/
    case.json
    numerical.json
    rae2822.dat           (the airfoil coordinates, when the grid is generated from a file)
```

## `case.json`

```json
{
    "general":    {"case_name": "rae2822_m073", "description": "RAE 2822, case 6 conditions"},
    "domain":     {"grid": "c_grid", "airfoil": "rae2822.dat",
                   "cells_airfoil": 256, "cells_wake": 64, "cells_normal": 96, "wall_spacing": 5e-6},
    "freestream": {"mach": 0.729, "alpha_deg": 2.31, "reynolds": 6.5e6, "temperature_K": 255.6},
    "turbulence": {"model": "sa_noft2"}
}
```

`airfoil` may also be a NACA 4-digit name, such as `naca0012`, which needs no file.

### `general`

`case_name` (required) names the output folder; `description` is printed in
the log; `save_path` (default `results`) is the output root, relative to the
case directory.

### `domain`: the grid

| `grid` | what | guide |
|---|---|---|
| `c_grid` | generated C-grid round one airfoil (sharp or blunt trailing edge) | [your own airfoil](own-airfoil.md) |
| `o_grid` | generated O-grid round one airfoil | [your own airfoil](own-airfoil.md) |
| `multi_element` | generated grid round a slat, main element and flap | [multi-element airfoil](multi-element.md) |
| `file` | Plot3D or CGNS file, any number of blocks, 2D or 3D | [a 3D wing](wing-3d.md) |

For a generated grid, `wall_spacing` (the first-cell height, in chords) sets
`y+`. `jaxrans mesh` estimates `y+` and suggests a spacing; see
[good practice](good-practice.md).

### `freestream`: the flow

| key | meaning |
|---|---|
| `mach` | freestream Mach number (required; subsonic) |
| `alpha_deg` | angle of attack, degrees |
| `sweep_deg` | sweep of an infinite swept wing on a 2D grid (2.5D); see [swept sections](swept.md) |

A viscous case needs a Reynolds number. Give it **one** of three ways:

| you know | keys | example |
|---|---|---|
| the Reynolds number | `reynolds` (per unit length of the grid: per chord for a grid of unit chord), `temperature_K` (default 288.15) | `"reynolds": 6.5e6, "temperature_K": 255.6` |
| the flight altitude | `altitude_m` (standard atmosphere, 0 to 20 km), `length_unit_m` | `"altitude_m": 11000, "length_unit_m": 3.0` |
| pressure and temperature | `pressure_Pa`, `temperature_K`, `length_unit_m` | `"pressure_Pa": 101325, "temperature_K": 288.15, "length_unit_m": 0.5` |

`length_unit_m` is the length of one grid unit in metres: the chord in
metres, for a grid of unit chord. With none of `reynolds`, `altitude_m` and
`pressure_Pa`, the case is inviscid (Euler).

Two things that silently give wrong results:

- **The Reynolds number is per grid unit.** Generated grids have unit chord.
  A grid read from a file keeps its own units: a grid in millimetres needs
  `"coordinate_scale": 0.001` (or the chord's inverse) in `domain`, or the
  Reynolds number is off by that factor. `jaxrans mesh` prints the body's
  extent: check that the chord is 1.
- **Swept cases (2.5D):** `mach` and `reynolds` are those of the whole
  freestream velocity, not of its part normal to the sweep line.

The temperature matters through the viscosity law (Sutherland's law: the
viscosity changes with the local temperature, which is significant in
transonic flow). All temperatures are in **kelvin**.

At the start of a run the header shows the result in physical units: the
Reynolds number, temperature, speed of sound and velocity, and, with a
length unit, pressure, density and viscosity. It warns about temperatures
outside 150 to 400 K and unusual Reynolds numbers.

### Fixed lift

To run at a lift coefficient instead of an incidence, give
`freestream.target_cl`. `alpha_deg` is then the incidence the run starts
from. Every `update_interval` iterations the incidence moves by the lift
error over `lift_slope`, at most `max_step_deg` at a time (a smooth bound):

```json
"freestream": {"mach": 0.5, "alpha_deg": 0.0, "target_cl": 0.3}
```

with, in `numerical.json` (the defaults shown; `update_interval` 25 is the
implicit solver's, 500 the explicit one's):

```json
"fixed_lift": {"lift_slope": 0.1, "update_interval": 25, "max_step_deg": 0.5}
```

`lift_slope` is dCL/dalpha per degree. It need not be exact: any value of
the right sign above half the true slope converges, only slower.
`update_interval` must give the flow time to follow the new incidence,
which is why its default depends on the solver.

- **Implicit solver** (the default for viscous cases): 25 works. Inviscid
  NACA 0012, 32 x 32 O-grid, Mach 0.5, target 0.3 from 0 deg: the run
  finds 2.20149 deg and converges in 700 iterations, CL within 1e-10 of
  the target. CL stays within 1e-6 from iteration 402. A plain run at
  2.20149 deg gets there at iteration 265, with the same CL and CD to 1e-10.
- **Explicit solver**: the flow responds far more slowly, hence 500. On the
  same case, after 20000 iterations, 25 still cycles between 1 and 4 deg
  (CL 0 to 0.62) and 100 between 2.0 and 2.4 deg (CL 0.24 to 0.37). With
  500, CL is within 1e-6 from iteration 12285, as early as a plain run at
  the final incidence (12331).

The result is at the incidence found, the one its field was last advanced
at, whenever the run stops: `summary.json` has `flow.alpha_deg`
and a `fixed_lift` record (target, incidence found and started from, CL
error left, the settings), and `jaxrans run` prints the incidence after the
forces. With grid sequencing each grid starts from the incidence the
coarser one found. The residual peak includes the jumps after each
correction, so `tol` is relative to a larger peak than in a plain run.
A run stops as `converged` or `settled` only with CL within `forces_tol`
of the target (1e-6 without `forces_tol`): a residual that converges
between two corrections does not end a run still off its target.
A target no incidence gives (CL 5 on an airfoil) stops the run as
`target_not_reached` once the incidence passes 30 deg either way; the
result is written at the last incidence and `jaxrans run` exits 1.
That test runs between blocks, so the case is refused when the incidence
could leave the valid range first: `alpha_deg` beyond 30 deg either way,
`max_step_deg` times the corrections one block holds (`block_iters` over
`update_interval`, rounded up) above 60 deg, or, swept, an in-plane Mach
number of 1 or more at 30 deg plus those corrections (Mach 1.3 at 45 deg
of sweep reaches 1 near 25 deg).
Without `target_cl` the `fixed_lift` section is checked but ignored, so
`--set case.freestream.target_cl=null` runs the same case at `alpha_deg`.
Not implemented: `jaxrans sweep` and `--devices` with more than one
device. A restart (`--restart`) starts again from `alpha_deg`: set it to
the incidence found.

### `material_properties`: the gas

| key | default | meaning |
|---|---|---|
| `specific_heat_ratio` | 1.4 | air |
| `dynamic_viscosity` | `sutherland` | `sutherland` (depends on temperature) or `constant` |
| `sutherland_temperature_K` | 110.4 | Sutherland's constant of air |
| `prandtl_number` | 0.72 | the only one implemented |

### `turbulence`

`model`: `none` (laminar, the default), `sa_noft2` (Spalart-Allmaras without
the trip term, with the SA-neg treatment of negative values: the usual
choice) or `sa_noft2_qcr` (the same with the quadratic constitutive relation,
for corner flows). `freestream_nu_tilde_ratio` (default 3) is the SA variable
in the freestream over the laminar viscosity.

### `boundary_conditions`

Usually not needed: a generated grid's `wall` and `farfield` get the right
conditions by default. See [boundary conditions](boundary-conditions.md).

## `numerical.json`

An empty file `{}` gives the defaults: HLLC flux, second order with the
minmod limiter, the implicit Newton-Krylov solver for a viscous case (the
explicit Runge-Kutta one for an inviscid case). A typical file for transonic
RANS:

```json
{
    "convective_fluxes": {"limiter": "van_albada"},
    "implicit":          {"max_relative_update": 0.2},
    "convergence":       {"max_iters": 6000, "grid_sequencing": 1}
}
```

| section | key | when to change it |
|---|---|---|
| `convective_fluxes` | `limiter` | `none` for subsonic viscous flow, `van_albada` with a shock and a boundary layer, `minmod` for Euler with shocks |
| `time_integration` | `solver` | rarely: `implicit` is the default for viscous cases, `explicit` for inviscid ones |
| `implicit` | `max_relative_update` | 0.2 for RANS at incidence: limits how much a step may change the flow, preventing blow-ups at the start |
| `implicit` | `krylov_subspace`, `krylov_restarts` | 30 and 3 for transonic polars past about 4 degrees, where the default stalls; slower elsewhere |
| `convergence` | `grid_sequencing` | 1: solve first on a grid with half the nodes each way; 1.6 to 2.4 times faster on generated C-grids. If a case does not settle with it, run without. Not for high-lift sections |
| `convergence` | `max_iters`, `tol` | iteration budget; residual drop at which a run is converged |
| `convergence` | `forces_tol`, `settle_orders` | a run stops as settled when CL, CD and CM vary less than `forces_tol` (1e-4) and the residual is `settle_orders` (2) orders down; `null` disables it |

[Good practice](good-practice.md) gives the settings per flow type.

## Checking a case

```bash
jaxrans mesh my_case
```

prints the flow in physical units, the patches with their conditions, the
bodies and their extent, the grid quality, the estimated `y+`, and warnings,
and writes `grid.cgns`. Understand every warning before solving.
