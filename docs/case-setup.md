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
    my_airfoil.dat        (if the grid is generated from coordinates)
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

The temperature matters through the viscosity law (Sutherland's law: the
viscosity changes with the local temperature, which is significant in
transonic flow). All temperatures are in **kelvin**.

At the start of a run the header shows the result in physical units: the
Reynolds number, temperature, speed of sound and velocity, and, with a
length unit, pressure, density and viscosity. It warns about temperatures
outside 150 to 400 K and unusual Reynolds numbers.

### `material_properties`: the gas

| key | default | meaning |
|---|---|---|
| `specific_heat_ratio` | 1.4 | air |
| `dynamic_viscosity` | `sutherland` | `sutherland` (depends on temperature) or `constant` |
| `sutherland_temperature_K` | 110.4 | Sutherland's constant of air |
| `prandtl_number` | 0.72 | the only one implemented |

### `turbulence`

`model`: `none` (laminar, the default), `sa_noft2` (Spalart-Allmaras, the
usual choice) or `sa_noft2_qcr` (SA with the quadratic constitutive relation,
for corner flows). `freestream_nu_tilde_ratio` (default 3) is the SA variable
in the freestream over the laminar viscosity.

### `boundary_conditions`

Usually not needed: a generated grid's `wall` and `farfield` get the right
conditions by default. See [boundary conditions](boundary-conditions.md).

## `numerical.json`

An empty file `{}` gives the defaults: HLLC flux, second order with the
minmod limiter, explicit Runge-Kutta stepping. For any viscous case set the
implicit solver, which is far faster. A typical file:

```json
{
    "convective_fluxes": {"limiter": "van_albada"},
    "time_integration":  {"solver": "implicit"},
    "implicit":          {"max_relative_update": 0.2},
    "convergence":       {"max_iters": 6000}
}
```

| section | key | when to change it |
|---|---|---|
| `convective_fluxes` | `limiter` | `none` for subsonic viscous flow, `van_albada` with a shock and a boundary layer, `minmod` for Euler with shocks |
| `time_integration` | `solver` | `implicit` (Newton-Krylov) for viscous cases; `explicit` (Runge-Kutta, the default) for Euler or testing |
| `implicit` | `max_relative_update` | 0.2 for RANS at incidence: limits how much a step may change the flow, preventing blow-ups at the start |
| `implicit` | `krylov_subspace`, `krylov_restarts` | 30 and 3 for transonic flow at high incidence |
| `convergence` | `max_iters`, `tol`, `forces_tol` | iteration budget; residual drop; force settling (null to disable) |
| `convergence` | `grid_sequencing` | 1 or 2: start on coarser grids, for large cases |

[Good practice](good-practice.md) gives the settings per flow type.

## Checking a case

```bash
jaxrans mesh my_case
```

prints the flow in physical units, the patches with their conditions, the
grid quality, the estimated `y+`, and warnings, and writes `grid.cgns`.
Fix every warning you do not understand before solving.
