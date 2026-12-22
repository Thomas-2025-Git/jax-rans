# Your own airfoil

This page takes a coordinate file you downloaded or exported and runs it.
The worked example is `examples/clarky_sa`: the Clark Y file from the
[UIUC database](https://m-selig.ae.illinois.edu/ads/coord_database.html),
used exactly as downloaded.

## 1. The coordinate file

Put the file in a new directory, next to where `case.json` will go:

```
my_airfoil/
    clarky.dat
    case.json
    numerical.json
```

The reader accepts the usual formats:

- **Selig**: a name line, then x y pairs going around the airfoil.
- **Lednicer**: a name line, a line with the point counts of the two
  surfaces, then the upper and the lower surface, each from the leading edge.
- **Plain**: two columns, no header.

Either direction around the contour is fine, and commas are read as spaces.
The airfoil is scaled to unit chord, with its leading edge at the origin.
Nothing is rotated: set the incidence with `alpha_deg`.

**Points.** The contour is a spline through the given points. A file with
few points (some have 40 a side) or noisy ones gives a wavy surface, which
shows as wiggles in the wall Cp: use a file with 100 or more points a side
when you can. A point repeated twice in a row is refused with a message
saying so: delete the duplicate. (The leading-edge point that a Lednicer
file lists with both surfaces is handled.)

**An open trailing edge.** Many downloaded files have a slightly open
trailing edge (0.1 to 0.3 % of the chord). Two choices:

| `domain.trailing_edge` | grid | when |
|---|---|---|
| `as_given` (default) | the base is kept: a C-grid adds a block off the base and one in the wake (an O-grid meshes it) | the real geometry; drag; a thick base |
| `close` | one-block C-grid; each surface moves by up to half the gap, linearly from the leading edge | a fast answer for lift with a thin gap |

**Measured:** both settle at Re 6.5 to 30 million; closed grids in 1400 to
2000 iterations, kept bases in 1500 to 8000 (faster with
`"grid_sequencing": 1`). The Clark Y example closes its 0.12 % gap. With a
kept base, `cells_airfoil` and `cells_wake` are not the final counts: the
base and wake blocks add cells, and `jaxrans mesh` prints the total.

A `.hug` file gives the two corners explicitly: `1` (the element count), the
point count, then `x y` rows from the lower to the upper trailing-edge corner,
with no points on the base.

## 2. case.json

```json
{
    "general": {"case_name": "clarky_sa"},
    "domain": {
        "grid": "c_grid",
        "airfoil": "clarky.dat",
        "trailing_edge": "close",
        "cells_airfoil": 256,
        "cells_wake": 64,
        "cells_normal": 96,
        "wall_spacing": 5e-6
    },
    "freestream": {"mach": 0.2, "alpha_deg": 4.0, "reynolds": 3e6, "temperature_K": 288.15},
    "turbulence": {"model": "sa_noft2"}
}
```

The generated grid has two patches, `wall` and `farfield`. With a Reynolds
number set, the wall defaults to no-slip and the far field to the
characteristic condition, so `boundary_conditions` can be left out.

**Grid type.** A C-grid for viscous flow, sharp or blunt trailing edge; an
O-grid for inviscid flow.

**Cell counts.** For RANS, 256 around the airfoil, 64 along the wake and
96 to 128 outward is a reasonable first grid (40 to 50 thousand cells).
[Good practice](good-practice.md#1-the-grid) shows a three-grid study.

**Wall spacing.** For RANS the first cell should sit at y+ of about 1.
`jaxrans mesh` estimates the y+ of your spacing from a turbulent flat-plate
correlation and, above 1.5, suggests a spacing. Typical values: 5e-6 chords
at Re 3 to 6 million, 1e-6 at Re 30 million. After a run, `surface.dat`
holds the actual `YPlus` on every wall face.

For laminar flow it is the boundary layer you need to resolve: aim for about
30 cells across it (the laminar example uses 1e-4 at Re 5000).

**Far field.** The default of 100 chords is safe. To bring it closer, add
the point-vortex correction, which accounts for the lift's far-field
signature:
`"boundary_conditions": {"farfield": {"type": "far_field", "model": "point_vortex"}}`.
The RAE 2822 validation grid uses it with its boundary 20 to 38 chords away.

## 3. numerical.json

```json
{
    "convective_fluxes": {"limiter": "none"},
    "implicit": {"max_relative_update": 0.2},
    "convergence": {"max_iters": 3000}
}
```

The limiter: `none` for subsonic flow without shocks, `van_albada` for
transonic RANS or high lift, `minmod` for inviscid shocks.
`max_relative_update` keeps the first few hundred SA steps from
overshooting. The solver is the implicit one, the default for viscous cases.

## 4. Check the grid, then run

```bash
jaxrans mesh my_airfoil
```

This builds the grid, prints the flow in physical units, the quality report
and the patches, and writes `results/clarky_sa/grid.cgns`. Open it in
ParaView and colour by `AspectRatio`, `Growth` or `MinAngle` to see where
the grid is poor. It does not solve anything.

A grid with folded cells (negative area) is refused. Warnings follow the
report when cells are skewed below 20 degrees, grow by more than 1.5
between neighbours, or the first cell is too thick for the Reynolds number.
These are worth fixing, usually with more cells or a smaller
`wall_spacing`, `leading_edge_spacing` or `trailing_edge_spacing`, but the
case still runs.

Then run it:

```bash
jaxrans run my_airfoil
python scripts/plotting.py my_airfoil/results/clarky_sa      # quick-look PNGs, optional
```

The Clark Y on one V100 (excerpt):

```
case     clarky_sa: Clark Y, SA RANS: M 0.2, alpha 4 deg, Re 3e6
flow     Mach 0.2, alpha 4 deg, sa_noft2
         Re 3e+06 per grid unit (given), T 288.15 K, speed of sound 340.3 m/s, velocity 68.1 m/s
grid     c_grid round clarky.dat: 256 + 2x64 wake x 96 cells, wall spacing 5e-06, far field 100; trailing-edge gap 0.0012 closed: 1 block(s), 36864 cells, 1 body(ies)
         grid quality: 36864 cells, min area 9.74e-09, min angle 86.0 deg, max growth 1.24, max aspect 6.49e+03; ...
method   implicit, flux hllc, limiter none, up to 3000 iterations
    iter    res rho orders    res max      at x         y      CFL         CL         CD         CM   time s
      20  8.955e-08   0.00  3.482e-05   -0.0881    0.0187       13  +1.280574  +0.865320  -0.721072     24.6
     ...
    1180  6.004e-09   3.46  2.890e-08  -26.6311  -54.4367    1e+03  +0.801205  +0.011016  -0.075398     51.9
result   settled after 1180 iterations, residual peak 1.713224e-05 -> 6.004034e-09 (3.46 orders from peak)
         CL = +0.801205   CD = +0.011016 (friction +0.007529)   CM = -0.075398
time     50.2 s, compile ~22.5 s, 23.47 ms/iteration
```

It stops by itself once the forces have settled. The first 20 iterations
include the compilation (about 20 seconds). At the end the largest residual
sits far out, in the large outer cells: the flow near the airfoil has
converged further. The result folder holds
`volume.cgns`, `surface.dat`, `history.csv` and `summary.json`
([outputs](outputs.md)).

## 5. Convergence

How a run stops and how to judge it: [running cases](guide.md#when-a-run-stops)
and [good practice](good-practice.md#3-judging-convergence). A run that hit
`max_iters` close to settling continues with `--restart`.

## 6. A polar

```bash
jaxrans sweep my_airfoil --alpha -4 12 2
```

Each angle starts from the previous one's solution, and stops as soon as it
converges or settles. `sweep.csv` has one row per angle: alpha, Mach, CL,
CD, friction drag, CM, orders of residual drop, iterations, the spread of CL
over the last `settle_window` iterations, and how the point ended (`Exit`). Each
angle also gets its own result folder. Near and past stall, look at the
`Exit` column: a steady solver cannot converge a flow that is really
unsteady.

## Changing one thing without editing the files

```bash
jaxrans run my_airfoil --set case.freestream.alpha_deg=8 --set case.domain.cells_normal=128
```

The changed values are saved with the result ([all options](guide.md#the-three-commands)).
