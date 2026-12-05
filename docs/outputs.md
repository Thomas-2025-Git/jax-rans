# Outputs

Every run writes one folder: `<case>/results/<case_name>/`, or the `--out`
directory. A sweep writes one such folder per point, plus a table.

| file | format | content |
|---|---|---|
| `volume.cgns` | CGNS (HDF5) | every block: nodes, boundary patches, cell fields |
| `surface.dat` | Tecplot ASCII | wall distributions, one zone per body |
| `history.csv` | CSV | one row per iteration, written while the run goes |
| `summary.json` | JSON | forces, convergence, timing, grid, the case files as run, provenance |
| `log.txt` | text | what the console printed |

`jaxrans mesh CASE` writes `grid.cgns`: the same layout as `volume.cgns`, with
grid-quality fields instead of flow fields.

## Opening the files

**ParaView.** Open `volume.cgns` with the CGNS reader. Tick *Load
Boundary Patches* to get each patch (wall, far field, ...) as its own block.
Velocity components appear as one vector. Open `surface.dat` with the Tecplot
reader.

**Tecplot 360.** Load `volume.cgns` with the CGNS loader and `surface.dat`
directly. `history.csv` loads with the *General Text* loader, or plot it in
any spreadsheet.

**Python.**

```python
from jaxrans.io.results import load_result, read_volume, read_surface

saved = load_result("results/naca0012_sa")
saved.summary["forces"]["cl"]            # the final coefficients
saved.history["Res_Density"]             # one value per iteration
saved.surface[0]["CoefPressure"]         # body 0, one value per wall face
blocks = read_volume(saved.volume)       # per block: "nodes" and the cell fields
```

`python scripts/plotting.py RESULT_DIR` draws quick-look PNGs (Mach and Cp
fields, wall Cp and Cf, convergence) into `RESULT_DIR/figures/`.

## Units

Everything is nondimensional:

| quantity | divided by |
|---|---|
| density | freestream density |
| velocity | freestream speed of sound (so the freestream speed is the Mach number) |
| pressure | freestream density times speed of sound squared (freestream: `1/gamma`) |
| temperature | freestream temperature |
| lengths | the grid's unit (the chord, for a grid of unit chord) |
| `CoefPressure`, `CoefFriction` | freestream dynamic pressure |

## `volume.cgns` fields

All values are at cell centres.

| field | meaning |
|---|---|
| `Density`, `VelocityX`, `VelocityY` (`VelocityZ` in 3D and 2.5D), `Pressure`, `Temperature` | the flow |
| `Mach` | local Mach number |
| `CoefPressure` | pressure coefficient |
| `NuTildeRatio` | SA variable over its freestream value of the laminar viscosity, `nu~ / nu_inf` (SA only) |
| `ViscosityEddyRatio` | eddy viscosity over laminar viscosity, `mu_t / mu` (SA only) |
| `WallDistance` | distance to the nearest wall (viscous only) |
| `Res_Density`, `Res_MomentumX`, ... | what is left of each equation: the cell's net flux |

The residual fields show where the solution is not yet converged. When the
residual stalls, look at where `Res_Density` is largest: a shock, a trailing
edge, a bad cell.

The base also holds `ReferenceState` (Mach, angle of attack, Reynolds
number, sweep).

## `surface.dat` variables

2D: one point per wall face (its midpoint), in order round each body from
the trailing edge. 3D: one quadrilateral per wall face.

| variable | meaning |
|---|---|
| `X`, `Y` (`Z`) | position |
| `X_Streamwise` | 2.5D only: `x / cos(sweep)` |
| `CoefPressure`, `Pressure` | pressure coefficient, static pressure |
| `CoefFriction` | 2D: skin friction along the wall, negative where the flow is separated |
| `CoefFrictionX/Y/Z` | 3D: skin-friction vector; 2.5D: `CoefFrictionZ` is the spanwise part |
| `WallShear` | magnitude of the wall shear stress |
| `YPlus` | `y+` of the first cell centre |
| `Block`, `I`, `K` | 3D: block and face indices on the wall, for cutting sections |

## `history.csv` columns

| column | meaning |
|---|---|
| `Iteration` | counts on across grid-sequencing levels |
| `Level` | grid-sequencing level: 0 is the case's grid, `k` is `2^k` times coarser |
| `Time_s` | seconds since the start (interpolated inside a block of iterations) |
| `Res_<equation>` | L2 norm of each equation's residual, volume-weighted |
| `Res_Max`, `Res_Max_X/Y/Z` | the largest density residual of any cell, and where |
| `CFL` | the pseudo-time step's CFL number |
| `Linear_Reduction` | how far the linear solve reduced its residual (implicit solver; smaller is better) |
| `Relaxation` | the fraction of the Newton update taken (1 is a full step) |
| `CL`, `CD`, `CM` | force coefficients after the iteration |

`Res_Density` is the residual that decides convergence (`convergence.tol`).

## `summary.json`

`forces` (CL, CD, friction drag, CM, per body), `convergence` (exit reason,
iterations, orders of residual drop, CL spread), `timing`, `grid` (source,
cells, quality), `flow` (the resolved freestream), `case_files` (the two JSON
files as run, overrides included), `resolved` (every setting after defaults)
and `provenance` (git commit, library versions, device).

## Sweeps

A sweep folder holds `sweep.csv`, one row per point (`Point, Alpha, Mach, CL,
CD, CD_Friction, CM, Orders, Iterations, CL_Spread, Exit, Continued`),
`sweep.json` (chains, timing, provenance), `log.txt`, and one result folder
per point named `M0.7300_a+2.50`.
