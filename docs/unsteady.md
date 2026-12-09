# Unsteady flow

A time-accurate run marches the flow in physical time: vortex shedding, a
transient after a change, any flow with no steady state. It uses **dual time
stepping**: every physical step is an implicit backward difference of the
solution, solved by the same Newton-Krylov iteration the steady path uses.
The grid does not move.

## 1. The case

`case.json` is that of any case. In `numerical.json`, set the time model and
add the section `unsteady`:

```json
"time_integration": {"time_model": "implicit_unsteady", "solver": "implicit"},
"unsteady": {
    "time_step": 0.025,
    "temporal_discretization": "bdf2",
    "max_physical_time": 150.0,
    "save_interval": 200
},
"convergence": {"block_iters": 50}
```

| key | meaning |
|---|---|
| `time_step` | the physical step, constant |
| `temporal_discretization` | `bdf1` (first order) or `bdf2` (second order) |
| `max_physical_time`, `max_steps` | the end of the run: give one, or both (the first reached ends it) |
| `max_inner_iters`, `inner_tol` | each physical step ends its inner iterations after `inner_tol` orders of residual, or `max_inner_iters` of them |
| `save_interval` | write the fields every this many steps; `null` (the default) writes the final state only |
| `convergence.block_iters` | physical steps per device call: the interval of the progress line and of the history file |

Every key is in the [case reference](case_reference.md).

**The time unit is convective**: `domain.reference_length` over the freestream
speed. With a reference length of one chord, `time_step: 0.025` moves the
freestream by 2.5 % of the chord per step, and a period of 6 units holds 240
steps. The solver's own unit, the grid's length unit over the freestream
speed of sound, is a factor `reference_length / Mach` away; the history file
gives both.

A time-accurate case needs the implicit solver, and refuses what it would
ignore: `convergence.tol`, `forces_tol`, `max_iters` and `grid_sequencing`,
`settle_orders`, the `point_vortex` far field (its vortex follows the lift at once, a
steady-state correction), and more than one device. Derivatives of a
converged solution (`sensitivity`) are for steady cases; `jaxrans sweep`
marches the operating points of a time-accurate case side by side
([section 6](#6-many-cases-at-once)).

## 2. Running

```bash
jaxrans validation/cases/cylinder_re100
```

```
      50  t     1.2500  inner   4.9 ( 3.41 orders)  CL = +0.012345   CD = +1.412345 ...
```

One line per block: the step, the time, the mean inner iterations of the
block's steps and the orders their residual fell, and the forces at the
block's end. From Python:

```python
from jaxrans import load_case, run_unsteady

result = run_unsteady(load_case("validation/cases/cylinder_re100"))
result.time, result.cl, result.cd      # one value per physical step
```

`run_unsteady(case, grid, initial=U)` starts from a field on the grid instead
of the freestream: a steady solution of the same case (`run(...).U`), or a
field with a disturbance on it.

Such a run takes its first step at first order (`bdf1`), as the first step
of every `bdf2` run: it knows one state only. One first-order step does not
lower the order of the run.

**Continuing a run.** `run_unsteady(case, grid, restart=RESULT_DIR)` (or
`restart=load_result(RESULT_DIR)`) continues the march a time-accurate
result stopped: from its last two states, its step count and the CFL its
inner iteration had reached (`restart.cgns` and `summary.json`, section 3).
The first step takes the scheme's own coefficients, and the steps, the
times, `history.csv` and the snapshot numbers go on from the result's. The
continued run is bitwise the run that was never interrupted (states, forces
and `history.csv`, on the 32 x 32 case of the unit tests). From the shell:

```bash
jaxrans run CASE --restart RESULT_DIR --set numerical.unsteady.max_steps=4000
```

**`max_steps` and `max_physical_time` count from the original start**: a
run of 2000 steps continued with `max_steps` 4000 takes 2000 more, and one
continued with `max_steps` 2000 is refused (there is nothing left to do).
Continued into its own directory (`--out` the result's), `history.csv` keeps
the earlier rows and goes on; into another, the new `history.csv` begins
with a copy of them, so either holds the whole run.

A result that cannot be continued exactly is still a start: one written
before `restart.cgns` existed, a steady result, or one marched at another
time step (convective, or in the solver's unit: another Mach number). The
run then starts from its last state at step 0, first step first order, as
`initial` would, and says so in a warning (`RuntimeWarning` from Python,
a `warning` line from the shell). Another time step is not refused: a
backward difference over two unequal steps needs other coefficients, and a
first-order step from the last state is the honest start.

`jaxrans run CASE --restart RESULT_DIR` also starts a time-accurate case
from a steady result (its `volume.cgns`). Ctrl-C ends a run cleanly: the
result is still written, with the exit reason `interrupted`, and can be
continued.

## 3. What is written

The result folder of a steady run ([outputs](outputs.md)), in
`<save_path>/<case_name>/`. While the run goes on:

| file | content |
|---|---|
| `history.csv` | one row per physical step: `Step`, `Time_Code` (the solver's unit), `Time` (convective), `Inner_Iterations`, `Orders`, `CL`, `CD`, `CM`, and the probes' columns (section 7); appended every block |
| `volume_t<step>.cgns` | every `save_interval` steps: the cell fields of `volume.cgns` at that step. ParaView opens the numbered files as one time series |

and at the end `volume.cgns`, `surface.dat` and `summary.json` for the final
state (`summary.json` holds the times under `time`), and `restart.cgns`:

| file | content |
|---|---|
| `restart.cgns` | the last two states as the solver holds them, conservative and in float64: `Density`, `MomentumX`, `MomentumY` [, `MomentumZ`], `EnergyStagnationDensity` [, `TurbulenceRow1`] (CGNS names) of the last step, and the same with the suffix `Previous` for the step before. `summary.json` holds the step, the time, both time steps and the CFL under `time.restart` |

`volume.cgns` cannot serve an exact continuation: it holds one state, and
in primitive variables, whose conversion back is not bitwise.
`jaxrans.io.results.read_restart(RESULT_DIR, grid)` reads both back.

`Orders` is how far the residual of the step's own equation fell during its
inner iterations, counted before the last of them: a lower bound. Watch it:
if it stays below `inner_tol` while `Inner_Iterations` sits at `max_inner_iters`,
the steps are not converged, and the time step or the iteration ceiling
needs changing.

## 4. Choosing the time step

The step is implicit: stability does not limit it, accuracy does. Count
steps per period of what you want resolved. On the cylinder at Re 100
(section 5), the shedding frequency with `bdf2` is 0.4 % low at a step of 0.1
(64 steps per period), 0.1 % at 0.05 and 0.03 % at 0.025, on one grid. The
defaults of the inner iteration (`inner_tol` 2, about 3 Newton iterations
per step) change it by 0.05 % from a run converged 6 orders per step. The
grid matters more than either: 4.5 % between the two levels of that case.

`bdf1` is first order and damps: use it to get past a rough start, not to
measure a frequency. No limiter (`"limiter": "none"`) where the flow is
smooth: a limiter's switching feeds noise into a periodic flow.

A bluff body in a symmetric stream sheds only once something breaks the
symmetry; left to round-off this takes long. Start from a disturbed field
(`validation/validate.py` puts a bump of cross-stream velocity behind the
body for this case).

## 5. Validation: the cylinder at Re 100

`validation/cases/cylinder_re100`: laminar flow past a circular cylinder at
Mach 0.2 and Reynolds number 100, O-grid to 50 diameters, `bdf2`.

```bash
python validation/validate.py cylinder_re100
```

| grid | time step | St | mean CD | lift amplitude |
|---|---|---|---|---|
| 96 x 64 | 0.05 | 0.1553 | 1.332 | 0.342 |
| 192 x 128 | 0.05 | 0.1624 | 1.349 | 0.330 |
| reference (incompressible) | | 0.165 | 1.33 | 0.33 |

Over the last 10 shedding periods of a run to t = 130 from a disturbed
freestream; 3 inner iterations per step. The reference is Park, Kwon and
Choi, KSME Int. J. 12 (1998), as tabulated by later papers
(`validation/references/cylinder_re100/README.md`). The fine level is within
the case's tolerances (2 % on St, 3 % on CD, 5 % on the lift amplitude); the
coarse one is 5.9 % low in St. Compressibility at Mach 0.2 accounts for about
2 % of the drag.

The method, the measured order in time and the reasons for the defaults are
in [Equations and method](theory.md) and the [design notes](dev/notes.md).

## 6. Many cases at once

Many small time-accurate cases run faster side by side than one after the
other: one compiled step advances all of them, so the device does several
cases' work per call.

```bash
jaxrans sweep CASE --alpha 0 4 1 --mach 0.5 0.6
```

on a time-accurate `CASE` marches the ten points (every angle at every Mach
number) together, each
from its own freestream, for the case's number of steps, and writes one
result folder per point (`M0.5000_a+2.00/`, ...) with the files of section
3. From Python:

```python
from jaxrans import load_case
from jaxrans.case import Point
from jaxrans.simulation import run_unsteady_batch

case = load_case("path/to/case")       # time-accurate
results = run_unsteady_batch(case, [Point(a, 0.5) for a in (0, 1, 2, 3, 4)])
results[2].cl                          # one UnsteadyResult per point
```

`initial=` gives one starting field for every point, or one per point.
`restart=` gives one written result per point (`[dir_1, dir_2, ...]`, in the
order of the points), each continued exactly as in section 2. The points of
a batch share their steps: the results must all be at the same step and
continuable (`restart.cgns`, the point's own time step), or the batch is
refused; it never falls back to a first-order start. `jaxrans sweep` has no
restart.

**What the points share**: the grid, the scheme, the convective
`time_step` and the number of steps. The incidence and the Mach number
enter only through the freestream, and the time step in the solver's unit
(`time_step * reference_length / Mach`) is part of each point's state, so
one compilation serves them all.

**What a batch costs**: every physical step iterates until the slowest
point of the batch has converged its inner iterations. The other points
stop changing as soon as they are done (their inner iterations and results
are their own, the same as alone to round-off), but their share of the
computation is still paid. Points that need very different numbers of inner
iterations (a separated flow beside an attached one) waste part of the
batch. A point that turns non-finite stops alone with the exit reason
`non_finite`; the others go on. A batch runs on one device.

Measured on one node of the pando cluster (Skylake-class CPU, 8 cores, the
node shared with other jobs), NACA 0012 O-grid of 64 x 64 cells, Euler,
Mach 0.5, angles spread over 0 to 4 degrees, `bdf2`, time step 0.05, 40
steps in blocks of 10, timed over the last 30 steps (3.6 inner iterations a
step for every point):

| points | s per step | s per step and point | first block (compilation) | peak memory |
|---|---|---|---|---|
| 1 | 0.225 | 0.225 | 12.2 s | 0.79 GB |
| 2 | 0.392 | 0.196 | 13.8 s | 0.82 GB |
| 4 | 0.616 | 0.154 | 17.7 s | 0.79 GB |
| 8 | 1.181 | 0.148 | 26.9 s | 0.88 GB |

Eight points cost 1.5 times less per point than one. The peak memory of the
process (resident set, compilation included) grows by under 0.1 GB from
one point to eight on this grid, where a field of one case is 0.15 MB. On a
GPU, where one small case leaves most of the device idle, the gain is
expected to be larger; it has not been measured.

## 7. Time averages and probes

A periodic or turbulent flow is judged by its mean and its fluctuations, and
at a few points by its signal. Two keys of the `unsteady` section give
them:

```json
"unsteady": {
    "time_step": 0.05, "temporal_discretization": "bdf2", "max_physical_time": 150.0,
    "average_from": 100.0,
    "probes": [[1.5, 0.0], [3.0, 0.5]]
}
```

| key | meaning |
|---|---|
| `average_from` | the convective time from which every step is averaged, to the end of the run; `null` (the default): no averages |
| `probes` | points `[x, y]` (`[x, y, z]` in 3D) in grid units; each records the values of the cell whose centre is nearest, at every step; `null` (the default): none |

**Averages.** From the first step whose time reaches `average_from`, the
running mean and variance of every primitive field (density, velocity,
pressure and, with SA, `nu~ / nu_inf`) are updated after every step by
Welford's recurrence (Welford, Technometrics 4 (1962)): exact to round-off
where a sum of squares would lose the small fluctuations of a large mean.
They are part of the compiled state: nothing goes to the host during the
run, a batch of cases (section 6) averages each case, and derivatives go
through them (`jax.jvp` of a mean in the time step or the incidence agrees
with central differences, `tests/unit/test_unsteady_statistics.py`). At
the end, `volume.cgns` holds `Mean_Density`, `Mean_VelocityX`, ...,
`Mean_Pressure` and `RMS_*` beside the last state's fields; `RMS` is the
square root of the population variance (`M2 / n`, `numpy.var`'s). The
window is in `summary.json` under `time.averaging` (first and last step,
samples, times). Pick `average_from` past the start-up transient, as the
validation of section 5 judges only the last 10 shedding periods of its run.

**Probes.** The cell is found once, before the run (`summary.json` gives
its centre under `time.probes`), and its primitive values are columns of
`history.csv`: `Probe1_Density`, `Probe1_VelocityX`, ..., `Probe1_Pressure`,
`Probe2_...`. A probe is not interpolated: the cell value is what the
finite-volume solution holds, and a spectrum of the wake needs its signal,
not its position to a fraction of a cell. Place probes where cells are
small enough for that.

From Python: `result.mean` and `result.variance` (`(fields, *canvas)`,
`grid.unpack` gives the blocks), `result.probes` (`(steps, probes,
fields)`).

A continued run (section 2) carries the averages on: `restart.cgns` holds
their running sums (`Mean_*`, `M2_*`) and `summary.json` their number, so
the means of a run continued are bitwise those of the run never interrupted.
A run continued with averages it did not have before, or with another
`average_from`, starts them at its first step, with a warning. A batch
carries the averages on when every point's result holds them.
