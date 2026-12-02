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
steady-state correction), and more than one device. Sweeps and
derivatives are for steady cases.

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

`jaxrans run CASE --restart RESULT_DIR` does the same from the shell: it
starts from the `volume.cgns` of a written result on the same grid, steady
or time-accurate. Ctrl-C ends a run cleanly: the result is still written,
with the exit reason `interrupted`.

**A restart knows one state only.** A run started from `initial` or
`--restart` takes its first step at first order (`bdf1`), as the first step
of every `bdf2` run; one first-order step does not lower the order of the
run. A run continued from the final field of another is therefore close to,
but not bitwise, the run that was never interrupted.

## 3. What is written

The result folder of a steady run ([outputs](outputs.md)), in
`<save_path>/<case_name>/`. While the run goes on:

| file | content |
|---|---|
| `history.csv` | one row per physical step: `Step`, `Time_Code` (the solver's unit), `Time` (convective), `Inner_Iterations`, `Orders`, `CL`, `CD`, `CM`; appended every block |
| `volume_t<step>.cgns` | every `save_interval` steps: the cell fields of `volume.cgns` at that step. ParaView opens the numbered files as one time series |

and at the end `volume.cgns`, `surface.dat` and `summary.json` for the final
state (`summary.json` holds the times under `time`).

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
