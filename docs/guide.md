# Running cases

A case is a directory with two files:

- `case.json`: the problem (grid, freestream, gas, turbulence model, boundary conditions);
- `numerical.json`: the method (flux, limiter, solver, iterations).

[Setting up a case](case-setup.md) explains both; every key is in the
[case reference](case_reference.md).

## The three commands

```bash
jaxrans mesh  CASE        # build the grid, report it, write grid.cgns; no solve
jaxrans run   CASE        # solve one case (jaxrans CASE does the same)
jaxrans sweep CASE --alpha START STOP STEP [--mach M1 M2 ...]
```

Options shared by all three:

| option | effect |
|---|---|
| `--set FILE.SECTION.KEY=VALUE` | change one key for this run, e.g. `--set case.freestream.alpha_deg=12`; repeatable |
| `--out DIR` | where results go (default: `<case>/results/<case_name>`, `_sweep` added for a sweep) |

`run` also takes `--devices N` (split one large case over N GPUs) and
`--quiet` (no lines while iterating). `sweep` takes `--split`, `--cold`,
`--devices` and `--quiet` (below).

Always run `jaxrans mesh` on a new case first: it prints the patches and
their conditions, the bodies, the grid quality, the estimated `y+`, and any
input that looks wrong.

## What a run prints

The header says what is about to be solved: the flow (with the Reynolds
number, temperature and velocity in physical units), the grid and its
quality, the method, and warnings. Then one line per block of iterations:

```
    iter    res rho orders    res max      at x         y      CFL         CL         CD         CM   time s
     300  1.946e-08   3.42  9.255e-08   14.9334   17.5086     1e+03  +0.017568  +0.055309  +0.008931    280.6
```

| column | meaning |
|---|---|
| `res rho` | L2 norm of the density residual (what convergence is judged on) |
| `orders` | how far it has fallen from its peak, in powers of ten |
| `res max`, `at x y` | the largest residual of any cell, and where it is |
| `CFL` | the pseudo-time step; it grows while the solver succeeds |
| `CL`, `CD`, `CM` | the force coefficients now |

A sweep prints the same lines, each starting with its point (`M0.7290_a+2.00`).
Everything printed also goes to `log.txt`, and every iteration to
`history.csv` ([outputs](outputs.md)).

## When a run stops

At the first of:

| exit | meaning |
|---|---|
| `converged` | the density residual fell by a factor `convergence.tol` (default 1e-12) from its peak |
| `settled` | CL, CD and CM each varied by less than `convergence.forces_tol` (1e-4) over the last quarter of the run, and the residual is at least `convergence.settle_orders` (2) orders below its peak |
| `max_iters` | `convergence.max_iters` reached |
| `stalled` | a whole block of iterations changed nothing (every step rejected) |
| `non_finite` | the solution blew up |

The command's exit status is 0 for `converged` or `settled`, 1 otherwise.
[Good practice](good-practice.md) says how to judge a run.

`convergence.grid_sequencing = n` solves first on the grid coarsened `n`
times (every other node each time), and starts each finer grid from the
coarser solution: fewer iterations on a fine grid. Block cell counts must
stay even.

## Sweeps: polars and Mach sweeps

```bash
jaxrans sweep examples/rae2822_transonic_sa --alpha -1 4 1                 # a polar
jaxrans sweep examples/rae2822_transonic_sa --mach 0.70 0.72 0.74          # a Mach sweep
jaxrans sweep examples/rae2822_transonic_sa --alpha -1 4 1 --mach 0.70 0.73
```

The points form **chains**: one in alpha (in the order given; a negative
step sweeps down), one in Mach for a single angle, or one alpha chain per
Mach number. Each point starts from the previous point's solution
(continuation), which saves about a third of the iterations on attached
flow. A point that fails is not used to start the next one. Each point stops
by the same tests as a single run.

All chains run side by side in one compiled batch on the GPU(s).

| option | effect |
|---|---|
| `--cold` | every point starts from the freestream (no continuation) |
| `--split N` | cut each chain in N, run side by side: worth it only when one case leaves the GPU idle (small grids) |
| `--devices N` | spread the chains over N GPUs |

Near separation, the solution reached can depend on where a point starts:
compare the last points with `--cold`. For transonic polars past the onset
of separation, a larger linear solver helps:

```bash
jaxrans sweep examples/rae2822_transonic_sa --alpha 2 7 1 \
    --set numerical.implicit.krylov_subspace=30 --set numerical.implicit.krylov_restarts=3
```

On RAE 2822 (one A100) this settled every angle from 2.31 to 7 degrees in 2
to 7 times fewer iterations; with the default (10 vectors, 2 restarts), 5 and
6 degrees did not settle. It is not the default because each iteration costs
2 to 3 times more: subsonic cases ran about twice as long.

The sweep writes `sweep.csv` (a row per point) and a result folder per point
([outputs](outputs.md)).

## Several GPUs

- **A sweep** spreads its chains over all visible GPUs.
- **One large case**: `jaxrans run CASE --devices 4` splits the grid in four
  slabs along its first index, one per GPU. The first grid index (ghost
  cells included) must divide by the number of devices. On four V100s the
  ONERA M6 (1.08 million cells) ran 1.8 times faster than on one.

## From Python

```python
from jaxrans import load_case, run
from jaxrans.io.monitor import RunLog

case = load_case("examples/naca0012_sa", overrides=("case.freestream.alpha_deg=12",))
result = run(case, log=RunLog())          # RunLog() prints; leave it out for silence
result.write("results/naca0012_a12")
print(result.forces.cl, result.forces.cd, result.history.reason)
```

```python
from jaxrans.sweep import Point, run_sweep

sweep = run_sweep(case, [[Point(a, 0.15) for a in (0, 4, 8, 12)]])
sweep.write("results/naca0012_polar")
```

`run(case, grid, initial=previous.U)` restarts a run from a solution on the
same grid.

## Examples

| example | flow | grid |
|---|---|---|
| `naca0012_euler` | Euler, M 0.8, 1.25 deg | generated O-grid |
| `naca0012_laminar` | laminar, M 0.5, 1 deg, Re 5000 | generated C-grid |
| `clarky_sa` | SA RANS, M 0.2, 4 deg, Re 3e6 | C-grid round a downloaded coordinate file |
| `naca0012_blunt_sa` | swept SA RANS, M 0.8, 1.25 deg, Re 6e6, blunt trailing edge | generated three-block C-grid |
| `naca0012_sa` | SA RANS, M 0.15, 10 deg, Re 6e6 | NASA TMR C-grid from file |
| `rae2822_transonic_sa` | transonic SA RANS, M 0.729, 2.31 deg, Re 6.5e6 | NASA NPARC C-grid from file |
| `rae2822_swept_sa` | swept transonic SA RANS (2.5D) | generated C-grid |
| `flatplate_sa` | SA RANS boundary layer, M 0.2, Re 5e6 | NASA TMR flat-plate grid |
| `30p30n_sa` | three-element high lift, M 0.17, 5.5 deg, Re 1.71e6 | JAXA 117-block grid from file |
| `main_flap_sa` | two-element high lift, M 0.17, 5.5 deg, Re 1.71e6 | generated multi-element grid |
| `onera_m6_sa` | 3D transonic wing | grid from file |

Grids read from files are not in the repository; `data/grids/README.md`
says where to download each. The validation cases in `validation/cases/`
run the same way.
