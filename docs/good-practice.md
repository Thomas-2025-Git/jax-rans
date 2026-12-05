# Good practice

What to check and choose so that a result can be trusted. Each point says
what to do and why.

## Before solving: the grid

Run `jaxrans mesh CASE` and read the report. Open `grid.cgns` in ParaView
and colour by `AspectRatio`, `Growth` and `MinAngle`.

| check | aim | why |
|---|---|---|
| first-cell height (RANS) | `y+` about 1 (the report estimates it and suggests a spacing) | SA is integrated to the wall; with `y+` above 2 to 3 the skin friction and the separation point are wrong |
| growth between neighbouring cells | below 1.2 near walls and shocks, never above 1.5 | sudden size changes add numerical error and slow convergence |
| cell angles | above 45 degrees near the wall, never below 20 | skewed cells degrade the gradients |
| far field | 100 chords; with `point_vortex`, 20 to 50 chords are enough | a near outer boundary changes lift by several counts |
| cells along the wall | 200 or more round an airfoil, clustered at leading and trailing edges | Cp peaks and shocks need them |

Use a sequence of three grids (each with about twice the cells in each
direction) at least once for a new kind of case. The difference between the
two finest grids is your discretization error.

**Generated C-grids.** `wall_spacing` is the first-cell height in chords.
For a quick estimate, `y+ ≈ 1` needs about `5e-6` at Re 6.5 million and
`1e-6` at Re 30 million.

## Choosing the numerics

| flow | `limiter` | `solver` | other settings |
|---|---|---|---|
| subsonic, attached | `none` | `implicit` | defaults |
| transonic (a shock) | `van_albada` | `implicit` | `"max_relative_update": 0.2` |
| shock with derivatives wanted | `van_albada_smooth` | `implicit` | as above |
| high incidence, separation | `van_albada` | `implicit` | `"max_relative_update": 0.2`; for transonic polars, `"krylov_subspace": 30, "krylov_restarts": 3` |
| Euler (inviscid) | `minmod` or `van_albada` | `implicit` or `explicit` | defaults |

`minmod` holds shocks but stalls viscous convergence at a few orders: prefer
`van_albada` with a boundary layer.

## Blunt trailing edges and high Reynolds numbers

A generated C-grid keeps a blunt base (`"trailing_edge": "as_given"`, the
default) with a block off the base and one in the wake, graded to meet the
grid round the airfoil. Measured on NACA 0012 and VR-15 sections with 0.24 to
0.25 % bases, SA, M 0.2 to 0.84, Re 6.5 to 30 million, every case from the
freestream (one V100):

- Every case settled with the defaults, 4.6 to 5.5 orders down; at Re 30
  million they take 4500 to 8000 iterations.
- `"convergence": {"grid_sequencing": 1}` (first on a grid with half the
  nodes each way) cut the time 1.6 to 2.4 times on 7 of these 8 cases, with
  the same forces; on one (VR-15, Re 30 million, subsonic) it did not settle
  in 8000 iterations. Try it first; if a case does not settle, run it
  without.
- `krylov_subspace` 30 with `krylov_restarts` 3 halved the iterations but
  took 1.3 to 4 times longer: not worth it on these cases.
- A thick base (1 % of the chord) sheds vortices: the lift then moves in the
  fourth decimal and the largest residual sits in the wake behind the base.
  A steady solution is an approximation there; the forces are still usable.
- Closing the trailing edge (`"trailing_edge": "close"`) gives a single-block
  grid that converges in 1500 to 2000 iterations; it changes the geometry by
  at most half the gap.

**When nothing settles.** NACA 2412 with a 1 % base at M 0.73 and 2.3 degrees
(lift about 0.65, well past buffet onset) did not settle with any setting,
and its lift depended on the settings. Such a flow is unsteady: a steady
solver cannot give its answer. Signs: the lift wanders by more than 0.01,
the largest residual stays at the shock, the CFL stops growing.

## Judging convergence

A run stops as:

- `converged`: the density residual fell by `convergence.tol` from its peak;
- `settled`: CL, CD and CM each varied by less than `convergence.forces_tol`
  over the last quarter of the run, with the residual at least
  `convergence.settle_orders` (2) orders below its peak, so forces frozen on
  an unconverged field do not count;
- `max_iters`, `stalled` or `non_finite`: not converged.

A `settled` run is a usable answer when the residual has also dropped by at
least 3 to 4 orders. Check:

1. `history.csv`: `Res_Density` falling, `CL` and `CD` flat over the last
   few hundred iterations.
2. `summary.json`: `orders_dropped`, `cl_spread`.
3. When the residual stalls, open `volume.cgns` and look at `Res_Density`:
   it shows where the solution is still moving (shock foot, trailing edge,
   separated region, a bad cell).

A residual that oscillates while CL keeps moving often means the flow is
physically unsteady (buffet, massive separation). A steady solver cannot
converge such a case.

## Sweeps

Use `jaxrans sweep` for polars and Mach sweeps. Each point starts from the
previous one, which saves about a third of the iterations on attached flow.
Near separation, the branch followed can depend on where a point starts: run
the last points again with `--cold` and compare.

## Troubleshooting

| symptom | likely cause | try |
|---|---|---|
| residual stalls 2 to 3 orders down, CL steady | limiter switching back and forth at a shock | `van_albada` instead of `minmod`; accept if CL and CD have settled |
| residual stalls, `Res_Max` at the trailing edge | blunt trailing edge poorly resolved, or a bad cell there | check `Growth` and `AspectRatio` there in `grid.cgns`; more `cells_wake` |
| `stalled` | every step rejected: the state left the physical range | `"max_relative_update": 0.2`, lower `cfl` |
| `non_finite` | the solution blew up | as above; check the grid for folded or very skewed cells |
| CFL stays low (`history.csv`) | the linear solve does not converge | `"krylov_subspace": 30, "krylov_restarts": 3` |
| transonic high-incidence points hit `max_iters` | linear solve too weak | `"krylov_subspace": 30, "krylov_restarts": 3` |
| skin friction noisy, separation early | first cell too thick | lower `wall_spacing` (the header shows the estimated `y+`) |
| lift depends on the far-field distance | outer boundary too close | `far_field` 100, or `"model": "point_vortex"` |
