# Design notes

Why some things are done the way they are, with the measurements behind
each choice, grouped by module.

## solvers/implicit.py

- **Defect correction is the default Jacobian.** On 112x32 over 400 steps, a
  limited second-order residual dropped 0.06 orders with the exact Jacobian
  and 2.8 with the first-order one; an unlimited residual gave 4.9 orders
  exact. The exact Jacobian of a limited scheme carries the limiter's kinks.
- **The CFL ramp keys off the linear solve, not the residual history.** A
  stagnated GMRES returns a null update, which leaves the residual unchanged
  and looks like success to a residual-based test; a freestream start makes
  the residual rise through the transient, which looks like failure to
  textbook SER (Mulder and van Leer, J. Comput. Phys. 59 (1985)). The linear
  reduction is measured instead, from the action GMRES already has (the
  Arnoldi relation ``A M^-1 V_m y = V_{m+1} H y``), times the relaxation
  factor: no extra Jacobian product.
- **GMRES products.** The residual ending a cycle starts the next one, and the
  Newton solve takes ``A x`` from the Arnoldi relation; the Hessenberg least
  squares is unrolled Givens rotations rather than ``lstsq`` (a cuSOLVER SVD
  per cycle on GPUs). On the RAE 2822 NPARC grid (23.5k cells, SA, FP64, one
  A100) these with the line-solve block products below took a Newton step
  from 13.2 to 9.8 ms. The run took the same 760 iterations and CL agreed
  to 1e-6. With forces integrated by one compiled kernel (post/forces.py),
  a whole run went from 43.1 to 12.0 ms per iteration.
- **`max_relative_update`.** Rejection alone only stops steps that leave the
  physical domain. On TMR NACA 0012 at 15 deg, 449x129, accepted steps built
  an odd-even checkerboard in nu~ and rho within 600 steps, after which every
  step was rejected; bounding the relative change (0.2) cured it.

## solvers/unsteady.py

Measured on the cylinder at Re 100, M 0.2 (`validation/cases/cylinder_re100`),
on a 96 x 64 O-grid (every other node of the 192 x 128 one), `bdf2`, from a
developed periodic state, 15 shedding periods at a time step of 0.05, the
last 10 judged; 16-core CPU.

- **The CFL is kept from one physical step to the next.** Resetting it to
  `implicit.cfl` at every step, with the same `inner_tol` of 3, took 5.0
  inner iterations a step instead of 4.0 and gave another flow: St 0.15341,
  mean CD 1.32349, lift amplitude 0.32393, against 0.15544, 1.33271, 0.34130
  with the CFL kept, the latter within 0.01 % of a run converged 6 orders a
  step (0.15546, 1.33275, 0.34134). Both runs report their 3 orders. The
  likely reason, not isolated: the residual norm is weighted by cell volume,
  so the large outer cells carry it, and at a low CFL the pseudo-time term
  still dominates the diagonal of the small wall cells (8 times the physical
  term there at CFL 10), whose error an iteration then barely reduces. With
  the CFL kept at its ceiling the iteration is close to Newton's on the
  step's residual everywhere. The reset variant is not in the code.
- **`inner_tol` 2 is the default.** Against the run converged 6 orders a
  step (8.0 inner iterations): 3 orders, 4.0 iterations, St -0.01 %, mean CD
  -0.003 %, lift amplitude -0.01 %; 2 orders, 3.0 iterations, -0.05 %,
  -0.008 %, +0.02 %; 1 order, 2.0 iterations, -0.31 %, +0.02 %, +0.78 %. One
  order keeps St and CD within 0.5 % but moves the lift amplitude by more.
  `max_inner_iters` 20 is a ceiling, not a setting: the first steps of a run
  from rest take up to 13, later ones 3; capping at 3 or at 2 gave the same
  numbers as tolerances of 2 and 1.
- **The inner iteration needs a round-off floor.** Its reference is the
  step's first residual, which is round-off already where the flow does not
  change over a step (a steady state marched in time, a uniform stream): no
  number of iterations lowers it by orders. The floor is 100 machine
  epsilons of the size of the terms the residual sums; a steady solution
  then takes one inner iteration a step and moves by 2e-15 in ten steps.
- **The time step of the cylinder is set by accuracy on the frequency, and
  0.1 is enough.** St 0.15501, 0.15544, 0.15556 at steps of 0.1, 0.05, 0.025
  (64, 129 and 257 steps a period): an observed order of 1.8, and 0.4 % from
  the limit at 0.1. The grid matters far more: St 0.1553 on 96 x 64, 0.1602 on
  96 x 128 (radial cells only), 0.1624 on 192 x 128 (the incompressible
  reference: 0.165). The O-grid stretches to 50 diameters, and the cells that
  carry the near wake are what the frequency depends on.
- **The steps of a device call are `convergence.block_iters`, the snapshots a
  key of their own.** One key for both would delay the history file and the
  non-finite check to the snapshot interval.
- **The time step is carried by the state, the freestream by the operator;
  neither is closed over.** The physical step took the time step as a Python
  float, checked by a Python `if` and baked into `V/dt`, and its freestream
  came with an operator built from the case, so cases at other incidences,
  Mach numbers or steps needed a compilation each and could not share a
  `jax.vmap`. `UnsteadyState.dt` is now a traced array, checked on the host
  when the state is built, and the operator is built from a traced
  freestream as the steady sweep builds its own. Carried rather than passed
  beside the state: the drivers and a batch's masking see one pytree per
  case, a restart keeps its step, and `jax.jvp` reaches it through the
  state's tangent. A single run is unchanged: on the 32 x 32 case of
  `test_unsteady_run`, 7 steps evaluated without `jit` are bitwise the
  previous code's; compiled, CL moves by 1.1e-14 at most.
- **A batch pays its slowest point's inner iterations.** Under `jax.vmap`
  the inner `lax.while_loop` runs until every point is done; JAX keeps the
  carry of a finished point as it was, so its iterations and result are its
  own (within 2.3e-14 in CL of the same point alone), but it is computed
  along. Splitting a batch by the iterations its points need, between
  blocks, was not built: on the 64 x 64 case of `docs/unsteady.md` every
  point took 3.6 inner iterations a step, and eight points cost 0.148 s a
  step each against 0.225 s alone (pando, 8 cores).
- **The CFL ramp's first quotient is guarded.** Each physical step starts
  the ramp from an infinite previous norm; the reduction `inf / |R|` has
  the forward value the ramp wants, but its tangent is `inf * 0`, NaN,
  which `jnp.clip`'s derivative passes on: every forward derivative through
  a step was NaN. The quotient is now taken only for a finite previous
  norm. Forward values unchanged (a steady run of 150 iterations bitwise
  so); two physical steps then agree with central differences to 2.8e-9
  (time step) and 6e-11 (incidence) in CL.

## mesh/motion.py (prescribed rigid-body motion)

The design of pitch and plunge of a body for time-accurate runs (a NACA
0012 pitching about its quarter chord, then a two-degree-of-freedom typical
section coupled to the flow, and gusts). Written before the code; what is
built so far is said at the end. Notation: pose `theta(t)` (nose-up pitch),
`h(t)` (displacement of the pivot), `Omega = theta_dot` about the spanwise
axis (z in 2D, y in 3D), pivot `c`, rotation `R(theta)`; a node moves as
`x(t) = R (x0 - c) + c + h`, with velocity `w(x) = Omega x (x - c - h) + h_dot`.

- **Three formulations were weighed.** (a) ALE on the moving grid:
  metrics of the moved nodes, the face flux `F . S - U (w . S)`, conserved
  variables in the inertial frame (Thomas and Lombard, AIAA J. 17 (1979)
  1030-1037). (b) The grid fixed and the equations in the body frame: with
  the relative velocity, Coriolis and centrifugal sources and a rothalpy
  energy; with the absolute velocity in body components, one source
  `-Omega x rho V` in the momentum. (c) The grid fixed and the far field
  moved: a freestream at the incidence `alpha + theta(t) - h_dot/U`
  ("effective incidence", or a transpiration velocity on the wall).
- **(c) is rejected: it is not the moving body.** It is right only as
  `k -> 0`. It misses the pitch-rate terms (the velocity `Omega x r` that
  varies along the chord: an apparent camber) and the apparent mass (the
  fictitious force `-rho h_ddot` of an accelerated frame, a uniform pressure
  gradient through the domain), the pitch damping a flutter case is about.
  And the far field is 50 to 100 chords out: at M 0.6 an incidence change
  set there reaches the body after ~60 time units `c/a_inf`, against a
  period of 39 at k = 0.08: the body sees it out of phase. Transpiration is
  a small-amplitude linearization that keeps the wall where it is.
- **(a) and (b) are one semi-discretization in two bases.** Rigid motion
  keeps volumes, rotates area vectors (`S(t) = R S0`) and every flux
  function here is rotation-covariant (built from dot products with `S`).
  Writing (a)'s momentum `m = R m_b` gives `d m_b/dt = -R^T R(U) - Omega x
  m_b`: (b)'s absolute-velocity form with its source. The difference is the
  time discretization: BDF2 on `m` (inertial) or on `m_b` plus the source.
  A uniform stream is steady in the inertial frame, but its body components
  rotate, and BDF2 does not integrate a rotation exactly: (b) does not
  preserve a freestream to round-off, (a) does (next bullet).
- **The GCL on a rigid motion: satisfied exactly, with the analytic grid
  velocity at `t^n+1`.** Volumes are constant, so the discrete GCL
  (Farhat, Geuzaine and Grandmont, J. Comput. Phys. 174 (2001) 669-694)
  reduces to `sum_faces w_f . S_f = 0` on every cell, at the one instant the
  BDF2 residual is taken. The translation part is `h_dot . sum S = 0` by the
  closure of the area vectors (exact on warped faces, mesh/block.py). The
  rotation part is `Omega . sum_f M_f` with `M_f = int_f (x - c) x dA`; by
  Stokes' theorem `int_f x x dA = -(1/2) oint |x|^2 dl` round the face's
  edges, exact for straight edges by Simpson's rule (`|x|^2` is quadratic
  along an edge), and each edge is shared by two faces of a cell in
  opposite senses: the cell sum vanishes to round-off, 2D and 3D, warped
  faces included. (In 2D `M_f = -(1/2)(|b|^2 - |a|^2)`, edge `a -> b`, which
  is `w` at the midpoint dotted with `S`; in 3D the node mean of a warped
  face is not its centroid and `w(x_f) . S_f` does not close.) Grid
  velocities from backward differences of node positions, the usual
  DGCL-consistent choice on deforming grids, do not close here: for
  `(3 x^n+1 - 4 x^n + x^n-1) / (2 dt)` of a rotation the divergence is
  `(3 - 4 cos dtheta + cos 2 dtheta) / dt = dtheta^4 / (2 dt) + ...`, not
  zero. The analytic `x_dot(t^n+1)` with the geometry of `t^n+1` is
  exact geometry, so BDF2 keeps its order (Koobus and Farhat, Comput.
  Methods Appl. Mech. Engrg. 170 (1999) 103-129, for the deforming case).
- **Recommended: (a), evaluated in the body basis.** The residual of (a)
  at pose `theta` equals `R` times the residual on the reference grid of the
  state whose velocities are turned to the body basis (`V_b = R^T V`), with
  body-basis grid velocities `w_b = Omega x (x0 - c) + R^T h_dot` and
  freestream `R^T V_inf`; only the momentum rows are turned in and out. So
  the unknowns, the BDF history and the time derivative are (a)'s
  (inertial; freestream preserved to round-off), while every metric stays
  the static array it is today, closed over and shared by a batch: area
  vectors, volumes, centres (gradients), boundary-condition normals and
  midpoints, wall faces, line chains, wall distance (constant). Per face,
  one more static array, `M_f` about the origin (a scalar per face in 2D, a
  vector in 3D), from which the traced grid flux is `Omega . (M_f - c x
  S_f) + (R^T h_dot) . S_f`: a pivot in a batch costs nothing. The exact
  equivalence with (a) holds where the scheme is rotation-covariant; a
  limiter acting on each velocity component is not, so with `minmod` or
  `van_albada` the limited slopes are those of the body basis (as in the
  steady case of the same body), and a uniform stream still has zero slopes.
  Limiter `none` is exactly (a).
- **Cost per step.** Recomputing metrics of 1e5 cells from moved nodes is
  ~30 flops a face, cheap on its own, but under (a) proper every closure
  above becomes a traced argument (atlas, boundary stages, preconditioner,
  forces), a per-case copy in a `jax.vmap` batch (3.2 MB of area vectors
  per case at 1e5 cells in 2D) and a refactor of every layer. The body basis
  adds a 2x2 or 3x3 rotation of the momentum per cell twice per residual
  and ~20 flops per face for the grid flux and the face-frame Riemann
  problem: an estimated few percent of a residual, to be measured.
- **The flux in the face frame.** Every registered Riemann flux is
  Galilean-invariant, so the ALE flux is the static flux of the face states
  with `w_f` subtracted from their velocities, then boosted back: mass
  `F'_rho`, momentum `F'_m + w_f F'_rho`, energy `F'_E + w_f . F'_m +
  |w_f|^2 F'_rho / 2`. Upwinding then follows the relative normal velocity,
  and for equal states it is `F . S - U (w_f . S)` exactly. `w_f` is `w`
  at the face's node mean plus the normal correction that makes `w_f . S_f`
  the exact `M_f` flux above (zero in 2D). Viscous fluxes are unchanged
  (the stress and heat flux are Galilean-invariant; the work term uses the
  absolute velocity, which the inertial unknowns are).
- **Boundary conditions with a wall velocity `w`.** No-slip: ghost velocity
  `2 w - V` (face velocity exactly `w`). Slip wall: the relative velocity
  mirrored, `V - 2 ((V - w) . n) n`. Far field: the characteristic state of
  the face-frame states (`q - w`, reference `q_inf - w`), plus `w`: the
  Riemann invariants carry the relative normal velocity. Rigid motion moves
  the far boundary with the body: pitching 2.4 deg at k = 0.08 about the
  quarter chord, a boundary 100 chords out moves at up to 0.68 `U_inf`, so
  the relative form is not optional. The point-vortex far field stays
  refused in time-accurate runs (it already is). A symmetry plane normal to
  the pitch axis (a 3D half wing) has `w . n = 0`: unchanged.
- **Implicit solver.** The first-order Jacobian is the JVP of the
  first-order residual built at the same pose, so it has the grid velocity
  with no extra code. The pseudo-time term and the line preconditioner take
  `|V . S - w . S| + a |S|`: `face_wave_speeds` gains the per-face grid
  flux, from the same `M_f`. With `w . S = 0` (no motion) everything is
  bitwise today's.
- **Forces and moments.** Computed from the body-basis state on the
  static walls, they are body-axis forces; projected on the body-basis
  freestream `R^T V_inf` they give wind-axis CL and CD directly (the
  projection is rotation-invariant), so `post/forces.py` needs the rotated
  state and freestream, nothing else. The moment is about the pivot, which
  moves with the body: `moment_centre` given in the reference position is
  the same body point at every time; CM about the spanwise axis is
  invariant under the pitch rotation. A 2-DOF section wants the moment
  about the elastic axis: the same thing with the pivot there.
- **The two properties.** The motion parameters (mean and amplitude of
  pitch, plunge amplitude, angular frequency, pivot, phase) are one traced
  pytree, like the freestream: `jax.vmap` maps a batch of motions on one
  compilation, `jax.jvp` reaches the frequency and amplitudes. The law is
  `theta = theta_m + theta_0 sin(omega t + phi)`, `h = h_0 sin(omega t)`
  along the vertical (y in 2D, z in 3D): smooth in every parameter, no
  branch; its derivatives grow like `t` in `omega` (a phase), as they must.
  The time of the step is carried by the unsteady state as `dt` is
  (`t^n+1 = t0 + (n+1) dt`, traced). The motion type is a registry resolved
  before tracing: `none` passes no pose, and the static path, its compiled
  code and its results are unchanged bitwise. Started from a steady
  solution at `theta_m`, the grid velocity jumps at `t = 0` (`theta_dot(0)
  = theta_0 omega`); a smooth ramp can be added later as another registry
  entry if the start-up transient matters.
- **2D and 3D, multi-block.** One code: `R` is 2x2 about z, or 3x3 about
  y in 3D; `M_f` is computed for the canvas faces of the atlas (ghost tiles
  included, from the same linearly extended nodes as their area vectors),
  so the multi-block canvas needs nothing new. Interfaces copy Cartesian
  velocities: in the body basis every block turns together, so a copy is
  still right.
- **Later physics on the same pieces.** The 2-DOF typical section makes
  `(h, theta)` and their rates a state advanced with the flow (the pose is
  an argument of the residual already). A gust by the field-velocity
  method (Parameswaran and Baeder, J. Aircraft 34 (1997) 131-133) is a
  prescribed velocity added to `w`. A deforming mesh (an elastic 3D wing)
  adds genuine ALE terms on top of the body basis: moving reference nodes,
  metrics recomputed in the step and swept-volume grid fluxes (the DGCL);
  the grid flux, face-frame flux and moving-wall conditions are the ones
  built here.
- **Case keys** (case.json, section `motion`): `type` (`none`,
  `pitch_plunge`), `pitch_mean_deg`, `pitch_amplitude_deg`,
  `plunge_amplitude` (grid length units), `reduced_frequency`
  `k = omega L / (2 U_inf)` with `L = domain.reference_length`, `pivot`
  (`[x, y]` or `[x, y, z]`, default the quarter chord), `phase_deg` (pitch
  ahead of plunge). The incidence the body sees is `freestream.alpha_deg +
  theta(t)`. In the solver's time unit `L/a_inf`, `omega = 2 k M / L`.
  A motion other than `none` needs `time_model` `implicit_unsteady`.
- **Verification and validation, in order.** (1) The law against its
  analytic derivatives; `M_f` cell sums zero to round-off on a 2D O-grid and
  a warped 3D block (the GCL at the metric level). (2) Free-stream
  preservation: a uniform stream on a grid pitching and plunging stays
  uniform to round-off over many BDF2 steps (the full residual, walls and
  far field included). (3) Galilean check: pure constant-velocity plunge
  equals the fixed grid at the freestream `V_inf - h_dot`. (4) Limiter
  `none`: the body-basis residual equals the residual on the moved grid to
  round-off. (5) BDF2 temporal order on a pitching airfoil. (6) Small
  amplitude, low Mach, against Theodorsen's lift and moment (Theodorsen,
  NACA Report 496 (1935)). (7) Validation: AGARD R-702 NACA 0012 pitching
  about the quarter chord (Landon, AGARD Report 702 (1982), dataset 3), as
  tabulated in open papers: CT1, M 0.6, `alpha = 2.89 + 2.41 sin(omega t)`
  deg, k 0.0808, Re 4.8e6; CT5, M 0.755, `alpha = 0.016 + 2.51 sin(omega
  t)` deg, k 0.0814, Re 5.5e6 (Euler is the usual comparison for CT5). The
  values are to be checked against the report before a validation case is
  committed, and the data's licence stated in its README.
- **Order of implementation**, a commit and its tests each: the motion law,
  its registry and the case section; the face moments `M_f` and the moved
  metrics (reference for test 4); the face-frame flux and the moving-wall
  and far-field conditions, with the pose an optional argument of the
  residual (tests 2-4); the wave speeds; the pose in the unsteady state and
  `make_time_stepper`, forces in wind axes, snapshots on the moved nodes
  (tests 5-6, then the motion is accepted by runs); the AGARD cases.
- **Built so far.** The law, its registry and the case section (a moving
  case is parsed, and refused by `make_time_stepper` until it is applied);
  `face_moments`, `moved_metrics` and the grid fluxes; the face-frame flux
  (`riemann.in_face_frame`); the moving-face conditions
  (`Conditions.face_velocity`); the residual at a pose (`make_residual(frame=)`),
  on one device, unswept, tested on a 2D grid. Still static under a
  `frame`: the local time step and the wave speeds of the implicit path.

- **Force-based stopping is the default** (`convergence.forces_tol` 1e-4,
  the gallery's settledness bar, applied to CL, CD and CM). On the M6 1.08M
  level from freestream it stops at 2540 steps with the forces within 3e-6 of
  the 3000-step values; 1e-5 did not stop within 3000 (the last-quarter
  window still holds the early drift). RANS residuals stall at
  round-off 10-11 orders down, and some cases at 2-3 (30P30N L1, NACA 0012
  at 0 deg) with the forces settled to six digits long before. On RAE 2822
  the run stops at 940 of 6000 steps with the 6000-step forces to every
  printed digit; on the M6 135k level at 1600, the same forces to six digits
  whatever the Krylov settings.
- **A frozen run stops as `stalled`, never `settled`.** When every step is
  rejected the state does not move, so the forces are flat and would pass
  the settledness test (a mis-started 1.08M M6 run stopped as settled after
  260 steps that way). A block whose residual is bitwise constant is no
  progress, whatever the equations.

- **Convergence is judged from the running peak.** Started from uniform
  freestream, the first residual is near zero (every cell away from the wall
  is in equilibrium), so normalising by it reports a residual that appears
  to grow through the transient.

## core/config.py

- **float64 only.** A float32 path existed and was removed. The 5.9x
  double-precision penalty on a 4 GB laptop card is real,
  but every verification gate must run in double: a suite that cannot tell a
  bug from round-off is no use, and no result was ever quoted from
  the single-precision path.
- **HLLC by default**: it resolves a stationary contact exactly and needs no
  entropy fix, so the scheme carries no tunable dissipation.
- **Krylov sizes.** The Arnoldi loop (solvers/krylov.py) runs to full length
  whether or not it has converged, testing only between restarts, so a large
  subspace is paid in full every step: small subspace (10), two restarts.
  Measured on an A100, every point cold: 30x3 settled RAE 2822 SA at 5 and 6
  degrees, where 10x2 stalled at 6000 steps (whole 2.31-7 degree set 210 s
  against 238 s), but ran NACA 0012 SA at 10 degrees, Clark-Y, the flat plate
  and NACA 0012 laminar 1.6-2.4x slower, and did not settle 30P30N in 8000
  steps (1537 s against 165 s); 20x2 lay between. Ending a cycle as soon as
  the tolerance is met (tried from Xavier Bertrand's branch) saved no steps
  on RAE 2822 and cost more per step; `krylov_tol` 0.06 took up to 5x more
  steps at 7 degrees. So 30x3 is a per-case setting for transonic incidence
  (docs/guide.md, Polars), not the default.
  Inexact Newton tolerance 1e-2 (Eisenstat and Walker, SIAM J. Sci. Comput.
  17 (1996)).
- **CFL ramp defaults.** Start at 10 (five times what the explicit path
  tolerates); growth capped at 1.3 per step and earned by the residual
  reduction; `cfl_max` is a backstop, not a tuning knob: the ramp settles at
  whatever the preconditioner sustains, limited in practice by
  `krylov_success`.

## numerics/riemann.py

- **Why HLLC.** Roe's scheme is shock-unstable on high-aspect-ratio cells, and
  the TMR grids reach such ratios at the shock foot: on 448x128 at M 0.8 the
  transonic shock never settled (CL oscillating 0.04-0.28), curable only by
  an entropy-fix coefficient large enough to bias CL by 16%. HLLC takes its
  dissipation from wave-speed estimates, has no vanishing eigenvalue, and
  needs no fix. On the O-grid at M 0.8, alpha 1.25, 128 squared, the two agree
  to three digits (CL 0.33567 vs 0.33585, CD 0.025711 vs 0.025698, observed
  orders 0.94/1.37 vs 0.92/1.33), so Roe stays as the independent check, 15%
  cheaper per iteration.
- **Contact resolution is required**: a slip wall has `vn = 0` along its
  length, so a flux that smears contacts smears exactly where CL and CD are
  computed. A Rusanov entry was built and removed for that reason.

## numerics/reconstruction.py, numerics/limiters.py

- **Raw index differences, not spacing-weighted gradients.** Limiting a
  gradient over the real cell spacings is the formally correct second-order
  form on a graded grid; it was built, measured and removed. On the strongly
  graded TMR C-grids it lost badly (transonic CL 0.1854 against 0.2461,
  oscillation 4.5x larger): the TVD region of a limiter depends on the spacing
  ratio and these limiters ignore it. On the mildly graded conformal O-grids
  it lost marginally, for no gain in order (CD 0.003103 against 0.002831 at
  128 squared, observed order 1.16 against 1.13). The weighted variant is in
  the git history.
- **Limiters take differences `(a, b)`, not ratios**: no 0/0 on a flat field,
  no guard epsilon. Every limiter must return exactly `a` at `a == b` (second
  order in smooth flow); this is unit-tested.
- **minmod vs van Albada.** On the explicit path on TMR's C-grids minmod held
  a transonic shock where van Albada reached 2.29 orders against minmod's
  4.39 (later confounded by those grids' own limit cycle). Van Albada came
  back for RAE 2822: smooth where active, close to the central
  slope in smooth flow. Van Leer is in the git history.
- **Venkatakrishnan is deliberately absent**: it is a smooth Barth-Jespersen
  for unstructured grids, not a slope-ratio limiter; fed `r = a/b` it returns
  `phi(1) = 3/4`, quietly losing second order.

## numerics/slabs.py (one case over several GPUs)

- **Explicit halo exchange for the stencils, automatic partitioning for the
  rest.** Left to XLA (GSPMD), the split step made one exchange per shifted
  array, ~1000 per step body: on the M6 1.08M grid, four A100s were 3.2x
  slower than one (all four GPUs talk over PCIe and the socket link, no
  NVLink). `block_residual` inside `shard_map`, each device taking `g` rows
  from either neighbour once per evaluation, brought it to 32 exchanges and
  four V100s 1.83x faster than one (2196 -> 1201 ms per step), a quarter of
  the memory each. The residual's stencils reach `g` cells, which is why
  `g` rows suffice and the unsplit edge padding reproduces the canvas ends.
- **No whole-canvas gather on a split canvas**: a flat gather of a split
  array is an all-gather (a copy of the state to every device). So the split
  atlas fills ghosts and face-average neighbours by gathering only the cells
  that move, and the line chains of a single 3D block are slices, run over
  every canvas row (ghost rows inert) so the split axis is never sliced. The
  unsplit atlas keeps the flat gathers: one code path each, same values.
- **Only the case's own grid is split**; grid-sequencing levels are small and
  run on one device (with the default allocator device 0 then keeps their
  memory: `XLA_PYTHON_CLIENT_ALLOCATOR=platform` for a sequenced split run).

## mesh/coarsen.py

- **Grid sequencing coarsens the case's own grid** (every other node, the
  segments' indices halved), so it needs no second grid file and works for
  generated, file and multi-block grids alike. Injection (each child takes its
  parent's value) is enough: from the settled 135k M6 level, the 1.08M level
  had its forces within 1e-4 of the 3000-step values for good from step 620,
  against 1760 from freestream. The canvas padding cells must keep the
  freestream start (a zero density there fails every step's physicality test).

## core/linalg.py

- **The line solve is block cyclic reduction**, Thomas kept as the reference
  in the tests. A Thomas sweep is `2L` dependent steps per application
  (`L` the chain length), each a small kernel: on an A100 the preconditioner
  was 89% of an RAE 2822 Newton step (121.7 against 13.6 ms with full-length
  GMRES). Odd-even reduction is `ceil(log2 L)` levels for about twice the
  flops: per apply 3.52 -> 0.136 ms on RAE 2822 (flow chains of 128), 2.08 ->
  0.24 ms on M6 135k, and still faster at 1.08M cells (4.81 -> 2.89 ms) once
  the power-of-two padding was dropped (with it, 1.08M was no faster).
  `lax.scan(unroll=8)` gave only 2-4x and was dropped.

## solvers/krylov.py

- **Right preconditioning.** On TMR's 112x32 C-grid at CFL 1000, ten
  left-preconditioned GMRES iterations returned a true residual 3.1x larger
  than they started with; ten right-preconditioned ones 0.47x (0.18x with the
  lines continued through the wake cut).

## derivatives.py, solvers/sensitivity.py

- **Defect correction, not Krylov, for the tangent solves.** On the
  converged `naca0012_laminar` and a 128x64 `clarky_sa`, GMRES on the exact
  second-order Jacobian, right-preconditioned by the line solves, stalls:
  GMRES(50) at 4.0e-4 (laminar) and 5.8e-3 (SA) relative residual, flat
  from 4000 iterations on; 800 unrestarted vectors 4.1e-3; GCROT(30, 20) and
  LGMRES 5e-3 and 2e-2 after 6200 products; an outer flexible GMRES around
  the Newton solve 3e-4. The system is consistent (`A^T r` of the stalled
  residual is not small) and its Ritz values have positive real parts
  (smallest 0.008): the line preconditioner, a first-order upwind Jacobian,
  does not see what the second-order one adds. Iterating the implicit
  solver's own Newton solve, `x <- x + G (b - A x)`, converges instead,
  about half an order every 50 steps: 1e-10 in ~1100 steps on SA. The
  derivatives then match central differences to 6e-7 (SA dCL/dalpha) and
  4e-6 (laminar).
- **No adjoint yet.** The transposed iteration, `lambda <- lambda + G^T
  (g - A^T lambda)` with `G^T` GMRES on the transposed Newton operator (the
  line preconditioner's transpose from `jax.linear_transpose`, exact), stalls
  at 0.62 for dCL/dU on the SA case after two steps: its inner GMRES makes no
  progress on residuals concentrated in the second wall cell. A linear `G`
  (the line solve alone, whose transpose would converge exactly as the
  tangent) diverges at CFL 20. Reverse mode also needs the face-gradient
  solve (numerics/gradients.py) guarded on degenerate canvas faces, whose
  `1/det` is masked forward but gives `0 * inf` backward.
- **A smooth limiter for derivatives.** `van_albada` cuts the slope to 0 at
  `a*b <= 0`, a kink in its derivative. On a transonic NACA 0012 (Euler,
  M 0.75, 2 deg, 96x48) the tangent then misses central differences by
  2e-3 in dCL/dalpha whatever the step; with the unclipped form
  (`van_albada_smooth`, `eps^2 = 1e-12`) by 5e-7 against differences
  extrapolated from 0.005 and 0.0025 deg (7.7e-5 at 0.01, all truncation).
- **Forces through one function.** `integrate_forces` converts
  `force_coefficients` (JAX, traceable in the freestream); against the
  NumPy sums it replaced, 1.1e-15 relative at most (2D, multi-body, 3D).

## mesh/atlas.py

- **Line chains stop at other blocks.** Continued through every interface,
  30P30N L1 ran 2.1x slower per step (chains of 190 cells instead of 66) for
  no convergence gain; only a block's own j-cut (the C-grid wake) is crossed.

## mesh/highlift.py, mesh/blocking.py (multi-element grids)

Measured on the 30P30N's elements at 150 wall cells per chord (75.9k cells
main + flap, 113k all three), quality as `tests/unit/test_highlift.py`
measures it.

- **One chain template, not three.** An O-layer's outer contour is rounded at
  every trailing edge (and the 30P30N's are blunt), so a cut leaving the nose
  tip meets the contour tangentially: blocks cannot be split there. The
  families are compositions per element pair: a slot block over the
  downstream element (left side the gap cut and the upstream base, top the
  upstream wake), a cove block (upstream lip to base, gap cut, downstream
  nose, mouth), a drop from every lip. Fill blocks have `j` from a wall where
  they touch one.
- **The gap is a side, never a chain member.** With the gap cut in the
  chain of one block over everything, 80 i-lines packed into the 0.005 gap
  ran up to the middle loop and Winslow's `psi` lost authority there (cells
  of 0.004-0.007 against 3e-4 wanted, 95x across the cut). As a side of both
  the cove and the slot it is 5-6x at worst, median 3.
- **Wakes are offsets of the slot's floor.** A Hermite wake from a slat's
  trailing edge cannot follow the main element's surface; the floor (the
  downstream contour and wake) offset node for node, by the gap growing 10 %
  per unit length, does, and gives the slot straight near-normal lines. The
  normals are smoothed over two offsets and the curve over one, then the
  nodes put back at their arc fractions (averaging alone slid them: 12.7x
  at the main element's base); unsmoothed, the flap's base creased the main
  wake (17-24x across it).
- **Connectors fixed, each block smoothed alone.** Smoothing all blocks at
  once with the connectors' nodes free (stencils across blocks) let corners
  collapse where three blocks meet (the slat cusp folded); anchoring the
  cuts' ends folded where anchored met free. Fixed Hermite cuts with spacing
  matched at their ends: no fold in any family.
- **Spacing control, iterated.** Thomas-Middlecoff `psi` interpolated from a
  block's sides ignores the layer it sits on (first cells 10-20x the layer's
  last step mid-block). `psi` from the heights wanted off the bottom and top
  (per j line, from its end nodes alone) fixed the medians; three
  GRAPE-style rounds (heights rescaled by sqrt(wanted/got)) brought the
  concave-corner peak from 26.6x to 22.8x and medians to 1.1-1.4; more
  rounds skewed the cove and slot (12 rounds: 11 deg) and cost 100 s.
- **Near-wall layer.** Hyperbolic marching folds into a concave corner
  (the main element's cove step) at any thickness above about a wall cell:
  its smoothing is raised 31x there, ramped from zero at the wall so the
  first steps stay normal; a residual fold halves the thickness round it and
  marches again. A sharp convex corner (the slat cusp, 18 deg) twisted its
  first cells until the corner's two neighbours were placed equally far
  (the step is normal to the chord through them). The march's smoothing at
  the wall tilted the first step 5-8 deg on the slat and main noses; from
  zero at the wall (except within two nodes of a convex corner, whose fan
  needs it) the wall is orthogonal to 0.05 deg. The first cell is
  re-marched until within 1 % of the wall spacing (up to 6 passes; the
  marching's area smoothing moved it 3-12 %).
- **Sharp trailing edges.** A sharp trailing edge is the layer's seam node:
  the convex-corner test (heading jumps, unwrapped) missed it, the wall got
  no smoothing there and the layer folded, then was thinned to the floor
  and refused (every sharp main element with a flap). Turning is taken from
  each node's two edges instead, and the edge's two neighbours placed equally
  far, as at the slat cusp. NACA-based sections then build at 22-38 deg.
- **Targets not met yet.** Smallest angle 20 deg: 17.4 deg at the
  main element's concave cove corner (one layer cell), 12.9 deg where the
  cove narrows into the flap gap (66 cells), 16.4 deg where the slot's left
  side turns from the gap cut onto the upstream base. Interface growth 1.3:
  22.8x at the concave corner (the layer is thinned there and the cove's
  lines fan), 5-7x round the gap; medians 1.1-1.4. Tried and dropped:
  splitting the cove at its corner (to the downstream nose in proportion, or
  at its nearest point: slivers of 0.1-7.5 deg), and starting the slot where
  the channel narrows to three gaps (its left side then ran along the
  ceiling, parallel to its floor, and folded).

## 3D

- **Face vectors from the diagonals' cross product**, `S = (x_c - x_a) x
  (x_d - x_b) / 2`: the vector area of every surface the face's edges bound,
  so a cell's six vectors sum to zero exactly on warped faces and a
  collapsed face (a pole) is exactly zero. Volumes `(1/3) sum S . x_f`
  equal the trilinear hexahedron's (tested against Gauss quadrature).
- **Face gradients: the 2D diamond generalized** (centre-to-centre vector
  plus the face's two diagonals, node values and positions both averaged
  from the 8 surrounding centres), not Green-Gauss on a dual cell: exact
  for linear fields on any hexahedra, the same property and code as 2D.
- **The pole is an interface**, `i_min` facing itself half a turn round the
  O seam: the ghost across the axis is the diametrically opposite cell. Its
  faces have zero area, so it only feeds slopes and gradients.
- **Plane-reflection ghosts on skewed cells** (walls, symmetry; 2D and 3D):
  the face state is off by O(h tan theta) on a cell skewed by theta, an
  O(1) local truncation error. Measured with the 3D MMS on a warped cube:
  first order in the solution with Dirichlet ghosts placed that way, second
  order with ghosts at the cells of linearly extrapolated nodes (a point
  reflection through the face midpoint). Kept for the physical conditions
  (standard; the M6 wall is within 2 deg of orthogonal except at the sharp
  trailing edge and the leading-edge seam); the MMS uses the latter.
- **3D incidence is in x-z, span y** (TMR's wing grids): `freestream_primitive(flow, 3)`
  is `M (cos a, 0, sin a)`; a 2D grid extruded in z needs the freestream
  passed explicitly (tests/verification/test_extruded.py does).

## Multi-block 3D (mesh/assemble3d.py, mesh/atlas3d.py)

- **Interfaces from the geometry, orientation from the corners.** Each
  boundary quad is matched to the one whose four corners coincide under one
  of the eight orientations of a quadrilateral (KD-tree on centroids,
  tolerance 5% of the shorter of the face's shortest edge and its cell's
  width, as in 2D). The orientation gives `axes` and `flip` of the
  `InterfaceRect`, so a one-cell-wide interface is oriented too, and partial
  faces and C-cuts come out of the same code. The CGNS `Transform` is not
  read; the file's 1-to-1 ranges only cross-check the matching.
- **Blocks keep the file's index order.** The wall-normal index is chosen in
  the atlas (`line_axis`: the normal of the wall faces, else of the
  far-field faces), where the conditions are known; the preconditioner's
  links index the canvas faces of all families concatenated. Transposing
  blocks on reading would have needed the conditions at assembly time.
- **Fill order per block, wall-normal pair first.** A ghost between two
  physical sides is filled by one condition applied to the other's ghost,
  and its centre reflected through two planes; two reflections commute only
  for orthogonal planes. With the stages in fixed index order (`j, i, k`), a
  re-indexed M6 split differed from the single block by 5e-4 (laminar) at
  the wall-symmetry edge; with the wall pair first, then by 4e-7 at the far
  field of the outer blocks (no wall: still `j` of their own frame); with the
  far-field normal as their line axis, 4e-15. Corners between two physical
  sides that are both off the line axis (e.g. symmetry and inflow) still
  depend on the index order: none of the grids here has one.
- **Repeated fill passes.** A stage extends each side over the ghosts of the
  stages before it, reading the partner's ghosts there. Across an interface
  that maps my `k` to its `i`, that partner ghost belongs to the same stage
  and is not filled yet. The three stages are repeated until a pass reads
  filled cells only, found once in NumPy (`_passes`): 1 pass for a single
  block (bitwise as before), 2 for the CRM grid and the permuted M6 splits.
  The edge ghosts round a vertex of three blocks become copies of one of
  them, value and centre together, so the diamond gradients stay exact for
  linear fields there (tests/verification/test_irregular3d.py).
- **Packing**: tiles in the plane of two canvas axes (the 2D `_pack`), as
  deep as the deepest along the third, choosing the axis that gives the
  smallest canvas. CRM: 1.70x the cells at 450k, 1.41x at 3.6M (ghost rings
  and gaps). A better packer only if memory requires it.
- **Measured (CPU)**: CRM 450k, assembly 7 s, atlas plans 14 s, freestream
  residual 1e-13 off the wall.
- **CRM 450k, `max_relative_update` off** (`adodg_crm_wing`). With the M6's
  0.2 the run reached `max_iters` (6000 steps) at 1.2 orders, the forces
  still drifting: the CFL never left its starting 10. GMRES was not the
  cause (linear reduction 0.001 at CFL 10, against 0.5 to succeed); the
  global relaxation was: omega = 0.04 every step, set by nu~ in ten cells
  of the first layers at the wing tip's trailing edge (an odd-even
  checkerboard there, the smallest and most skewed cells of the grid), and
  the CFL grows only on omega = 1. Copying the three-block edge ghosts from
  another neighbour left the residual there unchanged to five digits: not
  the vertex treatment. Without the bound the same case settles in 2940
  steps (3.95 orders): CL 0.502865, CD 0.022494. A bound applied per cell
  (or to the SA row alone) would keep both; a solver change, not made.
- **Memory**: 9.7 GB on one A100 for the CRM 450k canvas (0.77M cells),
  12.6 kB per canvas cell (nvidia-smi's peak, preallocation off; the M6's
  7.8 kB was XLA's compile-time estimate of temporaries, a different
  measure). The 3.6M level's canvas (5.07M cells) would need ~64 GB.
