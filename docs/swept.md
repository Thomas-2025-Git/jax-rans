# A swept wing section (2.5D)

One station of a swept wing, computed as an **infinite swept wing**: the
section is the same all along the sweep line, so nothing varies along it.
The grid is an ordinary 2D grid; the flow has three velocity components, and
the boundary layer carries the spanwise flow (crossflow, spanwise skin
friction). It does not capture taper, the root or the tip: it suits a
station well inside the span of a moderately tapered wing.

## 1. A worked case: a wing station from a streamwise cut

A transport wing flies at **Mach 0.78**, its quarter-chord line swept
**25 degrees**. You cut a station **parallel to the flight direction** (a
streamwise section, as wings are usually defined); its streamwise chord is
**4 m**, the aircraft cruises at **11,000 m**.

### The case files

```json
{
    "general":    {"case_name": "wing_station"},
    "domain":     {"grid": "c_grid", "airfoil": "my_section.dat",
                   "cells_airfoil": 256, "cells_wake": 64, "cells_normal": 96, "wall_spacing": 1.25e-6},
    "freestream": {"mach": 0.78, "alpha_deg": 2.0, "sweep_deg": 25.0,
                   "altitude_m": 11000, "length_unit_m": 4.0},
    "turbulence": {"model": "sa_noft2"}
}
```

```json
{
    "convective_fluxes": {"limiter": "van_albada"},
    "implicit":          {"max_relative_update": 0.2},
    "convergence":       {"max_iters": 8000, "grid_sequencing": 1}
}
```

- `my_section.dat` is the streamwise cut, as is: it is scaled to a
  streamwise chord of 1. No `section` key: the default, `streamwise`, says
  the coordinates are streamwise.
- `mach` and `alpha_deg` are the **flight values**: the Mach number of the
  whole velocity and the angle of attack measured streamwise. Do not
  decompose them yourself.
- The Reynolds number is computed from the standard atmosphere and
  Sutherland's law (T 216.65 K, p 22,632 Pa, V 230 m/s): **Re 2.36e7 on the
  4 m streamwise chord** (section 2 explains which Reynolds number this is).
- `wall_spacing` 1.25e-6 puts the first cell at `y+` about 1 at that
  Reynolds number: `jaxrans mesh` estimates it and suggests a value.

```bash
jaxrans mesh wing_station      # the freestream in physical units, the grid, y+
jaxrans run  wing_station
```

### What the solver does with it

1. **The section normal to the sweep line.** The grid is generated round the
   streamwise section, then every `x` is multiplied by `cos 25 = 0.906`: the
   thickness stays, the chord shrinks, so a 12 % streamwise section is 13.2 %
   thick normal to the sweep line. The flow is solved on that compressed
   grid.
2. **The freestream split.** In the grid's frame (`x` along the normal
   chord, `y` up, `z` along the sweep line):

       V = M (cos(alpha) cos(sweep),  sin(alpha),  cos(alpha) sin(sweep))

   At Mach 0.78 and 2 degrees the section sees an **in-plane flow at Mach
   0.707 and 2.21 degrees** (the header prints the in-plane Mach number),
   plus a uniform spanwise flow at Mach 0.33 along the sweep line. The
   in-plane Mach number is what sweep buys: the shock is that of Mach 0.707,
   not 0.78.
3. **The solution.** The 3D equations with every derivative along `z` zero:
   the spanwise momentum is a fifth unknown, so the boundary layer develops
   its crossflow.
4. **The results, back in the flight frame**: the force coefficients of the
   streamwise section, and the wall pressure at streamwise positions
   (section 4).

### Choosing the incidence

A station of a real wing does not see the aircraft's angle of attack: twist
and the downwash of the rest of the wing change it. Take the station's
effective incidence from a lifting-line or vortex-lattice model of the
planform, or run a small polar and pick the angle that gives the section
lift you expect there:

```bash
jaxrans sweep wing_station --alpha 0 4 0.5
```

## 2. The inputs

| key | meaning |
|---|---|
| `freestream.sweep_deg` | the sweep angle, degrees; any 2D case becomes 2.5D with it. `0` runs the 2.5D path without sweep (the 2D solution, a zero spanwise velocity) |
| `freestream.mach` | the Mach number of the **whole** freestream velocity |
| `freestream.alpha_deg` | the incidence **in the streamwise plane** |
| `domain.section` | which section the coordinates (or grid file) are: `streamwise` (default) or `normal` to the sweep line |
| `domain.reference_length`, `domain.moment_centre` | in streamwise units, as for the wing (default 1 and the quarter chord) |

**`section`.** `streamwise`: the solver scales `x` by `cos(sweep)` to get the
normal section. `normal`: the coordinates are used as given, for a section
already defined normal to the sweep line (some swept-wing theory and test
cases are).

**The Reynolds number.** Give the flight Reynolds number **as it is
usually quoted: on the streamwise chord and the full flight speed**,
`Re = rho V c / mu`. **Do not divide it by `cos(sweep)`**: the solver applies
the sweep itself. Per unit length of the grid, as always: with a streamwise
chord of 1 it is the streamwise-chord Reynolds number. Three ways, as for
any case ([setting up a case](case-setup.md)):

| you know | give |
|---|---|
| the Reynolds number | `"reynolds": 2.36e7, "temperature_K": 216.65` |
| the altitude | `"altitude_m": 11000, "length_unit_m": 4.0` (the streamwise chord in m) |
| pressure and temperature | `"pressure_Pa": 22632, "temperature_K": 216.65, "length_unit_m": 4.0` |

Give the temperature with `reynolds`: it sets the viscosity law, and the
default (288.15 K) is wrong at cruise altitude.

The only conversion: a Reynolds number defined **on the normal section**
(the chord normal to the sweep line and the velocity normal to it) is
`Re_normal = Re cos^2(sweep)`; give `reynolds = Re_normal / cos^2(sweep)`
(divide by 0.821 at 25 degrees). If you are not sure, yours is the
streamwise one.

**The far field** needs the Mach number in the plane of the grid,
`M sqrt(cos^2(alpha) cos^2(sweep) + sin^2(alpha))`, below 1: a supersonic
flight Mach number over a subsonic leading edge is accepted. Both far-field
models (`freestream`, `point_vortex`) work.

## 3. Grid and numerics

As for a 2D airfoil ([your own airfoil](own-airfoil.md),
[good practice](good-practice.md)), with two points:

- The grid is generated on the **streamwise** section, with `cells_airfoil`,
  `wall_spacing` and the other spacings as you give them (in streamwise
  chords), then compressed along `x` by `cos(sweep)`: spacings along the
  chord shrink by that factor, those across it (the wall spacing over most
  of the airfoil) do not. `jaxrans mesh` reports the compressed grid.
- The `y+` estimate uses the Reynolds number above; check the real one in
  `surface.dat` (`YPlus`) after the run.

**Measured** (SA, Re 3e7, M 0.843 at 30 degrees of sweep, every case from
the freestream): the RAE 2822, the VR-15 (closed and blunt) and a NACA 0012
with a blunt trailing edge all settled, in 1400 to 7600 iterations; one level
of `grid_sequencing` made the two slowest 1.4 and 1.7 times faster.

## 4. The results

Everything is in the **flight frame** (`X` streamwise, `Y` up, `S` along the
span), **per unit span**:

| output | what it is |
|---|---|
| `CL`, `CD` | lift normal to the freestream in the `X`-`Y` plane, drag along it, over the **whole** freestream dynamic pressure times `reference_length` |
| `CM` | about `moment_centre`, in streamwise coordinates, nose-up positive (pressure only, as in 2D) |
| `CY` | the spanwise force: pressure acts normal to the swept generators, so it has a spanwise part, and friction adds to it |
| `surface.dat` | `X` in the normal section, `X_Streamwise` (`x / cos(sweep)`, the station's streamwise position), `CoefPressure`, `CoefFriction` along the chord and `CoefFrictionZ` along the sweep line, all over the whole dynamic pressure |
| `volume.cgns` | the fields of the normal section, with `VelocityZ`, the spanwise velocity |

With a streamwise section of unit chord, `CL`, `CD` and `CM` are the wing's
**sectional coefficients** at that station, and `CoefPressure` against
`X_Streamwise` compares directly with a 3D wing's Cp at the station.

**Do not compare them with the 2D coefficients of the normal section.** By
simple sweep theory, a streamwise section's lift coefficient is about
`cos^2(sweep)` times the 2D one of the normal section at the in-plane Mach
number and incidence: the same pressures, over a larger dynamic pressure.

## 5. The repository example

`examples/rae2822_swept_sa` takes the RAE 2822 as the section **normal** to
a 30-degree sweep line (`"section": "normal"`), at Mach 0.842 and 2 degrees:
the in-plane flow is then exactly the 2D AGARD case 6 (Mach 0.729, 2.31
degrees), which makes it easy to check against 2D. On one V100:

```
flow     Mach 0.842, alpha 2 deg, sweep 30 deg (in-plane Mach 0.7293), sa_noft2
         Re 6.5e+06 per grid unit (given), T 255.56 K, speed of sound 320.5 m/s, velocity 269.8 m/s
...
result   settled after 680 iterations, residual peak 2.570574e-04 -> 1.947095e-08 (4.12 orders from peak)
         CL = +0.615906   CD = +0.011509 (friction +0.006341)   CM = -0.110218   CY = +0.009316
time     39.7 s, compile ~26.7 s, 19.09 ms/iteration
```

Here the unit chord is the normal one, so the coefficients are per unit
normal chord: `CL` is about `cos(sweep)` times the 2D value, 0.721 x 0.866 =
0.624 against 0.616 computed (viscous effects differ with the spanwise
flow). For a wing defined by streamwise sections, use section 1 instead.

## 6. What was checked

- Against the 3D operator on a periodic extrusion of the section: to 1e-11,
  every model (Euler, laminar, SA, SA-QCR).
- Inviscid, converged and transonic, against the 2D solution at the in-plane
  Mach number: to 4e-13.
- Unswept 2D and 3D results unchanged.

## 7. Sweeps, restarts, derivatives

Polars and Mach sweeps (`jaxrans sweep`) and `--restart` work as in 2D, at a
fixed sweep angle; the sweep angle itself is not swept. Derivatives
(`jaxrans.sensitivity`) are in `alpha` and `mach`, at fixed sweep.

## 8. Limits

- An infinite wing: no taper, root or tip effects; the station's effective
  incidence comes from you.
- Fully turbulent (SA, SA-QCR): no crossflow transition.
- 2D grids only.
