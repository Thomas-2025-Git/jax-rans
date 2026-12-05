# Boundary conditions

Every boundary face of the grid belongs to a **patch**, a name such as
`wall` or `farfield`. The case gives each patch a **condition** in its
`boundary_conditions` section. A patch the case does not name takes the
default for its name (table below), so most cases need no
`boundary_conditions` section at all.

```json
"boundary_conditions": {
    "wall":     {"type": "no_slip_wall"},
    "farfield": {"type": "far_field", "model": "point_vortex"}
}
```

## The conditions

| condition | imposes | use it for | default for the patch named |
|---|---|---|---|
| `no_slip_wall` | zero velocity, no heat flux (adiabatic) | solid walls, viscous flow | `wall` (viscous case) |
| `slip_wall` | no flow through the wall; the flow slides along it | solid walls, inviscid flow | `wall` (inviscid case) |
| `far_field` | the freestream, entering or leaving by characteristics (Riemann invariants) | the outer boundary round a body | `farfield` |
| `symmetry` | mirror plane | the root plane of a half wing | `symmetry` |
| `inflow_total` | freestream total pressure and total temperature, in the freestream direction | the inlet of a duct or tunnel | `inflow` |
| `outflow_static` | freestream static pressure | the outlet of a duct or tunnel | `outflow` |

A `far_field` patch may add `"model": "point_vortex"`. This adds to the
freestream the compressible vortex of the current lift, centred at the
quarter chord of the longest body. Use it when the outer boundary is closer
than about 100 chords, which is common with grids from files. One model
applies to the whole case.

The freestream must be subsonic. For a swept case, this means the Mach
number in the grid's plane.

## Patch names of the generated grids

| grid (`domain.grid`) | patches |
|---|---|
| `o_grid` | `wall` (the airfoil), `farfield` (the outer circle) |
| `c_grid` | `wall` (the airfoil, and a blunt trailing edge's base), `farfield` (the outer C and the outflow plane) |
| `multi_element` | `wall` (every element), `farfield` |

The wake cut of a C-grid and the seam of an O-grid are interfaces, not
patches. The solver connects the cells on both sides.

## Patches of a grid read from a file

- **CGNS.** Each `BC_t` gives its patch name: its family name if it has one,
  otherwise its CGNS type (`BCWall*` becomes `wall`, `BCFarfield` becomes
  `farfield`, `BCSymmetryPlane` becomes `symmetry`, inflow and outflow types
  become `inflow` and `outflow`), otherwise the node's name. Faces shared by
  two blocks are matched automatically.
- **Plot3D.** The format has no boundary information. Faces shared by two
  blocks are found by matching nodes. Every other face is named by
  `domain.patches`: rules with a bounding box, first match wins. A face no
  rule matches is named by the loop it lies on in 2D (`wall` round a body,
  `farfield` for the outer boundary); in 3D it is an error, so end the rules
  with one without bounds ([a 3D wing](wing-3d.md)).

```json
"patches": [
    {"name": "symmetry", "y_max": 1e-9},
    {"name": "farfield"}
]
```

`jaxrans mesh CASE` prints every patch with its condition and number of
faces, and writes `grid.cgns`. In ParaView, *Load Boundary Patches* shows each
patch so you can check where it lies. Always check this on a new grid before
solving.

## Common mistakes

| symptom | likely cause |
|---|---|
| `a patch the grid does not have` | a name in `boundary_conditions` that the grid does not use; the error lists the grid's patches |
| lift drifts with the far-field distance | outer boundary nearer than about 50 chords without `point_vortex` |
| flow leaks through a wall | a wall face matched no rule and was taken as `farfield`; check the patches with `jaxrans mesh` |
| `no_slip_wall in an inviscid case` | a no-slip wall without `freestream.reynolds` |
