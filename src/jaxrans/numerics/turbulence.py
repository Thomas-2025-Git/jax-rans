"""Discretization of a turbulence model's equations: the residual rows after
the mean flow.

Works on the primitive state with one ghost layer, ``(d+2+n, *(shape+2))``,
whose last ``n`` rows are the model's ``phi`` (core/state.py,
physics/turbulence_model.py), and returns those rows' residual, scaled
likewise. In finite-volume form, for cell ``c`` of volume ``V`` (an area in
2D) and row ``r``,

    R_c = sum_f [ mdot_f phi_up  -  D_r,f  grad(phi_r)_f . S_f ]  -  V S_r

with the model's diffusion coefficients ``D`` and sources ``S`` (for
Spalart-Allmaras, ``(mu + rho nu~ f_n) / sigma`` and
``rho [P - D + (c_b2 / sigma) |grad nu~|^2] / nu_inf``).

* **Convection**, first-order upwind on the mean flow's numerical mass flux
  ``mdot_f`` (row 0 of the Riemann flux), the standard choice for the
  turbulence variables: it keeps them bounded, and transport of ``rho phi``
  stays conservative because the same mass flux carries the mean flow.
* **Diffusion**, through the face gradients the viscous flux already uses, with
  the coefficient at the face from the face-averaged state.
* **Source**, at the cell, with the velocity and ``phi`` gradients from
  Green-Gauss over face-averaged values.

The model is evaluated pointwise, at faces as at cells
(``turbulence_model.Local``): a face's wall distance is the mean of its two
cells', the wall distance carrying one ghost layer like the state (partner
cells across interfaces, the cell itself across a boundary). On a wall the ghost of an odd
row is the negative of the cell's (numerics/boundary.py), so the face value
is exactly zero, as is the face eddy viscosity built from it.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ..core import constants
from ..core.state import RHO, Rows, dot
from ..mesh.block import Grid
from ..physics import navier_stokes
from ..physics.navier_stokes import Viscosity
from ..physics.turbulence_model import Local, TurbulenceModel, vorticity_magnitude  # noqa: F401


def interior_index(p1: Array, dim: int, axis: int | None = None, offset: int = 1) -> tuple:
    """Index of ``p1 (..., *(shape+2))`` without its ghost layer, except along
    ``axis``, where it takes ``n + 1`` cells from ``offset`` (0: the cells
    before each face, 1: after)."""
    lead = (slice(None),) * (p1.ndim - dim)
    index = [slice(1, -1)] * dim
    if axis is not None:
        index[axis] = slice(offset, p1.shape[p1.ndim - dim + axis] - 1 + offset)
    return lead + tuple(index)


def face_averages(p1: Array, dim: int) -> tuple[Array, ...]:
    """Mean of the two cells either side of every face, per family:
    ``(..., *face shape)``, from ``p1`` with one ghost layer."""
    return tuple(0.5 * (p1[interior_index(p1, dim, a, 0)] + p1[interior_index(p1, dim, a, 1)])
                 for a in range(dim))


def divergence(fluxes: tuple[Array, ...]) -> Array:
    """``sum_families (F[next face] - F[this face])``: the net outflow of each
    cell, from per-family face fields (the last ``d`` axes)."""
    dim = len(fluxes)
    total = None
    for a, f in enumerate(fluxes):
        axis = f.ndim - dim + a
        lo, hi = [slice(None)] * f.ndim, [slice(None)] * f.ndim
        lo[axis], hi[axis] = slice(0, -1), slice(1, None)
        diff = f[tuple(hi)] - f[tuple(lo)]
        total = diff if total is None else total + diff
    return total


def green_gauss(phi_faces: tuple[Array, ...], grid: Grid) -> Array:
    """Cell gradient ``(1/V) sum_f phi_f S_f`` from face values, one row per
    vector component, ``(components, ..., *shape)`` (the spanwise row of a
    swept flow's grid is zero: its faces have no spanwise component)."""
    return jnp.stack([divergence(tuple(phi * s[c] for phi, s in zip(phi_faces, grid.faces))) / grid.volume
                      for c in range(grid.components)])


def local_state(q: Array, viscosity: Viscosity, gamma: float, components: int, grad_v: Array | None = None,
                grad_phi: Array | None = None, distance: Array | None = None) -> Local:
    """What a model is evaluated at, from a primitive state ``(d+2+n, ...)``."""
    mu = viscosity(navier_stokes.temperature(q, gamma, components))
    return Local(q[RHO], q[Rows(components).turbulence], mu, grad_v, grad_phi, distance)


def face_distances(distance: Array | None, dim: int) -> tuple[Array | None, ...]:
    """The wall distance on every face family, from the cells' with one ghost
    layer, ``shape + 2``."""
    return (None,) * dim if distance is None else face_averages(distance, dim)


def face_eddy_viscosity(
    p1: Array, viscosity: Viscosity, gamma: float, model: TurbulenceModel, dim: int,
    components: int | None = None, grads: tuple[Array, ...] | None = None, distance: Array | None = None,
) -> tuple[Array, ...]:
    """``mu_t`` on every face family from the face-averaged state; ``dim``
    index axes, ``components`` velocity rows (default ``dim``). ``grads``
    (``gradients.face_gradients`` of velocity, temperature and ``phi``) and
    the wall ``distance`` (one ghost layer) are for the models that use them."""
    nv = dim if components is None else components
    all_grads = (None,) * dim if grads is None else grads

    def at(face, G, d):
        if G is None:
            return model.eddy_viscosity(local_state(face, viscosity, gamma, nv, distance=d))
        return model.eddy_viscosity(local_state(face, viscosity, gamma, nv, G[:, :nv], G[:, nv + 1:], d))

    return tuple(at(face, G, d) for face, G, d
                 in zip(face_averages(p1, dim), all_grads, face_distances(distance, dim)))


def velocity_gradient(p1: Array, grid: Grid) -> Array:
    """``g[b, a] = d v_a / d x_b`` per cell, by Green-Gauss over face-averaged velocities."""
    velocity = p1[Rows(grid.components).velocity]
    return green_gauss(face_averages(velocity, grid.dim), grid)


def vorticity(p1: Array, grid: Grid) -> Array:
    """Vorticity magnitude per cell."""
    return vorticity_magnitude(velocity_gradient(p1, grid))


def turbulence_residual(
    p1: Array,
    mass: tuple[Array, ...],
    grads: tuple[Array, ...],
    mu_t: tuple[Array, ...],
    grid: Grid,
    viscosity: Viscosity,
    gamma: float,
    model: TurbulenceModel,
    distance: Array,
) -> Array:
    """The model's residual rows, ``(n, *shape)``, from ``p1`` (one ghost
    layer), every face's mass flux, face gradients ``(d, d+1+n, *face shape)``
    (velocity, temperature, ``phi``) and eddy viscosity, and the wall distance
    with one ghost layer."""
    dim, nv = grid.dim, grid.components
    phi = p1[Rows(nv).turbulence]

    def face_flux(a, mass_f, face, G, eddy, s, d):
        left = phi[interior_index(phi, dim, a, 0)]
        right = phi[interior_index(phi, dim, a, 1)]
        upwind = jnp.where(mass_f > 0.0, left, right)
        coefficient = model.diffusion(local_state(face, viscosity, gamma, nv, G[:, :nv], G[:, nv + 1:], d), eddy)
        normal = jnp.stack([dot(G[:, nv + 1 + r], s) for r in range(model.n_rows)])
        return mass_f * upwind - coefficient * normal

    fluxes = tuple(face_flux(a, *terms) for a, terms in enumerate(zip(
        mass, face_averages(p1, dim), grads, mu_t, grid.faces, face_distances(distance, dim))))

    cell = p1[interior_index(p1, dim)]
    grad_phi = green_gauss(face_averages(phi, dim), grid)
    at = local_state(cell, viscosity, gamma, nv, velocity_gradient(p1, grid), grad_phi,
                     distance[interior_index(distance, dim)])
    return divergence(fluxes) - model.source(at) * grid.volume


def turbulent_conductivity(mu_t: Array, gamma: float) -> Array:
    """The eddy part of the heat-flux coefficient, ``mu_t / (Pr_t (gamma - 1))``."""
    return navier_stokes.conductivity(mu_t, gamma, constants.PRANDTL_TURBULENT)
