"""The residual ``R(U)`` of the Euler, Navier-Stokes and RANS equations,
in 2D and 3D.

For cell ``c`` of volume ``V_c`` (an area in 2D), with face area vectors ``S``
(mesh/block.py), the semi-discrete system is ``V_c dU_c/dt = -R_c`` with

    R_c = sum_faces (F_num - F_v) . S  -  V_c S_c

the last term the turbulence model's source (numerics/turbulence.py). Everything runs on an
atlas canvas (mesh/atlas.py): ghosts filled, the single-block assembly applied
once, the result kept on interior cells. The dimension is the grid's: ``dim``
index axes, ``components`` entries per vector (velocity rows, face vectors),
3 on the 2D grid of a swept flow (``mesh.atlas.lift_atlas``), where the face
vectors and gradients have a zero spanwise component and the spanwise
velocity is carried as a third component with no derivative along it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable

import jax.numpy as jnp
from jax import Array

from ..core import constants
from ..core.config import FlowConditions, NumericsConfig
from ..core.state import (
    RHO, Rows, conservative_to_primitive, dot, freestream_primitive, magnitude,
    primitive_to_conservative, split, stack_primitive,
)
from ..mesh.atlas import Atlas, build_atlas, lift_atlas
from ..mesh.block import Grid
from ..mesh.mesh import wall_distance
from ..physics import euler, navier_stokes
from ..physics.navier_stokes import Viscosity
from ..physics.turbulence_model import Local, TurbulenceModel
from ..physics.turbulence_registry import turbulence_model
from . import boundary as bc
from . import gradients, reconstruction, turbulence
from .limiters import get_limiter
from .riemann import get_flux
from .slabs import SlabAtlas, fill_ghosts as slab_fill_ghosts, slab_stencil


def primitive_from_conservative(U: Array, gamma: float, dim: int) -> Array:
    """``(rho, V, p[, phi])`` from ``(rho, rho V, E[, rho phi])``, ``phi`` the
    turbulence rows."""
    q = stack_primitive(*conservative_to_primitive(U, gamma, dim))
    if U.shape[0] == Rows(dim).n_flow:
        return q
    return jnp.concatenate([q, U[Rows(dim).turbulence] / U[RHO]], axis=0)


def block_residual(
    padded: Array, grid: Grid, centres: Array | None, distance: Array | None, *,
    flux: Callable, limiter: Callable, gamma: float, n_ghost: int, first_order: bool,
    viscosity: Viscosity | None, model: TurbulenceModel | None, kappa: float = 0.0,
) -> Array:
    """Net flux of every cell of ``grid`` from its ghosted primitive state
    ``(nvar, *(shape + 2g))``; ``centres`` (cell centres with one ghost
    layer, ``(d, *(shape + 2))``) are needed when viscous, ``distance`` (to
    the wall, one ghost layer too) with a turbulence model."""
    dim, shape, nv = grid.dim, grid.shape, grid.components
    rows = Rows(nv)
    flow_rows = padded[:rows.n_flow]

    def reconstruct(axis: int) -> tuple[Array, Array]:
        if first_order:
            return reconstruction.first_order_faces(flow_rows, n_ghost, shape, axis)
        return reconstruction.face_states(flow_rows, n_ghost, shape, limiter, axis, kappa)

    fluxes = [flux(*reconstruct(a), s, gamma) for a, s in enumerate(grid.faces)]   # (d+2, *face shape)
    turbulent = None
    if viscosity is not None:
        g = n_ghost - 1
        p1 = padded[(slice(None),) + (slice(g, -g),) * dim]
        if model is None:
            visc = viscous_fluxes(p1, grid, viscosity, gamma, centres=centres)
        else:
            phi = jnp.concatenate([p1[rows.velocity], navier_stokes.temperature(p1, gamma, nv)[None],
                                   p1[rows.turbulence]])
            grads = gradients.pad_directions(gradients.face_gradients(phi, centres), nv)
            mu_t = turbulence.face_eddy_viscosity(p1, viscosity, gamma, model, dim, nv, grads, distance)
            visc = viscous_fluxes(p1, grid, viscosity, gamma, mu_t, grads, extra_stress=model.extra_stress)
            turbulent = turbulence.turbulence_residual(
                p1, tuple(f[0] for f in fluxes), grads, mu_t, grid, viscosity, gamma, model, distance,
            )
        fluxes = [f - v for f, v in zip(fluxes, visc)]

    flow = turbulence.divergence(tuple(fluxes))
    return flow if turbulent is None else jnp.concatenate([flow, turbulent], axis=0)


def viscous_fluxes(
    q: Array, grid: Grid, viscosity: Viscosity, gamma: float,
    mu_t: tuple[Array, ...] | None = None, grads=None, centres: Array | None = None,
    extra_stress: Callable[[Array, Array], Array | None] | None = None,
) -> tuple[Array, ...]:
    """``F_v . S`` on every face family from primitives with one ghost layer,
    ``(d+2, *(shape+2))``; ``mu_t`` adds the eddy viscosity (and, over ``Pr_t``,
    conductivity), and ``extra_stress(grad_v, mu_t)`` a model's addition to
    the Boussinesq stress (``TurbulenceModel.extra_stress``). Face velocity and temperature are two-cell means, so a
    no-slip wall's face velocity is exactly zero, and its heat flux zero to
    round-off (the ghost centre is the reflected cell centre)."""
    dim, nv = grid.dim, grid.components
    rows = Rows(nv)
    if grads is None:
        phi = jnp.concatenate([q[rows.velocity], navier_stokes.temperature(q, gamma, nv)[None]])
        grads = gradients.pad_directions(gradients.face_gradients(phi, centres), nv)
    eddies = (None,) * dim if mu_t is None else mu_t

    def flux(a, grad, s, eddy):
        left = q[turbulence.interior_index(q, dim, a, 0)]
        right = q[turbulence.interior_index(q, dim, a, 1)]
        velocity = 0.5 * (left[rows.velocity] + right[rows.velocity])
        T = 0.5 * (navier_stokes.temperature(left, gamma, nv) + navier_stokes.temperature(right, gamma, nv))
        mu = viscosity(T)
        k = navier_stokes.conductivity(mu, gamma, constants.PRANDTL_LAMINAR)
        if eddy is not None:
            mu, k = mu + eddy, k + turbulence.turbulent_conductivity(eddy, gamma)
        grad_v = jnp.swapaxes(grad[:, :nv], 0, 1)           # [component, direction]
        extra = extra_stress(grad_v, eddy) if eddy is not None and extra_stress is not None else None
        return navier_stokes.viscous_flux(velocity, grad_v, grad[:, nv], s, mu, k, extra)

    return tuple(flux(a, grad, s, eddy) for a, (grad, s, eddy) in enumerate(zip(grads, grid.faces, eddies)))


def spectral_radius(q: Array, s: Array, gamma: float) -> Array:
    """``|V . S| + a |S|``: the one wave speed of the time step, the
    pseudo-time term and the preconditioner."""
    rho, velocity, p = split(q, s.shape[0])
    return jnp.abs(dot(velocity, s)) + euler.sound_speed(rho, p, gamma) * magnitude(s)


def lower_upper(f: Array, axis: int) -> tuple[Array, Array]:
    """A face field's values on each cell's lower and upper face along ``axis``
    (counted from the end: the face fields' leading axes vary)."""
    lo, hi = [slice(None)] * f.ndim, [slice(None)] * f.ndim
    lo[axis], hi[axis] = slice(0, -1), slice(1, None)
    return f[tuple(lo)], f[tuple(hi)]


def local_time_step(U: Array, grid: Grid, gamma: float, cfl: float,
                    viscosity: Viscosity | None = None, model: TurbulenceModel | None = None) -> Array:
    """``dt = CFL V / sum_faces lambda_f`` per cell, the faces' spectral radii
    at the cell state, plus the diffusive limit when viscous (Blazek, 3rd ed.,
    eq. 6.22: ``(gamma/Pr)(mu/rho) sum_a S_a^2 / V``, x4, ``S_a`` the mean area
    of the two faces normal to ``a``)."""
    dim, nv = grid.dim, grid.components
    q = primitive_from_conservative(U, gamma, nv)
    total = None
    for a, s in enumerate(grid.faces):
        lo, hi = lower_upper(s, a - dim)
        lo, hi = spectral_radius(q, lo, gamma), spectral_radius(q, hi, gamma)
        total = lo + hi if total is None else total + lo + hi
    if viscosity is not None:
        mean_area = [0.5 * (magnitude(lo) + magnitude(hi)) for lo, hi in
                     (lower_upper(s, a - dim) for a, s in enumerate(grid.faces))]
        squares = mean_area[0] ** 2
        for m in mean_area[1:]:
            squares = squares + m ** 2
        mu = viscosity(navier_stokes.temperature(q, gamma, nv))
        if model is not None:
            mu = mu + model.eddy_viscosity(Local(q[RHO], q[Rows(nv).turbulence], mu))
        factor = gamma / constants.PRANDTL_LAMINAR * mu / q[RHO]
        total = total + 4.0 * factor * squares / grid.volume
    return cfl * grid.volume / jnp.maximum(total, 1e-300)


def face_wave_speeds(U: Array, atlas: Atlas, gamma: float,
                     viscosity: Viscosity | None = None, model: TurbulenceModel | None = None
                     ) -> tuple[Array, ...]:
    """``lambda`` on every canvas face, per family, from the face-averaged
    state: the dissipation scale of a first-order flux, which the implicit
    path's pseudo-time term and preconditioner use. Viscous: plus the
    thin-layer ``2 (gamma/Pr) mu |S|^2 / (rho V)``, ``V`` the two cells' mean
    volume, with the eddy viscosity in RANS."""
    grid = atlas.grid
    nv = grid.components
    q = primitive_from_conservative(U, gamma, nv)
    q_faces = atlas.face_averages(q)
    lambdas = tuple(spectral_radius(qf, s, gamma) for qf, s in zip(q_faces, grid.faces))
    if viscosity is None:
        return lambdas
    volumes = atlas.face_averages(grid.volume)
    factor = 2.0 * gamma / constants.PRANDTL_LAMINAR
    out = []
    for lam, qf, s, vol in zip(lambdas, q_faces, grid.faces, volumes):
        mu = viscosity(navier_stokes.temperature(qf, gamma, nv))
        if model is not None:
            mu = mu + model.eddy_viscosity(Local(qf[RHO], qf[Rows(nv).turbulence], mu))
        out.append(lam + factor * mu * dot(s, s) / (qf[RHO] * vol))
    return tuple(out)


def cell_wave_speed_sum(lambdas: tuple[Array, ...]) -> Array:
    """``sum_faces lambda_f`` per cell: ``V/dt = sum / CFL``, and the
    preconditioner diagonal."""
    dim = len(lambdas)
    total = None
    for a, lam in enumerate(lambdas):
        lo, hi = lower_upper(lam, a - dim)
        total = lo + hi if total is None else total + lo + hi
    return total


@dataclass(frozen=True)
class ResidualOperator:
    """A configured residual on an atlas canvas, and what solvers need with it.

    ``residual``, ``time_step`` and ``norm`` take canvas fields
    ``(nvar, *canvas shape)``; ``grid`` is the canvas geometry. Canvas cells that are
    no block's keep their initial value (their residual is ``U - U_0``).
    """

    residual: Callable[[Array], Array]
    time_step: Callable[[Array], Array]
    atlas: Atlas
    q_inf: Array
    gamma: float
    viscosity: Viscosity | None = None
    model: TurbulenceModel | None = None
    distance: Array | None = None
    initial_turbulence: Array | None = None

    @property
    def grid(self) -> Grid:
        return self.atlas.grid

    @property
    def dim(self) -> int:
        return self.grid.dim

    @property
    def components(self) -> int:
        """Velocity components of the state (``dim``, or 3 swept)."""
        return self.grid.components

    def norm(self, residual: Array, variable: int = RHO) -> Array:
        """Volume-weighted L2 norm of one component over the block cells."""
        weight = jnp.where(self.atlas.interior, self.grid.volume, 0.0)
        return jnp.sqrt(jnp.sum(weight * residual[variable] ** 2) / jnp.sum(weight))

    def wave_speeds(self, U: Array):
        return face_wave_speeds(U, self.atlas, self.gamma, self.viscosity, self.model)

    def initial_state(self, dtype=jnp.float64) -> Array:
        """The freestream on every canvas cell; in the block cells, the
        model's own start for its rows where it has one
        (``TurbulenceModel.initial_rows``)."""
        U = uniform_canvas(self.q_inf, self.grid, self.gamma, dtype)
        if self.initial_turbulence is None:
            return U
        rows = Rows(self.components).turbulence
        start = (self.q_inf[RHO] * self.initial_turbulence).astype(dtype)
        return U.at[rows].set(jnp.where(self.atlas.interior, start, U[rows]))


def uniform_canvas(q: Array, grid: Grid, gamma: float, dtype=jnp.float64) -> Array:
    """The primitive state ``q (nvar,)`` on every cell, conservative."""
    rows, ones = Rows(grid.components), jnp.ones(grid.shape, dtype=dtype)
    cells = (slice(None),) + (None,) * grid.dim
    rho, velocity, p = split(q, grid.components)
    U = primitive_to_conservative(rho * ones, velocity[cells] * ones, p * ones, gamma)
    if q.shape[0] > rows.n_flow:
        U = jnp.concatenate([U, (q[RHO] * q[rows.n_flow:][cells]) * ones], axis=0)
    return U.astype(dtype)


def swept_atlas(atlas: Atlas, flow: FlowConditions) -> Atlas:
    """``atlas`` as ``flow`` needs it: lifted when swept, unchanged otherwise
    (where a lifted one is refused)."""
    if flow.swept:
        if atlas.dim != 2:
            raise ValueError("a swept flow (sweep_deg) needs a 2D grid")
        return lift_atlas(atlas)
    if atlas.components != atlas.dim:
        raise ValueError("a lifted (swept) atlas needs a swept flow")
    return atlas


def make_residual(
    grid: Atlas | Grid | tuple[Grid, ...],
    flow: FlowConditions,
    numerics: NumericsConfig,
    first_order: bool = False,
    freestream: Array | None = None,
    distance: Array | None = None,
    mu_inf: Array | None = None,
) -> ResidualOperator:
    """The residual of one case. A ``Grid`` or a mesh is packed into an atlas.

    ``freestream`` and ``mu_inf`` replace ``flow``'s primitives ``(d+2,)`` and
    ``M / Re``, and may be traced (a polar maps the step over the freestream,
    a sensitivity differentiates both); ``distance`` is a precomputed
    wall-distance canvas (with a turbulence model). Registries are resolved here, before tracing.
    A swept ``flow`` lifts the atlas (``mesh.atlas.lift_atlas``).
    """
    atlas = grid if isinstance(grid, Atlas) else build_atlas(grid, numerics.n_ghost)
    atlas = swept_atlas(atlas, flow)
    if atlas.g != numerics.n_ghost:
        raise ValueError(f"the atlas has {atlas.g} ghost layers, the scheme needs {numerics.n_ghost}")
    viscosity = Viscosity.of(flow, mu_inf)
    model = turbulence_model(flow, mu_inf)
    dtype, gamma, g, dim, nv = numerics.dtype, flow.gamma, numerics.n_ghost, atlas.grid.dim, atlas.components
    if numerics.far_field not in bc.far_field_models(dim):
        raise ValueError(f"far field model {numerics.far_field!r} is not available in {dim}D; "
                         f"available: {bc.far_field_models(dim)}")
    q_inf = jnp.asarray(freestream_primitive(flow, nv) if freestream is None else freestream, dtype=dtype)
    if model is not None:
        q_inf = jnp.concatenate([q_inf, jnp.asarray(model.freestream, dtype=dtype)])
        if distance is None:
            distance = atlas.pack([jnp.asarray(d, dtype=dtype) for d in wall_distance(atlas.mesh)], 1.0)
    else:
        distance = None
    canvas = atlas.grid
    far_field = bc.FAR_FIELDS[numerics.far_field]
    flux, limiter = get_flux(numerics.flux), get_limiter(numerics.limiter)
    U_0 = uniform_canvas(q_inf, canvas, gamma, dtype)
    wall_distance_flat = None if distance is None else distance.reshape(-1)
    # The stencils' wall distance carries one ghost layer, like the centres: a
    # model evaluated at a face reads both sides (numerics/turbulence.py).
    ghosted = None if distance is None else jnp.pad(bc.copy_ghosts(distance, atlas), 1, mode="edge")

    stencil = partial(block_residual, flux=flux, limiter=limiter, gamma=gamma, n_ghost=g,
                      first_order=first_order, viscosity=viscosity, model=model, kappa=numerics.kappa)
    if isinstance(atlas, SlabAtlas):        # split over devices: numerics/slabs.py
        slab = slab_stencil(atlas, ghosted, stencil)

        def net_flux(q: Array, conditions: bc.Conditions) -> Array:
            return slab(slab_fill_ghosts(q, atlas, conditions))
    else:
        def net_flux(q: Array, conditions: bc.Conditions) -> Array:
            padded = jnp.pad(bc.fill_ghosts(q, atlas, conditions), ((0, 0),) + ((g, g),) * dim, mode="edge")
            return stencil(padded, canvas, atlas.centres, ghosted)

    def residual(U: Array) -> Array:
        q = primitive_from_conservative(U, gamma, nv)
        conditions = bc.Conditions(q_inf, gamma, far_field(q, atlas, q_inf, gamma), model, wall_distance_flat)
        return jnp.where(atlas.interior, net_flux(q, conditions), U - U_0)

    return ResidualOperator(
        residual=residual,
        time_step=partial(local_time_step, grid=canvas, gamma=gamma, cfl=numerics.cfl,
                          viscosity=viscosity, model=model),
        atlas=atlas, q_inf=q_inf, gamma=gamma, viscosity=viscosity, model=model, distance=distance,
        initial_turbulence=None if model is None else model.initial_rows(distance),
    )
