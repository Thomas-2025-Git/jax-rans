"""What the solver asks of a turbulence model, and what models share.

A model adds ``n_rows`` transported scalars after the mean flow
(``core.state.Rows.turbulence``), stored scaled so they are O(1) in the far
field (one GMRES norm spans every equation, core/state.py): ``rho phi``
conservative, ``phi`` primitive. The numerics (numerics/turbulence.py,
numerics/boundary.py, solvers/) know the rows only through the methods
below, each a pointwise function of a ``Local`` state, so the same model is
evaluated at cells and at faces, in 2D and 3D.

Only what both an algebraic-length-scale model (Spalart-Allmaras) and a
two-equation one (``k``-``omega`` SST) need is here:

* the far-field values (and, optionally, a better start than them), the wall
  ghost of every row (odd, so the face value
  is zero, or a value set on the wall from the first cell's wall distance),
  and the floor under which a relative update is not measured;
* the eddy viscosity, one diffusion coefficient and one source per row, and
  the source's diagonal derivative for the line preconditioner (rows are
  preconditioned as independent scalars);
* an optional addition to the Boussinesq stress: the quadratic constitutive
  relation, common to every eddy-viscosity model (``qcr_stress``);
* the names of the rows in result files and in the history (post/fields.py,
  io/monitor.py, io/results.py).

Convection of the rows is the numerics' (first-order upwind on the mean
flow's mass flux). Models are registered by case-file name in
physics/turbulence_registry.py.

References
----------
* Spalart, "Strategies for turbulence modelling and simulations", Int. J. Heat
  Fluid Flow 21 (2000) 252-263: the quadratic constitutive relation (QCR2000),
  as on the NASA Turbulence Modeling Resource,
  <https://tmbwg.github.io/turbmodels/spalart.html> (SA-noft2-QCR2000).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from ..core.state import Rows, dot

C_CR1_QCR2000 = 0.3
"""QCR2000's constant (Spalart 2000)."""


class Local(NamedTuple):
    """The state a model is evaluated at, fields of one shape ``(...)``:

    ``phi (n_rows, ...)`` the model's primitive rows, as stored; ``mu`` the
    molecular viscosity; ``grad_v[b, a] = d v_a / d x_b`` ``(d, d, ...)`` and
    ``grad_phi[b, r] = d phi_r / d x_b`` ``(d, n_rows, ...)``; ``distance`` to
    the nearest wall. The last three are ``None`` where the caller has none
    (time steps, preconditioner faces): a model then returns its estimate
    without them.
    """

    rho: Array
    phi: Array
    mu: Array
    grad_v: Array | None = None
    grad_phi: Array | None = None
    distance: Array | None = None


class TurbulenceModel:
    """Base of the registered models; subclasses are frozen dataclasses (static
    under ``jit``) and override what is not shared.

    ``names``: one per row; ``relax_floors``: per row, the magnitude below
    which ``solvers.implicit.relax`` measures an update against the floor,
    not the value (1 for a row scaled to O(1) in the far field);
    ``positive``: per row, whether it must stay positive (an implicit step
    then never takes more than a fraction of it, cell by cell; none when
    empty); ``c_cr1``: the QCR constant, 0 without it. ``fields``: per row,
    the name of ``phi`` as stored in a result's volume fields (read back on a
    restart); ``equations``: per row, the name of its residual
    (``Res_<name>`` in the volume fields and ``history.csv``).
    """

    names: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()
    equations: tuple[str, ...] = ()
    relax_floors: tuple[float, ...] = ()
    positive: tuple[bool, ...] = ()
    c_cr1: float = 0.0

    @property
    def n_rows(self) -> int:
        return len(self.names)

    @property
    def freestream(self) -> tuple:
        """Far-field value of every row, as stored."""
        raise NotImplementedError

    def initial_rows(self, distance: Array) -> Array | None:
        """The rows a run starts from, ``(n_rows, *distance.shape)``, where the
        far-field values are a poor start; ``None`` (the default): the far
        field everywhere."""
        return None

    def wall_ghost(self, q: Array, distance: Array | None, gamma: float, components: int) -> Array:
        """Ghost rows ``(n_rows, n)`` across a wall, from the primitive state
        ``q (nvar, n)`` of the cells read and their wall distance. Default:
        every row odd, so its face value is exactly zero."""
        return -q[Rows(components).turbulence]

    def eddy_viscosity(self, at: Local) -> Array:
        raise NotImplementedError

    def diffusion(self, at: Local, mu_t: Array) -> Array:
        """What multiplies ``grad phi_r`` in each row's diffusion flux, ``(n_rows, ...)``."""
        raise NotImplementedError

    def source(self, at: Local) -> Array:
        """Source of every row per unit volume, ``(n_rows, ...)``, scaled as the rows."""
        raise NotImplementedError

    def source_diagonal(self, at: Local) -> Array:
        """``- d source_r / d (rho phi_r)`` kept by the line preconditioner,
        ``(n_rows, ...)``, never negative (destruction only)."""
        raise NotImplementedError

    def extra_stress(self, grad_v: Array, mu_t: Array) -> Array | None:
        """Addition to the Boussinesq stress ``(d, d, ...)`` from
        ``grad_v[a, b] = d v_a / d x_b``, or ``None``."""
        return qcr_stress(grad_v, mu_t, self.c_cr1) if self.c_cr1 else None


def vorticity_magnitude(g: Array) -> Array:
    """``|curl V|`` (``|dv/dx - du/dy|`` in 2D) from ``g[b, a] = d v_a / d x_b``."""
    if g.shape[0] == 2:
        return jnp.abs(g[0, 1] - g[1, 0])
    curl = jnp.stack([g[1, 2] - g[2, 1], g[2, 0] - g[0, 2], g[0, 1] - g[1, 0]])
    # sqrt has an infinite derivative at 0, and a freestream start has zero
    # vorticity in most cells: inf * 0 = NaN in every JVP (ONERA M6, case 2308:
    # every Newton step rejected). Derivative 0 there, as jnp.abs's in 2D.
    square = dot(curl, curl)
    positive = square > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, square, 1.0)), 0.0)


def qcr_stress(grad_v: Array, mu_t: Array, c_cr1: float) -> Array:
    """The quadratic constitutive relation's addition to the turbulent stress,
    ``(d, d, ...)``, from ``grad_v[a, b] = d v_a / d x_b`` ``(d, d, ...)``:

        - c_cr1 (O_ik tau_jk + O_jk tau_ik),
        O_ik = (d u_i / d x_k - d u_k / d x_i) / sqrt(d u_m / d x_n d u_m / d x_n),

    ``tau = mu_t (grad V + grad V^T - 2/3 div V I)`` the Boussinesq turbulent
    stress (Spalart 2000; TMR, SA-noft2-QCR2000, ``c_cr1 = 0.3``)."""
    dim = grad_v.shape[0]
    square = jnp.sum(grad_v * grad_v, axis=(0, 1))
    # sqrt has an infinite derivative at 0 (a uniform flow): derivative 0 there.
    positive = square > 0.0
    norm = jnp.where(positive, jnp.sqrt(jnp.where(positive, square, 1.0)), 1.0)
    rotation = (grad_v - jnp.swapaxes(grad_v, 0, 1)) / norm
    divergence = sum(grad_v[a, a] for a in range(dim))
    identity = jnp.eye(dim).reshape((dim, dim) + (1,) * (grad_v.ndim - 2))
    tau = mu_t * (grad_v + jnp.swapaxes(grad_v, 0, 1) - (2.0 / 3.0) * divergence * identity)
    product = jnp.einsum("ik...,jk...->ij...", rotation, tau)
    return -c_cr1 * (product + jnp.swapaxes(product, 0, 1))
