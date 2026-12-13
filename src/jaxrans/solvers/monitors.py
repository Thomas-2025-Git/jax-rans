"""What a step reports besides its state: the residual that the driver's
convergence test reads, and the quantities a user follows (residual of every
equation, largest residual and where, CFL, linear solve, relaxation, forces)."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
from jax import Array

from ..core.state import RHO


class Monitors(NamedTuple):
    """What a step reports when asked for more than its residual: the
    convergence residual (``residual``, density L2), the L2 of every
    equation ``(nvar,)``, the largest density residual over the cells and its
    flat canvas index, the CFL the step used, the linear solve's residual
    reduction and the update's relaxation factor (NaN where the scheme has
    none), the force coefficients after the step (NaN until filled by
    ``simulation.make_stepper``), the largest rate of every equation ``(nvar,)``
    and its flat canvas index, and the update bound (``relaxation: cell``):
    the share of interior cells bounded, the flat index of the cell with the
    smallest factor and which quantity set that factor (``BOUND_VARIABLES``
    index; -1 where nothing was bounded or the scheme has no bound). Every
    field gains the batch axis of a batch."""

    residual: Array
    equations: Array
    max_residual: Array
    max_cell: Array
    cfl: Array
    linear: Array
    relaxation: Array
    cl: Array
    cd: Array
    cm: Array
    equation_max: Array
    equation_cell: Array
    bound_share: Array
    bound_cell: Array
    bound_variable: Array


BOUND_VARIABLES = ("density", "pressure", "nu_tilde")
"""What ``Monitors.bound_variable`` indexes (``solvers/implicit.change_ratios``)."""


def residual_of(out: Any) -> Any:
    """The convergence residual of a step's output: itself, or ``Monitors.residual``."""
    return out.residual if isinstance(out, Monitors) else out


def report(operator, residual: Array, norm: Array, cfl: Array, linear: Array,
           relaxation: Array, bound: tuple[Array, Array, Array] | None = None) -> Monitors:
    """``Monitors`` of one step from its residual (forces left NaN); the
    largest residual of each equation is its largest rate ``|R / V|`` (the
    norm's measure, ``ResidualOperator.norm``), and where it is. ``bound``:
    ``(share, cell, variable)`` of the update bound, ``None`` for none."""
    nan = jnp.full((), jnp.nan, residual.dtype)
    rates = jnp.stack([operator.rate(residual, k).ravel() for k in range(residual.shape[0])])
    cells = jnp.argmax(rates, axis=1)
    largest = jnp.take_along_axis(rates, cells[:, None], axis=1)[:, 0]
    if bound is None:
        bound = (nan, jnp.zeros((), jnp.int32), jnp.full((), -1, jnp.int32))
    share, bound_cell, variable = bound
    return Monitors(
        residual=norm,
        equations=jnp.stack([operator.norm(residual, k) for k in range(residual.shape[0])]),
        max_residual=largest[RHO], max_cell=cells[RHO].astype(jnp.int32),
        cfl=jnp.asarray(cfl, residual.dtype), linear=jnp.asarray(linear, residual.dtype),
        relaxation=jnp.asarray(relaxation, residual.dtype), cl=nan, cd=nan, cm=nan,
        equation_max=largest, equation_cell=cells.astype(jnp.int32),
        bound_share=jnp.asarray(share, residual.dtype), bound_cell=jnp.asarray(bound_cell, jnp.int32),
        bound_variable=jnp.asarray(variable, jnp.int32))
