"""Time-accurate marching by dual time stepping.

A backward difference of the cell averages replaces the time derivative, and
each physical step solves

    R*(U) = R(U) + V/dt (a0 U + a1 U^n + a2 U^n-1) = 0

for ``U^n+1`` by iterating in pseudo-time (Jameson, AIAA Paper 91-1596
(1991)). The pseudo-time iteration is the steady path's Newton-Krylov step
(``implicit.py``) on ``R*``: the term ``a0 V/dt`` joins the diagonal of its
operator and of its preconditioner, so a small physical step makes the
linear systems easier, not harder. The grid does not move.

``TIME_SCHEMES`` holds ``(a0, a1, a2)``: first- and second-order backward
differences at a constant step. A second-order run takes its first step at
first order, having one earlier state only; one such step keeps the global
order.

The inner iteration stops once ``|R*|`` has fallen ``inner_tol`` orders from
its value at the step's first iterate (``U^n``), at a round-off floor, or
after ``max_inner_iters``. The floor is there because the first residual is
a degenerate reference when the flow does not change over the step: it is
then round-off already. The Newton step reports the residual before its
update, so the test sees an iterate one step late: the iteration after the
one that reached the tolerance is taken as well, and the ``orders`` reported
are those reached before the last update, a lower bound.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax.numpy as jnp
from jax import Array, lax

from ..numerics.residual import ResidualOperator, cell_wave_speed_sum
from .implicit import ImplicitState

TIME_SCHEMES: dict[str, tuple[float, float, float]] = {
    "bdf1": (1.0, -1.0, 0.0),
    "bdf2": (1.5, -2.0, 0.5),
}
"""``(a0, a1, a2)`` of ``dU/dt ~ (a0 U^n+1 + a1 U^n + a2 U^n-1) / dt``."""

ROUND_OFF = 100.0
"""The inner iteration's floor, in units of machine epsilon times the size of
the terms the residual sums (``(a0 V/dt + sum_f lambda_f) |U|``)."""


def get_time_scheme(name: str) -> tuple[float, float, float]:
    try:
        return TIME_SCHEMES[name]
    except KeyError:
        raise KeyError(f"unknown time scheme '{name}'. Available: {sorted(TIME_SCHEMES)}") from None


class UnsteadyState(NamedTuple):
    """``newton.U`` is ``U^n``, ``U_prev`` is ``U^n-1``; ``step_index`` counts
    the physical steps taken from the start of the run."""

    newton: ImplicitState
    U_prev: Array
    step_index: Array


def initial_state(newton: ImplicitState) -> UnsteadyState:
    """A run's start: no earlier state, so the first step is first order."""
    return UnsteadyState(newton, newton.U, jnp.zeros((), dtype=jnp.int32))


def make_physical_step(
    newton_step: Callable[..., tuple[ImplicitState, Array]],
    operator: ResidualOperator,
    scheme: str,
    dt: float,
    max_inner_iters: int,
    inner_tol: float,
) -> Callable[[UnsteadyState], tuple[UnsteadyState, dict[str, Array]]]:
    """``step(state) -> (state, {"inner_iters", "orders"})``: one physical step
    of ``dt`` (in the code's time unit, ``core/constants.py``) with ``scheme``,
    ``newton_step`` (``implicit.make_newton_step`` on ``operator``) iterating
    on it. ``orders``: by how many orders ``|R*|`` fell over the inner
    iterations (module docstring).

    Each step starts from ``U^n`` with the CFL the previous one ended at: the
    physical term bounds the operator's conditioning, so the ramp need not be
    climbed again (docs/dev/notes.md)."""
    if not dt > 0.0:
        raise ValueError(f"the time step must be positive, got {dt}")
    if max_inner_iters < 1:
        raise ValueError(f"max_inner_iters must be >= 1, got {max_inner_iters}")
    a0, a1, a2 = get_time_scheme(scheme)
    b0, b1, _ = TIME_SCHEMES["bdf1"]
    interior = operator.atlas.interior
    volume_over_dt = jnp.where(interior, operator.grid.volume / dt, 0.0)
    drop = 10.0 ** (-inner_tol)

    def step(state: UnsteadyState) -> tuple[UnsteadyState, dict[str, Array]]:
        U_n = state.newton.U
        dtype = U_n.dtype
        first = state.step_index == 0
        c0, c1, c2 = (jnp.where(first, b, a).astype(dtype) for b, a in ((b0, a0), (b1, a1), (0.0, a2)))
        shift = c0 * volume_over_dt
        source = volume_over_dt[None] * (c1 * U_n + c2 * state.U_prev)
        scale = shift + cell_wave_speed_sum(operator.wave_speeds(U_n))
        floor = ROUND_OFF * jnp.finfo(dtype).eps * operator.norm(scale[None] * U_n)

        def running(carry) -> Array:
            _, k, first_norm, last_norm = carry
            return (k < max_inner_iters) & ((k == 0) | (last_norm > jnp.maximum(drop * first_norm, floor)))

        def iterate(carry):
            newton, k, first_norm, _ = carry
            newton, norm = newton_step(newton, (shift, source))
            return newton, k + 1, jnp.where(k == 0, norm, first_norm), norm

        # A new residual: the previous step's last norm is no reference for the ramp.
        infinity = jnp.asarray(jnp.inf, dtype=dtype)
        start = state.newton._replace(residual_norm=infinity)
        newton, k, first_norm, last_norm = lax.while_loop(
            running, iterate, (start, jnp.zeros((), dtype=jnp.int32), infinity, infinity))
        orders = jnp.log10(jnp.maximum(first_norm, 1e-300) / jnp.maximum(last_norm, 1e-300))
        return (UnsteadyState(newton, U_n, state.step_index + 1),
                {"inner_iters": k, "orders": orders})

    return step
