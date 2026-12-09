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

The time step is part of the state (``UnsteadyState.dt``), a traced array
like the CFL, and the freestream reaches the step only through ``operator``,
which may be built from a traced freestream (``make_residual(freestream=,
mu_inf=)``). One compilation then serves cases at other incidences, Mach
numbers (hence other steps in the solver's unit) and steps: ``jax.vmap``
maps the step over a batch of states, and ``jax.jvp`` reaches the step
through the state's tangent. Carried rather than passed beside the state:
the drivers (``driver.run_in_time``, ``make_block``) and the batch's masking
see one pytree per case, and a state restarted or continued keeps the step
it was marched with. The step is checked on the host when the state is
built (``initial_state``), not in the traced code.
"""

from __future__ import annotations

import math
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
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
    the physical steps taken from the start of the run; ``dt`` is the
    physical step in the solver's time unit (``core/constants.py``).
    ``statistics``: what the caller accumulates over the steps (a pytree,
    ``post/statistics.py``; ``None``, no leaf, by default), carried through
    the step untouched so that it is part of the one state a driver, a
    batch's mask or a derivative sees."""

    newton: ImplicitState
    U_prev: Array
    step_index: Array
    dt: Array
    statistics: Any = None


def check_time_step(dt: float) -> None:
    """Refuse a step that is not a finite positive number: on the host, before
    any tracing."""
    if not (math.isfinite(float(dt)) and float(dt) > 0.0):
        raise ValueError(f"the time step must be positive and finite, got {dt}")


def initial_state(newton: ImplicitState, dt: float | Array) -> UnsteadyState:
    """A run's start, marched at steps of ``dt``: no earlier state, so the
    first step is first order. A host value of ``dt`` is checked here
    (``check_time_step``); a traced one (a batch's, a derivative's) is the
    caller's to check before tracing."""
    if not isinstance(dt, jax.core.Tracer):
        for value in np.ravel(np.asarray(dt, dtype=float)):
            check_time_step(value)
    dt = jnp.asarray(dt, dtype=newton.U.dtype)
    return UnsteadyState(newton, newton.U, jnp.zeros(jnp.shape(dt), dtype=jnp.int32), dt)


def make_physical_step(
    newton_step: Callable[..., tuple[ImplicitState, Array]],
    operator: ResidualOperator,
    scheme: str,
    max_inner_iters: int,
    inner_tol: float,
) -> Callable[[UnsteadyState], tuple[UnsteadyState, dict[str, Array]]]:
    """``step(state) -> (state, {"inner_iters", "orders"})``: one physical step
    of ``state.dt`` with ``scheme``, ``newton_step``
    (``implicit.make_newton_step`` on ``operator``) iterating on it.
    ``orders``: by how many orders ``|R*|`` fell over the inner iterations
    (module docstring). Of a case only the grid, the scheme and the inner
    iteration's settings are closed over: the freestream comes with
    ``operator`` (traced if it was built so), the step with the state.

    Each step starts from ``U^n`` with the CFL the previous one ended at: the
    physical term bounds the operator's conditioning, so the ramp need not be
    climbed again (docs/dev/notes.md)."""
    if max_inner_iters < 1:
        raise ValueError(f"max_inner_iters must be >= 1, got {max_inner_iters}")
    a0, a1, a2 = get_time_scheme(scheme)
    b0, b1, _ = TIME_SCHEMES["bdf1"]
    interior, volume = operator.atlas.interior, operator.grid.volume
    drop = 10.0 ** (-inner_tol)

    def step(state: UnsteadyState) -> tuple[UnsteadyState, dict[str, Array]]:
        U_n = state.newton.U
        dtype = U_n.dtype
        volume_over_dt = jnp.where(interior, volume / state.dt, 0.0)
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
        return (state._replace(newton=newton, U_prev=U_n, step_index=state.step_index + 1),
                {"inner_iters": k, "orders": orders})

    return step
