"""Verification of the time-accurate path (dual time stepping).

A steady solution is a solution of the unsteady equations: marched in time
it must not move, whatever the scheme and the step. That holds only if the
physical term vanishes identically for a constant history (the scheme's
coefficients sum to zero, applied to the same field) and the step solves the
same residual as the steady path.

The order in time is measured on a smooth transient, the steady solution
with a Gaussian pulse on it: on one grid, the solutions at steps ``dt``,
``dt/2``, ``dt/4``, ``dt/8`` differ by the time-integration error alone, so
the ratio of successive differences is ``2^p``. A change of incidence would
not do: it enters through the far field, 100 chords away, and a step change
is not smooth in time. No limiter (the flow is smooth, and a limiter's
switches are not), and inner iterations taken to the round-off floor, so the
error left in each step is far below the differences measured.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrans.core.config import FlowConditions, ImplicitConfig, NumericsConfig
from jaxrans.numerics.residual import make_residual
from jaxrans.post.forces import force_coefficients
from jaxrans.solvers import implicit, unsteady
from jaxrans.solvers.driver import run_in_time, run_to_steady

from ..single import atlas_of


@pytest.fixture(scope="module")
def steady(coarse_grid):
    """The 32 x 32 O-grid at M 0.5, 2 degrees, to round-off (9.9 orders, 6e-15)."""
    flow = FlowConditions(mach=0.5, alpha_deg=2.0)
    atlas = atlas_of(coarse_grid, 2, False)
    numerics = NumericsConfig(limiter="none")
    operator = make_residual(atlas, flow, numerics)
    config = ImplicitConfig(cfl=10.0, cfl_max=1e6, cfl_growth=2.0)
    newton = implicit.make_newton_step(operator, config, make_residual(atlas, flow, numerics, first_order=True))
    state, history = run_to_steady(newton, implicit.initial_state(operator, config), max_iters=400, tol=1e-13,
                                   block_iters=25)
    assert history.orders_dropped > 9.0
    return atlas, flow, operator, newton, state


@pytest.mark.parametrize("scheme", sorted(unsteady.TIME_SCHEMES))
def test_a_steady_solution_does_not_move_in_time(scheme, steady) -> None:
    atlas, flow, operator, newton, state = steady
    step = jax.jit(unsteady.make_physical_step(newton, operator, scheme, 0.1, max_inner_iters=20, inner_tol=3.0))
    marched = unsteady.initial_state(state)
    for _ in range(10):
        marched, _ = step(marched)
    assert float(jnp.max(jnp.abs(marched.newton.U - state.U))) < 1e-10
    before, after = (force_coefficients(U, atlas, flow) for U in (state.U, marched.newton.U))
    for name in ("cl", "cd", "cm"):
        assert abs(float(after[name]) - float(before[name])) < 1e-10


PULSE_WIDTH, PULSE_HEIGHT = 1.0, 0.05      # chords; relative to the steady state
SPAN, FIRST_STEP, LEVELS = 0.4, 0.025, 4   # the solver's time unit: the pulse travels 0.4 chords


def marched_with(scheme: str, dt: float, steady) -> tuple[np.ndarray, float]:
    """Density and CL at ``SPAN``, from the steady state with the pulse on it."""
    atlas, flow, operator, newton, state = steady
    x, y = operator.grid.centres
    pulse = PULSE_HEIGHT * jnp.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / PULSE_WIDTH ** 2)
    start = state._replace(U=jnp.where(atlas.interior, state.U * (1.0 + pulse), state.U))
    advance = unsteady.make_physical_step(newton, operator, scheme, dt, max_inner_iters=40, inner_tol=10.0)
    steps = round(SPAN / dt)
    end, march = run_in_time(lambda s: advance(s), unsteady.initial_state(start), n_steps=steps, block_steps=steps)
    # Every step ended at the floor, not at the iteration ceiling.
    assert march.outputs["inner_iters"].max() < 40
    return np.asarray(end.newton.U[0]), float(force_coefficients(end.newton.U, atlas, flow)["cl"])


@pytest.mark.slow
@pytest.mark.parametrize("scheme, order", [("bdf1", 1.0), ("bdf2", 2.0)])
def test_the_schemes_converge_at_their_order_in_time(scheme, order, steady) -> None:
    """Measured (32 x 32 O-grid, M 0.5): bdf1 0.94, 0.97 on the density field
    and 0.95, 0.98 on CL; bdf2 1.97, 2.00 and 2.06, 2.01. bdf2's first step
    is first order: one such step leaves the global order at two."""
    atlas, _, operator, _, _ = steady
    weight = np.where(np.asarray(atlas.interior), np.asarray(operator.grid.volume), 0.0)
    runs = [marched_with(scheme, FIRST_STEP / 2 ** k, steady) for k in range(LEVELS)]
    field = [np.sqrt((weight * (a[0] - b[0]) ** 2).sum() / weight.sum()) for a, b in zip(runs, runs[1:])]
    lift = [abs(a[1] - b[1]) for a, b in zip(runs, runs[1:])]
    for differences in (field, lift):
        observed = [np.log2(coarse / fine) for coarse, fine in zip(differences, differences[1:])]
        assert all(abs(p - order) < 0.1 for p in observed), f"{scheme}: observed orders {observed}"
