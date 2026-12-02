"""Verification of the time-accurate path (dual time stepping).

A steady solution is a solution of the unsteady equations: marched in time
it must not move, whatever the scheme and the step. That holds only if the
physical term vanishes identically for a constant history (the scheme's
coefficients sum to zero, applied to the same field) and the step solves the
same residual as the steady path.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from jaxrans.core.config import FlowConditions, ImplicitConfig, NumericsConfig
from jaxrans.numerics.residual import make_residual
from jaxrans.post.forces import force_coefficients
from jaxrans.solvers import implicit, unsteady
from jaxrans.solvers.driver import run_to_steady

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
