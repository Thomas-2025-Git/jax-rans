"""The iteration driver, on toy steps whose residuals are known in closed form.

A batched step returns one residual per case; each case must be judged on its
own peak, and the march must end only when every case is finished.
"""

from __future__ import annotations

import jax.numpy as jnp

import numpy as np
import pytest

from jaxrans.solvers.driver import ExitReason, run_in_time, run_to_steady, steps_to


def decay(rates):
    """Case k's residual is ``x_k``, multiplied by ``rates[k]`` every step."""
    rates = jnp.asarray(rates)
    return lambda x: (x * rates, x * rates)


def test_a_single_case_converges_from_its_peak() -> None:
    _, history = run_to_steady(decay(0.5), jnp.asarray(1.0), max_iters=1000, tol=1e-6, block_iters=10)
    assert history.converged and history.residual.ndim == 1
    # Peak 0.5 (the first residual); 0.5^n <= 1e-6 * 0.5 from n = 21, seen at the block end, 30.
    assert history.n_iters == 30
    assert history.seconds >= history.first_block_seconds > 0.0


def test_each_case_of_a_batch_is_judged_on_its_own() -> None:
    _, history = run_to_steady(decay([0.5, 0.999, 0.9]), jnp.asarray([1.0, 3.0, 1e-3]),
                               max_iters=200, tol=1e-6, block_iters=10)
    assert history.residual.shape == (200, 3)
    assert history.case_reasons == (ExitReason.CONVERGED, ExitReason.MAX_ITERS, ExitReason.CONVERGED)
    assert history.reason == ExitReason.MAX_ITERS     # not every case converged
    # Case 2 starts 1000x smaller, but is judged against its own peak, not case 1's.
    assert history.case(2).converged and history.case(2).orders_dropped > 6.0
    assert not history.case(1).converged and history.case(1).orders_dropped < 0.1


def test_the_march_stops_when_every_case_is_finished() -> None:
    _, history = run_to_steady(decay([0.5, 0.25]), jnp.asarray([1.0, 1.0]),
                               max_iters=1000, tol=1e-6, block_iters=10)
    assert history.converged and history.n_iters == 30     # the slower case, as above


def test_a_non_finite_case_fails_alone() -> None:
    step = lambda x: (x * jnp.asarray([0.5, jnp.inf]), x * jnp.asarray([0.5, jnp.inf]))  # noqa: E731
    _, history = run_to_steady(step, jnp.asarray([1.0, 1.0]), max_iters=100, tol=1e-6, block_iters=10)
    assert history.case_reasons == (ExitReason.CONVERGED, ExitReason.NON_FINITE)


def test_the_caller_can_stop_the_march_as_settled() -> None:
    """``on_block`` returning true ends a run that has not reached ``tol``, as
    ``SETTLED``, at the end of that block."""
    _, history = run_to_steady(decay(0.999), jnp.asarray(1.0), max_iters=1000, tol=1e-6, block_iters=10,
                               on_block=lambda b, state, residuals: b == 4)
    assert history.reason == ExitReason.SETTLED and not history.converged
    assert history.n_iters == 50


def test_a_frozen_state_stalls_and_is_never_settled() -> None:
    """A step that never changes the state (every update rejected) has a
    constant residual and constant forces: it must stop as a failure, not as
    settled."""
    _, history = run_to_steady(lambda x: (x, x), jnp.asarray(1.0), max_iters=1000, tol=1e-6, block_iters=10,
                               on_block=lambda b, state, residuals: True)
    assert history.reason == ExitReason.STALLED and history.n_iters == 10


def test_a_settled_stop_does_not_hide_a_failure() -> None:
    _, history = run_to_steady(decay([0.999, jnp.inf]), jnp.asarray([1.0, 1.0]), max_iters=100, tol=1e-6,
                               block_iters=10, on_block=lambda b, state, residuals: True)
    assert history.case_reasons == (ExitReason.SETTLED, ExitReason.NON_FINITE)
    assert history.reason == ExitReason.NON_FINITE


def test_ctrl_c_stops_with_the_last_completed_block() -> None:
    def on_block(b, state, out):
        if b == 2:
            raise KeyboardInterrupt

    state, history = run_to_steady(decay(0.999), jnp.asarray(1.0), max_iters=1000, tol=1e-6, block_iters=10,
                                   on_block=on_block)
    assert history.reason == ExitReason.INTERRUPTED
    assert history.n_iters == 30 and abs(float(state) - 0.999 ** 30) < 1e-14


# --- The march in time ---------------------------------------------------------


def counting(x):
    """The state counts the steps; each step records its number, twice over."""
    return x + 1, {"n": x + 1, "pair": jnp.stack([x + 1.0, -(x + 1.0)])}


def test_a_march_in_time_stacks_the_records_of_every_step() -> None:
    seen = []
    state, march = run_in_time(counting, jnp.asarray(0), n_steps=25, block_steps=10,
                               on_block=lambda taken, state, outputs: seen.append((taken, int(state), len(outputs["n"]))))
    # Two blocks of 10 and one of 5: the count is exact, not rounded up to a block.
    assert int(state) == 25 and march.n_steps == 25 and march.reason == ExitReason.COMPLETED
    assert seen == [(10, 10, 10), (20, 20, 10), (25, 25, 5)]
    assert np.array_equal(march.outputs["n"], np.arange(1, 26)) and march.outputs["pair"].shape == (25, 2)
    assert np.array_equal(march.outputs["pair"][:, 1], -np.arange(1.0, 26.0))
    assert march.seconds >= march.first_block_seconds > 0.0


def test_a_non_finite_record_stops_the_march() -> None:
    step = lambda x: (x + 1, {"value": jnp.where(x >= 12, jnp.nan, 1.0)})  # noqa: E731
    state, march = run_in_time(step, jnp.asarray(0), n_steps=100, block_steps=10)
    assert march.reason == ExitReason.NON_FINITE and march.n_steps == 20 and int(state) == 20
    assert np.isnan(march.outputs["value"][12]) and march.outputs["value"].shape == (20,)


def test_a_non_finite_state_stops_the_march() -> None:
    _, march = run_in_time(counting, jnp.asarray(0), n_steps=100, block_steps=10,
                           finite_check=lambda state: state < 30)
    assert march.reason == ExitReason.NON_FINITE and march.n_steps == 30


def test_a_batch_marches_on_without_its_non_finite_case() -> None:
    """Three cases counting from 0, 100 and 200; the second turns non-finite
    at its step 12: it stops with its first two blocks and its state frozen,
    the others take every step."""
    def step(x):
        value = jnp.where((x >= 100) & (x < 200) & (x - 100 >= 12), jnp.nan, 1.0)
        return x + 1, {"n": x + 1, "value": value}

    state, march = run_in_time(step, jnp.asarray([0, 100, 200]), n_steps=35, block_steps=10, batched=True)
    assert march.case_reasons == (ExitReason.COMPLETED, ExitReason.NON_FINITE, ExitReason.COMPLETED)
    assert march.case_steps == (35, 20, 35) and march.reason == ExitReason.NON_FINITE and march.n_steps == 35
    assert np.array_equal(np.asarray(state), [35, 120, 235])          # frozen after its block
    second = march.case(1)
    assert second.n_steps == 20 and np.array_equal(second.outputs["n"], np.arange(101, 121))
    assert np.isnan(second.outputs["value"][12]) and march.case(2).outputs["n"][-1] == 235


def test_a_batch_whose_cases_all_fail_ends_early() -> None:
    _, march = run_in_time(counting, jnp.asarray([0, 5]), n_steps=100, block_steps=10, batched=True,
                           finite_check=lambda state: state < 30)
    assert march.case_reasons == (ExitReason.NON_FINITE,) * 2 and march.case_steps == (30, 30)
    assert march.n_steps == 30


def test_the_caller_can_stop_the_march() -> None:
    _, march = run_in_time(counting, jnp.asarray(0), n_steps=100, block_steps=10,
                           on_block=lambda taken, state, outputs: taken >= 40)
    assert march.reason == ExitReason.STOPPED and march.n_steps == 40


@pytest.mark.parametrize("time, dt, steps", [(0.3, 0.1, 3), (1.0, 0.125, 8), (1.0, 0.3, 4), (2.0, 0.05, 40),
                                             (0.05, 0.1, 1)])
def test_the_step_count_of_a_physical_time(time, dt, steps) -> None:
    """The ceiling, without one step too many when the quotient is an integer
    in exact arithmetic only (0.3 / 0.1 = 2.9999999999999996)."""
    assert steps_to(time, dt) == steps
