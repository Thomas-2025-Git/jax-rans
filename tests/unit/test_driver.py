"""The iteration driver, on toy steps whose residuals are known in closed form.

A batched step returns one residual per case; each case must be judged on its
own peak, and the march must end only when every case is finished.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jaxrans.solvers.driver import ExitReason, run_to_steady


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


def test_a_restart_is_judged_against_the_peak_it_continues_from() -> None:
    # A restart starts low (1e-4 here); its own peak would ask for 6 more
    # orders, the source run's peak (1.0) only for 2.
    _, own = run_to_steady(decay(0.5), jnp.asarray(1e-4), max_iters=1000, tol=1e-6, block_iters=10)
    _, continued = run_to_steady(decay(0.5), jnp.asarray(1e-4), max_iters=1000, tol=1e-6, block_iters=10,
                                 peak=1.0)
    assert own.converged and continued.converged
    assert continued.n_iters < own.n_iters
    assert continued.peak == 1.0 and own.peak == 0.5e-4
    assert continued.orders_dropped >= 6.0                # counted from 1.0, as the source run would


def test_forces_are_judged_over_a_fixed_window() -> None:
    """``settled`` looks at the last ``settle_window`` iterations, not a share
    of the run: a run whose forces drifted early and then held still settles
    however long the drift was (with the last quarter, 2400 iterations of
    drift kept a 4000-iteration run open); a drift inside the window does not."""
    from jaxrans.core.config import NumericsConfig
    from jaxrans.simulation import settled, window_blocks

    numerics = NumericsConfig(forces_tol=1e-4, settle_window=500)
    assert window_blocks(numerics, 20) == 25 and window_blocks(numerics, 200) == 4
    drift = np.linspace(0.40, 0.50, 120)                       # 2400 iterations, 1e-5 per 20
    still = np.full(80, 0.50)                                  # 1600 iterations at rest
    cl = np.concatenate([drift, still])
    forces = np.stack([cl, 0.02 + 0 * cl, -0.1 + 0 * cl])
    assert settled(numerics, forces, peak=1.0, last=1e-3, block_iters=20)
    assert not settled(numerics, forces[:, :130], peak=1.0, last=1e-3, block_iters=20)   # drift in the window
    assert not settled(numerics, forces, peak=1.0, last=1e-1, block_iters=20)            # 1 order: too soon
    assert not settled(NumericsConfig(forces_tol=None), forces, peak=1.0, last=1e-3, block_iters=20)
