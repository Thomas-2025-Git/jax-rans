"""The backward differences, the physical term in the Newton step and its
preconditioners, and the physical step mapped over cases and differentiated."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrans.core.config import FlowConditions, ImplicitConfig, NumericsConfig
from jaxrans.core.state import freestream_vector
from jaxrans.mesh.block import Grid, rectangle_sides
from jaxrans.numerics.residual import face_wave_speeds, make_residual
from jaxrans.post.forces import force_coefficients
from jaxrans.solvers import implicit, unsteady
from jaxrans.solvers import preconditioners as pre

from ..single import atlas_of

GAMMA = 1.4


@pytest.mark.parametrize("name, order", [("bdf1", 1), ("bdf2", 2)])
def test_a_scheme_differentiates_polynomials_of_its_order_exactly(name, order) -> None:
    a0, a1, a2 = unsteady.get_time_scheme(name)
    t, dt = 0.7, 0.13
    for degree in range(order + 1):
        difference = (a0 * (t + dt) ** degree + a1 * t ** degree + a2 * (t - dt) ** degree) / dt
        exact = degree * (t + dt) ** (degree - 1) if degree else 0.0
        assert difference == pytest.approx(exact, abs=1e-13)
    # ... and not one degree more: the order is the scheme's, not higher.
    degree = order + 1
    difference = (a0 * (t + dt) ** degree + a1 * t ** degree + a2 * (t - dt) ** degree) / dt
    assert abs(difference - degree * (t + dt) ** order) > 1e-4


def test_an_unknown_scheme_is_rejected() -> None:
    with pytest.raises(KeyError, match="bdf3"):
        unsteady.get_time_scheme("bdf3")


@pytest.fixture(scope="module")
def setup(coarse_grid):
    atlas = atlas_of(coarse_grid, 2, False)
    flow = FlowConditions(mach=0.5, alpha_deg=2.0)
    operator = make_residual(atlas, flow, NumericsConfig(limiter="none"))
    jacobian = make_residual(atlas, flow, NumericsConfig(limiter="none"), first_order=True)
    return atlas, operator, jacobian


@pytest.mark.parametrize("name", sorted(pre.PRECONDITIONERS))
def test_every_preconditioner_takes_the_shift(name, setup) -> None:
    """A shift far above the flux Jacobian's entries leaves a diagonal system:
    the line solve must return ``r / shift`` (the identity, ``r``)."""
    atlas, operator, _ = setup
    U = operator.initial_state()
    lambdas = face_wave_speeds(U, atlas, GAMMA)
    shift = jnp.where(atlas.interior, 1e12 * (1.0 + operator.grid.volume), 0.0)
    r = jnp.asarray(np.random.default_rng(3).normal(size=U.shape))
    z = pre.get_preconditioner(name)(atlas, GAMMA)(U, lambdas, jnp.asarray(5.0), shift)
    expected = r if name == "none" else r / shift[None]
    inside = np.asarray(atlas.interior)
    got, expected = np.asarray(z(r))[:, inside], np.asarray(expected)[:, inside]
    assert np.abs(got - expected).max() < 1e-8 * np.abs(expected).max()


@pytest.mark.parametrize("jacobian", ["exact", "first_order"])
def test_the_newton_step_solves_the_shifted_residual(jacobian, setup) -> None:
    """One step with a physical term: the norm it reports is that of ``R +
    shift U + source``, and with a shift that dominates the operator the
    update is ``-R* / shift``."""
    atlas, operator, first_order = setup
    config = ImplicitConfig(jacobian=jacobian, cfl=1e3, cfl_max=1e3, krylov_tol=1e-10)
    step = implicit.make_newton_step(operator, config, None if jacobian == "exact" else first_order)
    state = implicit.initial_state(operator, config)
    shift = jnp.where(atlas.interior, 1e8 * operator.grid.volume, 0.0)
    wave = jnp.cos(3.0 * operator.grid.centres[0]) * jnp.sin(2.0 * operator.grid.centres[1])
    source = -shift[None] * (1.0 - 1e-6 * wave[None]) * state.U      # U^n: 1e-6 away
    after, norm = jax.jit(step)(state, (shift, source))
    star = operator.residual(state.U) + shift[None] * state.U + source
    assert float(norm) == pytest.approx(float(operator.norm(star)), rel=1e-12)
    inside = np.asarray(atlas.interior)
    update = np.asarray(after.U - state.U)[:, inside]
    assert np.allclose(update, -np.asarray(star / jnp.where(atlas.interior, shift, 1.0)[None])[:, inside],
                       rtol=1e-5, atol=1e-13)


def far_field_box(n: int = 12) -> Grid:
    """A skewed box, far field on every side: the freestream solves it exactly."""
    i, j = np.meshgrid(np.linspace(0.0, 1.0, n + 1), np.linspace(0.0, 1.0, n + 1), indexing="ij")
    x = i + 0.1 * np.sin(2.0 * np.pi * j) * i * (1.0 - i)
    y = j + 0.1 * np.sin(2.0 * np.pi * i) * j * (1.0 - j)
    sides = rectangle_sides(n, n, **{side: "farfield" for side in ("i_min", "i_max", "j_min", "j_max")})
    return Grid.from_nodes(x, y, sides)


@pytest.mark.parametrize("scheme", sorted(unsteady.TIME_SCHEMES))
def test_a_uniform_flow_stays_uniform(scheme) -> None:
    """Ten physical steps of the freestream in a box of far-field sides: no
    term of the step may disturb an exact solution, and the round-off floor
    ends each inner iteration at once (the first residual is no reference
    there)."""
    flow = FlowConditions(mach=0.4, alpha_deg=7.0)
    operator = make_residual(atlas_of(far_field_box(), 2, False), flow, NumericsConfig(limiter="none"))
    config = ImplicitConfig(jacobian="exact")
    newton = implicit.make_newton_step(operator, config)
    step = jax.jit(unsteady.make_physical_step(newton, operator, scheme, max_inner_iters=10, inner_tol=3.0))
    start = unsteady.initial_state(implicit.initial_state(operator, config), 0.05)
    state = start
    for n in range(10):
        previous = state
        state, outputs = step(state)
        assert int(outputs["inner_iters"]) == 1
        assert np.array_equal(np.asarray(state.U_prev), np.asarray(previous.newton.U))
    assert int(state.step_index) == 10
    assert float(jnp.max(jnp.abs(state.newton.U - start.newton.U))) < 1e-13


@pytest.mark.parametrize("dt", [0.0, -0.1, float("inf"), float("nan"), [0.1, 0.0]])
def test_the_state_refuses_a_time_step_that_is_not_positive_and_finite(dt, setup) -> None:
    """On the host, when the state is built: the traced step checks nothing."""
    _, operator, _ = setup
    with pytest.raises(ValueError, match="time step"):
        unsteady.initial_state(implicit.initial_state(operator, ImplicitConfig()), dt)


def test_the_turbulence_row_takes_the_shift_and_a_rans_step_runs() -> None:
    """SA: the model's row has its own chains; the shift must reach their
    diagonal too (a huge one leaves ``r / shift`` on every row), and a
    physical step of the whole system must be accepted."""
    from tests.karman_trefftz import TMR, make_o_grid

    grid = make_o_grid(32, 44, 4e-4, section=TMR)
    atlas = atlas_of(grid, 2, True)
    flow = FlowConditions(mach=0.15, alpha_deg=2.0, reynolds=6.0e6, turbulence="sa_noft2")
    numerics = NumericsConfig(limiter="none")
    operator = make_residual(atlas, flow, numerics)
    U = operator.initial_state()
    assert U.shape[0] == 5
    shift = jnp.where(atlas.interior, 1e14 * (1.0 + operator.grid.volume), 0.0)
    r = jnp.asarray(np.random.default_rng(5).normal(size=U.shape))
    prepare = pre.get_preconditioner("line_j")(atlas, flow.gamma, operator.viscosity, operator.model, operator.distance)
    z = prepare(U, operator.wave_speeds(U), jnp.asarray(5.0), shift)(r)
    inside = np.asarray(atlas.interior)
    got, expected = np.asarray(z)[:, inside], np.asarray(r / jnp.where(atlas.interior, shift, 1.0)[None])[:, inside]
    assert np.abs(got - expected).max(axis=1) == pytest.approx(0.0, abs=1e-6 * np.abs(expected).max())

    config = ImplicitConfig(max_relative_update=0.2)
    newton = implicit.make_newton_step(operator, config, make_residual(atlas, flow, numerics, first_order=True))
    step = jax.jit(unsteady.make_physical_step(newton, operator, "bdf2", max_inner_iters=8, inner_tol=2.0))
    state = unsteady.initial_state(implicit.initial_state(operator, config), 0.02)
    for _ in range(3):
        state, outputs = step(state)
        assert float(outputs["orders"]) > 0.5 and bool(jnp.all(jnp.isfinite(state.newton.U)))
    assert float(jnp.max(jnp.abs(state.newton.U - state.U_prev))) > 0.0


# --- Batches and derivatives: the step traced in the freestream and the time step ---------------

CASES = ((2.0, 0.5, 0.2), (-1.0, 0.4, 0.3), (4.0, 0.6, 0.1))
"""Incidence (degrees), Mach number and time step (the solver's unit) of three cases."""


def traced_step(atlas, q, config: ImplicitConfig, max_inner_iters: int, inner_tol: float):
    """The physical step of the 32 x 32 O-grid built from a (possibly traced)
    freestream ``q``, as a batch builds it, and the Newton state it starts from."""
    flow, numerics = FlowConditions(mach=0.5, alpha_deg=2.0), NumericsConfig(limiter="none")
    operator = make_residual(atlas, flow, numerics, freestream=q)
    jacobian = None if config.jacobian == "exact" else make_residual(atlas, flow, numerics, first_order=True,
                                                                      freestream=q)
    step = unsteady.make_physical_step(implicit.make_newton_step(operator, config, jacobian), operator, "bdf2",
                                       max_inner_iters=max_inner_iters, inner_tol=inner_tol)
    return step, implicit.initial_state(operator, config)


def freestream_of(alpha_deg, mach):
    return freestream_vector(mach, jnp.deg2rad(alpha_deg), GAMMA, 2, xp=jnp)


def test_one_compiled_step_maps_over_incidence_mach_and_time_step(setup) -> None:
    """``jax.jit(jax.vmap(step))`` over three cases that differ in all three
    gives each case's own march: state to round-off, same inner iterations."""
    atlas = setup[0]
    config = ImplicitConfig()
    qs = jnp.stack([freestream_of(a, m) for a, m, _ in CASES])
    dts = jnp.asarray([dt for *_, dt in CASES])

    def start(q, dt):
        return unsteady.initial_state(traced_step(atlas, q, config, 6, 2.0)[1], dt)

    def advance(state, q):
        return traced_step(atlas, q, config, 6, 2.0)[0](state)

    batched = jax.jit(jax.vmap(advance))
    states, iterations = jax.vmap(start)(qs, dts), []
    for _ in range(4):
        states, record = batched(states, qs)
        iterations.append(np.asarray(record["inner_iters"]))
    iterations = np.stack(iterations)                                     # (steps, cases)
    assert len(set(map(tuple, iterations.T))) > 1, "the cases should not all iterate alike"

    alone = jax.jit(advance)
    for k, (alpha, mach, dt) in enumerate(CASES):
        state, own = start(freestream_of(alpha, mach), dt), []
        for _ in range(4):
            state, record = alone(state, freestream_of(alpha, mach))
            own.append(int(record["inner_iters"]))
        assert own == list(iterations[:, k])
        for single, batch in ((state.newton.U, states.newton.U[k]), (state.U_prev, states.U_prev[k])):
            scale = float(jnp.max(jnp.abs(single)))
            assert float(jnp.max(jnp.abs(single - batch))) < 1e-11 * scale
        assert float(states.dt[k]) == dt and int(states.step_index[k]) == 4


def test_the_march_differentiates_in_the_time_step_and_the_incidence() -> None:
    """Forward mode through two physical steps (``bdf1`` then ``bdf2``) of a
    16 x 16 O-grid, against central differences. Eight inner iterations a
    step whatever the residual (``inner_tol`` out of reach), so the
    differences see the same iteration as the derivative. Measured: CL to
    2.8e-9 and the state to 4.7e-10 in the time step (h = 1e-5 dt), 6e-11
    and 4e-11 in the incidence (h = 1e-5 rad). The derivative was NaN until
    the CFL ramp's first quotient, inf over the norm, was guarded."""
    from tests.karman_trefftz import make_o_grid

    atlas = atlas_of(make_o_grid(16), 2, False)
    config = ImplicitConfig(cfl=1e4, cfl_max=1e8, krylov_tol=1e-10)
    flow = FlowConditions(mach=0.5, alpha_deg=2.0)

    def march(dt, alpha):
        q = freestream_vector(flow.mach, alpha, GAMMA, 2, xp=jnp)
        step, newton = traced_step(atlas, q, config, max_inner_iters=8, inner_tol=30.0)
        state = unsteady.initial_state(newton, dt)
        for _ in range(2):
            state, _ = step(state)
        return state.newton.U, force_coefficients(state.newton.U, atlas, flow, freestream=q)["cl"]

    dt, alpha = 0.2, float(np.deg2rad(2.0))
    value = jax.jit(march)
    derivative = jax.jit(lambda d, a, td, ta: jax.jvp(march, (d, a), (td, ta))[1])
    inside = np.asarray(atlas.interior)
    for tangent, h, tolerance in (((1.0, 0.0), 1e-5 * dt, 3e-8), ((0.0, 1.0), 1e-5, 1e-9)):
        dU, dcl = derivative(dt, alpha, *tangent)
        assert bool(jnp.all(jnp.isfinite(dU)))
        (U_plus, cl_plus), (U_minus, cl_minus) = (value(dt + s * h * tangent[0], alpha + s * h * tangent[1])
                                                  for s in (1.0, -1.0))
        fd_U, fd_cl = np.asarray(U_plus - U_minus) / (2 * h), float(cl_plus - cl_minus) / (2 * h)
        assert abs(float(dcl) - fd_cl) < tolerance * abs(fd_cl)
        gap = np.abs(np.where(inside, np.asarray(dU) - fd_U, 0.0)).max()
        assert gap < tolerance * np.abs(np.where(inside, fd_U, 0.0)).max()
