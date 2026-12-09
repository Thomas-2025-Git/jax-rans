"""The residual of a grid in prescribed rigid motion (numerics/residual.py,
``frame``): free-stream preservation (the GCL with the flux and the
boundary conditions), the body-basis evaluation against the moved grid's,
the grid at rest unchanged, and the two properties."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrans.core.config import FlowConditions, NumericsConfig
from jaxrans.mesh.atlas import build_atlas
from jaxrans.mesh.block import Grid
from jaxrans.mesh.mesh import assign_conditions
from jaxrans.core.state import dot, split
from jaxrans.mesh.motion import Frame, MotionParams, Pose, moved_nodes, pitch_plunge, rotation, vertical
from jaxrans.numerics.residual import make_residual, primitive_from_conservative, turn_vectors

from ..karman_trefftz import make_o_grid
from ..unit.test_moving_flux import slow as params

FLOW = FlowConditions(mach=0.5, alpha_deg=3.0)


def atlas(inner: str = "slip_wall", nodes: np.ndarray | None = None):
    """A 16 x 16 O-grid round a Karman-Trefftz airfoil; ``inner`` is the
    condition on the airfoil (``far_field``: an annulus with no body)."""
    grid = make_o_grid(16)
    if nodes is not None:
        grid = Grid.from_node_array(nodes, grid.sides)
    return build_atlas(assign_conditions(grid, {"wall": inner, "farfield": "far_field"}), 2)


def frame(q: MotionParams, t: float = 1.9) -> Frame:
    return Frame(pitch_plunge(q, jnp.asarray(t)), q.pivot)


def perturbed(U: jax.Array, seed: int = 8) -> jax.Array:
    rng = np.random.default_rng(seed)
    return U * (1.0 + 0.01 * jnp.asarray(rng.uniform(-1.0, 1.0, U.shape)))


@pytest.mark.parametrize("flux", ["hllc", "roe"])
@pytest.mark.parametrize("limiter", ["minmod", "none"])
def test_a_uniform_stream_stays_uniform_on_a_pitching_plunging_grid(flux, limiter) -> None:
    """No body (far field inside and out): the stream is a solution whatever
    the grid does, so the residual is round-off, relative to the largest
    face area (fluxes are of order one per unit area)."""
    a = atlas("far_field")
    numerics = NumericsConfig(flux=flux, limiter=limiter)
    for t in (0.0, 1.9, 4.4):
        operator = make_residual(a, FLOW, numerics, frame=frame(params(2), t))
        R = np.asarray(operator.residual(operator.initial_state()))[:, a.interior]
        scale = max(float(np.abs(np.asarray(S)).max()) for S in a.grid.faces)
        assert np.abs(R).max() < 1e-12 * scale, (t, np.abs(R).max() / scale)


def test_a_grid_at_rest_gives_the_static_residual_bitwise() -> None:
    a = atlas()
    numerics = NumericsConfig()
    static = make_residual(a, FLOW, numerics)
    zero = jnp.asarray(0.0)
    at_rest = make_residual(a, FLOW, numerics, frame=Frame(Pose(zero, zero, zero, zero), params(2).pivot))
    U = perturbed(static.initial_state())
    np.testing.assert_array_equal(at_rest.residual(U), static.residual(U))


@pytest.mark.parametrize("flux", ["hllc", "roe"])
def test_the_body_basis_residual_is_the_moved_grids(flux) -> None:
    """Without a limiter the scheme is rotation-covariant: the residual on
    the reference grid in the body basis equals that on the grid moved to
    the pose (in the inertial frame, at rest in its own orientation), for a
    non-uniform state, slip wall and far field included."""
    q = params(2)
    f = frame(q)
    numerics = NumericsConfig(flux=flux, limiter="none")
    reference = atlas()
    nodes = np.asarray(moved_nodes(jnp.asarray(reference.mesh[0].nodes), f.pose, q.pivot))
    moved = atlas(nodes=nodes)
    zero = jnp.asarray(0.0)
    inertial = Frame(Pose(zero, f.pose.theta_dot, zero, f.pose.h_dot), q.pivot + f.pose.h * vertical(2))
    body = make_residual(reference, FLOW, numerics, frame=f)
    U = perturbed(body.initial_state())
    R_body = np.asarray(body.residual(U))[:, reference.interior]
    R_moved = np.asarray(make_residual(moved, FLOW, numerics, frame=inertial).residual(U))[:, moved.interior]
    assert np.abs(R_body - R_moved).max() < 1e-11 * np.abs(R_moved).max()


def flat_residual(a, numerics, U):
    def f(q: MotionParams) -> jax.Array:
        return make_residual(a, FLOW, numerics, frame=frame(q, 2.3)).residual(U)[:, a.interior].ravel()
    return f


@pytest.mark.parametrize("field", ["pitch_amplitude", "plunge_amplitude", "omega", "pivot"])
def test_moving_residual_derivatives_match_central_differences(field) -> None:
    a = atlas()
    numerics = NumericsConfig(limiter="none")
    f, p = flat_residual(a, numerics, perturbed(make_residual(a, FLOW, numerics).initial_state())), params(2)
    direction = jax.tree_util.tree_map(jnp.zeros_like, p)._replace(**{field: jnp.ones_like(getattr(p, field))})
    _, tangent = jax.jvp(f, (p,), (direction,))
    # A short step: the fluxes have kinks (|V.n - w.n| and the sonic points
    # of the waves, now relative to moving faces), and a 1e-6 step in the
    # pitch amplitude moves the outer faces' velocity across one on a few
    # faces of this grid.
    step = 1e-8
    fd = (f(p._replace(**{field: getattr(p, field) + step})) - f(p._replace(**{field: getattr(p, field) - step}))) \
        / (2.0 * step)
    assert np.all(np.isfinite(tangent))
    # The differences' round-off: 1e-16 of fluxes of a few hundred, over the step.
    np.testing.assert_allclose(tangent, fd, rtol=1e-4, atol=2e-5 + 1e-6 * np.abs(np.asarray(tangent)).max())


def test_a_batch_of_motions_gives_each_motions_residual() -> None:
    a = atlas()
    numerics = NumericsConfig()
    f = flat_residual(a, numerics, perturbed(make_residual(a, FLOW, numerics).initial_state()))
    batch = [params(2, pitch_amplitude=amp, omega=w, plunge_amplitude=h) for amp, w, h in
             ((0.0, 0.5, 0.0), (0.05, 0.2, 0.3), (0.1, 0.1, 0.1))]
    together = jax.jit(jax.vmap(f))(jax.tree_util.tree_map(lambda *v: jnp.stack(v), *batch))
    for k, q in enumerate(batch):
        alone = f(q)
        np.testing.assert_allclose(together[k], alone, rtol=1e-12, atol=1e-12 * np.abs(np.asarray(alone)).max())


def test_the_wave_speeds_are_those_relative_to_the_moving_faces() -> None:
    """The implicit path's ``|V . S - w . S| + a |S|``, with the state in the
    body basis; at rest, the static wave speeds bitwise."""
    a = atlas()
    numerics = NumericsConfig()
    static = make_residual(a, FLOW, numerics)
    U = perturbed(static.initial_state())
    zero = jnp.asarray(0.0)
    at_rest = make_residual(a, FLOW, numerics, frame=Frame(Pose(zero, zero, zero, zero), params(2).pivot))
    for x, y in zip(at_rest.wave_speeds(U), static.wave_speeds(U)):
        np.testing.assert_array_equal(x, y)
    f = frame(params(2))
    moving = make_residual(a, FLOW, numerics, frame=f)
    R = rotation(f.pose.theta, 2)
    q = primitive_from_conservative(turn_vectors(U, R.T), FLOW.gamma, 2)
    for lam, qf, S, w in zip(moving.wave_speeds(U), a.face_averages(q), a.grid.faces, moving.moving.face_velocities):
        rho, velocity, p = split(qf, 2)
        expected = jnp.abs(dot(velocity - w, S)) + jnp.sqrt(FLOW.gamma * p / rho) * jnp.sqrt(dot(S, S))
        np.testing.assert_allclose(lam, expected, rtol=1e-12, atol=1e-14)


def test_a_batch_of_motions_gives_each_motions_wave_speeds() -> None:
    a = atlas()
    numerics = NumericsConfig()
    U = perturbed(make_residual(a, FLOW, numerics).initial_state())

    def f(q: MotionParams) -> jax.Array:
        lambdas = make_residual(a, FLOW, numerics, frame=frame(q, 2.3)).wave_speeds(U)
        return jnp.concatenate([lam.ravel() for lam in lambdas])

    batch = [params(2, pitch_amplitude=amp, omega=w) for amp, w in ((0.0, 0.5), (0.05, 0.2), (0.1, 0.1))]
    together = jax.jit(jax.vmap(f))(jax.tree_util.tree_map(lambda *v: jnp.stack(v), *batch))
    for k, q in enumerate(batch):
        np.testing.assert_allclose(together[k], f(q), rtol=1e-13, atol=1e-14)
