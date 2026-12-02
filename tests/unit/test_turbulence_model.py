"""The turbulence-model interface: what every registered model must provide,
and how the numerics hand it the wall distance and its update floors.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from jaxrans.core.config import FlowConditions, NumericsConfig
from jaxrans.core.state import Rows
from jaxrans.numerics import boundary as bc
from jaxrans.numerics.residual import make_residual
from jaxrans.physics.turbulence_model import Local, TurbulenceModel
from jaxrans.physics.turbulence_registry import TURBULENCE_MODELS, turbulence_model
from jaxrans.solvers.implicit import relax
from tests.karman_trefftz import make_o_grid
from tests.single import atlas_of


def flow(model: str) -> FlowConditions:
    return FlowConditions(0.2, 2.0, 5e6, sutherland_ratio=198.6 / 540.0, turbulence=model)


def test_no_model_and_an_unknown_one() -> None:
    assert turbulence_model(FlowConditions(0.5, reynolds=1e4)) is None
    with pytest.raises(ValueError, match="unknown turbulence model 'k_tau'"):
        turbulence_model(flow("k_tau"))
    with pytest.raises(ValueError, match="needs a Reynolds number"):
        FlowConditions(0.5, turbulence="sa_noft2")


@pytest.mark.parametrize("name", sorted(TURBULENCE_MODELS))
def test_every_model_fills_the_interface(name) -> None:
    """Shapes of every method at a boundary-layer-like state, in 2D and 3D:
    one entry per row; diffusion positive; the preconditioner's source
    derivative not negative."""
    model = turbulence_model(flow(name))
    assert isinstance(model, TurbulenceModel)
    n = model.n_rows
    assert n == len(model.names) == len(model.relax_floors) == len(model.freestream) >= 1
    assert n == len(model.fields) == len(model.equations)          # result files, history
    assert all(f > 0.0 for f in model.relax_floors)
    rng = np.random.default_rng(1)
    for dim in (2, 3):
        shape = (7,)
        phi = jnp.asarray(np.asarray(model.freestream)[:, None] * (1.0 + 50.0 * rng.random((n,) + shape)))
        at = Local(rho=jnp.asarray(1.0 + 0.1 * rng.random(shape)), phi=phi,
                   mu=jnp.full(shape, flow(name).mu_inf),
                   grad_v=jnp.asarray(rng.standard_normal((dim, dim) + shape)),
                   grad_phi=jnp.asarray(rng.standard_normal((dim, n) + shape)),
                   distance=jnp.asarray(1e-4 + rng.random(shape)))
        mu_t = model.eddy_viscosity(at)
        assert mu_t.shape == shape and bool(jnp.all(mu_t >= 0.0))
        assert model.eddy_viscosity(Local(at.rho, at.phi, at.mu)).shape == shape     # no gradients: an estimate
        diffusion = model.diffusion(at, mu_t)
        assert diffusion.shape == (n,) + shape and bool(jnp.all(diffusion > 0.0))
        assert model.diffusion(Local(at.rho, at.phi, at.mu), mu_t).shape == (n,) + shape
        source = model.source(at)
        assert source.shape == (n,) + shape and bool(jnp.all(jnp.isfinite(source)))
        diagonal = model.source_diagonal(Local(at.rho, at.phi, at.mu, at.grad_v, None, at.distance))
        assert diagonal.shape == (n,) + shape and bool(jnp.all(diagonal >= 0.0))
        extra = model.extra_stress(at.grad_v, mu_t)
        assert (extra is None) == (model.c_cr1 == 0.0)
        q = jnp.concatenate([jnp.ones((dim + 2,) + shape), phi])
        ghost = model.wall_ghost(q, at.distance, 1.4, dim)
        assert ghost.shape == (n,) + shape


def test_walls_get_the_wall_distance_and_only_walls() -> None:
    """``Face.distance`` holds the distance of the cells a wall's ghosts read,
    and is ``None`` on every other kind, or without a model."""
    grid = make_o_grid(16, 24, 1e-3)
    atlas = atlas_of(grid, 2, True)
    op = make_residual(atlas, flow("sa_noft2"), NumericsConfig(limiter="none"))
    flat = op.distance.reshape(-1)
    with_model = bc.Conditions(op.q_inf, 1.4, lambda m: None, op.model, flat)
    without = bc.Conditions(op.q_inf, 1.4, lambda m: None)
    kinds = set()
    for stage in atlas.stages:
        for kind, source, normal, midpoint in stage.conditions:
            kinds.add(kind)
            face = bc.boundary_face(kind, source, normal, midpoint, with_model)
            if kind in bc.WALLS:
                assert np.array_equal(np.asarray(face.distance), np.asarray(flat)[source])
                assert float(jnp.min(face.distance)) > 0.0
            else:
                assert face.distance is None
            assert bc.boundary_face(kind, source, normal, midpoint, without).distance is None
    assert "no_slip_wall" in kinds and "far_field" in kinds


def test_a_model_sets_its_rows_on_the_wall() -> None:
    """A model's wall rule replaces the odd ghost: here a row held at a value
    that depends on the wall distance (as omega is in k-omega models)."""

    class Held(TurbulenceModel):
        names = ("odd", "held")
        relax_floors = (1.0, 1.0)

        def wall_ghost(self, q, distance, gamma, components):
            phi = q[Rows(components).turbulence]
            return jnp.stack([-phi[0], 2.0 / distance**2 - phi[1]])

    rng = np.random.default_rng(2)
    q = jnp.asarray(1.0 + rng.random((6, 5)))
    normal = jnp.asarray(np.stack([np.zeros(5), np.ones(5)]))
    d = jnp.asarray(0.1 + rng.random(5))
    face = bc.Face(normal, jnp.zeros((2, 5)), d)
    ghost = bc.no_slip_wall(q, face, bc.Conditions(q[:, 0], 1.4, lambda m: None, Held(), None))
    np.testing.assert_array_equal(np.asarray(ghost[4]), -np.asarray(q[4]))
    np.testing.assert_allclose(0.5 * np.asarray(ghost[5] + q[5]), 1.0 / np.asarray(d) ** 2, rtol=1e-14)
    np.testing.assert_array_equal(np.asarray(ghost[1:3]), -np.asarray(q[1:3]))
    plain = bc.no_slip_wall(q, face, bc.Conditions(q[:, 0], 1.4, lambda m: None))
    np.testing.assert_array_equal(np.asarray(plain[4:]), -np.asarray(q[4:]))


def test_update_relaxation_uses_each_rows_floor() -> None:
    """A row far below its floor is measured against the floor: the same
    update is cut with a small floor and passes whole with a large one."""
    U = jnp.asarray(np.stack([np.ones(4), 0.2 * np.ones(4), np.zeros(4), 2.0 * np.ones(4),
                              1e-3 * np.ones(4), 5.0 * np.ones(4)]))
    dU = jnp.zeros_like(U).at[4].set(1e-3).at[5].set(0.5)
    _, tight = relax(dU, U, 1.4, 0.2, 2, floors=(1e-3, 1.0))
    np.testing.assert_allclose(float(tight), 0.2, rtol=1e-12)          # row 4 doubles
    _, loose = relax(dU, U, 1.4, 0.2, 2, floors=(1.0, 1.0))
    assert float(loose) == 1.0                                          # 1e-3 of floor 1, 10 % of row 5
    _, default = relax(dU, U, 1.4, 0.2, 2)
    assert float(default) == 1.0


def test_positive_rows_lose_at_most_half_per_step() -> None:
    """Cell by cell, and only the rows the model marks: a step to a negative
    value is cut to half the old one, growth and the other rows are untouched,
    a value already negative is left alone."""
    from jaxrans.solvers.implicit import POSITIVE_DECREASE, keep_positive

    U = jnp.asarray(np.stack([np.ones(4)] * 4 + [np.array([2.0, 2.0, 2.0, -1.0]), np.array([4.0, 4.0, 4.0, 4.0])]))
    candidate = U.at[4].set(jnp.asarray([-3.0, 1.5, 9.0, -5.0])).at[5].set(jnp.asarray([-1.0, 0.1, 3.0, 8.0]))
    kept = np.asarray(keep_positive(candidate, U, 2, (True, False)))
    np.testing.assert_array_equal(kept[4], [2.0 * (1.0 - POSITIVE_DECREASE), 1.5, 9.0, -5.0])
    np.testing.assert_array_equal(kept[5], np.asarray(candidate[5]))
    np.testing.assert_array_equal(kept[:4], np.asarray(candidate[:4]))
    for name in TURBULENCE_MODELS:
        model = turbulence_model(flow(name))
        assert model.positive == () or len(model.positive) == model.n_rows


def test_a_run_starts_from_the_far_field_unless_the_model_says_otherwise() -> None:
    grid = make_o_grid(16, 24, 1e-3)
    atlas = atlas_of(grid, 2, True)
    op = make_residual(atlas, flow("sa_noft2"), NumericsConfig(limiter="none"))
    assert op.model.initial_rows(op.distance) is None and op.initial_turbulence is None
    U = np.asarray(op.initial_state())
    assert np.all(U[4] == U[0] * 3.0)
