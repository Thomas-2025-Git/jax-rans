"""The flux through a moving face (numerics/riemann.py, ``in_face_frame``)
and the face velocities of a rigid motion (mesh/motion.py): consistency,
a uniform stream kept on a pitching and plunging grid, the two properties."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrans.core.state import dot, primitive_to_conservative, split
from jaxrans.mesh.motion import (
    MotionParams, face_centres, face_velocities, grid_velocity, moved_metrics, pitch_plunge,
)
from jaxrans.numerics import boundary as bc
from jaxrans.numerics.riemann import FLUXES, in_face_frame

from .test_motion import GRIDS, cell_scale, cell_sums, o_grid_nodes, params

GAMMA = 1.4


def slow(dim: int = 2, **changes) -> MotionParams:
    """``params`` at a pitch rate of the size of the AGARD cases': the outer
    faces of the O-grid (149 chords) sweep at up to 1.6, three times the
    stream. (``params``' rates, 40 times larger, are for the metrics: the
    energy flux's boost cancels terms of size ``|w|^2`` and would measure
    that cancellation instead.)"""
    return params(dim, **{"pitch_amplitude": 0.05, "omega": 0.2, **changes})


def uniform(dim: int, shape) -> jnp.ndarray:
    velocity = [0.5, 0.1, 0.05][:dim]
    q = jnp.asarray([1.0, *velocity, 1.0 / GAMMA])
    return jnp.broadcast_to(q.reshape((dim + 2,) + (1,) * len(shape)), (dim + 2, *shape))


def random_state(rng, dim: int, n: int) -> jnp.ndarray:
    rho = rng.uniform(0.6, 1.4, n)
    velocity = rng.uniform(-0.6, 0.6, (dim, n))
    p = rng.uniform(0.5, 1.0, n)
    return jnp.asarray(np.concatenate([rho[None], velocity, p[None]]))


@pytest.mark.parametrize("name", sorted(FLUXES))
@pytest.mark.parametrize("dim", [2, 3])
def test_equal_states_give_the_flux_less_the_swept_state(name, dim) -> None:
    rng = np.random.default_rng(3)
    q, s, w = random_state(rng, dim, 50), jnp.asarray(rng.normal(size=(dim, 50))), jnp.asarray(rng.normal(size=(dim, 50)))
    rho, velocity, p = split(q, dim)
    U = primitive_to_conservative(rho, velocity, p, GAMMA)
    expected = FLUXES[name](q, q, s, GAMMA) - U * dot(w, s)[None]
    np.testing.assert_allclose(in_face_frame(FLUXES[name], q, q, s, GAMMA, w), expected, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("name", sorted(FLUXES))
def test_a_face_at_rest_is_the_static_flux_bitwise(name) -> None:
    rng = np.random.default_rng(4)
    qL, qR, s = random_state(rng, 2, 40), random_state(rng, 2, 40), jnp.asarray(rng.normal(size=(2, 40)))
    np.testing.assert_array_equal(in_face_frame(FLUXES[name], qL, qR, s, GAMMA, jnp.zeros_like(s)),
                                  FLUXES[name](qL, qR, s, GAMMA))


def moving_fluxes(nodes, q: MotionParams, t: float, states=None, name: str = "hllc"):
    """The face-frame fluxes of every face of the grid moved to the pose at
    ``t``: of a uniform stream, or of ``states`` (left, right) per family."""
    pose = pitch_plunge(q, jnp.asarray(t))
    moved = moved_metrics(jnp.asarray(nodes), pose, q.pivot)
    w = face_velocities(face_centres(moved.nodes, jnp), moved.faces, moved.grid_fluxes,
                        lambda x: grid_velocity(x, pose, q.pivot))
    dim = nodes.shape[0]
    out = []
    for a, (S, wf) in enumerate(zip(moved.faces, w)):
        left, right = (uniform(dim, S.shape[1:]),) * 2 if states is None else states[a]
        out.append(in_face_frame(FLUXES[name], left, right, S, GAMMA, wf))
    return out


@pytest.mark.parametrize("name", sorted(FLUXES))
@pytest.mark.parametrize("grid", sorted(GRIDS))
def test_a_uniform_stream_stays_uniform_on_a_moving_grid(grid, name) -> None:
    """Free-stream preservation at the flux level: the net face-frame flux of
    a uniform stream round every cell of a pitching and plunging grid is
    round-off, every row (closure of S, and the GCL of the grid fluxes)."""
    nodes = GRIDS[grid]()
    q = slow(nodes.shape[0])
    for t in (0.0, 1.9):
        fluxes = moving_fluxes(nodes, q, t, name=name)
        for row in range(nodes.shape[0] + 2):
            rows = [f[row] for f in fluxes]
            assert np.max(np.abs(cell_sums(rows)) / cell_scale(rows)) < 1e-13, (t, row)


def nonuniform_states(nodes, seed: int = 5):
    dim = nodes.shape[0]
    rng = np.random.default_rng(seed)
    shapes = [S.shape[1:] for S in moved_metrics(jnp.asarray(nodes), pitch_plunge(params(dim), jnp.asarray(0.0)),
                                                  params(dim).pivot).faces]
    def state(shape):
        n = int(np.prod(shape))
        return random_state(rng, dim, n).reshape((dim + 2, *shape))
    return [(state(s), state(s)) for s in shapes]


def flat_fluxes(nodes, states):
    def f(q: MotionParams) -> jax.Array:
        return jnp.concatenate([F.ravel() for F in moving_fluxes(nodes, q, 2.3, states)])
    return f


@pytest.mark.parametrize("field", ["pitch_amplitude", "plunge_amplitude", "omega", "pivot"])
def test_moving_fluxes_derivatives_match_central_differences(field) -> None:
    nodes = o_grid_nodes()
    f, p = flat_fluxes(nodes, nonuniform_states(nodes)), slow(2)
    direction = jax.tree_util.tree_map(jnp.zeros_like, p)._replace(**{field: jnp.ones_like(getattr(p, field))})
    _, tangent = jax.jvp(f, (p,), (direction,))
    step = 1e-6
    fd = (f(p._replace(**{field: getattr(p, field) + step})) - f(p._replace(**{field: getattr(p, field) - step}))) \
        / (2.0 * step)
    assert np.all(np.isfinite(tangent))
    np.testing.assert_allclose(tangent, fd, rtol=1e-5, atol=1e-6 * np.abs(np.asarray(tangent)).max())


def test_a_batch_of_motions_gives_each_motions_fluxes() -> None:
    nodes = o_grid_nodes()
    f = flat_fluxes(nodes, nonuniform_states(nodes))
    batch = [slow(2, pitch_amplitude=a, omega=w, plunge_amplitude=h) for a, w, h in
             ((0.0, 0.5, 0.0), (0.05, 0.2, 0.3), (0.1, 0.1, 0.1))]
    together = jax.jit(jax.vmap(f))(jax.tree_util.tree_map(lambda *v: jnp.stack(v), *batch))
    for k, q in enumerate(batch):
        alone = f(q)
        np.testing.assert_allclose(together[k], alone, rtol=1e-12, atol=1e-12 * np.abs(np.asarray(alone)).max())


# --- Moving boundaries ---------------------------------------------------------------


def boundary(dim: int = 2, n: int = 30, seed: int = 6):
    """Cells beside a boundary, their faces (random unit normals), the
    freestream, and a face velocity of the size a pitching grid gives."""
    rng = np.random.default_rng(seed)
    normal = rng.normal(size=(dim, n))
    face = bc.Face(jnp.asarray(normal / np.linalg.norm(normal, axis=0)), jnp.asarray(rng.normal(size=(dim, n))))
    q_inf = jnp.asarray([1.0, *[0.5, 0.1, 0.05][:dim], 1.0 / GAMMA])
    reference = lambda m: jnp.broadcast_to(q_inf[:, None], (dim + 2, m.shape[1]))  # noqa: E731
    w = jnp.asarray(0.3 * rng.normal(size=(dim, n)))
    return random_state(rng, dim, n), face, q_inf, reference, w


def conditions(q_inf, reference, w=None):
    return bc.Conditions(q_inf, GAMMA, reference, None if w is None else (lambda m: w))


@pytest.mark.parametrize("kind", ["slip_wall", "no_slip_wall", "symmetry", "far_field"])
def test_a_boundary_at_rest_is_the_static_condition_bitwise(kind) -> None:
    q, face, q_inf, reference, w = boundary()
    np.testing.assert_array_equal(bc.CONDITIONS[kind](q, face, conditions(q_inf, reference, jnp.zeros_like(w))),
                                  bc.CONDITIONS[kind](q, face, conditions(q_inf, reference)))


@pytest.mark.parametrize("dim", [2, 3])
def test_a_moving_no_slip_wall_moves_its_fluid_with_it(dim) -> None:
    q, face, q_inf, reference, w = boundary(dim)
    ghost = bc.no_slip_wall(q, face, conditions(q_inf, reference, w))
    np.testing.assert_allclose(0.5 * (ghost[1:1 + dim] + q[1:1 + dim]), w, atol=1e-15)
    np.testing.assert_array_equal(np.asarray(ghost)[[0, dim + 1]], np.asarray(q)[[0, dim + 1]])


@pytest.mark.parametrize("kind", ["slip_wall", "symmetry"])
@pytest.mark.parametrize("dim", [2, 3])
def test_a_moving_slip_wall_passes_no_mass_relative_to_it(kind, dim) -> None:
    q, face, q_inf, reference, w = boundary(dim)
    ghost = bc.CONDITIONS[kind](q, face, conditions(q_inf, reference, w))
    relative = 0.5 * (ghost[1:1 + dim] + q[1:1 + dim]) - w
    np.testing.assert_allclose(dot(relative, face.normal), 0.0, atol=1e-15)
    tangential = lambda v: v - dot(v, face.normal) * face.normal  # noqa: E731
    np.testing.assert_allclose(tangential(ghost[1:1 + dim] - w), tangential(q[1:1 + dim] - w), atol=1e-15)


@pytest.mark.parametrize("dim", [2, 3])
def test_a_moving_far_field_keeps_an_undisturbed_freestream(dim) -> None:
    _, face, q_inf, reference, w = boundary(dim)
    q = reference(face.midpoint)
    ghost = bc.far_field(q, face, conditions(q_inf, reference, w))
    np.testing.assert_allclose(ghost, q, rtol=1e-14, atol=1e-15)


def test_a_far_boundary_moving_out_faster_than_the_flow_takes_in_the_freestream() -> None:
    """At rest the flow leaves through the face (entropy from the cell);
    when the face moves outward faster, it enters (entropy of the reference)."""
    _, _, q_inf, reference, _ = boundary(2, n=1)
    n = jnp.asarray([[1.0], [0.0]])                     # the freestream leaves at 0.5
    face = bc.Face(n, jnp.zeros((2, 1)))
    q = jnp.asarray([[1.3], [0.2], [0.0], [1.3 / GAMMA]])  # leaving at 0.2, at the freestream's sound speed
    entropy = lambda g: g[3] / g[0] ** GAMMA  # noqa: E731
    at_rest = bc.far_field(q, face, conditions(q_inf, reference))
    moving = bc.far_field(q, face, conditions(q_inf, reference, 0.6 * n))
    assert float(entropy(at_rest)[0]) == pytest.approx(float(entropy(q)[0]), rel=1e-12)
    assert float(entropy(moving)[0]) == pytest.approx(1.0 / GAMMA, rel=1e-12)


@pytest.mark.parametrize("kind", ["slip_wall", "no_slip_wall", "far_field"])
def test_moving_conditions_derivatives_and_batches(kind) -> None:
    q, face, q_inf, reference, w = boundary()
    f = lambda v: bc.CONDITIONS[kind](q, face, conditions(q_inf, reference, v))  # noqa: E731
    direction = jnp.asarray(np.random.default_rng(7).normal(size=w.shape))
    _, tangent = jax.jvp(f, (w,), (direction,))
    step = 1e-6
    fd = (f(w + step * direction) - f(w - step * direction)) / (2.0 * step)
    assert np.all(np.isfinite(tangent))
    np.testing.assert_allclose(tangent, fd, rtol=1e-6, atol=1e-8)
    batch = jnp.stack([w, 0.5 * w, -w])
    together = jax.jit(jax.vmap(f))(batch)
    for k in range(3):
        np.testing.assert_allclose(together[k], f(batch[k]), rtol=1e-14, atol=1e-15)
