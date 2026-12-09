"""Prescribed rigid motion (mesh/motion.py): the law, the moved grid, and
the grid fluxes the geometric conservation law constrains."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrans.core.config import MOTION_TYPES, MotionConfig
from jaxrans.mesh.block import metrics
from jaxrans.mesh.motion import (
    MOTIONS, MotionParams, Pose, body_grid_fluxes, face_moments, grid_velocity, motion_params, moved_metrics,
    pitch_plunge, rotation,
)

from ..karman_trefftz import make_o_grid
from .test_grid3d import warped_box


def params(dim: int = 2, **changes) -> MotionParams:
    """A law far from every special value: pitch and plunge, a phase, an
    off-origin pivot."""
    values = dict(pitch_mean=0.1, pitch_amplitude=0.3, plunge_amplitude=0.4, omega=1.3, phase=0.7,
                  pivot=(0.25, 0.1, -0.05)[:dim])
    values.update(changes)
    return MotionParams(*(jnp.asarray(values[k], dtype=jnp.float64) for k in MotionParams._fields))


def o_grid_nodes() -> np.ndarray:
    return np.asarray(make_o_grid(16).nodes)


def cell_sums(fluxes) -> np.ndarray:
    """Net outward value of a face field round each cell (faces point toward
    increasing index)."""
    return sum(np.take(f, range(1, f.shape[a]), axis=a) - np.take(f, range(f.shape[a] - 1), axis=a)
               for a, f in enumerate(np.asarray(f) for f in fluxes))


def cell_scale(fluxes) -> np.ndarray:
    return sum(np.take(np.abs(f), range(1, f.shape[a]), axis=a) + np.take(np.abs(f), range(f.shape[a] - 1), axis=a)
               for a, f in enumerate(np.asarray(f) for f in fluxes))


GRIDS = {"2d_o_grid": o_grid_nodes, "3d_warped": lambda: warped_box()}


# --- The law ----------------------------------------------------------------------


def test_the_registry_is_the_case_types() -> None:
    assert tuple(MOTIONS) == MOTION_TYPES and MOTIONS["none"] is None


def test_the_rates_are_the_time_derivatives_of_the_pose() -> None:
    p = params()
    for t in (0.0, 0.9, 4.2):
        pose, tangent = jax.jvp(lambda s: pitch_plunge(p, s), (jnp.asarray(t),), (jnp.asarray(1.0),))
        assert abs(float(tangent.theta - pose.theta_dot)) < 1e-15
        assert abs(float(tangent.h - pose.h_dot)) < 1e-15


def test_the_law_is_the_harmonic_one() -> None:
    p = params(phase=0.0)
    t = 2.0 * np.pi / float(p.omega) / 4.0                      # a quarter period
    pose = pitch_plunge(p, jnp.asarray(t))
    np.testing.assert_allclose([float(pose.theta), float(pose.h), float(pose.theta_dot), float(pose.h_dot)],
                               [0.1 + 0.3, 0.4, 0.0, 0.0], atol=1e-15)


def central(f, p: MotionParams, field: str, step: float):
    plus = f(p._replace(**{field: getattr(p, field) + step}))
    minus = f(p._replace(**{field: getattr(p, field) - step}))
    return jax.tree_util.tree_map(lambda a, b: (a - b) / (2.0 * step), plus, minus)


@pytest.mark.parametrize("field", ["pitch_mean", "pitch_amplitude", "plunge_amplitude", "omega", "phase"])
def test_the_law_derivatives_match_central_differences(field) -> None:
    p, t = params(), jnp.asarray(3.7)
    f = lambda q: jnp.stack(pitch_plunge(q, t))  # noqa: E731
    direction = jax.tree_util.tree_map(jnp.zeros_like, p)._replace(**{field: jnp.asarray(1.0)})
    _, tangent = jax.jvp(f, (p,), (direction,))
    np.testing.assert_allclose(tangent, central(f, p, field, 1e-6), rtol=1e-8, atol=1e-10)
    assert np.all(np.isfinite(tangent))


def test_the_case_values_become_the_solver_parameters() -> None:
    config = MotionConfig("pitch_plunge", pitch_mean_deg=0.016, pitch_amplitude_deg=2.51, reduced_frequency=0.0814)
    p = motion_params(config, 0.755, 1.0, 2)
    assert float(p.omega) == pytest.approx(2.0 * 0.0814 * 0.755, rel=1e-15)
    assert float(p.pitch_amplitude) == pytest.approx(np.deg2rad(2.51), rel=1e-15)
    np.testing.assert_array_equal(p.pivot, [0.25, 0.0])
    assert motion_params(config, 0.755, 2.0, 3).pivot.shape == (3,)
    assert float(motion_params(config, 0.755, 2.0, 3).omega) == pytest.approx(0.0814 * 0.755, rel=1e-15)
    with pytest.raises(ValueError, match="pivot"):
        motion_params(MotionConfig("pitch_plunge", pivot=(0.25, 0.0, 1.0)), 0.5, 1.0, 2)
    with pytest.raises(ValueError, match="pivot"):
        motion_params(MotionConfig("pitch_plunge", pivot=(0.25, 0.0)), 0.5, 1.0, 3)


@pytest.mark.parametrize("bad", [dict(type="flap"), dict(reduced_frequency=-0.1), dict(pivot=(1.0,)),
                                 dict(pitch_amplitude_deg=float("nan")), dict(pitch_mean_deg=80.0,
                                                                              pitch_amplitude_deg=20.0)])
def test_the_config_refuses_what_cannot_be_run(bad) -> None:
    with pytest.raises(ValueError):
        MotionConfig(**{"type": "pitch_plunge", **bad})


# --- The rigid transformation -------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
def test_the_rotation_is_proper_and_nose_up(dim) -> None:
    R = np.asarray(rotation(jnp.asarray(0.3), dim))
    np.testing.assert_allclose(R @ R.T, np.eye(dim), atol=1e-15)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-15)
    leading_edge = np.zeros(dim)
    leading_edge[0] = -0.25                         # ahead of the pivot
    assert (R @ leading_edge)[dim - 1] > 0.0        # rises
    plane = [0, 2] if dim == 3 else [0, 1]
    np.testing.assert_array_equal(R[np.ix_(plane, plane)], np.asarray(rotation(jnp.asarray(0.3), 2)))


def test_traced_metrics_are_the_numpy_ones() -> None:
    for nodes in (o_grid_nodes(), warped_box()):
        for traced, reference in zip(jax.tree_util.tree_leaves(metrics(jnp.asarray(nodes), xp=jnp)),
                                     jax.tree_util.tree_leaves(metrics(nodes))):
            np.testing.assert_allclose(traced, reference, rtol=1e-14, atol=1e-14 * np.abs(reference).max())


def pose_at(p: MotionParams, t: float = 1.9) -> Pose:
    return pitch_plunge(p, jnp.asarray(t))


@pytest.mark.parametrize("grid", sorted(GRIDS))
def test_a_rigid_motion_keeps_volumes_and_turns_area_vectors(grid) -> None:
    nodes = GRIDS[grid]()
    dim = nodes.shape[0]
    p = params(dim)
    pose = pose_at(p)
    moved = moved_metrics(jnp.asarray(nodes), pose, p.pivot)
    centres, volume, faces = metrics(nodes)
    R = np.asarray(rotation(pose.theta, dim))
    shift = np.asarray(p.pivot) + float(pose.h) * np.eye(dim)[dim - 1]
    expand = lambda v, a: v.reshape(v.shape + (1,) * (a.ndim - 1))  # noqa: E731
    np.testing.assert_allclose(moved.volume, volume, rtol=1e-12)
    for S, S0 in zip(moved.faces, faces):
        turned = np.tensordot(R, S0, axes=1)
        size = np.sqrt(np.sum(S0 ** 2, axis=0))
        assert np.max(np.sqrt(np.sum((np.asarray(S) - turned) ** 2, axis=0)) / size) < 1e-12
    expected = np.tensordot(R, centres - expand(np.asarray(p.pivot), centres), axes=1) + expand(shift, centres)
    np.testing.assert_allclose(moved.centres, expected, atol=1e-13 * np.abs(centres).max())


@pytest.mark.parametrize("grid", sorted(GRIDS))
def test_the_grid_fluxes_of_every_cell_sum_to_zero(grid) -> None:
    """The discrete GCL of a rigid motion: constant volumes, so zero net grid
    flux, at round-off relative to the cell's own fluxes."""
    nodes = GRIDS[grid]()
    p = params(nodes.shape[0])
    moved = moved_metrics(jnp.asarray(nodes), pose_at(p), p.pivot)
    assert np.max(np.abs(cell_sums(moved.grid_fluxes)) / cell_scale(moved.grid_fluxes)) < 1e-13


def test_the_face_velocity_times_the_area_does_not_close_on_warped_faces() -> None:
    """Why ``face_moments`` integrates over the edges: ``w`` at a warped face's
    node mean, dotted with its area vector, leaves a net flux per cell."""
    nodes = warped_box()
    p = params(3)
    pose = pose_at(p)
    moved = moved_metrics(jnp.asarray(nodes), pose, p.pivot)
    naive = []
    for a, S in enumerate(moved.faces):
        x = np.asarray(moved.nodes)
        n = np.moveaxis(x, (1 + a, 1 + (a + 1) % 3, 1 + (a + 2) % 3), (1, 2, 3))
        mean = 0.25 * (n[:, :, :-1, :-1] + n[:, :, 1:, :-1] + n[:, :, 1:, 1:] + n[:, :, :-1, 1:])
        mean = np.moveaxis(mean, (1, 2, 3), (1 + a, 1 + (a + 1) % 3, 1 + (a + 2) % 3))
        naive.append(np.sum(np.asarray(grid_velocity(jnp.asarray(mean), pose, p.pivot)) * np.asarray(S), axis=0))
    assert np.max(np.abs(cell_sums(naive)) / cell_scale(naive)) > 1e-6


def test_2d_grid_fluxes_are_the_midpoint_velocity_times_the_area() -> None:
    nodes = o_grid_nodes()
    p = params(2)
    pose = pose_at(p)
    moved = moved_metrics(jnp.asarray(nodes), pose, p.pivot)
    x = np.asarray(moved.nodes)
    for a, (S, flux) in enumerate(zip(moved.faces, moved.grid_fluxes)):
        mid = 0.5 * (x[:, :, 1:] + x[:, :, :-1]) if a == 0 else 0.5 * (x[:, 1:, :] + x[:, :-1, :])
        w = np.asarray(grid_velocity(jnp.asarray(mid), pose, p.pivot))
        np.testing.assert_allclose(flux, np.sum(w * np.asarray(S), axis=0), rtol=1e-12,
                                   atol=1e-13 * np.abs(flux).max())


def test_3d_grid_fluxes_on_parallelograms_are_the_centroid_velocity_times_the_area() -> None:
    """An affine image of a box has planar parallelogram faces, whose node
    mean is the centroid: there the midpoint rule is exact."""
    axes = [np.linspace(0.0, 1.0, n + 1) for n in (3, 4, 2)]
    box = np.stack(np.meshgrid(*axes, indexing="ij"))
    A = np.array([[1.0, 0.3, -0.2], [0.1, 0.9, 0.25], [0.15, -0.1, 1.2]])
    nodes = np.tensordot(A, box, axes=1) + np.array([0.3, -0.2, 0.4])[:, None, None, None]
    p = params(3)
    pose = pose_at(p)
    moved = moved_metrics(jnp.asarray(nodes), pose, p.pivot)
    x = np.asarray(moved.nodes)
    for a, (S, flux) in enumerate(zip(moved.faces, moved.grid_fluxes)):
        n = np.moveaxis(x, (1 + a, 1 + (a + 1) % 3, 1 + (a + 2) % 3), (1, 2, 3))
        mean = 0.25 * (n[:, :, :-1, :-1] + n[:, :, 1:, :-1] + n[:, :, 1:, 1:] + n[:, :, :-1, 1:])
        mean = np.moveaxis(mean, (1, 2, 3), (1 + a, 1 + (a + 1) % 3, 1 + (a + 2) % 3))
        w = np.asarray(grid_velocity(jnp.asarray(mean), pose, p.pivot))
        np.testing.assert_allclose(flux, np.sum(w * np.asarray(S), axis=0), rtol=1e-12,
                                   atol=1e-13 * np.abs(flux).max())


@pytest.mark.parametrize("grid", sorted(GRIDS))
def test_the_body_basis_grid_fluxes_are_the_moving_grids(grid) -> None:
    """What the residual will use (static faces and moments, a traced pose)
    against the metrics of the moved grid."""
    nodes = GRIDS[grid]()
    p = params(nodes.shape[0])
    pose = pose_at(p)
    _, _, faces = metrics(nodes)
    body = body_grid_fluxes(tuple(jnp.asarray(S) for S in faces),
                            tuple(jnp.asarray(m) for m in face_moments(nodes)), pose, p.pivot)
    moved = moved_metrics(jnp.asarray(nodes), pose, p.pivot)
    for b, m in zip(body, moved.grid_fluxes):
        np.testing.assert_allclose(b, m, rtol=1e-11, atol=1e-12 * np.abs(np.asarray(m)).max())


# --- The two properties ---------------------------------------------------------------


def moved_outputs(nodes: np.ndarray):
    """Moved centres, area vectors and grid fluxes at one time, flat: a
    function of the law's parameters."""
    def f(q: MotionParams) -> jax.Array:
        moved = moved_metrics(jnp.asarray(nodes), pitch_plunge(q, jnp.asarray(2.3)), q.pivot)
        return jnp.concatenate([moved.centres.ravel(), *(S.ravel() for S in moved.faces),
                                *(g.ravel() for g in moved.grid_fluxes)])
    return f


@pytest.mark.parametrize("field", ["pitch_amplitude", "plunge_amplitude", "omega", "pivot"])
def test_moved_metrics_derivatives_match_central_differences(field) -> None:
    nodes = o_grid_nodes()
    f, p = moved_outputs(nodes), params(2)
    direction = jax.tree_util.tree_map(jnp.zeros_like, p)
    direction = direction._replace(**{field: jnp.ones_like(getattr(p, field))})
    _, tangent = jax.jvp(f, (p,), (direction,))
    step = 1e-6
    fd = (f(p._replace(**{field: getattr(p, field) + step})) - f(p._replace(**{field: getattr(p, field) - step}))) \
        / (2.0 * step)
    assert np.all(np.isfinite(tangent))
    np.testing.assert_allclose(tangent, fd, rtol=1e-6, atol=1e-7 * np.abs(np.asarray(tangent)).max())


def test_a_batch_of_motions_under_jit_and_vmap_is_each_motion_alone() -> None:
    nodes = o_grid_nodes()
    f = moved_outputs(nodes)
    batch = [params(2, pitch_amplitude=a, omega=w, pivot=(x, 0.0)) for a, w, x in
             ((0.0, 0.5, 0.25), (0.05, 1.0, 0.0), (0.3, 0.2, 0.5), (0.1, 2.0, 0.35))]
    stacked = jax.tree_util.tree_map(lambda *v: jnp.stack(v), *batch)
    together = jax.jit(jax.vmap(f))(stacked)
    for k, q in enumerate(batch):
        alone = f(q)
        np.testing.assert_allclose(together[k], alone, rtol=1e-14, atol=1e-14 * np.abs(np.asarray(alone)).max())
