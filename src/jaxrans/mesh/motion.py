"""Prescribed rigid-body motion: the law, the pose, the moved grid and its
exact grid fluxes.

A body pitches by ``theta`` (nose up) about a pivot ``c`` and plunges by
``h`` along the vertical axis ``e_v`` (y in 2D, z in 3D). A point moves as

    x(t) = R(theta) (x0 - c) + c + h e_v,    w(x) = theta_dot J (x - c - h e_v) + h_dot e_v

with ``R = exp(theta J)`` and ``J`` the generator of a nose-up rotation about
the spanwise axis (z in 2D, y in 3D; ``R^T J R = J``). Why the solver
evaluates the moving-grid (ALE) residual in the body basis, on the static
reference grid, rather than moving the metrics: docs/dev/notes.md, section
``mesh/motion.py``.

The grid flux of a face, ``int w . dA``, is what the geometric conservation
law constrains (Thomas and Lombard, AIAA J. 17 (1979) 1030-1037). Volumes
are constant under a rigid motion, so the discrete law (Farhat, Geuzaine and
Grandmont, J. Comput. Phys. 174 (2001) 669-694) asks that the grid fluxes of
every cell sum to zero at the instant the residual is taken. The translation
part does by the closure of the area vectors. The rotation part is
``theta_dot int (J x) . dA``, and for the spanwise unit vector ``e``

    int (J x) . dA = e . int x x dA = -(1/2) e . oint |x|^2 dl

(Stokes' theorem), a sum over the face's straight edges that Simpson's rule
integrates exactly; every edge is shared by two faces of a cell in opposite
senses, so the cell sum vanishes, on warped 3D faces too. ``face_moments``
holds ``int (J x) . dA`` per face, taken about the face's node mean for
accuracy far from the origin. The analytic grid velocity at the step's
time is used, not backward differences of the node positions: those are
not divergence-free for a rotation.

Everything a batch varies (the law's parameters, the pivot, the time) is a
traced array (``MotionParams``); the law is smooth in all of them. The motion
type is a registry (``MOTIONS``), resolved before tracing; ``none`` means no
pose at all, so the static path is untouched.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..core.config import MotionConfig
from .block import metrics


class MotionParams(NamedTuple):
    """A pitch-plunge law in the solver's units: angles in radians, ``omega``
    per unit of solver time (``reference_length / a_inf``), ``pivot (d,)``.

        theta = pitch_mean + pitch_amplitude sin(omega t + phase)
        h     = plunge_amplitude sin(omega t)
    """

    pitch_mean: Array
    pitch_amplitude: Array
    plunge_amplitude: Array
    omega: Array
    phase: Array
    pivot: Array


class Pose(NamedTuple):
    """Where the body is at one instant, and how fast it moves."""

    theta: Array
    theta_dot: Array
    h: Array
    h_dot: Array


Law = Callable[[MotionParams, Array], Pose]


def pitch_plunge(params: MotionParams, t: Array) -> Pose:
    """Harmonic pitch, ahead of a harmonic plunge by ``phase``."""
    pitch_arg = params.omega * t + params.phase
    plunge_arg = params.omega * t
    return Pose(params.pitch_mean + params.pitch_amplitude * jnp.sin(pitch_arg),
                params.pitch_amplitude * params.omega * jnp.cos(pitch_arg),
                params.plunge_amplitude * jnp.sin(plunge_arg),
                params.plunge_amplitude * params.omega * jnp.cos(plunge_arg))


MOTIONS: dict[str, Law | None] = {"none": None, "pitch_plunge": pitch_plunge}
"""``motion.type`` -> its law; ``none`` has no pose (the grid does not move).
The names are ``core.config.MOTION_TYPES``, which the case schema offers."""


def get_motion(name: str) -> Law | None:
    try:
        return MOTIONS[name]
    except KeyError:
        raise KeyError(f"unknown motion '{name}'. Available: {sorted(MOTIONS)}") from None


def motion_params(config: MotionConfig, mach, reference_length: float, dim: int, dtype=jnp.float64) -> MotionParams:
    """The traced parameters of ``config`` for a grid of ``dim`` dimensions:
    degrees to radians, and ``omega = 2 k U_inf / L`` in the solver's time
    unit, where ``U_inf = M`` (core/constants.py). ``mach`` may be traced."""
    pivot = tuple(config.pivot)
    if dim == 2 and len(pivot) == 3:
        if pivot[2] != 0.0:
            raise ValueError(f"a 2D grid's pivot is [x, y]; got z = {pivot[2]}")
        pivot = pivot[:2]
    if len(pivot) != dim:
        raise ValueError(f"the pivot of a {dim}D grid has {dim} coordinates, got {list(config.pivot)}")
    scalar = lambda v: jnp.asarray(v, dtype=dtype)  # noqa: E731
    return MotionParams(scalar(np.deg2rad(config.pitch_mean_deg)), scalar(np.deg2rad(config.pitch_amplitude_deg)),
                        scalar(config.plunge_amplitude),
                        2.0 * config.reduced_frequency * jnp.asarray(mach, dtype=dtype) / reference_length,
                        scalar(np.deg2rad(config.phase_deg)), jnp.asarray(pivot, dtype=dtype))


# --- The rigid transformation ------------------------------------------------------


def generator(dim: int, xp=jnp):
    """``J``: ``J r`` is the velocity of ``r`` in a unit nose-up pitch rate,
    about z in 2D (clockwise in x-y), about y in 3D (x toward -z)."""
    if dim == 2:
        return xp.asarray([[0.0, 1.0], [-1.0, 0.0]])
    if dim == 3:
        return xp.asarray([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    raise ValueError(f"grids are 2D or 3D, got {dim}")


def vertical(dim: int, xp=jnp):
    """``e_v``, the plunge direction: y in 2D, z in 3D."""
    return xp.eye(dim)[dim - 1]


def rotation(theta: Array, dim: int) -> Array:
    """``R = exp(theta J) = cos(theta) (I - P) + sin(theta) J + P``, ``P = I + J^2``
    the projector on the pitch axis (zero in 2D): every entry is ``cos``,
    ``sin``, 0 or 1 exactly."""
    J = generator(dim)
    P = jnp.eye(dim) + J @ J
    return jnp.cos(theta) * (jnp.eye(dim) - P) + jnp.sin(theta) * J + P


def _apply(matrix: Array, vectors: Array) -> Array:
    """``matrix @ v`` for every vector of a field ``(d, ...)``."""
    return jnp.tensordot(matrix, vectors, axes=1)


def _column(v: Array, ndim: int) -> Array:
    return jnp.reshape(v, v.shape + (1,) * (ndim - 1))


def moved_nodes(nodes: Array, pose: Pose, pivot: Array) -> Array:
    """Reference nodes ``(d, ...)`` at ``pose``: ``R (x0 - c) + c + h e_v``."""
    dim = nodes.shape[0]
    c = _column(pivot, nodes.ndim)
    return _apply(rotation(pose.theta, dim), nodes - c) + c + _column(pose.h * vertical(dim), nodes.ndim)


def rigid_velocity(x: Array, theta_dot: Array, centre: Array, translation: Array) -> Array:
    """``theta_dot J (x - centre) + translation`` at positions ``x (d, ...)``."""
    dim = x.shape[0]
    return theta_dot * _apply(generator(dim), x - _column(centre, x.ndim)) + _column(translation, x.ndim)


def grid_velocity(x: Array, pose: Pose, pivot: Array) -> Array:
    """``w`` at positions ``x (d, ...)`` of the moved grid (inertial frame)."""
    e_v = vertical(x.shape[0])
    return rigid_velocity(x, pose.theta_dot, pivot + pose.h * e_v, pose.h_dot * e_v)


def body_velocity(x0: Array, pose: Pose, pivot: Array) -> Array:
    """``w`` at reference positions ``x0 (d, ...)``, in the body basis:
    ``R^T w(x)``, which is ``theta_dot J (x0 - c) + R^T h_dot e_v``."""
    dim = x0.shape[0]
    return rigid_velocity(x0, pose.theta_dot, pivot, rotation(pose.theta, dim).T @ (pose.h_dot * vertical(dim)))


# --- Face moments and grid fluxes ----------------------------------------------------


def face_moments(nodes, xp=np) -> tuple:
    """``int (J x) . dA`` over every face, per family (the shape of
    ``metrics``' area vectors without their leading axis), from nodes
    ``(d, ...)``; ``xp = jax.numpy`` traces them. Taken as ``(J m) . S`` with
    ``m`` the face's node mean, plus the edge integral about ``m``
    (module docstring), which is zero in 2D (``m`` is the edge's midpoint)."""
    dim = nodes.shape[0]
    J = generator(dim, xp)
    if dim == 2:
        x, y = nodes
        out = []
        for mid_x, mid_y, ex, ey, sign in (
                (0.5 * (x[:, 1:] + x[:, :-1]), 0.5 * (y[:, 1:] + y[:, :-1]), x[:, 1:] - x[:, :-1], y[:, 1:] - y[:, :-1], 1.0),
                (0.5 * (x[1:, :] + x[:-1, :]), 0.5 * (y[1:, :] + y[:-1, :]), x[1:, :] - x[:-1, :], y[1:, :] - y[:-1, :], -1.0)):
            # S = sign (e_y, -e_x), J m = (m_y, -m_x)
            out.append(sign * (mid_y * ey + mid_x * ex))
        return tuple(out)
    if dim != 3:
        raise ValueError(f"grids are 2D or 3D, got {dim} coordinates")
    out = []
    for axis in range(3):
        a1, a2 = (axis + 1) % 3, (axis + 2) % 3
        n = xp.moveaxis(nodes, (1 + axis, 1 + a1, 1 + a2), (1, 2, 3))
        loop = (n[:, :, :-1, :-1], n[:, :, 1:, :-1], n[:, :, 1:, 1:], n[:, :, :-1, 1:])   # a b c d, as metrics
        mean = 0.25 * (loop[0] + loop[1] + loop[2] + loop[3])
        S = 0.5 * xp.cross(loop[2] - loop[0], loop[3] - loop[1], axis=0)
        r = [p - mean for p in loop]
        # oint |r|^2 dl, spanwise (y) component: Simpson on each edge p -> q.
        edges = 0.0
        for k in range(4):
            p, q = r[k], r[(k + 1) % 4]
            edges = edges + (q[1] - p[1]) * (xp.sum(p * p, axis=0) + xp.sum(p * q, axis=0) + xp.sum(q * q, axis=0))
        moment = xp.sum(xp.tensordot(J, mean, axes=1) * S, axis=0) - edges / 6.0
        out.append(xp.moveaxis(moment, (0, 1, 2), (axis, a1, a2)))
    return tuple(out)


def grid_fluxes(faces: tuple[Array, ...], moments: tuple[Array, ...], theta_dot: Array, centre: Array,
                translation: Array) -> tuple[Array, ...]:
    """``int w . dA`` per face for ``w = theta_dot J (x - centre) + translation``:
    ``theta_dot (moment - (J centre) . S) + translation . S``."""
    dim = faces[0].shape[0]
    Jc = generator(dim) @ centre
    out = []
    for S, m in zip(faces, moments):
        Jc_dot_S = jnp.tensordot(Jc, S, axes=1)
        out.append(theta_dot * (m - Jc_dot_S) + jnp.tensordot(translation, S, axes=1))
    return tuple(out)


def body_grid_fluxes(faces: tuple[Array, ...], moments: tuple[Array, ...], pose: Pose, pivot: Array
                     ) -> tuple[Array, ...]:
    """Grid fluxes of the reference grid in the body basis: the moving grid's
    own (``moved_metrics``), as the rotation leaves ``(J r) . S`` unchanged and
    turns the plunge velocity into ``R^T h_dot e_v``. What the residual needs,
    from static ``faces`` and ``moments`` and the traced pose and pivot."""
    dim = faces[0].shape[0]
    translation = rotation(pose.theta, dim).T @ (pose.h_dot * vertical(dim))
    return grid_fluxes(faces, moments, pose.theta_dot, pivot, translation)


class MovedMetrics(NamedTuple):
    """A grid at one pose, in the inertial frame: what a solver moving its
    metrics would use (the reference the body-basis evaluation is checked
    against), and the moved nodes for output."""

    nodes: Array
    centres: Array
    volume: Array
    faces: tuple[Array, ...]
    grid_fluxes: tuple[Array, ...]


def moved_metrics(nodes: Array, pose: Pose, pivot: Array) -> MovedMetrics:
    """Every metric of reference ``nodes (d, ...)`` recomputed at ``pose``,
    traced; ``grid_fluxes`` are ``int w . dA`` on the moved faces."""
    x = moved_nodes(jnp.asarray(nodes), pose, pivot)
    centres, volume, faces = metrics(x, xp=jnp)
    dim = x.shape[0]
    fluxes = grid_fluxes(faces, face_moments(x, xp=jnp), pose.theta_dot, pivot + pose.h * vertical(dim),
                         pose.h_dot * vertical(dim))
    return MovedMetrics(x, centres, volume, faces, fluxes)


def face_centres(nodes, xp=np) -> tuple:
    """The node mean of every face, per family, ``(d, *face shape)``."""
    dim = nodes.shape[0]
    if dim == 2:
        return 0.5 * (nodes[:, :, 1:] + nodes[:, :, :-1]), 0.5 * (nodes[:, 1:, :] + nodes[:, :-1, :])
    out = []
    for axis in range(3):
        a1, a2 = (axis + 1) % 3, (axis + 2) % 3
        n = xp.moveaxis(nodes, (1 + axis, 1 + a1, 1 + a2), (1, 2, 3))
        mean = 0.25 * (n[:, :, :-1, :-1] + n[:, :, 1:, :-1] + n[:, :, 1:, 1:] + n[:, :, :-1, 1:])
        out.append(xp.moveaxis(mean, (1, 2, 3), (1 + axis, 1 + a1, 1 + a2)))
    return tuple(out)


def face_velocities(centres: tuple[Array, ...], faces: tuple[Array, ...], fluxes: tuple[Array, ...],
                    velocity: Callable[[Array], Array]) -> tuple[Array, ...]:
    """One velocity per face for the flux in the face's frame
    (``numerics.riemann.in_face_frame``): ``w`` at the face's node mean,
    corrected along ``S`` so that ``w_f . S`` is the exact grid flux, which
    keeps the GCL. The correction is zero in 2D and on planar
    parallelograms, round-off-sized there; a collapsed face (``S = 0``, a
    pole) keeps ``w`` at its centre. ``velocity``: ``x -> w(x)``, inertial
    (``grid_velocity``) on a moved grid, ``body_velocity`` on the reference one."""
    out = []
    for x, S, g in zip(centres, faces, fluxes):
        w = velocity(x)
        area2 = jnp.sum(S * S, axis=0)
        safe = jnp.where(area2 > 0.0, area2, 1.0)
        out.append(w + S * jnp.where(area2 > 0.0, (g - jnp.sum(w * S, axis=0)) / safe, 0.0))
    return tuple(out)


class Frame(NamedTuple):
    """A moving grid at one instant, for the residual: the pose and the pivot."""

    pose: Pose
    pivot: Array


def canvas_face_geometry(atlas) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """``face_moments`` and ``face_centres`` of every canvas face of an atlas,
    per family, from each tile's linearly extended nodes, as its area vectors
    are (mesh/atlas.py); zero on gap faces, whose area vectors are zero."""
    from .atlas import _extended_nodes
    from .atlas3d import _extended_nodes as _extended_nodes_3d

    dim, shape, g = atlas.dim, atlas.shape, atlas.g
    sizes = [tuple(n + (a == x) for x, n in enumerate(shape)) for a in range(dim)]
    moments = [np.zeros(size) for size in sizes]
    centres = [np.zeros((dim,) + size) for size in sizes]
    for block, origin in zip(atlas.mesh, atlas.origins):
        # NumPy before any indexing: under tracing a jax.numpy index is traced.
        nodes = np.asarray(block.nodes, dtype=np.float64)
        nodes = np.stack(_extended_nodes(nodes[0], nodes[1], g)) if dim == 2 else _extended_nodes_3d(nodes, g)
        for a, (m, c) in enumerate(zip(face_moments(nodes), face_centres(nodes))):
            tile = tuple(slice(o, o + n) for o, n in zip(origin, m.shape))
            moments[a][tile] = m
            centres[a][(slice(None),) + tile] = c
    return tuple(moments), tuple(centres)
