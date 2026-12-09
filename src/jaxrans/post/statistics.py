"""Time statistics of a time-accurate run: running means and variances of
the fields, and probes, carried by the compiled march.

The mean and variance of every primitive field (density, velocity, pressure
and, with SA, ``nu~ / nu_inf``) over the physical steps from
``unsteady.average_from`` on are updated at every step by Welford's
recurrence (Welford, Technometrics 4 (1962) 419-420): with ``n`` samples,
``mean`` and ``M2`` the sum of squared deviations,

    n' = n + w,   d = x - mean,   mean' = mean + (w / n') d,   M2' = M2 + w d (x - mean')

``w`` 1 for a step in the window, 0 before it, so the update is one traced
expression for every step: no branch on the step, no copy of the fields to
the host, and a batch (``jax.vmap``) or a derivative (``jax.jvp``) goes
through it as through the step. A sum of squares, ``sum x^2 / n - mean^2``,
loses the variance to cancellation when the fluctuations are small against
the mean (with a pressure fluctuation of 1e-4 of the pressure, half of the
sixteen digits go); Welford's update keeps it to round-off. The variance written is
the population variance, ``M2 / n`` (``numpy.var``'s), and its square root
the RMS of the fluctuation.

A probe is the nearest cell centre to a point, found on the host before
anything is traced: its primitive values are one gather a step, recorded with
the step's forces. Not interpolated: an interpolation in a structured
multi-block grid needs the cell that holds the point and its neighbours
across block interfaces, and the cell value is what the finite-volume
solution holds; at the resolution of a wake probe the two differ by the
reconstruction error of one cell.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..core.state import Rows, conservative_to_primitive


class Statistics(NamedTuple):
    """Welford's running ``samples`` (a float, the steps averaged), ``mean``
    and ``m2`` (the sum of squared deviations) of the primitive fields,
    ``(rows, *canvas shape)``."""

    samples: Array
    mean: Array
    m2: Array


def primitive_rows(U: Array, gamma: float, components: int) -> Array:
    """``(rho, V, p[, nu~ / nu_inf])`` of a conservative state, rows as ``U``'s."""
    rows = Rows(components)
    rho, velocity, p = conservative_to_primitive(U[:rows.n_flow], gamma, components)
    return jnp.concatenate([rho[None], velocity, p[None], U[rows.n_flow:] / rho[None]], axis=0)


def field_names(rows: int, components: int) -> list[str]:
    """The names of ``primitive_rows``' rows, as ``volume.cgns`` names the fields."""
    names = ["Density", *(f"Velocity{c}" for c in "XYZ"[:components]), "Pressure"]
    extra = rows - len(names)
    return names + (["NuTildeRatio"] if extra == 1 else [f"TurbulenceRow{k + 1}" for k in range(extra)])


def empty(fields: Array) -> Statistics:
    """No sample yet, for fields shaped as ``fields``."""
    zero = jnp.zeros_like(fields)
    return Statistics(jnp.zeros((), fields.dtype), zero, zero)


def accumulate(statistics: Statistics, fields: Array, weight: Array) -> Statistics:
    """``statistics`` with ``fields`` added at ``weight`` (1 or 0; traced)."""
    samples = statistics.samples + weight
    delta = fields - statistics.mean
    mean = statistics.mean + (weight / jnp.maximum(samples, 1.0)) * delta
    return Statistics(samples, mean, statistics.m2 + weight * delta * (fields - mean))


def variance(statistics: Statistics) -> Array:
    """The population variance, ``M2 / n`` (zero before any sample)."""
    return statistics.m2 / jnp.maximum(statistics.samples, 1.0)


def probe_cells(centres: np.ndarray, interior: np.ndarray, points) -> np.ndarray:
    """Flat canvas index of the block cell whose centre is nearest each point
    (``centres`` ``(dim, *canvas)``, ``points`` ``(n, dim)``); on the host."""
    centres, interior = np.asarray(centres), np.asarray(interior)
    points = np.asarray(points, dtype=float)
    dim = centres.shape[0]
    if points.ndim != 2 or points.shape[1] != dim:
        raise ValueError(f"probes must be points of {dim} coordinates on this {dim}D grid, got {points.tolist()}")
    flat = centres.reshape(dim, -1)
    inside = np.flatnonzero(interior.ravel())
    distance = ((flat[:, inside, None] - points.T[:, None, :]) ** 2).sum(axis=0)
    return inside[np.argmin(distance, axis=0)]


def probe_values(fields: Array, cells: np.ndarray) -> Array:
    """``(probes, rows)``: the values of ``fields`` ``(rows, *canvas)`` at the flat canvas ``cells``."""
    return fields.reshape(fields.shape[0], -1)[:, cells].T
