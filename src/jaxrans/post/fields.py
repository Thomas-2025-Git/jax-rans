"""The fields a result file holds: flow variables per cell, the residual left
in every equation, derived fields, and the wall quantities (pressure,
friction, y+).

Everything is nondimensional, by the freestream density, speed of sound and
temperature and by the grid's length unit ``L``: ``p`` over ``rho_inf
a_inf^2`` (``1/gamma`` in the freestream), velocities over ``a_inf`` (``|V| =
M`` in the freestream), ``T`` over ``T_inf``, vorticity over ``a_inf / L``,
the Q criterion over ``(a_inf / L)^2``. Coefficients (``Cp``, ``Cf``, the
total-pressure ``Cp0``) are over the freestream dynamic pressure.

The volume fields come in groups a case chooses (``output.volume_fields``;
``VOLUME_GROUPS``), in the spirit of SU2's ``VOLUME_OUTPUT``; the state a
restart reads (``io.results.read_state``) is always written. One kernel per
grid and choice computes them on the device, once per write. The velocity
gradient behind the vorticity and the Q criterion is the viscous flux's own
(``numerics.gradients.cell_gradients``) on the canvas the residual reads,
its ghosts set by the boundary conditions, so a wall cell's gradient sees
the wall; it is exact for a linear velocity field.
"""

from __future__ import annotations

import dataclasses
from collections import OrderedDict
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..core.state import Rows, conservative_to_primitive, freestream_primitive
from ..mesh.atlas import Atlas
from ..numerics import gradients
from ..numerics.residual import make_residual, swept_atlas
from ..physics.navier_stokes import Viscosity
from .forces import dynamic_pressure, surface, wall_loads

if TYPE_CHECKING:       # the case layer imports this one (its schema names the groups)
    from ..case import Case

SA_CV1 = 7.1
"""Spalart-Allmaras ``c_v1`` of ``f_v1 = chi^3 / (chi^3 + c_v1^3)``."""

_KERNELS: OrderedDict = OrderedDict()


def _residual_kernel(case: Case, grid: Atlas):
    """``(U, q_inf, mu_inf) -> R`` jitted for ``grid`` and ``case``'s scheme,
    the incidence and Mach number traced (a sweep's points share it), and the
    wall distance it uses. Kept for the last few grids."""
    flow = dataclasses.replace(case.flow, alpha_deg=0.0)
    key = (id(grid), flow, case.numerics)
    if key not in _KERNELS:
        distance = make_residual(grid, flow, case.numerics).distance
        viscous = not flow.inviscid

        def residual(U, q, mu):
            operator = make_residual(grid, flow, case.numerics, freestream=q, distance=distance,
                                     mu_inf=mu if viscous else None)
            return operator.residual(U)

        _KERNELS[key] = (jax.jit(residual), distance, grid)
        while len(_KERNELS) > 4:
            _KERNELS.popitem(last=False)
    _KERNELS.move_to_end(key)
    return _KERNELS[key][:2]


def residual_and_distance(case: Case, grid: Atlas, U: Array) -> tuple[Array, Array | None]:
    """The residual ``R(U)`` on the canvas (each cell's net flux, the
    quantity whose L2 norm the run drove down) and the wall distance (None
    when inviscid)."""
    kernel, distance = _residual_kernel(case, grid)
    components = swept_atlas(grid, case.flow).components
    q = jnp.asarray(freestream_primitive(case.flow, components), U.dtype)
    mu = jnp.asarray(case.flow.mu_inf if not case.flow.inviscid else 0.0, U.dtype)
    return kernel(U, q, mu), distance


def equation_labels(nvar: int, components: int) -> tuple[str, ...]:
    labels = ["Density"] + [f"Momentum{c}" for c in "XYZ"[:components]] + ["Energy"]
    return tuple(labels + ["NuTilde"] * (nvar - len(labels)))


VOLUME_GROUPS: dict[str, str] = {
    "flow": "`Temperature`, `Mach`, `CoefPressure`, `VelocityMagnitude`",
    "turbulence": "`ViscosityEddyRatio` (SA)",
    "wall_distance": "`WallDistance` (viscous)",
    "residual": "`Res_<equation>`",
    "total": "`TotalPressure`, `CoefTotalPressure`, `TotalTemperature`, `Entropy`",
    "vorticity": "`Vorticity` (2D); `VorticityX/Y/Z`, `VorticityMagnitude` (3D, 2.5D)",
    "q_criterion": "`QCriterion`",
}
"""The groups of volume fields a case may choose (``output.volume_fields``),
beyond the state that is always written (``Density``, ``VelocityX/Y[/Z]``,
``Pressure``, with SA ``NuTildeRatio``)."""

DEFAULT_VOLUME_GROUPS: tuple[str, ...] = tuple(VOLUME_GROUPS)
GRADIENT_GROUPS = ("vorticity", "q_criterion")


def check_groups(groups) -> tuple[str, ...]:
    """``groups`` as a tuple; ``ValueError`` naming any that is not a group."""
    unknown = [g for g in groups if g not in VOLUME_GROUPS]
    if unknown:
        raise ValueError(f"unknown volume field group(s) {unknown}; choose from {list(VOLUME_GROUPS)}")
    return tuple(groups)


def _fields_kernel(case: Case, grid: Atlas, groups: tuple[str, ...]):
    """``(U, q_inf, mu_inf, q_dyn, residual, distance) -> {name: canvas}``
    jitted for ``grid``, ``case``'s scheme and ``groups``, the freestream
    traced as in ``_residual_kernel``. Kept with the residual kernels."""
    flow = dataclasses.replace(case.flow, alpha_deg=0.0)
    key = ("fields", id(grid), flow, case.numerics, groups)
    if key not in _KERNELS:
        gamma = flow.gamma
        atlas = swept_atlas(grid, flow)
        dim, components = atlas.dim, atlas.components
        rows = Rows(components)
        viscous = not flow.inviscid
        gradient = any(g in groups for g in GRADIENT_GROUPS)
        wall = _residual_kernel(case, grid)[1] if gradient else None
        names: dict[tuple[bool, bool], tuple[str, ...]] = {}

        def fields(U, q, mu_inf, q_dyn, residual, distance):
            rho, velocity, p = conservative_to_primitive(U[:rows.n_flow], gamma, components)
            T = gamma * p / rho
            speed2 = sum(velocity[k] ** 2 for k in range(components))
            named = {"Density": rho}
            named.update({f"Velocity{c}": velocity[k] for k, c in enumerate("XYZ"[:components])})
            named["Pressure"] = p
            if "flow" in groups:
                named.update({"Temperature": T, "Mach": jnp.sqrt(speed2) / jnp.sqrt(T),
                              "CoefPressure": (p - 1.0 / gamma) / q_dyn})
            if U.shape[0] > rows.n_flow:
                nu_ratio = U[rows.nu] / rho
                named["NuTildeRatio"] = nu_ratio
                if "turbulence" in groups:
                    chi = nu_ratio * mu_inf * rho / Viscosity.of(flow, mu_inf)(T)
                    fv1 = chi ** 3 / (chi ** 3 + SA_CV1 ** 3)
                    named["ViscosityEddyRatio"] = jnp.where(chi > 0, chi * fv1, 0.0)
            if distance is not None and "wall_distance" in groups:
                named["WallDistance"] = jnp.broadcast_to(distance.reshape(rho.shape), rho.shape)
            if residual is not None and "residual" in groups:
                for name, k in zip(equation_labels(U.shape[0], components), range(U.shape[0])):
                    named[f"Res_{name}"] = residual[k]
            if "flow" in groups:
                named["VelocityMagnitude"] = jnp.sqrt(speed2)
            if "total" in groups:
                # Isentropic stagnation of each cell: T0 = T (1 + (gamma-1)/2 M^2),
                # p0 = p (T0/T)^(gamma/(gamma-1)); the freestream's alike.
                power = gamma / (gamma - 1.0)
                T0 = T + 0.5 * (gamma - 1.0) * speed2
                p0 = p * (T0 / T) ** power
                rho_i, p_i = q[0], q[components + 1]
                T_i = gamma * p_i / rho_i
                T0_i = T_i + 0.5 * (gamma - 1.0) * jnp.sum(q[1:components + 1] ** 2)
                p0_i = p_i * (T0_i / T_i) ** power
                named.update({"TotalPressure": p0, "CoefTotalPressure": (p0 - p0_i) / q_dyn,
                              "TotalTemperature": T0 / T_i,
                              "Entropy": jnp.log(p / p_i * (rho_i / rho) ** gamma)})
            if gradient:
                operator = make_residual(grid, flow, case.numerics, freestream=q, distance=wall,
                                         mu_inf=mu_inf if viscous else None)
                filled = operator.ghost_filled(U)[rows.velocity]
                phi = jnp.pad(filled, ((0, 0),) + ((1, 1),) * dim, mode="edge")
                # G[j, i] = d u_i / d x_j; no derivative along the span of a swept grid.
                G = gradients.pad_directions((gradients.cell_gradients(phi, operator.atlas.centres),),
                                             components)[0]
                if "vorticity" in groups:
                    def curl(k):
                        i, j = (k + 1) % 3, (k + 2) % 3
                        return G[i, j] - G[j, i]
                    if components == 2:
                        named["Vorticity"] = curl(2)
                    else:
                        omega = [curl(k) for k in range(3)]
                        named.update({f"Vorticity{c}": w for c, w in zip("XYZ", omega)})
                        named["VorticityMagnitude"] = jnp.sqrt(sum(w * w for w in omega))
                if "q_criterion" in groups:
                    # Q = (|Omega|^2 - |S|^2) / 2 = -G_ij G_ji / 2 (Hunt, Wray and Moin,
                    # Center for Turbulence Research CTR-S88 (1988)), dilatation included.
                    named["QCriterion"] = -0.5 * sum(G[i, j] * G[j, i] for i in range(components)
                                                     for j in range(components))
            names[(residual is None, distance is None)] = tuple(named)      # order kept: a jitted dict is sorted
            return tuple(named.values())

        _KERNELS[key] = ((jax.jit(fields), names), grid)
        while len(_KERNELS) > 4:
            _KERNELS.popitem(last=False)
    _KERNELS.move_to_end(key)
    return _KERNELS[key][0]


def volume_fields(case: Case, grid: Atlas, U: Array, residual: Array | None = None,
                  distance: Array | None = None, groups=None) -> list[dict[str, np.ndarray]]:
    """Per block, cell fields by name: the state (``Density``,
    ``VelocityX/Y[/Z]``, ``Pressure``, with SA ``NuTildeRatio``, nu~ /
    nu_inf) and those of ``groups`` (``VOLUME_GROUPS``; default the case's
    ``output.volume_fields``): ``ViscosityEddyRatio`` is mu_t / mu,
    ``WallDistance`` needs ``distance`` and the ``Res_<equation>`` fields
    ``residual``. Docs: docs/outputs.md."""
    groups = check_groups(case.volume_fields if groups is None else groups)
    flow = case.flow
    components = swept_atlas(grid, flow).components
    U = jnp.asarray(U)
    q = jnp.asarray(freestream_primitive(flow, components), U.dtype)
    mu_inf = jnp.asarray(flow.mu_inf if not flow.inviscid else 0.0, U.dtype)
    q_dyn = jnp.asarray(dynamic_pressure(flow), U.dtype)
    kernel, names = _fields_kernel(case, grid, groups)
    values = kernel(U, q, mu_inf, q_dyn, None if residual is None else jnp.asarray(residual, U.dtype),
                    None if distance is None else jnp.asarray(distance, U.dtype))
    host = dict(zip(names[(residual is None, distance is None)], jax.device_get(values)))
    return [{name: v[(Ellipsis,) + tuple(window)] for name, v in host.items()} for window in grid.windows]


def wall_fields(case: Case, grid: Atlas, U: Array, distance: Array | None = None) -> dict[str, np.ndarray]:
    """Per wall face, body by body in loop order from each trailing edge
    (``post.forces.surface``), with the static ``p`` and, viscous, the wall
    shear magnitude ``tau_w`` and ``y_plus`` of the first cell centre
    (``sqrt(tau_w rho_w) y / mu_w``, wall distance ``y`` of that centre)."""
    flow = case.flow
    out = dict(surface(U, grid, flow))
    p, S, shear = (np.asarray(a) for a in wall_loads(U, grid, flow))
    out["p"] = p + 1.0 / flow.gamma
    if flow.inviscid:
        return out
    atlas = swept_atlas(grid, flow)
    rows = Rows(atlas.components)
    cells = atlas.walls.cell
    area = np.linalg.norm(S, axis=0)
    tau = np.linalg.norm(shear, axis=0) / area
    rho, _, pw = (np.asarray(a) for a in conservative_to_primitive(jnp.asarray(U)[:rows.n_flow], flow.gamma,
                                                                    atlas.components))
    rho_w, p_w = rho.ravel()[cells], pw.ravel()[cells]
    mu_w = np.asarray(Viscosity.of(flow)(jnp.asarray(flow.gamma * p_w / rho_w)))
    out["tau_w"] = tau
    if distance is not None:
        y = np.asarray(distance).ravel()[cells]
        out["y_plus"] = np.sqrt(tau * rho_w) * y / mu_w
    return out
