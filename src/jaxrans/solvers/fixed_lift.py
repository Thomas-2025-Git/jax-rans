"""Fixed lift: the incidence corrected in the step until CL meets a target.

A run at a target lift coefficient instead of a given incidence. Every
``update_interval`` iterations the incidence moves by the lift error over an
assumed lift slope, bounded smoothly:

    alpha <- alpha + s tanh(((CL_target - CL) / a) / s)

with ``a`` the slope dCL/dalpha per degree (``FixedLiftConfig.lift_slope``)
and ``s`` the largest correction (``max_step_deg``). Near the target the
correction is the secant step ``(CL_target - CL) / a``; far from it, at the
start of a run, ``s``, so the flow is never asked to turn by more than ``s``
degrees at once. The idea of correcting the incidence inside the pseudo-time
iteration is SU2's fixed-CL mode (Economon et al., AIAA J. 54 (2016)); the
law, its bound and where it runs are this code's.

Choices, and what was rejected:

* **In the compiled step.** The incidence, the target and the iteration
  counter are traced values of the step's state (``FixedLiftState``), so
  ``jax.vmap`` maps one step over a batch of targets and nothing returns to
  the host between corrections. An update on the host between blocks was
  rejected: it ties the update to ``block_iters`` and cannot be vmapped.
  Only the floating leaves (the inner state's fields, the incidence, the
  target, the last CL) carry derivatives; the counter is an integer.
* **At the start of a step, from the CL of the step before.** The state
  carries that CL, and a step first corrects the incidence (when due),
  resets the ghosts to the new freestream, then advances there. So the
  incidence in the state is always the one its field was advanced at, at
  any block end. Correcting after the advance instead left a block that
  ends on a correction with a field one correction behind its incidence:
  forces, outputs and the next grid were taken at an incidence the field
  never saw. The sequence of incidences and fields is the same.
* **A fixed slope, not Newton on the exact derivative.** ``sensitivity``
  gives the exact dCL/dalpha of a converged solution, at the price of one
  linear solve per update, and on an unconverged field it is no better than
  a guess. With the flow settled between corrections, a wrong slope only
  slows the fixed point: the CL error is multiplied by ``1 - a_true / a``
  per update, which converges for any ``a`` of the right sign above half
  the true slope. The flow must settle, though: ``update_interval``
  belongs to the solver (``core.config.FIXED_LIFT_INTERVALS``: 25
  implicit, 500 explicit).
* **A stop for a target out of reach**, between blocks on the host
  (``MAX_ALPHA_DEG``): past it the incidence would keep moving by up to
  ``max_step_deg`` per correction to nonsense values, and the run would only
  fail once its result is built. The test sees block ends only, so the
  case loader bounds what one block can add past it (the start, at most
  ``MAX_ALPHA_DEG``, plus ``max_step_deg`` per correction a block holds,
  at most 90 deg) and, swept, refuses a case whose in-plane Mach number
  would reach 1 within that range (``FlowConditions``).
* **tanh, not a clip.** ``clip`` has a kink at the bound; ``tanh`` is smooth
  and differs from the secant step by a third-order term near the target, so the
  corrected incidence is differentiable in CL, the target and the incidence
  everywhere (no ``jnp.where`` on values; the periodic switch is on the
  integer counter only).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
from jax import Array

from ..core.config import FixedLiftConfig

MAX_ALPHA_DEG = 30.0
"""Largest incidence, degrees either way, a fixed-lift run may reach: past
it the target is taken as out of reach and the run stops
(``target_not_reached``). Attached flow on an airfoil, where a lift target
makes sense, ends well before 30 deg (stall at 10 to 20 deg), and a steady
solution past it means little. The test is between blocks: the case loader
keeps what a block adds past it inside the ``FlowConditions`` range (90),
so the result at the last incidence is valid."""

CL_TOL = 1e-6
"""Largest lift error a fixed-lift run without ``forces_tol`` may stop at
(``lift_tolerance``)."""


def lift_tolerance(forces_tol: float | None) -> float:
    """Largest ``|CL - target|`` at which a fixed-lift run may stop as
    converged or settled: ``forces_tol``, the precision asked of the
    forces, or ``CL_TOL`` for a run to the residual tolerance alone."""
    return CL_TOL if forces_tol is None else forces_tol


class FixedLiftState(NamedTuple):
    """A fixed-lift run's state: the inner solver's state (``inner``), the
    incidence in degrees its field was advanced at, the target CL, the
    iterations taken and the CL after the last of them, all traced (each
    gains the batch axis of a batch)."""

    inner: Any
    alpha_deg: Array
    target_cl: Array
    count: Array
    cl: Array


def correct_incidence(alpha_deg: Array, cl: Array, target_cl: Array, count: Array,
                      config: FixedLiftConfig) -> Array:
    """The incidence for the iteration after ``count`` taken, the last one
    ending at lift ``cl``: corrected when ``count`` is a positive multiple
    of ``config.update_interval``, unchanged otherwise. Smooth in
    ``alpha_deg``, ``cl`` and ``target_cl``."""
    bound = config.max_step_deg
    correction = bound * jnp.tanh((target_cl - cl) / config.lift_slope / bound)
    due = (count > 0) & (jnp.remainder(count, config.update_interval) == 0)
    return alpha_deg + jnp.where(due, correction, jnp.zeros_like(correction))


def initial_state(inner: Any, alpha_deg: float, target_cl: float, dtype=jnp.float64) -> FixedLiftState:
    """``inner`` at incidence ``alpha_deg`` with ``target_cl``, no iteration
    taken (no CL yet: the first correction comes after ``update_interval``)."""
    return FixedLiftState(inner, jnp.asarray(alpha_deg, dtype=dtype), jnp.asarray(target_cl, dtype=dtype),
                          jnp.zeros((), dtype=jnp.int32), jnp.zeros((), dtype=dtype))
