"""The iteration driver: blocks of steps fused into one on-device ``lax.scan``,
with Python between blocks for monitoring. It knows nothing of the equations,
so the explicit and implicit paths share it and its convergence test. A step
may advance a batch of independent cases (one residual each), split over
devices along the leading axis with no communication; or one case may be
split over devices in slabs of its canvas (``slabs``): the residual's
stencils exchange their halos explicitly (``numerics/slabs.py``), XLA
partitions the rest of the step (GSPMD).

``run_in_time`` marches a fixed number of physical steps the same way (a
time-accurate run has no convergence test, and its step returns a record per
step, not a residual), on one device; the step may advance a batch of cases,
of which one that turns non-finite is frozen while the others go on.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from ..numerics.slabs import SPACE_AXIS
from .monitors import Monitors, residual_of

BATCH_AXIS = "case"


class StepFunction(Protocol):
    """``state -> (state, residual norm)`` or ``(state, Monitors)``, pure and
    jittable; the norm is ``(n_cases,)`` for a batch."""

    def __call__(self, state: Any) -> tuple[Any, Array]: ...


class ExitReason:
    """Why the driver stopped."""

    CONVERGED = "converged"
    SETTLED = "settled"
    MAX_ITERS = "max_iters"
    NON_FINITE = "non_finite"
    STALLED = "stalled"
    INTERRUPTED = "interrupted"
    COMPLETED = "completed"
    STOPPED = "stopped"


@dataclass
class ConvergenceHistory:
    """``residual``: ``(n_iters,)`` or ``(n_iters, n_cases)``; ``reason``: ``CONVERGED``
    only if every case converged; times include compilation (the first block's)."""

    residual: np.ndarray
    reason: str
    n_iters: int
    seconds: float = float("nan")
    first_block_seconds: float = float("nan")
    case_reasons: tuple[str, ...] = ()
    monitors: Monitors | None = None
    """Per iteration (leading axis), when the step reports ``Monitors``."""

    def case(self, k: int) -> "ConvergenceHistory":
        """Case ``k`` of a batch, as a single run's history."""
        monitors = None if self.monitors is None else Monitors(*(m[:, k] for m in self.monitors))
        return ConvergenceHistory(self.residual[:, k], self.case_reasons[k], self.n_iters,
                                  self.seconds, self.first_block_seconds, monitors=monitors)

    @property
    def converged(self) -> bool:
        return self.reason == ExitReason.CONVERGED

    @property
    def peak(self) -> float:
        """Largest finite residual over the run: the convergence reference."""
        finite = self.residual[np.isfinite(self.residual)]
        return float(finite.max()) if finite.size else float("nan")

    @property
    def orders_dropped(self) -> float:
        """Orders of magnitude the residual fell from its peak (``run_to_steady``)."""
        if self.residual.size == 0:
            return 0.0
        peak, last = self.peak, self.residual[-1]
        if not (np.isfinite(peak) and np.isfinite(last)) or peak <= 0 or last <= 0:
            return float("nan")
        return float(np.log10(peak / last))

    def summary(self) -> str:
        return (
            f"{self.reason} after {self.n_iters} iterations, "
            f"residual peak {self.peak:.6e} -> {self.residual[-1]:.6e} "
            f"({self.orders_dropped:.2f} orders from peak)"
        )


def make_block(step: StepFunction, block_iters: int, devices: Sequence | None = None,
               shardings: Any = None) -> Callable[[Any], tuple[Any, Array]]:
    """``block_iters`` steps as one jitted call, ``state -> (state, residuals)``;
    with two or more ``devices`` a batch is split over them (``shard_map``);
    with ``shardings`` (``slab_shardings``) one state is kept split so."""

    def run_block(state: Any) -> tuple[Any, Array]:
        return lax.scan(lambda carry, _: step(carry), state, xs=None, length=block_iters)

    if shardings is not None:
        return jax.jit(run_block, in_shardings=(shardings,), out_shardings=(shardings, None))
    if devices is None or len(devices) < 2:
        return jax.jit(run_block)
    from jax.experimental.shard_map import shard_map
    from jax.sharding import PartitionSpec as P

    return jax.jit(shard_map(run_block, mesh=_mesh(devices), in_specs=(P(BATCH_AXIS),),
                             out_specs=(P(BATCH_AXIS), P(None, BATCH_AXIS)), check_rep=False))


def slab_shardings(state: Any, devices: Sequence) -> Any:
    """Shardings splitting every field of ``state`` (``(nvar, *canvas)``)
    along its first spatial axis over ``devices``; scalars replicated."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    mesh = _mesh(devices, SPACE_AXIS)
    return jax.tree_util.tree_map(
        lambda leaf: NamedSharding(mesh, P(None, SPACE_AXIS) if np.ndim(leaf) > 1 else P()), state)


def _mesh(devices: Sequence, axis: str = BATCH_AXIS):
    from jax.sharding import Mesh

    return Mesh(np.array(devices), (axis,))


def run_to_steady(
    step: StepFunction,
    state: Any,
    *,
    max_iters: int,
    tol: float,
    block_iters: int = 100,
    on_block: Callable[[int, Any, np.ndarray], bool | None] | None = None,
    finite_check: Callable[[Any], Array] | None = None,
    devices: Sequence | None = None,
    slabs: Sequence | None = None,
) -> tuple[Any, ConvergenceHistory]:
    """Iterate until the residual is ``tol`` times its running **peak**, per case.

    The peak, not the first value: a uniform-freestream start has a near-zero
    first residual (free-stream preservation), a degenerate reference.
    ``on_block(block, state, out)`` runs between blocks (the only place
    for I/O), ``out`` the block's residuals or ``Monitors``; returning true stops every running case as ``SETTLED`` (the
    caller's own test, e.g. on forces). A block in which a case's residual
    does not change at all stops that case as ``STALLED``: no step was
    taken. ``finite_check(state)`` is an optional device-side health test.
    ``devices`` split a batch of cases, ``slabs`` one case (the step's own,
    ``numerics/slabs.py``). Ctrl-C stops the run as ``INTERRUPTED`` with the
    state of the last completed block.
    """
    shardings = slab_shardings(state, slabs) if slabs else None
    if shardings is not None:
        state = jax.device_put(state, shardings)
    block = make_block(step, block_iters, devices, shardings)
    if devices is not None and len(devices) > 1:
        from jax.sharding import NamedSharding, PartitionSpec as P

        state = jax.device_put(state, NamedSharding(_mesh(devices), P(BATCH_AXIS)))
    n_blocks = max(1, -(-max_iters // block_iters))  # ceiling division

    blocks: list[np.ndarray] = []
    reports: list[Monitors] = []
    peak = reasons = None
    started = time.perf_counter()
    first_block = float("nan")
    interrupted = False
    try:
        for b in range(n_blocks):
            state, out = block(state)
            if isinstance(out, Monitors):
                out = Monitors(*(np.asarray(m) for m in out))
                reports.append(out)
            else:
                out = np.asarray(out)
            block_residual = residual_of(out)
            if b == 0:
                first_block = time.perf_counter() - started
            blocks.append(block_residual)
            stop = on_block(b, state, out) if on_block is not None else False

            columns = block_residual.reshape(block_residual.shape[0], -1)   # (block, n_cases)
            if peak is None:
                peak = np.zeros(columns.shape[1])
                reasons = np.full(columns.shape[1], ExitReason.MAX_ITERS, dtype=object)
            finite = np.where(np.isfinite(columns), columns, 0.0)
            peak = np.maximum(peak, finite.max(axis=0))
            last = columns[-1]
            running = reasons == ExitReason.MAX_ITERS
            failed = ~np.all(np.isfinite(columns), axis=0)
            if finite_check is not None and not bool(finite_check(state)):
                failed[:] = True
            reasons[running & failed] = ExitReason.NON_FINITE
            reasons[running & ~failed & (peak > 0) & (last <= tol * peak)] = ExitReason.CONVERGED
            # A whole block with bitwise the same residual: no step was accepted
            # (the state is frozen), which would also look settled.
            frozen = (len(columns) > 1) & np.all(columns == columns[0], axis=0)
            reasons[(reasons == ExitReason.MAX_ITERS) & frozen] = ExitReason.STALLED
            if stop:
                reasons[reasons == ExitReason.MAX_ITERS] = ExitReason.SETTLED
            if not np.any(reasons == ExitReason.MAX_ITERS):
                break
    except KeyboardInterrupt:
        # Ctrl-C: stop between (or inside) blocks with the last completed
        # block's state, so the caller can still write what it has.
        interrupted = True
    if reasons is None:
        reasons = np.full(1, ExitReason.INTERRUPTED, dtype=object)
    elif interrupted:
        reasons[reasons == ExitReason.MAX_ITERS] = ExitReason.INTERRUPTED
    # A block interrupted half-way left its residuals unrecorded and its state
    # unassigned: the lists and the state agree.
    reports = reports[:len(blocks)]

    residual = np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float64)
    failures = [r for r in reasons if r not in (ExitReason.CONVERGED, ExitReason.SETTLED)]
    settled = ExitReason.SETTLED in reasons
    return state, ConvergenceHistory(
        residual=residual,
        reason=failures[0] if failures else ExitReason.SETTLED if settled else ExitReason.CONVERGED,
        n_iters=int(residual.shape[0]),
        seconds=time.perf_counter() - started,
        first_block_seconds=first_block,
        case_reasons=tuple(reasons) if residual.ndim > 1 else (),
        monitors=Monitors(*(np.concatenate(m) for m in zip(*reports))) if reports else None,
    )


@dataclass
class TimeMarch:
    """A march in time: ``outputs``, the step's record stacked over the steps
    taken (a pytree of arrays ``(n_steps, ...)``, ``(n_steps, n_cases, ...)``
    for a batch); ``reason``: ``COMPLETED``, ``STOPPED`` (by ``on_block``),
    ``INTERRUPTED`` (Ctrl-C) or ``NON_FINITE``, for a batch the first case's
    that did not complete; times as in ``ConvergenceHistory``. A batch's
    ``case_reasons`` and ``case_steps``: each case's own, its steps those up
    to and including the block in which it turned non-finite."""

    outputs: Any
    reason: str
    n_steps: int
    seconds: float = float("nan")
    first_block_seconds: float = float("nan")
    case_reasons: tuple[str, ...] = ()
    case_steps: tuple[int, ...] = ()

    def case(self, k: int) -> "TimeMarch":
        """Case ``k`` of a batch, as a single march."""
        steps = self.case_steps[k]
        outputs = None if self.outputs is None else jax.tree_util.tree_map(
            lambda leaf: leaf[:steps, k], self.outputs)
        return TimeMarch(outputs, self.case_reasons[k], steps, self.seconds, self.first_block_seconds)


def steps_to(time: float, dt: float) -> int:
    """Steps of ``dt`` that reach ``time``: the ceiling, a quotient within
    round-off of an integer taken as that integer (0.3 / 0.1 is 3 steps)."""
    quotient = time / dt
    nearest = round(quotient)
    return int(nearest) if abs(quotient - nearest) <= 1e-9 * max(1.0, abs(quotient)) else int(np.ceil(quotient))


def run_in_time(
    step: Callable[[Any], tuple[Any, Any]],
    state: Any,
    *,
    n_steps: int,
    block_steps: int = 20,
    on_block: Callable[[int, Any, Any], bool | None] | None = None,
    finite_check: Callable[[Any], Array] | None = None,
    batched: bool = False,
) -> tuple[Any, TimeMarch]:
    """Take ``n_steps`` of ``step`` (``state -> (state, outputs)``, ``outputs``
    a pytree of arrays), ``block_steps`` per device call; the last block is
    shorter when ``n_steps`` is no multiple (one more compilation).

    ``on_block(steps taken, state, block outputs)`` runs between blocks, the
    outputs as NumPy arrays ``(block, ...)``; returning true stops the march.
    A non-finite output, or a false ``finite_check(state)``, stops it as
    ``NON_FINITE``; the outputs up to and including that block are kept.
    Ctrl-C stops it as ``INTERRUPTED`` with the blocks completed (``outputs``
    ``None`` when there is none).

    ``batched``: ``step`` advances independent cases, the case the leading
    axis of every leaf of the state and of the outputs (``(block, n_cases,
    ...)`` once stacked), and ``finite_check`` returns ``(n_cases,)``. A case
    that turns non-finite stops alone: from the next block on its state is
    kept as it was (the step's update masked out, as a sweep masks its idle
    slots, at the cost of computing it), and the march ends when every case
    has stopped or ``n_steps`` are taken.
    """
    if n_steps < 1 or block_steps < 1:
        raise ValueError(f"n_steps and block_steps must be >= 1, got {n_steps} and {block_steps}")
    if batched:
        return _run_batch_in_time(step, state, n_steps, block_steps, on_block, finite_check)
    blocks: dict[int, Callable] = {}
    taken, reason = 0, ExitReason.COMPLETED
    collected: list[Any] = []
    started = time.perf_counter()
    first_block = float("nan")
    try:
        while taken < n_steps:
            length = min(block_steps, n_steps - taken)
            if length not in blocks:
                blocks[length] = make_block(step, length)
            advanced, outputs = blocks[length](state)
            outputs = jax.tree_util.tree_map(np.asarray, outputs)
            if not collected:
                first_block = time.perf_counter() - started
            # State, records and count move together: an interruption leaves all three at the same block.
            state, taken = advanced, taken + length
            collected.append(outputs)
            stop = on_block(taken, state, outputs) if on_block is not None else False
            finite = all(np.all(np.isfinite(leaf)) for leaf in jax.tree_util.tree_leaves(outputs))
            if not finite or (finite_check is not None and not bool(finite_check(state))):
                reason = ExitReason.NON_FINITE
                break
            if stop and taken < n_steps:
                reason = ExitReason.STOPPED
                break
    except KeyboardInterrupt:
        reason = ExitReason.INTERRUPTED
    if not collected:                    # interrupted in the first block: no step to report
        return state, TimeMarch(None, reason, 0, time.perf_counter() - started, first_block)
    stacked = jax.tree_util.tree_map(lambda *leaves: np.concatenate(leaves), *collected)
    return state, TimeMarch(stacked, reason, taken, time.perf_counter() - started, first_block)


def _run_batch_in_time(step, state, n_steps, block_steps, on_block, finite_check) -> tuple[Any, TimeMarch]:
    """``run_in_time`` over a batch of cases (``batched``)."""
    n_cases = jax.tree_util.tree_leaves(state)[0].shape[0]

    def masked(carry):
        current, live = carry
        advanced, outputs = step(current)
        keep = lambda new, old: jnp.where(live.reshape(live.shape + (1,) * (old.ndim - 1)), new, old)
        return (jax.tree_util.tree_map(keep, advanced, current), live), outputs

    blocks: dict[int, Callable] = {}
    live = np.ones(n_cases, dtype=bool)
    steps = np.zeros(n_cases, dtype=int)
    reasons = np.full(n_cases, ExitReason.COMPLETED, dtype=object)
    taken = 0
    collected: list[Any] = []
    started = time.perf_counter()
    first_block = float("nan")
    try:
        while taken < n_steps and live.any():
            length = min(block_steps, n_steps - taken)
            if length not in blocks:
                blocks[length] = make_block(masked, length)
            (advanced, _), outputs = blocks[length]((state, jnp.asarray(live)))
            outputs = jax.tree_util.tree_map(np.asarray, outputs)
            if not collected:
                first_block = time.perf_counter() - started
            state, taken = advanced, taken + length
            steps[live] = taken
            collected.append(outputs)
            stop = on_block(taken, state, outputs) if on_block is not None else False
            finite = np.ones(n_cases, dtype=bool)
            for leaf in jax.tree_util.tree_leaves(outputs):
                finite &= np.all(np.isfinite(leaf.reshape(leaf.shape[:2] + (-1,))), axis=(0, 2))
            if finite_check is not None:
                finite &= np.asarray(finite_check(state), dtype=bool)
            reasons[live & ~finite] = ExitReason.NON_FINITE
            live &= finite
            if stop and taken < n_steps:
                reasons[live] = ExitReason.STOPPED
                break
    except KeyboardInterrupt:
        reasons[live] = ExitReason.INTERRUPTED
    seconds = time.perf_counter() - started
    failures = [r for r in reasons if r != ExitReason.COMPLETED]
    reason = failures[0] if failures else ExitReason.COMPLETED
    if not collected:
        return state, TimeMarch(None, reason, 0, seconds, first_block, tuple(reasons), (0,) * n_cases)
    stacked = jax.tree_util.tree_map(lambda *leaves: np.concatenate(leaves), *collected)
    return state, TimeMarch(stacked, reason, taken, seconds, first_block, tuple(reasons),
                            tuple(int(n) for n in steps))
