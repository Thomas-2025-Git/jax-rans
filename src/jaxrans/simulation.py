"""Run a case: build the operator, march to steady state (``run``) or in
physical time (``run_unsteady``), write the result.

    from jaxrans import load_case, run

    case = load_case("examples/naca0012_euler")
    result = run(case)              # silent; run(case, log=RunLog()) prints
    result.write()                  # -> <case output>/<case name>/

``run`` composes the residual (discretization), the case's pseudo-time path
(solvers) and the shared device driver; it knows nothing about reference data
or validation, which live in ``validation/``.

A time-accurate run (``time_integration.time_model``: ``implicit_unsteady``)
writes as it goes, between device calls: the history of every step, and the
field snapshots asked for. Its times are in the case's convective unit,
``reference_length / U_inf``; the solver's is the grid's length unit over the
freestream speed of sound (core/constants.py), a factor ``reference_length /
M`` from it.

``run_unsteady_batch`` marches one case at many operating points side by
side: one physical step, ``jax.vmap``-ed over the points, the freestream,
``mu_inf`` and the time step (in the solver's unit, so it differs with the
Mach number) traced, every point's own files written as it goes. The inner
iteration of a batch runs until its slowest point is done, the others' updates
masked out (``lax.while_loop`` under ``vmap``): each point keeps its own
iterations and its own result, but the batch pays the slowest point's
iterations at every step.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .mesh.atlas import Atlas
from .mesh.coarsen import prolong
from .mesh.quality import quality
from .numerics.residual import make_residual, swept_atlas
from .numerics.slabs import SlabAtlas
from .case import Case, CaseError, Point, at_point
from .core.state import freestream_primitive
from .post.forces import Forces, force_coefficients, integrate_forces, surface
from .io.monitor import RunLog, write_history_csv
from .io.results import (HISTORY, RESTART, SUMMARY, SURFACE, VOLUME, VOLUME_TECPLOT, Restart, SavedResult,
                         config_record, read_restart, read_state, snapshot_name, write_restart, write_summary,
                         write_surface, write_time_history, write_volume, write_volume_tecplot)
from .post import statistics as stats
from .post.fields import residual_and_distance, volume_fields, wall_fields
from .solvers import explicit, implicit, unsteady
from .solvers.driver import ConvergenceHistory, ExitReason, TimeMarch, run_in_time, run_to_steady, steps_to
from .solvers.monitors import Monitors


SETTLED_CL_SPREAD = 1e-4
"""Largest CL range over the last quarter of a run for it to count as settled:
most RANS runs stall at round-off (9.8-10.8 orders) before ``tol``."""


def cl_spread(cl_history: np.ndarray) -> float:
    """CL (or any per-block history's) range over the last quarter of the
    blocks; NaN with fewer than four samples there, so a short run is never
    settled."""
    tail = np.asarray(cl_history)[3 * len(cl_history) // 4:]
    return float(tail.max() - tail.min()) if tail.size >= 4 else float("nan")


@dataclass(frozen=True)
class Timing:
    """Wall clock of a run; the first block carries the compilation, the later
    ones give the steady cost. ``cases``: advanced together (a polar's angles)."""

    total: float
    first_block: float
    iterations: int
    block_iters: int
    cells: int
    cases: int = 1
    devices: int = 1

    @classmethod
    def of(cls, history: ConvergenceHistory, block_iters: int, cells: int, **batch) -> "Timing":
        return cls(history.seconds, history.first_block_seconds, history.n_iters, block_iters,
                   cells, **batch)

    @property
    def per_iteration(self) -> float:
        """Steady seconds per iteration (of the whole batch), from every block
        after the first; NaN for a single-block run."""
        later = self.iterations - self.block_iters
        return (self.total - self.first_block) / later if later > 0 else float("nan")

    @property
    def compile(self) -> float:
        """The first block minus its iterations at the steady rate."""
        return self.first_block - self.block_iters * self.per_iteration

    @property
    def case_iterations_per_second(self) -> float:
        return self.cases / self.per_iteration

    def record(self) -> dict[str, float]:
        return {"total_s": self.total, "compile_s": self.compile,
                "per_iteration_s": self.per_iteration,
                "case_iterations_per_s": self.case_iterations_per_second,
                "ns_per_cell_iteration": 1e9 / (self.case_iterations_per_second * self.cells),
                "iterations": self.iterations, "cells": self.cells,
                "cases": self.cases, "devices": self.devices}

    def summary(self) -> str:
        if not self.per_iteration == self.per_iteration:          # one block: no steady rate
            return f"{self.total:.1f} s (one block, compilation included)"
        return (f"{self.total:.1f} s, compile ~{self.compile:.1f} s, "
                f"{1e3 * self.per_iteration:.2f} ms/iteration"
                + (f" for {self.cases} cases on {self.devices} device(s)" if self.cases > 1
                   else f" on {self.devices} devices" if self.devices > 1 else ""))


@dataclass(frozen=True)
class Result:
    """A run: ``U`` on the atlas canvas, ``(nvar, NI, NJ)`` (``grid.unpack`` gives
    the blocks), and the lift at the end of every block, ``cl_history``;
    ``levels``, the coarser grids solved first (grid sequencing), coarsest first."""

    case: Case
    grid: Atlas
    U: Array
    forces: Forces
    history: ConvergenceHistory
    cl_history: np.ndarray
    timing: Timing
    levels: tuple[dict, ...] = ()
    table: tuple[tuple[str, ...], np.ndarray] = ((), np.zeros((0, 0)))
    """Every iteration's monitors (``io/monitor.py``), all grids of a sequence."""

    @property
    def seconds(self) -> float:
        return self.timing.total

    @property
    def cl_spread(self) -> float:
        return cl_spread(self.cl_history)

    @property
    def cells(self) -> int:
        return self.grid.cells

    def surface(self) -> dict[str, np.ndarray]:
        """Wall distributions per face: ``x``, ``y``, ``body``, ``cp`` [, ``cf``]."""
        return surface(self.U, self.grid, self.case.flow)

    def write(self, directory: str | Path | None = None, extra: dict | None = None,
              tecplot: bool = False) -> Path:
        """Write ``volume.cgns``, ``surface.dat``, ``history.csv`` and
        ``summary.json`` (``io/results.py``) to ``directory`` (default:
        ``<case output>/<case name>``); ``extra`` joins the summary;
        ``tecplot`` also writes the volume as ``volume.dat`` (Tecplot ASCII).
        Returns the directory."""
        directory = Path(directory) if directory is not None else self.case.output / self.case.name
        directory.mkdir(parents=True, exist_ok=True)
        case, grid = self.case, self.grid
        residual, distance = residual_and_distance(case, grid, self.U)
        title = f"{case.name}: {case.description}" if case.description else case.name
        mesh = grid.mesh
        fields = volume_fields(case, grid, self.U, residual, distance)
        write_volume(directory / VOLUME, mesh, fields, case.flow, title)
        if tecplot:
            write_volume_tecplot(directory / VOLUME_TECPLOT, mesh, fields, title)
        write_surface(directory / SURFACE, wall_fields(case, grid, self.U, distance), grid.walls.faces, title)
        columns, rows = self.table
        if len(columns):
            write_history_csv(directory / HISTORY, columns, rows)
        write_summary(directory / SUMMARY, {
            "case": case.name, "description": case.description,
            "forces": {"cl": self.forces.cl, "cd": self.forces.cd, "cd_friction": self.forces.cd_friction,
                       "cm": self.forces.cm, **({"cy": self.forces.cy} if self.forces.cy else {}),
                       "bodies": [dict(zip(("cl", "cd", "cm"), b)) for b in self.forces.bodies]},
            "convergence": {"exit_reason": self.history.reason, "iterations": self.history.n_iters,
                            "orders_dropped": self.history.orders_dropped, "cl_spread": self.cl_spread,
                            **({"grid_sequencing": list(self.levels)} if self.levels else {})},
            "timing": self.timing.record(),
            "grid": {"source": case.grid_spec.describe(case.directory), "cells": self.cells,
                     "quality": quality(mesh).record()},
            "flow": asdict(case.flow),
            **({"freestream": asdict(case.freestream)} if case.freestream is not None else {}),
            "case_files": case.raw,
            "resolved": config_record(case),
            **(extra or {}),
        })
        return directory


def settled(numerics, coefficients: np.ndarray, peak: float, last: float) -> bool:
    """Whether a run's forces have settled (``coefficients`` ``(3, n_blocks)``:
    CL, CD, CM at each block's end) on a residual at least
    ``numerics.settle_orders`` below its ``peak``."""
    if numerics.forces_tol is None or not (peak > 0.0 and last > 0.0):
        return False
    return (np.log10(peak / last) >= numerics.settle_orders
            and all(cl_spread(h) < numerics.forces_tol for h in coefficients))


def make_stepper(case: Case, grid: Atlas, freestream: Array | None = None,
                 distance: Array | None = None, mu_inf: Array | None = None,
                 initial: Array | None = None, monitors: bool = False) -> tuple[Callable, object]:
    """``(step, initial state)`` of the case's pseudo-time path; ``freestream``
    (``(4,)`` primitives) and ``mu_inf`` (``M / Re``), possibly traced, are
    how a sweep maps it over angles and Mach numbers. ``initial``
    (a field on this grid) replaces the freestream start in the physical
    cells; ghosts and canvas gaps keep the new freestream, and the solver
    control (CFL, residual reference) starts afresh. ``monitors``: the step
    reports ``Monitors``, forces after the step included."""
    if case.unsteady is not None:
        raise CaseError(f"case '{case.name}' is time-accurate ('time_integration.time_model'): a steady run "
                        "or a sweep does not apply; use run_unsteady, or jaxrans run")
    flow, numerics = case.flow, case.numerics
    operator = make_residual(grid, flow, numerics, freestream=freestream, distance=distance, mu_inf=mu_inf)
    if numerics.solver == "implicit":
        step = _newton_step(case, grid, operator, freestream, mu_inf, monitors)
        state = implicit.initial_state(operator, case.implicit, dtype=numerics.dtype)
    else:
        step = explicit.make_rk_step(operator, scheme=case.rk_scheme, monitors=monitors)
        state = explicit.initial_state(operator, dtype=numerics.dtype)
    if initial is not None:
        state = state._replace(U=warm_start(state.U, initial, grid))
    if not monitors:
        return step, state
    reference = case.grid_spec.force_reference()

    def with_forces(current):
        advanced, report = step(current)
        c = force_coefficients(advanced.U, grid, flow, reference, freestream=freestream, mu_inf=mu_inf)
        return advanced, report._replace(cl=c["cl"], cd=c["cd"], cm=c["cm"])

    return with_forces, state


def _newton_step(case: Case, grid: Atlas, operator, freestream: Array | None = None,
                 mu_inf: Array | None = None, monitors: bool = False) -> Callable:
    """The case's Newton-Krylov step on ``operator``, with the first-order
    residual its Jacobian is taken from unless the case asks for the exact one."""
    jacobian = None if case.implicit.jacobian == "exact" else make_residual(
        grid, case.flow, case.numerics, first_order=True, freestream=freestream, distance=operator.distance,
        mu_inf=mu_inf)
    return implicit.make_newton_step(operator, case.implicit, jacobian, monitors=monitors)


def warm_start(fresh: Array, initial: Array, grid: Atlas) -> Array:
    """``initial`` in the physical cells of ``grid``, ``fresh`` (the freestream
    start) elsewhere: a solution continued to new conditions on the same grid."""
    initial = jnp.asarray(initial, dtype=fresh.dtype)
    if initial.shape != fresh.shape:
        raise ValueError(f"initial field must have shape {fresh.shape}, got {initial.shape}")
    return jnp.where(grid.interior, initial, fresh)


def run(case: Case, grid: Atlas | None = None, log: RunLog | None = None, devices: Sequence | None = None,
        *, initial: Array | None = None) -> Result:
    """March ``case`` to steady state on ``grid`` (default: ``case.grid()``),
    after its ``sequencing`` coarser grids, each started from the one before.
    ``log`` (default: silent) follows the run: console lines and
    ``history.csv`` (``io/monitor.py``). ``devices`` (two or more) split the
    state in slabs along the canvas's first axis, one per device
    (``numerics/slabs.py``). Only the case's own grid is split; its coarser
    levels, small, run on one device. ``initial``, a field on ``grid`` (a
    previous solution at nearby conditions), starts the run instead of the
    freestream, without grid sequencing (``make_stepper``)."""
    grid = case.grid() if grid is None else grid
    log = RunLog(console=None) if log is None else log
    devices = tuple(devices) if devices is not None and len(devices) > 1 else None
    if initial is not None:
        return replace(_march(case, grid, log, None, devices, initial=initial), table=log.table())
    levels, start = [], None
    for level in range(case.sequencing, 0, -1):
        coarse = case.grid(coarsen=level)
        log.level(level, coarse)
        r = _march(case, coarse, log, start)
        levels.append({"cells": coarse.cells, "iterations": r.history.n_iters, "seconds": r.seconds,
                       "exit_reason": r.history.reason, "cl": r.forces.cl, "cd": r.forces.cd})
        if r.history.reason == ExitReason.INTERRUPTED:          # Ctrl-C: the coarse grid's result
            return replace(r, levels=tuple(levels[:-1]), table=log.table())
        start = (r.U, coarse)
    if levels:
        log.level(0, grid)
    return replace(_march(case, grid, log, start, devices), levels=tuple(levels), table=log.table())


def _march(case: Case, grid: Atlas, log: RunLog, start: tuple[Array, Atlas] | None,
           devices: Sequence | None = None, *, initial: Array | None = None) -> Result:
    """One grid to steady state, from freestream, from ``start``, a coarser
    grid's solution ``(U, atlas)``, or from ``initial`` on this grid."""
    flow, numerics = case.flow, case.numerics
    length = case.grid_spec.force_reference()
    if devices:
        grid = SlabAtlas.of(grid, devices)
    step, state = make_stepper(case, grid, initial=initial, monitors=True)
    if start is not None:
        state = state._replace(U=prolong(*start, grid, state.U))
    log.start(swept_atlas(grid, flow), state.U.shape[0], swept_atlas(grid, flow).components)

    cl_history: list[float] = []
    coefficients: list[tuple[float, float, float]] = []
    peak = [0.0]

    def on_block(index: int, current, monitors: Monitors) -> bool:
        residuals = monitors.residual
        finite = residuals[np.isfinite(residuals)]
        if finite.size:
            peak[0] = max(peak[0], float(finite.max()))
        last = (float(monitors.cl[-1]), float(monitors.cd[-1]), float(monitors.cm[-1]))
        cl_history.append(last[0])
        coefficients.append(last)
        log(index * case.block_iters, monitors, peak[0])
        # NaN (too few blocks) compares false: a short run never stops here.
        return settled(numerics, np.transpose(coefficients), peak[0], float(residuals[-1]))

    state, history = run_to_steady(
        step, state,
        max_iters=numerics.max_iters, tol=numerics.tol, block_iters=case.block_iters,
        on_block=on_block, finite_check=lambda s: jnp.all(jnp.isfinite(s.U)), slabs=devices,
    )
    return Result(
        case=case, grid=grid, U=state.U,
        forces=integrate_forces(state.U, grid, flow, length),
        history=history, cl_history=np.asarray(cl_history),
        timing=Timing.of(history, case.block_iters, grid.cells, devices=len(devices) if devices else 1),
    )


# --- Time-accurate runs ------------------------------------------------------------

UnsteadyProgress = Callable[[int, float, np.ndarray, np.ndarray, Forces], None]
"""``(step, time, inner iterations and residual orders of the block's steps,
forces) -> None``, once per block; the time in convective units."""

BatchProgress = Callable[[Point, int, float, np.ndarray, np.ndarray, Forces], None]
"""``UnsteadyProgress`` with the point first, once per block and running point."""


@dataclass(frozen=True)
class UnsteadyResult:
    """A time-accurate run: the last two states on the atlas canvas (``U``,
    ``U_previous``), and per physical step the ``time`` reached (convective
    units), ``cl``, ``cd``, ``cm``, the ``inner_iters`` taken and the
    ``orders`` the step's residual fell. ``time_code``: the same times in the
    solver's unit. ``directory``: where the run wrote its files."""

    case: Case
    grid: Atlas
    U: Array
    U_previous: Array
    forces: Forces
    march: TimeMarch
    time: np.ndarray
    time_code: np.ndarray
    directory: Path
    snapshots: tuple[int, ...] = field(default=())
    start_step: int = 0
    """The step the run started from: nonzero when it continued another (``restart``)."""
    cfl: float = float("nan")
    """The inner iteration's CFL at the end, which an exact continuation needs."""
    statistics: stats.Statistics | None = None
    """The running mean and variance at the end (``unsteady.average_from``)."""

    @property
    def mean(self) -> Array | None:
        """The time mean of the primitive fields, ``(rows, *canvas)``."""
        return None if self.statistics is None else self.statistics.mean

    @property
    def variance(self) -> Array | None:
        """The time variance (population) of the primitive fields."""
        return None if self.statistics is None else stats.variance(self.statistics)

    def _series(self, name: str) -> np.ndarray:
        """A per-step record; empty when the run was interrupted before its first block."""
        outputs = self.march.outputs
        return np.zeros(0) if outputs is None or name not in outputs else outputs[name]

    cl = property(lambda self: self._series("cl"))
    cd = property(lambda self: self._series("cd"))
    cm = property(lambda self: self._series("cm"))
    inner_iters = property(lambda self: self._series("inner_iters"))
    orders = property(lambda self: self._series("orders"))
    probes = property(lambda self: self._series("probes"))
    """``(steps, probes, fields)``: the probes' primitive values (``unsteady.probes``)."""

    @property
    def steps(self) -> int:
        return self.march.n_steps

    @property
    def seconds(self) -> float:
        return self.march.seconds

    def summary(self) -> str:
        if not self.steps:
            return f"{self.march.reason} before the first block of steps; {self.seconds:.1f} s"
        per_step = self.seconds / self.steps
        return (f"{self.march.reason} after {self.steps} steps, t = {self.time[-1]:g} "
                f"({self.time_code[-1]:g} in the solver's unit); inner iterations {self.inner_iters.mean():.1f} "
                f"a step (most {self.inner_iters.max()}), residual down {self.orders.mean():.2f} orders a step "
                f"(least {self.orders.min():.2f}); {self.seconds:.1f} s, {per_step:.3f} s a step")


def _time_accurate(case: Case):
    """The case's ``unsteady`` section; a steady case is refused."""
    if case.unsteady is None:
        raise CaseError(f"case '{case.name}' is steady; set 'time_integration.time_model' to "
                        "'implicit_unsteady' and give the section 'unsteady', or use run")
    return case.unsteady


def code_time_step(case: Case) -> float:
    """The case's physical time step in the solver's unit."""
    return case.unsteady.time_step * case.grid_spec.reference_length / case.flow.mach


def physical_steps(case: Case) -> int:
    """Steps of the run: to ``max_physical_time``, at most ``max_steps``."""
    config = case.unsteady
    counts = [steps_to(config.max_physical_time, config.time_step)] if config.max_physical_time is not None else []
    return min(counts + ([config.max_steps] if config.max_steps is not None else []))


def make_time_stepper(case: Case, grid: Atlas, freestream: Array | None = None,
                      distance: Array | None = None, mu_inf: Array | None = None,
                      time_step: float | Array | None = None,
                      initial: Array | None = None) -> tuple[Callable, unsteady.UnsteadyState]:
    """``(step, initial state)`` of a time-accurate case: ``step(state) ->
    (state, record)`` takes one physical step and records its
    ``inner_iters``, ``orders`` and the forces after it, ``cl``, ``cd``,
    ``cm``. As in ``make_stepper``, ``freestream`` and ``mu_inf``, possibly
    traced, replace the case's, and ``initial`` the freestream start; the time
    step, in the solver's unit (default the case's, ``code_time_step``), is
    carried by the state and may be traced too (``solvers/unsteady.py``).

    With ``unsteady.average_from``, the state carries the running mean and
    variance of the primitive fields (``state.statistics``,
    ``post/statistics.py``), every step from ``averaging_start`` on added;
    with ``unsteady.probes``, the record holds ``probes``, ``(probes,
    fields)``, the primitive values at their cells (``probe_cells``)."""
    config = _time_accurate(case)
    flow, numerics = case.flow, case.numerics
    reference = case.grid_spec.force_reference()
    operator = make_residual(grid, flow, numerics, freestream=freestream, distance=distance, mu_inf=mu_inf)
    newton = implicit.initial_state(operator, case.implicit, dtype=numerics.dtype)
    if initial is not None:
        newton = newton._replace(U=warm_start(newton.U, initial, grid))
    advance = unsteady.make_physical_step(_newton_step(case, grid, operator, freestream, mu_inf), operator,
                                          config.temporal_discretization, config.max_inner_iters,
                                          config.inner_tol)
    components = swept_atlas(grid, flow).components
    first = averaging_start(case)
    cells = probe_cells(case, grid)

    def step(state):
        state, record = advance(state)
        U = state.newton.U
        coefficients = force_coefficients(U, grid, flow, reference, freestream=freestream, mu_inf=mu_inf)
        record = {**record, **{name: coefficients[name] for name in ("cl", "cd", "cm")}}
        if first is not None or cells is not None:
            fields = stats.primitive_rows(U, flow.gamma, components)
            if first is not None:     # the window, in steps: fixed for a case, a batch shares it
                weight = (state.step_index >= first).astype(U.dtype)
                state = state._replace(statistics=stats.accumulate(state.statistics, fields, weight))
            if cells is not None:
                record["probes"] = stats.probe_values(fields, cells)
        return state, record

    start = unsteady.initial_state(newton, code_time_step(case) if time_step is None else time_step)
    if first is not None:
        start = start._replace(statistics=stats.empty(stats.primitive_rows(newton.U, flow.gamma, components)))
    return step, start


def averaging_start(case: Case) -> int | None:
    """The first step of the time averages: the first whose time reaches
    ``unsteady.average_from`` (at least step 1); ``None`` without averages."""
    config = case.unsteady
    if config.average_from is None:
        return None
    return max(1, steps_to(config.average_from, config.time_step))


def probe_cells(case: Case, grid: Atlas) -> np.ndarray | None:
    """The flat canvas cells of ``unsteady.probes``: the nearest cell centres."""
    if case.unsteady.probes is None:
        return None
    try:
        return stats.probe_cells(grid.grid.centres, grid.interior, case.unsteady.probes)
    except ValueError as error:
        raise CaseError(f"'unsteady.probes': {error}") from None


def restarted(state: unsteady.UnsteadyState, restart: Restart, grid: Atlas) -> unsteady.UnsteadyState:
    """``state`` (a run's start, a batch's when the restart's arrays are
    stacked) continued from ``restart``: its two states in the physical
    cells, its step count and CFL. The step's own ``dt`` is kept: the caller
    has checked it is the restart's. With ``step_index`` nonzero the first
    step takes the scheme's own coefficients (``unsteady.make_physical_step``)."""
    newton = state.newton
    dtype = newton.U.dtype
    state = state._replace(
        newton=newton._replace(U=warm_start(newton.U, restart.U, grid),
                               cfl=jnp.broadcast_to(jnp.asarray(restart.cfl, dtype), newton.cfl.shape)),
        U_prev=warm_start(state.U_prev, restart.U_previous, grid),
        step_index=jnp.broadcast_to(jnp.asarray(restart.step, state.step_index.dtype), state.step_index.shape))
    if state.statistics is None or restart.samples is None:
        return state
    running = state.statistics
    return state._replace(statistics=stats.Statistics(
        jnp.broadcast_to(jnp.asarray(restart.samples, dtype), running.samples.shape),
        warm_start(running.mean, restart.mean, grid), warm_start(running.m2, restart.m2, grid)))


def resolve_restart(case: Case, grid: Atlas, source: str | Path | SavedResult | Restart,
                    dt: float) -> Restart | None:
    """The ``Restart`` a result directory (or ``SavedResult``) gives ``case``,
    or ``None`` when it cannot continue the march exactly: it holds no
    previous state (a steady result, an older one), or it was marched at
    another time step (convective, or in the solver's unit: another Mach
    number). ``None`` comes with a warning; the caller then starts from the
    result's last state at first order, from step 0 (the behaviour before
    exact restarts existed)."""
    if isinstance(source, Restart):
        restart = source
    else:
        directory = source.directory if isinstance(source, SavedResult) else Path(source)
        restart = read_restart(directory, grid)
        if restart is None:
            warnings.warn(f"{directory} holds no previous state ({RESTART}): the run starts from its last "
                          "state at step 0, the first step first order", RuntimeWarning, stacklevel=3)
            return None
    config = case.unsteady
    if not (math.isclose(restart.time_step, config.time_step, rel_tol=1e-12)
            and math.isclose(restart.time_step_code, dt, rel_tol=1e-12)):
        warnings.warn(f"{restart.directory} was marched at a time step of {restart.time_step:g} "
                      f"({restart.time_step_code:g} in the solver's unit), this case at {config.time_step:g} "
                      f"({dt:g}): the run starts from its last state at step 0, the first step first order",
                      RuntimeWarning, stacklevel=3)
        return None
    first = averaging_start(case)
    if restart.samples is not None and (first is None or restart.average_from != config.average_from):
        restart = replace(restart, samples=None, mean=None, m2=None)
    if first is not None and restart.samples is None and restart.step >= first:
        # Not a RuntimeWarning: the march itself continues exactly, and a batch need not refuse it.
        warnings.warn(f"{restart.directory} holds no time averages from t = {config.average_from:g}: they "
                      f"start at step {restart.step + 1}", UserWarning, stacklevel=3)
    return restart


def last_state(source, grid: Atlas, gamma: float) -> Array:
    """The last state of a result that cannot be continued exactly."""
    if isinstance(source, Restart):
        return source.U
    directory = source.directory if isinstance(source, SavedResult) else Path(source)
    restart = read_restart(directory, grid)
    return restart.U if restart is not None else read_state(directory, grid, gamma)


def remaining_steps(case: Case, start: int) -> int:
    """Steps left to a run continued from step ``start``: ``max_steps`` and
    ``max_physical_time`` count from the original start."""
    n_steps = physical_steps(case) - start
    if n_steps < 1:
        raise ValueError(f"the run to continue is at step {start}, time {start * case.unsteady.time_step:g}: "
                         f"the case ends at step {physical_steps(case)} (max_steps and max_physical_time count "
                         "from the original start); raise them to go on")
    return n_steps


class _TimeOutput:
    """The files of one time-accurate case: ``history.csv`` and the snapshots
    as the march goes, the final ones at its end (``run_unsteady``). Continued
    from ``restart``, the history file begins with the earlier run's rows up
    to the restart's step, and the steps go on from there."""

    def __init__(self, case: Case, grid: Atlas, directory: Path, dt: float, restart: Restart | None = None):
        self.case, self.grid, self.directory, self.dt = case, grid, directory, dt
        self.title = f"{case.name}: {case.description}" if case.description else case.name
        self.saved: list[int] = []
        self.start = restart.step if restart is not None else 0
        self.begun = False
        directory.mkdir(parents=True, exist_ok=True)
        if restart is not None and (restart.directory / HISTORY).exists():
            lines = (restart.directory / HISTORY).read_text().splitlines(keepends=True)
            kept = lines[:1] + [line for line in lines[1:] if int(line.split(",", 1)[0]) <= self.start]
            (directory / HISTORY).write_text("".join(kept))      # the same file when continued in place
            self.begun = True

    def block(self, taken: int, U: Array, record: dict[str, np.ndarray]) -> None:
        """The rows of a block's steps (``record``: ``(steps,)`` each), and the
        fields ``U`` after it at every ``save_interval``; ``taken`` counts from
        the run's original start."""
        config, count = self.case.unsteady, len(record["cl"])
        steps = np.arange(taken - count + 1, taken + 1)
        write_time_history(
            self.directory / HISTORY,
            {"Step": steps, "Time_Code": steps * self.dt, "Time": steps * config.time_step,
             "Inner_Iterations": record["inner_iters"], "Orders": record["orders"],
             "CL": record["cl"], "CD": record["cd"], "CM": record["cm"], **self.probe_columns(record)},
            append=self.begun)
        self.begun = True
        if config.save_interval is not None and taken % config.save_interval == 0:
            write_volume(self.directory / snapshot_name(taken), self.grid.mesh,
                         volume_fields(self.case, self.grid, U), self.case.flow,
                         f"{self.title}, step {taken}, time {taken * config.time_step:g}")
            self.saved.append(taken)

    def field_names(self, rows: int) -> list[str]:
        return stats.field_names(rows, swept_atlas(self.grid, self.case.flow).components)

    def probe_columns(self, record: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """``Probe<k>_<field>``: the probes' values of a block's steps."""
        if "probes" not in record:
            return {}
        values = record["probes"]                                   # (steps, probes, fields)
        names = self.field_names(values.shape[2])
        return {f"Probe{k + 1}_{name}": values[:, k, r] for k in range(values.shape[1]) for r, name in enumerate(names)}

    def finish(self, result: "UnsteadyResult", timing: dict, tecplot: bool = False, extra: dict | None = None) -> None:
        """``volume.cgns`` (``volume.dat`` with ``tecplot``), with the time
        averages as ``Mean_*`` and ``RMS_*`` fields; ``surface.dat``,
        ``restart.cgns`` and ``summary.json``, whose ``time.restart`` holds the
        scalars an exact continuation needs (``io/results.py``)."""
        case, grid, directory, march = self.case, self.grid, self.directory, result.march
        flow, config = case.flow, case.unsteady
        _, distance = residual_and_distance(case, grid, result.U)
        fields = volume_fields(case, grid, result.U, distance=distance)
        step = self.start + march.n_steps
        averages, running, restart_record = {}, None, {}
        if result.statistics is not None:
            mean, deviation = np.asarray(result.mean), np.sqrt(np.asarray(result.variance))
            names = self.field_names(mean.shape[0])
            for block, m, d in zip(fields, grid.unpack(mean), grid.unpack(deviation)):
                block.update({f"Mean_{n}": m[r] for r, n in enumerate(names)})
                block.update({f"RMS_{n}": d[r] for r, n in enumerate(names)})
            running = {n: (mean[r], np.asarray(result.statistics.m2)[r]) for r, n in enumerate(names)}
            samples = float(result.statistics.samples)
            first = averaging_start(case)
            restart_record = {"samples": samples, "average_from": config.average_from}
            averages = {"averaging": {"average_from": config.average_from, "first_step": first,
                                      "last_step": step if samples else None, "samples": int(samples),
                                      "time_from": first * config.time_step,
                                      "time_to": step * config.time_step if samples else None,
                                      "fields": [f"Mean_{n}" for n in names] + [f"RMS_{n}" for n in names],
                                      "variance": "population (M2 / samples)"}}
        if config.probes is not None:
            centres = np.asarray(grid.grid.centres).reshape(grid.dim, -1)
            averages["probes"] = [{"name": f"Probe{k + 1}", "point": list(point),
                                   "cell_centre": centres[:, cell].tolist()}
                                  for k, (point, cell) in enumerate(zip(config.probes, probe_cells(case, grid)))]
        write_volume(directory / VOLUME, grid.mesh, fields, flow, self.title)
        if tecplot:
            write_volume_tecplot(directory / VOLUME_TECPLOT, grid.mesh, fields, self.title)
        write_surface(directory / SURFACE, wall_fields(case, grid, result.U, distance), grid.walls.faces, self.title)
        write_restart(directory / RESTART, grid, result.U, result.U_previous, f"{self.title}, step {step}", running)
        forces = result.forces
        write_summary(directory / SUMMARY, {
            "case": case.name, "description": case.description,
            "forces": {"cl": forces.cl, "cd": forces.cd, "cd_friction": forces.cd_friction, "cm": forces.cm,
                       **({"cy": forces.cy} if forces.cy else {}),
                       "bodies": [dict(zip(("cl", "cd", "cm"), b)) for b in forces.bodies]},
            "time": {"exit_reason": march.reason, "steps": march.n_steps, "start_step": self.start,
                     "time": step * config.time_step, "time_code": step * self.dt,
                     "time_step": config.time_step, "time_step_code": self.dt,
                     "inner_iterations_mean": float(result.inner_iters.mean()) if march.n_steps else 0.0,
                     "orders_mean": float(result.orders.mean()) if march.n_steps else 0.0,
                     "snapshots": list(self.saved),
                     **averages,
                     "restart": {"file": RESTART, "step": step, "time": step * config.time_step,
                                 "time_code": step * self.dt, "time_step": config.time_step,
                                 "time_step_code": self.dt, "cfl": result.cfl, **restart_record}},
            "timing": timing,
            "grid": {"source": case.grid_spec.describe(case.directory), "cells": grid.cells,
                     "quality": quality(grid.mesh).record()},
            "flow": asdict(flow),
            **({"freestream": asdict(case.freestream)} if case.freestream is not None else {}),
            "case_files": case.raw,
            "resolved": {**config_record(case), "unsteady": asdict(config)},
            **(extra or {}),
        })


def run_unsteady(case: Case, grid: Atlas | None = None, *, initial: Array | None = None,
                 restart: str | Path | SavedResult | Restart | None = None,
                 progress: UnsteadyProgress | None = None, directory: str | Path | None = None,
                 tecplot: bool = False) -> UnsteadyResult:
    """March ``case`` (``time_model``: ``implicit_unsteady``) in physical time
    on ``grid`` (default: ``case.grid()``), from the freestream or from
    ``initial`` (a field on ``grid``: a steady solution, a perturbed one); the
    first step is first order either way, there being no earlier state.

    ``restart``, a time-accurate result (its directory, ``load_result``'s
    ``SavedResult`` or ``read_restart``'s ``Restart``), continues that march
    exactly: from its last two states, its step and its CFL, so the first
    step takes the scheme's own coefficients, and the steps and times go on
    from its own. ``max_steps`` and ``max_physical_time`` count from the
    original start: a run of ``max_steps`` 20 continued from step 12 takes 8
    steps. A result that cannot be continued exactly (no ``restart.cgns``: a
    steady result or an older one; another time step) starts the run from
    its last state at step 0, as ``initial`` would, with a warning.

    Written to ``directory`` (default ``<case output>/<case name>``) between
    device calls: ``history.csv``, a row per physical step, and every
    ``save_interval`` steps the fields (``volume_t<step>.cgns``); at the end
    ``volume.cgns`` (which a later run can restart from), ``surface.dat``,
    ``restart.cgns`` and ``summary.json`` (``io/results.py``); ``tecplot``
    adds ``volume.dat``. Continued, ``history.csv`` begins with the earlier
    run's rows. Ctrl-C ends the march as ``interrupted`` with the steps
    completed, and the result is still written."""
    config = _time_accurate(case)
    if initial is not None and restart is not None:
        raise ValueError("give initial or restart, not both")
    grid = case.grid() if grid is None else grid
    flow = case.flow
    reference = case.grid_spec.force_reference()
    dt = code_time_step(case)
    resumed = None if restart is None else resolve_restart(case, grid, restart, dt)
    if restart is not None and resumed is None:
        initial = last_state(restart, grid, flow.gamma)
    first = resumed.step if resumed is not None else 0
    n_steps = remaining_steps(case, first)
    step, start = make_time_stepper(case, grid, time_step=dt, initial=initial)
    if resumed is not None:
        start = restarted(start, resumed, grid)
    output = _TimeOutput(case, grid, Path(directory) if directory is not None else case.output / case.name, dt,
                         resumed)

    def on_block(taken: int, state, record) -> None:
        output.block(first + taken, state.newton.U, record)
        if progress is not None:
            progress(first + taken, (first + taken) * config.time_step, record["inner_iters"], record["orders"],
                     integrate_forces(state.newton.U, grid, flow, reference))

    state, march = run_in_time(step, start, n_steps=n_steps, block_steps=case.block_iters, on_block=on_block,
                               finite_check=lambda s: jnp.all(jnp.isfinite(s.newton.U)))
    steps = np.arange(first + 1, first + march.n_steps + 1)
    result = UnsteadyResult(
        case=case, grid=grid, U=state.newton.U, U_previous=state.U_prev,
        forces=integrate_forces(state.newton.U, grid, flow, reference), march=march,
        time=steps * config.time_step, time_code=steps * dt, directory=output.directory,
        snapshots=tuple(output.saved), start_step=first, cfl=float(state.newton.cfl),
        statistics=state.statistics)
    output.finish(result, {"total_s": march.seconds, "first_block_s": march.first_block_seconds,
                           "cells": grid.cells}, tecplot)
    return result


def run_unsteady_batch(case: Case, points: Sequence[Point], grid: Atlas | None = None, *,
                       initial: Array | None = None,
                       restart: Sequence[str | Path | SavedResult | Restart] | None = None,
                       directory: str | Path | None = None,
                       progress: BatchProgress | None = None,
                       tecplot: bool = False) -> tuple[UnsteadyResult, ...]:
    """March ``case`` (time-accurate) at every operating point of ``points``
    side by side, one ``UnsteadyResult`` per point, in their order. Every
    point shares the case's grid, scheme, convective ``time_step`` and number
    of steps; its incidence and Mach number (hence its time step in the
    solver's unit) are traced arguments of one compiled, ``jax.vmap``-ed
    physical step (module docstring).

    ``initial``: one field on ``grid`` that starts every point, or one per
    point (leading axis the points); default the freestream of each.
    ``restart``: one time-accurate result per point, each continued exactly
    as ``run_unsteady`` continues one. The points sharing their steps, every
    result must be at the same step and continuable (``restart.cgns``, the
    point's own time step), or the batch is refused: a batch does not fall
    back to a first-order start. Written as ``run_unsteady`` writes one case, in ``directory /
    point.name`` (default ``directory``: ``<case output>/<case name>_sweep``).
    A point that turns non-finite stops alone as ``non_finite``, its state
    frozen, and the others go on; Ctrl-C ends every point as
    ``interrupted``, each result still written. ``progress``: as
    ``run_unsteady``'s, the point first."""
    config = _time_accurate(case)
    points = tuple(points)
    if not points:
        raise ValueError("a batch needs at least one point")
    if len({p.name for p in points}) != len(points):
        raise ValueError(f"two points have the same name: {[p.name for p in points]}")
    grid = case.grid() if grid is None else grid
    flow, numerics = case.flow, case.numerics
    reference = case.grid_spec.force_reference()
    cases = tuple(at_point(case, p) for p in points)
    dts = [code_time_step(c) for c in cases]
    for dt in dts:                           # on the host: the traced step checks nothing
        unsteady.check_time_step(dt)
    resumed = None if restart is None else _batch_restarts(cases, grid, tuple(restart), dts)
    if resumed is not None and initial is not None:
        raise ValueError("give initial or restart, not both")
    first = resumed[0].step if resumed is not None else 0
    n_steps = remaining_steps(case, first)
    viscous = not flow.inviscid
    components = swept_atlas(grid, flow).components
    dtype = numerics.dtype
    q = jnp.asarray(np.stack([freestream_primitive(c.flow, components) for c in cases]), dtype)
    mu = jnp.asarray([c.flow.mu_inf if viscous else 0.0 for c in cases], dtype)
    distance = make_residual(grid, flow, numerics).distance

    def stepper(f, m, dt, field=None):
        return make_time_stepper(case, grid, freestream=f, distance=distance, mu_inf=m if viscous else None,
                                 time_step=dt, initial=field)

    def advance(carry):
        states, f, m = carry
        states, record = jax.vmap(lambda s, f1, m1: stepper(f1, m1, s.dt)[0](s))(states, f, m)
        return (states, f, m), record

    if initial is None:
        start = jax.jit(jax.vmap(lambda f, m, dt: stepper(f, m, dt)[1]))(q, mu, jnp.asarray(dts, dtype))
    else:
        initial = jnp.asarray(initial, dtype)
        per_point = initial.ndim == grid.interior.ndim + 2
        if per_point and initial.shape[0] != len(points):
            raise ValueError(f"initial holds {initial.shape[0]} fields for {len(points)} points")
        start = jax.jit(jax.vmap(lambda f, m, dt, u: stepper(f, m, dt, u)[1],
                                 in_axes=(0, 0, 0, 0 if per_point else None)))(q, mu, jnp.asarray(dts, dtype), initial)
    if resumed is not None:
        averaged = all(r.samples is not None for r in resumed)
        stacked = Restart(resumed[0].directory, jnp.stack([r.U for r in resumed]),
                          jnp.stack([r.U_previous for r in resumed]), first, first * config.time_step,
                          config.time_step, float("nan"), jnp.asarray([r.cfl for r in resumed], dtype),
                          **({} if not averaged else {
                              "samples": jnp.asarray([r.samples for r in resumed], dtype),
                              "mean": jnp.stack([r.mean for r in resumed]),
                              "m2": jnp.stack([r.m2 for r in resumed])}))
        start = restarted(start, stacked, grid)

    root = Path(directory) if directory is not None else case.output / f"{case.name}_sweep"
    outputs = [_TimeOutput(c, grid, root / p.name, dt, None if resumed is None else resumed[k])
               for k, (c, p, dt) in enumerate(zip(cases, points, dts))]
    running = np.ones(len(points), dtype=bool)

    def finite_cases(states) -> Array:
        U = states.newton.U
        return jnp.all(jnp.isfinite(U), axis=tuple(range(1, U.ndim)))

    def on_block(taken: int, carry, record) -> None:
        states = carry[0]
        U = states.newton.U
        finite = np.asarray(finite_cases(states))
        for k in np.flatnonzero(running):    # a point that stopped writes no more
            own = {name: leaf[:, k] for name, leaf in record.items()}
            outputs[k].block(first + taken, U[k], own)
            if progress is not None:
                progress(points[k], first + taken, (first + taken) * config.time_step, own["inner_iters"],
                         own["orders"],
                         integrate_forces(U[k], grid, cases[k].flow, reference))
            running[k] = finite[k] and all(np.all(np.isfinite(v)) for v in own.values())

    carry, march = run_in_time(advance, (start, q, mu), n_steps=n_steps, block_steps=case.block_iters,
                               on_block=on_block, finite_check=lambda c: finite_cases(c[0]), batched=True)
    states = carry[0]
    timing = {"total_s": march.seconds, "first_block_s": march.first_block_seconds, "cells": grid.cells,
              "cases": len(points)}
    results = []
    for k, (sub, point, output) in enumerate(zip(cases, points, outputs)):
        own = march.case(k)
        steps = np.arange(first + 1, first + own.n_steps + 1)
        U = states.newton.U[k]
        result = UnsteadyResult(
            case=sub, grid=grid, U=U, U_previous=states.U_prev[k],
            forces=integrate_forces(U, grid, sub.flow, reference), march=own,
            time=steps * config.time_step, time_code=steps * dts[k], directory=output.directory,
            snapshots=tuple(output.saved), start_step=first, cfl=float(states.newton.cfl[k]),
            statistics=None if states.statistics is None else jax.tree_util.tree_map(lambda a: a[k],
                                                                                     states.statistics))
        output.finish(result, timing, tecplot, {"batch": {"point": point.name, "alpha": point.alpha,
                                                          "mach": point.mach,
                                                          "points": [p.name for p in points]}})
        results.append(result)
    return tuple(results)


def _batch_restarts(cases: Sequence[Case], grid: Atlas, sources: tuple, dts: Sequence[float]) -> list[Restart]:
    """One exact ``Restart`` per point of a batch, all at the same step;
    anything else is refused (``run_unsteady_batch``)."""
    if len(sources) != len(cases):
        raise ValueError(f"restart holds {len(sources)} results for {len(cases)} points")
    resumed = []
    for case, source, dt in zip(cases, sources, dts):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            try:
                resumed.append(resolve_restart(case, grid, source, dt))
            except RuntimeWarning as reason:
                raise ValueError(f"a batch continues every point exactly or none: {reason}") from None
    steps = {r.step for r in resumed}
    if len(steps) > 1:
        raise ValueError(f"the results to continue are at different steps, {sorted(steps)}: a batch shares its steps")
    return resumed
