"""Time averages and probes of a time-accurate run: Welford's update against
numpy, the probes against the cells they sit on, what is written, a batch
against its points alone, a continued run against one never interrupted,
and the derivative of a mean."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrans import run_unsteady
from jaxrans.case import Point, at_point, parse_case
from jaxrans.core.state import freestream_vector
from jaxrans.io.results import load_result, read_volume
from jaxrans.post import statistics as stats
from jaxrans.simulation import make_time_stepper, run_unsteady_batch
from tests.karman_trefftz import make_o_grid

from ..single import atlas_of

CASE = {"general": {"case_name": "averaged"},
        "domain": {"grid": "o_grid", "airfoil": "naca0012", "cells_airfoil": 16, "cells_normal": 16,
                   "wall_spacing": 1e-3},
        "freestream": {"mach": 0.5, "alpha_deg": 2.0}}
NUMERICAL = {"convective_fluxes": {"limiter": "none"},
             "time_integration": {"time_model": "implicit_unsteady", "solver": "implicit"},
             "unsteady": {"time_step": 0.05, "temporal_discretization": "bdf2", "max_steps": 6,
                          "max_inner_iters": 6, "average_from": 0.1},
             "convergence": {"block_iters": 3}}
PROBED = (7, 150)
"""The block cells (in canvas order) the two probes sit on."""


def case_with(directory, steps: int = 6, **unsteady):
    document = json.loads(json.dumps(NUMERICAL))
    document["unsteady"].update({"max_steps": steps, **unsteady})
    case = parse_case(CASE, document, directory)
    return case


def test_welford_is_numpys_mean_and_variance() -> None:
    """Small fluctuations on a large mean, the case a sum of squares loses;
    the first two samples weighted out."""
    rng = np.random.default_rng(7)
    samples = 3.0 + 1e-5 * rng.normal(size=(9, 2, 5))
    weights = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=float)
    running = stats.empty(jnp.asarray(samples[0]))
    update = jax.jit(stats.accumulate)
    for x, w in zip(samples, weights):
        running = update(running, jnp.asarray(x), jnp.asarray(w))
    assert float(running.samples) == 7.0
    assert np.allclose(running.mean, samples[2:].mean(axis=0), rtol=1e-14, atol=0)
    assert np.allclose(stats.variance(running), samples[2:].var(axis=0), rtol=1e-8, atol=0)
    assert np.array_equal(stats.variance(stats.empty(jnp.zeros(3))), np.zeros(3))


def test_a_probe_is_the_nearest_cell_centre() -> None:
    centres = np.stack(np.meshgrid(np.arange(4.0), np.arange(3.0), indexing="ij"))
    interior = np.ones((4, 3), bool)
    interior[0] = False
    cells = stats.probe_cells(centres, interior, [[2.1, 0.9], [-5.0, 0.0]])
    assert cells.tolist() == [2 * 3 + 1, 1 * 3 + 0]               # (2, 1); (0, 0) is no block cell
    with pytest.raises(ValueError, match="2 coordinates"):
        stats.probe_cells(centres, interior, [[0.0, 0.0, 0.0]])


@pytest.fixture(scope="module")
def marched(tmp_path_factory):
    """The case run by ``run_unsteady``, with probes on two cell centres, and
    the same steps taken one by one with every step's fields kept."""
    root = tmp_path_factory.mktemp("statistics")
    grid = case_with(root).grid()
    centres = np.asarray(grid.grid.centres)
    cells = [tuple(c) for c in np.argwhere(np.asarray(grid.interior))[list(PROBED)]]
    points = [centres[(slice(None), *cell)].tolist() for cell in cells]
    case = case_with(root, probes=points)
    result = run_unsteady(case, grid, directory=root / "run")
    step, state = make_time_stepper(case, grid)
    step = jax.jit(step)
    fields, records = [], []
    for _ in range(6):
        state, record = step(state)
        fields.append(np.asarray(stats.primitive_rows(state.newton.U, case.flow.gamma, 2)))
        records.append(record)
    return case, grid, result, state, np.stack(fields), records, cells


def test_the_running_mean_and_variance_are_numpys(marched) -> None:
    """From step 2 (``average_from`` 0.1 at steps of 0.05) to step 6."""
    case, grid, _, state, fields, *_ = marched
    inside = np.asarray(grid.interior)
    kept = fields[1:][:, :, inside]
    running = state.statistics
    assert float(running.samples) == 5.0
    scale = np.abs(kept).max(axis=(0, 2))[:, None]
    assert np.abs(np.asarray(running.mean)[:, inside] - kept.mean(axis=0)).max() < 1e-14 * scale.max()
    variance = np.asarray(stats.variance(running))[:, inside]
    assert np.all(np.abs(variance - kept.var(axis=0)) <= 1e-13 * scale ** 2)
    assert kept.var(axis=0).max() > 1e-10, "the fields should change over the window"


def test_a_run_writes_its_means_and_rms(marched) -> None:
    case, grid, result, state, *_ = marched
    inside = np.asarray(grid.interior)
    # The march in blocks and the steps one by one: the same to round-off.
    assert np.allclose(np.asarray(result.mean)[:, inside], np.asarray(state.statistics.mean)[:, inside],
                       rtol=1e-11, atol=1e-14)
    (zone,) = read_volume(result.directory / "volume.cgns")
    (block,) = grid.unpack(np.asarray(result.mean))
    (deviation,) = grid.unpack(np.sqrt(np.asarray(result.variance)))
    for r, name in enumerate(("Density", "VelocityX", "VelocityY", "Pressure")):
        assert np.array_equal(zone[f"Mean_{name}"], block[r]) and np.array_equal(zone[f"RMS_{name}"], deviation[r])
    window = load_result(result.directory).summary["time"]["averaging"]
    assert (window["first_step"], window["last_step"], window["samples"]) == (2, 6, 5)
    assert window["time_from"] == pytest.approx(0.1) and window["time_to"] == pytest.approx(0.3)


def test_a_probe_records_the_values_of_its_cell(marched) -> None:
    case, grid, result, _, fields, records, cells = marched
    assert result.probes.shape == (6, 2, 4)
    history = load_result(result.directory).history
    for k, cell in enumerate(cells):
        own = fields[(slice(None), slice(None), *cell)]                         # (steps, fields)
        assert np.allclose(np.stack([np.asarray(r["probes"][k]) for r in records]), own, rtol=1e-14, atol=0)
        assert np.allclose(result.probes[:, k], own, rtol=1e-11, atol=1e-14)
        assert np.allclose(history[f"Probe{k + 1}_Pressure"], result.probes[:, k, 3], rtol=1e-11, atol=0)
    probes = load_result(result.directory).summary["time"]["probes"]
    centres = np.asarray(grid.grid.centres)
    assert probes[1]["cell_centre"] == centres[(slice(None), *cells[1])].tolist()


def test_one_compiled_batch_averages_each_point_as_alone(tmp_path) -> None:
    """``run_unsteady_batch`` (``jax.jit`` of ``jax.vmap``-ed steps) of two
    points: each point's mean, variance and probes as the point run alone."""
    case = case_with(tmp_path, steps=4, average_from=0.05, probes=[[0.5, 0.2]])
    points = (Point(2.0, 0.5), Point(-1.0, 0.45))
    together = run_unsteady_batch(case, points, directory=tmp_path / "batch")
    for point, got in zip(points, together):
        alone = run_unsteady(at_point(case, point), directory=tmp_path / point.name)
        assert np.array_equal(got.inner_iters, alone.inner_iters)
        inside = np.asarray(got.grid.interior)
        for a, b in ((got.mean, alone.mean), (got.variance, alone.variance)):
            scale = np.abs(np.asarray(b)[:, inside]).max()
            assert np.abs(np.asarray(a)[:, inside] - np.asarray(b)[:, inside]).max() < 1e-10 * scale
        assert np.allclose(got.probes, alone.probes, rtol=1e-10, atol=1e-13)


def test_a_continued_run_keeps_its_averages(tmp_path) -> None:
    """Six steps, or three then three continued (blocks of three either
    way): the running sums go through ``restart.cgns``, and the means are
    bitwise the same."""
    full = run_unsteady(case_with(tmp_path, steps=6), directory=tmp_path / "full")
    run_unsteady(case_with(tmp_path, steps=3), directory=tmp_path / "half")
    more = run_unsteady(case_with(tmp_path, steps=6), restart=tmp_path / "half", directory=tmp_path / "more")
    inside = np.asarray(full.grid.interior)
    assert float(more.statistics.samples) == float(full.statistics.samples) == 5.0
    for a, b in ((more.mean, full.mean), (more.statistics.m2, full.statistics.m2)):
        assert np.array_equal(np.asarray(a)[:, inside], np.asarray(b)[:, inside])
    # Averaging turned on for the continuation, past its start: a warning, and the samples taken from then.
    with pytest.warns(UserWarning, match="no time averages"):
        late = run_unsteady(case_with(tmp_path, steps=6, average_from=0.0), restart=tmp_path / "half",
                            directory=tmp_path / "late")
    assert float(late.statistics.samples) == 3.0


def test_the_mean_differentiates_in_the_time_step_and_the_incidence(tmp_path) -> None:
    """Forward mode through two physical steps of the 16 x 16 grid, both
    averaged, against central differences; the inner iteration fixed at
    eight (``inner_tol`` out of reach), as in ``test_unsteady``'s derivative
    test, so the differences see the same iteration as the derivative.
    On that test's 16 x 16 Karman-Trefftz O-grid, measured: 6.8e-10 (time
    step, h = 1e-5 dt) and 4.8e-11 (incidence, h = 1e-5 rad), relative to
    the largest derivative. On the generated 16 x 16 O-grid (wall spacing
    1e-3) the time step's gap was 2.4e-7, not investigated."""
    document = json.loads(json.dumps(NUMERICAL))
    document["unsteady"].update({"max_steps": 2, "max_inner_iters": 8, "inner_tol": 30.0, "average_from": 0.0})
    document["implicit"] = {"cfl": 1e4, "cfl_max": 1e8, "krylov_tol": 1e-10}
    case = parse_case(CASE, document, tmp_path)
    grid = atlas_of(make_o_grid(16), 2, False)          # test_unsteady's grid and settings

    def mean(dt, alpha):
        q = freestream_vector(case.flow.mach, alpha, case.flow.gamma, 2, xp=jnp)
        step, state = make_time_stepper(case, grid, freestream=q, time_step=dt)
        for _ in range(2):
            state, _ = step(state)
        return state.statistics.mean

    dt, alpha = 0.2, float(np.deg2rad(2.0))
    value = jax.jit(mean)
    derivative = jax.jit(lambda d, a, td, ta: jax.jvp(mean, (d, a), (td, ta))[1])
    inside = np.asarray(grid.interior)
    for tangent, h, tolerance in (((1.0, 0.0), 1e-5 * dt, 3e-8), ((0.0, 1.0), 1e-5, 1e-9)):
        d_mean = np.asarray(derivative(dt, alpha, *tangent))
        assert np.all(np.isfinite(d_mean))
        plus, minus = (np.asarray(value(dt + s * h * tangent[0], alpha + s * h * tangent[1])) for s in (1.0, -1.0))
        fd = (plus - minus) / (2 * h)
        gap = np.abs(np.where(inside, d_mean - fd, 0.0)).max() / np.abs(np.where(inside, fd, 0.0)).max()
        assert gap < tolerance
