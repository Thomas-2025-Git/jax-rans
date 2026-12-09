"""A time-accurate run end to end, on a grid small enough for the unit suite:
what it returns, what it writes, and what refuses a case of the other kind;
then a batch of operating points against the same runs alone."""

from __future__ import annotations

import json

import numpy as np
import pytest

from jaxrans import CaseError, run, run_unsteady
from jaxrans.case import Point, at_point, parse_case
from jaxrans.cli import main
from jaxrans.io.results import load_result, read_state, read_volume
from jaxrans.numerics.residual import make_residual
from jaxrans.simulation import code_time_step, physical_steps, run_unsteady_batch
from jaxrans.sweep import chains_of, run_sweep

CASE = {"general": {"case_name": "pulse"},
        "domain": {"grid": "o_grid", "airfoil": "naca0012", "cells_airfoil": 32, "cells_normal": 32,
                   "wall_spacing": 1e-3, "reference_length": 2.0},
        "freestream": {"mach": 0.5, "alpha_deg": 2.0}}
NUMERICAL = {"convective_fluxes": {"limiter": "none"},
             "time_integration": {"time_model": "implicit_unsteady", "solver": "implicit"},
             "unsteady": {"time_step": 0.05, "temporal_discretization": "bdf2", "max_steps": 7, "save_interval": 3,
                          "max_inner_iters": 6},
             "convergence": {"block_iters": 3}}


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    case = parse_case(CASE, NUMERICAL, tmp_path_factory.mktemp("case"))
    seen = []
    result = run_unsteady(case, progress=lambda step, time, inner, orders, forces: seen.append((step, time, len(inner))))
    return case, result, seen


def test_the_time_step_is_converted_to_the_solver_unit(result) -> None:
    """Convective units: reference length over the freestream speed, the
    speed being the Mach number in the solver's units."""
    case, run_, _ = result
    assert code_time_step(case) == pytest.approx(0.05 * 2.0 / 0.5)
    assert np.allclose(run_.time, 0.05 * np.arange(1, 8)) and np.allclose(run_.time_code, 0.2 * np.arange(1, 8))


def test_a_run_ends_at_the_first_of_its_two_limits() -> None:
    def steps(**limits):
        document = json.loads(json.dumps(NUMERICAL))
        document["unsteady"].update({"max_steps": None, "save_interval": None, **limits})
        return physical_steps(parse_case(CASE, document))
    assert steps(max_physical_time=1.0) == 20 and steps(max_physical_time=1.01) == 21
    assert steps(max_physical_time=1.0, max_steps=12) == 12 and steps(max_physical_time=0.3, max_steps=12) == 6


def test_a_run_records_every_step(result) -> None:
    _, run_, seen = result
    assert run_.steps == 7 and run_.march.reason == "completed"
    assert seen == [(3, pytest.approx(0.15), 3), (6, pytest.approx(0.30), 3), (7, pytest.approx(0.35), 1)]
    for series in (run_.cl, run_.cd, run_.cm, run_.orders, run_.inner_iters):
        assert series.shape == (7,) and np.all(np.isfinite(series))
    assert np.all((run_.inner_iters >= 1) & (run_.inner_iters <= 6))
    assert run_.cl[-1] == pytest.approx(run_.forces.cl, abs=1e-12)
    assert run_.U.shape == run_.U_previous.shape and not np.array_equal(run_.U, run_.U_previous)


def test_a_run_writes_its_history_and_snapshots(result) -> None:
    case, run_, _ = result
    directory = run_.directory
    assert directory == case.output / "pulse"
    saved = load_result(directory)
    assert list(saved.history) == ["Step", "Time_Code", "Time", "Inner_Iterations", "Orders", "CL", "CD", "CM"]
    assert np.array_equal(saved.history["Step"], np.arange(1, 8))
    assert np.allclose(saved.history["Time"], run_.time) and np.allclose(saved.history["CL"], run_.cl, atol=1e-11)
    # Snapshots at steps 3 and 6 (every save_interval), not at the last, shorter block.
    assert run_.snapshots == (3, 6)
    assert sorted(p.name for p in directory.glob("volume_t*.cgns")) == ["volume_t0000003.cgns", "volume_t0000006.cgns"]
    (zone,) = read_volume(directory / "volume_t0000003.cgns")
    assert {"Density", "VelocityX", "VelocityY", "Pressure", "Mach"} <= set(zone)
    assert saved.summary["time"]["steps"] == 7 and saved.summary["time"]["snapshots"] == [3, 6]
    assert saved.summary["resolved"]["unsteady"]["time_step"] == 0.05
    assert saved.summary["time"]["exit_reason"] == "completed" and len(saved.surface) == 1


def test_the_final_state_can_be_restarted_from(result) -> None:
    """``volume.cgns`` holds the last state to round-off: what ``--restart`` reads."""
    case, run_, _ = result
    state = np.asarray(read_state(run_.directory, run_.grid, case.flow.gamma))
    inside = np.asarray(run_.grid.interior)
    assert np.allclose(np.where(inside, state, 0.0), np.where(inside, np.asarray(run_.U), 0.0), rtol=1e-12, atol=1e-13)


def test_each_kind_of_run_refuses_a_case_of_the_other_kind(result) -> None:
    case, _, _ = result
    with pytest.raises(CaseError, match="time-accurate"):
        run(case)
    with pytest.raises(CaseError, match="time-accurate"):
        run_sweep(case, chains_of([0.0, 1.0], [0.5]))
    with pytest.raises(CaseError, match="is steady"):
        run_unsteady(parse_case(CASE, {}))
    with pytest.raises(CaseError, match="is steady"):
        run_unsteady_batch(parse_case(CASE, {}), [Point(0.0, 0.5)])


def test_the_command_line_marches_a_time_accurate_case(tmp_path, capsys) -> None:
    (tmp_path / "case.json").write_text(json.dumps(CASE))
    (tmp_path / "numerical.json").write_text(json.dumps(NUMERICAL))
    out = tmp_path / "out"
    assert main([str(tmp_path), "--devices", "2"]) == 2 and "one device" in capsys.readouterr().err
    assert main([str(tmp_path), "--out", str(out), "--set", "numerical.unsteady.max_steps=3",
                 "--set", "numerical.unsteady.save_interval=null"]) == 0
    printed = capsys.readouterr().out
    assert "bdf2, time step 0.05" in printed and "completed after 3 steps, t = 0.15" in printed
    assert len(load_result(out).history["Step"]) == 3 and not list(out.glob("volume_t*.cgns"))
    assert "completed after 3 steps" in (out / "log.txt").read_text()
    # Restarted from its own result: the march goes on from step 3 to max_steps, counted from the start.
    again = tmp_path / "again"
    assert main(["run", str(tmp_path), "--out", str(again), "--restart", str(out),
                 "--set", "numerical.unsteady.max_steps=3", "--set", "numerical.unsteady.save_interval=null"]) == 2
    assert "raise them" in capsys.readouterr().err
    assert main(["run", str(tmp_path), "--out", str(again), "--restart", str(out),
                 "--set", "numerical.unsteady.max_steps=5", "--set", "numerical.unsteady.save_interval=null"]) == 0
    printed = capsys.readouterr().out
    assert f"restart  from {out}: step 3, t = 0.15, continued exactly" in printed
    assert "completed after 2 steps, t = 0.25" in printed
    first, second = load_result(out).history, load_result(again).history
    assert np.array_equal(second["Step"], np.arange(1, 6)) and np.array_equal(second["CL"][:3], first["CL"])
    # A result that holds no previous state: its last state, from step 0, with a warning.
    (out / "restart.cgns").unlink()
    assert main(["run", str(tmp_path), "--out", str(tmp_path / "cold"), "--restart", str(out),
                 "--set", "numerical.unsteady.max_steps=2", "--set", "numerical.unsteady.save_interval=null"]) == 0
    printed = capsys.readouterr().out
    assert "warning  " in printed and "holds no previous state" in printed and "its last state, at step 0" in printed
    assert np.array_equal(load_result(tmp_path / "cold").history["Step"], [1, 2])


def test_ctrl_c_ends_the_march_and_the_result_is_still_written(tmp_path) -> None:
    case = parse_case(CASE, NUMERICAL, tmp_path)

    def progress(step, *_):
        if step == 6:
            raise KeyboardInterrupt

    run_ = run_unsteady(case, progress=progress)
    assert run_.march.reason == "interrupted" and run_.steps == 6
    saved = load_result(run_.directory)
    assert saved.summary["time"]["exit_reason"] == "interrupted" and len(saved.history["Step"]) == 6


# --- Continuing a run exactly -----------------------------------------------------------------

def limited(steps: int, **unsteady) -> dict:
    document = json.loads(json.dumps(NUMERICAL))
    document["unsteady"].update({"max_steps": steps, **unsteady})
    return document


@pytest.fixture(scope="module")
def continued(tmp_path_factory):
    """Six steps in one run; three, then three more continued from the
    written directory, once into another directory and once in place."""
    root = tmp_path_factory.mktemp("continued")
    grid = parse_case(CASE, NUMERICAL, root).grid()
    full = run_unsteady(parse_case(CASE, limited(6), root), grid, directory=root / "full")
    half = run_unsteady(parse_case(CASE, limited(3), root), grid, directory=root / "half")
    half_history = (root / "half" / "history.csv").read_text()
    elsewhere = run_unsteady(parse_case(CASE, limited(6), root), grid, restart=root / "half",
                             directory=root / "elsewhere")
    in_place = run_unsteady(parse_case(CASE, limited(6), root), grid, restart=load_result(root / "half"),
                            directory=root / "half")
    return full, half, half_history, elsewhere, in_place


def test_a_continued_run_is_bitwise_the_run_never_interrupted(continued) -> None:
    """The first continued step takes the BDF2 coefficients, from the two
    states, the step count and the CFL the written directory holds:
    states, forces and the history file are bitwise those of six steps in
    one run (CGNS stores float64, the CFL is a JSON float, both exact)."""
    full, half, _, elsewhere, in_place = continued
    assert half.steps == 3 and elsewhere.steps == 3 and in_place.steps == 3
    for run_ in (elsewhere, in_place):
        assert run_.start_step == 3 and run_.march.reason == "completed"
        assert np.array_equal(np.asarray(run_.U), np.asarray(full.U))
        assert np.array_equal(np.asarray(run_.U_previous), np.asarray(full.U_previous))
        for name in ("cl", "cd", "cm", "inner_iters", "orders"):
            assert np.array_equal(getattr(run_, name), getattr(full, name)[3:]), name
        assert np.array_equal(run_.time, full.time[3:]) and np.array_equal(run_.time_code, full.time_code[3:])
        assert run_.cfl == full.cfl
        assert (run_.directory / "history.csv").read_text() == (full.directory / "history.csv").read_text()
        summary = load_result(run_.directory).summary["time"]
        assert summary["steps"] == 3 and summary["start_step"] == 3 and summary["restart"]["step"] == 6
        assert summary["time"] == load_result(full.directory).summary["time"]["time"]
    # Snapshots are numbered from the original start: step 6 (save_interval 3), as the full run's.
    assert elsewhere.snapshots == (6,) and full.snapshots == (3, 6)
    assert (elsewhere.directory / "volume_t0000006.cgns").exists()
    assert not (elsewhere.directory / "volume_t0000003.cgns").exists()


def test_the_history_file_continues(continued) -> None:
    full, half, half_history, elsewhere, in_place = continued
    assert half_history.count("\n") == 4                       # the header and three steps
    for run_ in (elsewhere, in_place):
        history = load_result(run_.directory).history
        assert np.array_equal(history["Step"], np.arange(1, 7))
        assert np.array_equal(history["CL"], load_result(full.directory).history["CL"])


def test_the_restart_file_holds_the_last_two_states(continued) -> None:
    """``restart.cgns``: the conservative rows of ``U^n`` and ``U^n-1`` by
    their CGNS names, exactly; the scalars in ``summary.json``."""
    from jaxrans.io.results import read_restart

    full = continued[0]
    (zone,) = read_volume(full.directory / "restart.cgns")
    assert {"Density", "MomentumX", "MomentumY", "EnergyStagnationDensity", "DensityPrevious",
            "EnergyStagnationDensityPrevious"} <= set(zone)
    restart = read_restart(full.directory, full.grid)
    inside = np.asarray(full.grid.interior)
    for got, expected in ((restart.U, full.U), (restart.U_previous, full.U_previous)):
        assert np.array_equal(np.asarray(got)[:, inside], np.asarray(expected)[:, inside])
    assert (restart.step, restart.cfl) == (6, full.cfl)
    assert restart.time == pytest.approx(0.3) and restart.time_step == 0.05
    assert load_result(full.directory).restart == full.directory / "restart.cgns"


def test_a_run_that_cannot_be_continued_exactly_starts_at_first_order(continued, tmp_path) -> None:
    """Another time step, or no previous state: the last state at step 0,
    with a warning; a run already at its end is refused."""
    full, half = continued[:2]
    with pytest.warns(RuntimeWarning, match="time step of 0.05"):
        other = run_unsteady(parse_case(CASE, limited(2, time_step=0.04), tmp_path), full.grid,
                             restart=half.directory, directory=tmp_path / "other")
    assert other.start_step == 0 and other.steps == 2 and np.allclose(other.time, [0.04, 0.08])
    steady = tmp_path / "steady"
    steady.mkdir()
    for name in ("volume.cgns", "summary.json"):
        (steady / name).write_bytes((full.directory / name).read_bytes())
    with pytest.warns(RuntimeWarning, match="holds no previous state"):
        cold = run_unsteady(parse_case(CASE, limited(1), tmp_path), full.grid, restart=steady,
                            directory=tmp_path / "cold")
    assert cold.start_step == 0 and cold.steps == 1
    with pytest.raises(ValueError, match="raise them"):
        run_unsteady(parse_case(CASE, limited(6), tmp_path), full.grid, restart=full.directory)
    with pytest.raises(ValueError, match="not both"):
        run_unsteady(parse_case(CASE, limited(6), tmp_path), full.grid, restart=half.directory, initial=full.U)


# --- A batch of operating points --------------------------------------------------------------

POINTS = (Point(2.0, 0.5), Point(-1.0, 0.45), Point(3.0, 0.55))
"""The case's own point, another, and one started from a field with a NaN in it."""


@pytest.fixture(scope="module")
def batch(tmp_path_factory, result):
    case = parse_case(CASE, NUMERICAL, tmp_path_factory.mktemp("batch"))
    grid = case.grid()
    fields = [make_residual(grid, at_point(case, p).flow, case.numerics).initial_state() for p in POINTS]
    inside = np.argwhere(np.asarray(grid.interior))[0]
    fields[2] = fields[2].at[(0, *inside)].set(np.nan)
    seen = []
    results = run_unsteady_batch(case, POINTS, grid, initial=np.stack(fields),
                                 progress=lambda point, step, *_: seen.append((point.name, step)))
    alone = run_unsteady(at_point(case, POINTS[1]), grid, directory=case.output / "alone")
    return case, results, (result[1], alone), seen


def test_every_point_of_a_batch_marches_as_it_would_alone(batch) -> None:
    _, results, alone, _ = batch
    for got, expected in zip(results, alone):
        assert got.march.reason == "completed" and got.steps == 7
        assert np.array_equal(got.inner_iters, expected.inner_iters)
        for name in ("cl", "cd", "cm"):
            assert np.allclose(getattr(got, name), getattr(expected, name), rtol=1e-10, atol=1e-13), name
        assert np.allclose(got.time_code, expected.time_code, rtol=1e-15)
    # The Mach number sets the step in the solver's unit: 0.05 * 2 / M.
    assert results[1].time_code[0] == pytest.approx(0.1 / 0.45)


def test_a_non_finite_point_stops_alone(batch) -> None:
    case, results, _, seen = batch
    bad = results[2]
    assert bad.march.reason == "non_finite" and bad.steps == 3
    assert bad.cl.shape == (3,) and not np.all(np.isfinite(bad.orders))
    # It wrote its first block and nothing after; the others every block.
    assert [step for name, step in seen if name == POINTS[2].name] == [3]
    assert [step for name, step in seen if name == POINTS[0].name] == [3, 6, 7]
    assert len(load_result(bad.directory).history["Step"]) == 3


def test_a_batch_writes_a_result_directory_per_point(batch) -> None:
    case, results, _, _ = batch
    for point, run_ in zip(POINTS[:2], results):
        assert run_.directory == case.output / "pulse_sweep" / point.name
        saved = load_result(run_.directory)
        assert np.allclose(saved.history["CL"], run_.cl, atol=1e-11)
        assert run_.snapshots == (3, 6)
        assert sorted(p.name for p in run_.directory.glob("volume_t*.cgns")) == [
            "volume_t0000003.cgns", "volume_t0000006.cgns"]
        assert saved.summary["batch"]["point"] == point.name and saved.summary["time"]["steps"] == 7
        assert saved.summary["flow"]["mach"] == point.mach and len(saved.surface) == 1


def test_a_batch_continues_every_point_exactly(batch, tmp_path) -> None:
    """Two points continued from their step 7 to step 9 side by side, as
    each continued alone (to the batch's round-off, as from the start);
    results at different steps are refused."""
    case, results, _, _ = batch
    more = parse_case(CASE, limited(9), tmp_path)
    with pytest.raises(ValueError, match="different steps"):
        run_unsteady_batch(more, POINTS, results[0].grid, restart=[r.directory for r in results])
    together = run_unsteady_batch(more, POINTS[:2], results[0].grid, restart=[r.directory for r in results[:2]],
                                  directory=tmp_path / "batch")
    for k, (point, got) in enumerate(zip(POINTS[:2], together)):
        alone = run_unsteady(at_point(more, point), results[0].grid, restart=results[k].directory,
                             directory=tmp_path / f"alone{k}")
        assert got.start_step == 7 and got.steps == 2 and np.allclose(got.time, [0.4, 0.45])
        assert np.array_equal(got.inner_iters, alone.inner_iters)
        assert np.allclose(got.cl, alone.cl, rtol=1e-10, atol=1e-13)
        assert np.array_equal(load_result(got.directory).history["Step"], np.arange(1, 10))


def test_the_command_line_sweeps_a_time_accurate_case_side_by_side(tmp_path, capsys) -> None:
    (tmp_path / "case.json").write_text(json.dumps(CASE))
    (tmp_path / "numerical.json").write_text(json.dumps(NUMERICAL))
    out = tmp_path / "out"
    assert main(["sweep", str(tmp_path), "--alpha", "0", "2", "2", "--split", "2"]) == 2
    assert "--split" in capsys.readouterr().err
    assert main(["sweep", str(tmp_path), "--devices", "2"]) == 2 and "one device" in capsys.readouterr().err
    assert main(["sweep", str(tmp_path), "--alpha", "0", "2", "2", "--mach", "0.5", "--out", str(out), "--quiet",
                 "--set", "numerical.unsteady.max_steps=3", "--set", "numerical.unsteady.save_interval=null"]) == 0
    printed = capsys.readouterr().out
    assert "2 time-accurate points side by side" in printed
    for name in ("M0.5000_a+0.00", "M0.5000_a+2.00"):
        assert name in printed and len(load_result(out / name).history["Step"]) == 3
