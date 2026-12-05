"""A batched sweep is, point for point, the sequential runs it stands for:
a cold point is ``run``, a continued point ``run(initial=previous)``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jaxrans import load_case, run
from jaxrans.sweep import Point, at_point, chains_of, run_sweep

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ("case.domain.cells_airfoil=32", "case.domain.cells_normal=16",
            "numerical.time_integration.solver=implicit", "numerical.convergence.max_iters=200",
            "numerical.convergence.block_iters=10", "numerical.convergence.tol=1e-3",
            "numerical.convergence.forces_tol=null")


@pytest.fixture(scope="module")
def case():
    return load_case(ROOT / "examples/naca0012_euler", SETTINGS)


def sequential(case, grid, chain, continuation=True):
    out, previous = [], None
    for point in chain:
        r = run(at_point(case, point), grid, initial=previous if continuation else None)
        out.append(r)
        previous = r.U if r.history.reason in ("converged", "settled") else None
    return out


@pytest.mark.parametrize("continuation", [True, False])
def test_sweep_matches_sequential_runs(case, continuation) -> None:
    """Two chains of unequal length (alpha at M 0.5, Mach at alpha 1) in one
    batch: each point equals its own sequential run, iterations included."""
    grid = case.grid()
    chains = [[Point(0.0, 0.5), Point(1.0, 0.5), Point(2.0, 0.5)], [Point(1.0, 0.45), Point(1.0, 0.55)]]
    sweep = run_sweep(case, chains, grid, continuation=continuation)
    assert sweep.points == tuple(p for chain in chains for p in chain)
    k = 0
    for chain in chains:
        for point, single in zip(chain, sequential(case, grid, chain, continuation)):
            batched = sweep.results[k]
            assert batched.history.reason == single.history.reason
            assert batched.history.n_iters == single.history.n_iters
            np.testing.assert_allclose(batched.U, single.U, rtol=1e-9, atol=1e-12)
            assert batched.forces.cl == pytest.approx(single.forces.cl, rel=1e-9, abs=1e-12)
            assert sweep.continued[k] == (continuation and point is not chain[0])
            k += 1


def test_fewer_slots_than_chains_queue_the_rest(case) -> None:
    chains = [[Point(a, 0.5)] for a in (0.0, 1.0, 2.0)]
    one = run_sweep(case, chains, slots=1)
    three = run_sweep(case, chains)
    assert one.timing.slots == 1 and three.timing.slots == 3
    for a, b in zip(one.results, three.results):
        np.testing.assert_allclose(a.U, b.U, rtol=1e-9, atol=1e-12)


def test_cli_arrangement() -> None:
    assert chains_of([0, 1, 2, 3], [0.5]) == [[Point(a, 0.5) for a in (0, 1, 2, 3)]]
    assert chains_of([1], [0.5, 0.6]) == [[Point(1, 0.5), Point(1, 0.6)]]
    assert chains_of([0, 1], [0.5, 0.6]) == [[Point(0, 0.5), Point(1, 0.5)], [Point(0, 0.6), Point(1, 0.6)]]
    assert chains_of([0, 1, 2, 3], [0.5], split=2) == [[Point(0, 0.5), Point(1, 0.5)], [Point(2, 0.5), Point(3, 0.5)]]


def test_the_history_of_a_point_is_its_own_runs(case) -> None:
    """Each point carries the per-iteration monitors of a single run: same rows."""
    grid = case.grid()
    point = Point(1.0, 0.5)
    sweep = run_sweep(case, [[point]], grid)
    single = run(at_point(case, point), grid)
    (columns, rows), (single_columns, single_rows) = sweep.results[0].table, single.table
    assert columns == single_columns and rows.shape == single_rows.shape
    keep = [k for k, c in enumerate(columns) if c != "Time_s"]
    np.testing.assert_allclose(rows[:, keep], single_rows[:, keep], rtol=1e-8, atol=1e-13)


def test_the_command_line_writes_a_table_and_a_directory_per_point(tmp_path) -> None:
    """``--alpha START STOP STEP``: a negative START is a number, not an option."""
    from jaxrans.cli import main
    from jaxrans.io.results import load_result

    out = tmp_path / "cli"
    assert main(["sweep", str(ROOT / "examples" / "naca0012_euler"), "--alpha", "-1", "1", "1", "--cold",
                 *(f"--set={s}" for s in SETTINGS), "--out", str(out)]) == 0
    rows = (out / "sweep.csv").read_text().splitlines()
    assert rows[0].startswith("Point,Alpha,Mach,CL") and len(rows) == 4
    assert [float(r.split(",")[1]) for r in rows[1:]] == [-1.0, 0.0, 1.0]
    for point in ("M0.8000_a-1.00", "M0.8000_a+0.00", "M0.8000_a+1.00"):
        saved = load_result(out / point)
        assert saved.summary["sweep"]["point"] == point and saved.history["Iteration"][-1] > 0
    assert (out / "log.txt").read_text().count("M0.8000_a+1.00") > 1


def test_two_devices_give_the_one_device_answer(case) -> None:
    """Slots split over two (CPU) devices; three points, so one slot is padding."""
    import os
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(f"""
        import jax, numpy as np
        from jaxrans import load_case
        from jaxrans.sweep import Point, run_sweep
        assert len(jax.devices()) == 2, jax.devices()
        case = load_case({str(ROOT / "examples" / "naca0012_euler")!r}, {SETTINGS!r})
        sweep = run_sweep(case, [[Point(a, 0.5)] for a in (0.0, 1.0, 2.0)])
        assert sweep.timing.devices == 2
        np.save("U.npy", np.stack([np.asarray(r.U) for r in sweep.results]))
    """)
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
           "PYTHONPATH": str(ROOT / "src")}
    workdir = Path(__file__).parent / "_two_devices"
    workdir.mkdir(exist_ok=True)
    try:
        done = subprocess.run([sys.executable, "-c", script], cwd=workdir, env=env,
                              capture_output=True, text=True, timeout=900)
        assert done.returncode == 0, done.stderr[-2000:]
        U = np.load(workdir / "U.npy")
    finally:
        for f in workdir.glob("*"):
            f.unlink()
        workdir.rmdir()
    one = run_sweep(case, [[Point(a, 0.5)] for a in (0.0, 1.0, 2.0)], devices=1)
    for k, result in enumerate(one.results):
        np.testing.assert_allclose(U[k], np.asarray(result.U), rtol=1e-10, atol=1e-11)
