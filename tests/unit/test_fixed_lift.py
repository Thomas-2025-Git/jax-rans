"""Fixed lift: the incidence corrected in the compiled step until CL meets a
target (solvers/fixed_lift.py, simulation.make_fixed_lift_stepper)."""

from __future__ import annotations

import dataclasses
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrans import CaseError, run
from jaxrans.case import parse_case
from jaxrans.core.config import FixedLiftConfig
from jaxrans.solvers.driver import make_block
from jaxrans.solvers.fixed_lift import FixedLiftState, correct_incidence

CONFIG = FixedLiftConfig(target_cl=0.3, lift_slope=0.1, update_interval=25, max_step_deg=0.5)
TARGET = 0.3


def documents(freestream: dict | None = None, numerical: dict | None = None) -> tuple[dict, dict]:
    """Inviscid NACA 0012 at Mach 0.5 on the generated 32 x 32 O-grid, implicit,
    run to the residual tolerance (no force-settling stop)."""
    numerical = {"time_integration": {"solver": "implicit"},
                 "convergence": {"forces_tol": None, "max_iters": 800}, **(numerical or {})}
    return ({"general": {"case_name": "fixed_lift"},
             "domain": {"grid": "o_grid", "airfoil": "naca0012", "cells_airfoil": 32, "cells_normal": 32,
                        "wall_spacing": 1e-3},
             "freestream": {"mach": 0.5, "alpha_deg": 0.0, "target_cl": TARGET, **(freestream or {})}},
            numerical)


# --- The update law ------------------------------------------------------------------


def test_the_incidence_is_unchanged_between_updates() -> None:
    for count in (0, 1, 7, 24, 26, 49):            # 0: no iteration taken, no CL yet
        assert correct_incidence(jnp.asarray(1.5), jnp.asarray(0.1), TARGET, count, CONFIG) == 1.5


@pytest.mark.parametrize("cl", [0.1, 0.29, 0.5, -3.0])
def test_an_update_moves_the_incidence_by_the_bounded_secant_step(cl) -> None:
    for count in (25, 50, 2500):
        alpha = correct_incidence(jnp.asarray(1.5), jnp.asarray(cl), TARGET, count, CONFIG)
        want = 1.5 + 0.5 * np.tanh((TARGET - cl) / 0.1 / 0.5)
        np.testing.assert_allclose(float(alpha), want, rtol=1e-15)
        assert abs(float(alpha) - 1.5) <= 0.5                  # tanh rounds to 1 far out


def test_the_target_lift_leaves_the_incidence_exactly() -> None:
    alpha = correct_incidence(jnp.asarray(2.2014886), jnp.asarray(TARGET), jnp.asarray(TARGET), 25, CONFIG)
    assert float(alpha) == 2.2014886


@pytest.mark.parametrize("error", [0.0, 0.03, -0.2, 1e6])
@pytest.mark.parametrize("count", [25, 26])
def test_the_corrected_incidence_has_the_derivatives_of_central_differences(error, count) -> None:
    """d alpha_new / d(cl, target, alpha) by ``jax.jvp`` and ``jax.grad``
    against central differences: finite everywhere, at the target and with
    a lift error far past the bound included."""
    point = jnp.asarray([TARGET - error, TARGET, 1.5])               # cl, target, alpha

    def corrected(p):
        return correct_incidence(p[2], p[0], p[1], count, CONFIG)

    gradient = jax.grad(corrected)(point)
    assert np.all(np.isfinite(np.asarray(gradient)))
    h = 1e-6
    for k in range(3):
        direction = jnp.zeros(3).at[k].set(1.0)
        _, tangent = jax.jvp(corrected, (point,), (direction,))
        central = (corrected(point + h * direction) - corrected(point - h * direction)) / (2 * h)
        assert np.isfinite(float(tangent))
        np.testing.assert_allclose(float(tangent), float(central), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(float(gradient[k]), float(tangent), rtol=1e-14, atol=1e-15)
    if count % CONFIG.update_interval == 0:
        with np.errstate(over="ignore"):                       # cosh(2e7): the slope is 0
            slope = 1.0 / CONFIG.lift_slope / np.cosh(error / CONFIG.lift_slope / CONFIG.max_step_deg) ** 2
        np.testing.assert_allclose(float(gradient[1]), slope, rtol=1e-12)
        np.testing.assert_allclose(float(gradient[0]), -slope, rtol=1e-12)
    else:
        np.testing.assert_array_equal(np.asarray(gradient), [0.0, 0.0, 1.0])


def test_the_update_law_maps_over_a_batch_of_targets() -> None:
    targets = jnp.asarray([-0.2, 0.0, 0.3, 0.5, 4.0])
    alphas, cls = jnp.asarray([0.0, 1.0, 2.0, 3.0, 4.0]), jnp.asarray([0.1, 0.0, 0.25, 0.6, 0.4])
    counts = jnp.asarray([25, 25, 25, 26, 50], dtype=jnp.int32)
    batched = jax.jit(jax.vmap(lambda a, c, t, n: correct_incidence(a, c, t, n, CONFIG)))(
        alphas, cls, targets, counts)
    one_by_one = [float(correct_incidence(a, c, t, n, CONFIG)) for a, c, t, n in zip(alphas, cls, targets, counts)]
    np.testing.assert_allclose(np.asarray(batched), one_by_one, rtol=1e-15, atol=0.0)


# --- A run at a target lift ------------------------------------------------------------


@pytest.fixture(scope="module")
def runs():
    """The fixed-lift run from 0 deg, and a plain run at the incidence it found."""
    lifted = run(parse_case(*documents()))
    plain = run(parse_case(*documents({"alpha_deg": lifted.case.flow.alpha_deg, "target_cl": None})))
    return lifted, plain


def test_a_run_finds_the_incidence_of_the_target_lift(runs) -> None:
    lifted, plain = runs
    assert lifted.history.reason == "converged"
    assert abs(lifted.forces.cl - TARGET) < 1e-6
    assert lifted.start_alpha_deg == 0.0 and 2.0 < lifted.case.flow.alpha_deg < 2.4
    # A plain run at that incidence is the same solution.
    assert plain.case.fixed_lift is None and plain.history.orders_dropped > 9
    assert abs(plain.forces.cl - lifted.forces.cl) < 1e-7 and abs(plain.forces.cd - lifted.forces.cd) < 1e-7


def test_the_summary_records_the_target_and_the_incidence(runs, tmp_path) -> None:
    lifted, _ = runs
    summary = json.loads((lifted.write(tmp_path) / "summary.json").read_text())
    record = summary["fixed_lift"]
    assert set(record) == {"target_cl", "alpha_deg", "start_alpha_deg", "cl_error", "lift_slope",
                           "update_interval", "max_step_deg"}
    assert record["target_cl"] == TARGET and record["start_alpha_deg"] == 0.0
    assert record["alpha_deg"] == lifted.case.flow.alpha_deg == summary["flow"]["alpha_deg"]
    assert record["cl_error"] == summary["forces"]["cl"] - TARGET and abs(record["cl_error"]) < 1e-6
    assert (record["lift_slope"], record["update_interval"], record["max_step_deg"]) == (0.1, 25, 0.5)


def test_a_plain_run_writes_no_fixed_lift_record(runs, tmp_path) -> None:
    _, plain = runs
    assert "fixed_lift" not in json.loads((plain.write(tmp_path) / "summary.json").read_text())


@pytest.mark.parametrize("solver", ["explicit", "implicit"])
def test_the_step_maps_over_a_batch_of_targets(solver) -> None:
    """The fixed-lift step under ``jax.jit(jax.vmap(...))`` over two targets,
    thirty steps (two corrections) long, gives each target's own run: the state to 1e-12
    relative. Implicit, the batched and the single executables differ in
    the last bits inside GMRES: the field still agrees to 1e-12, the CFL (a
    product of residual ratios) to 3e-11 and the incidence to 5e-12 (CL
    near zero, its round-off over the slope) and so the CL; those to 1e-10."""
    from jaxrans.simulation import make_fixed_lift_stepper

    case = parse_case(*documents(numerical={"time_integration": {"solver": solver},
                                            "fixed_lift": {"update_interval": 10}}))
    grid = case.grid()
    step, state = make_fixed_lift_stepper(case, grid)
    targets = (0.3, -0.1)
    states = [state._replace(target_cl=jnp.asarray(t)) for t in targets]
    block = make_block(step, 30)
    singles = [block(s)[0] for s in states]
    stacked = jax.tree_util.tree_map(lambda *leaves: jnp.stack(leaves), *states)
    batched, _ = jax.jit(jax.vmap(lambda s: jax.lax.scan(lambda c, _: step(c), s, length=30)))(stacked)
    assert np.asarray(batched.count).tolist() == [30, 30]
    for k, single in enumerate(singles):
        assert float(single.alpha_deg) != 0.0
        control = set(single.inner._fields) - {"U"}
        for name in single._fields:
            got, want = getattr(batched, name), getattr(single, name)
            pairs = (zip(got._fields, got, want) if name == "inner" else [(name, got, want)])
            for field, a, b in pairs:
                tol = 1e-10 if field in control or (solver == "implicit" and field in ("alpha_deg", "cl")) \
                    else 1e-12
                np.testing.assert_allclose(np.asarray(a)[k], np.asarray(b), rtol=tol,
                                           atol=tol * float(np.max(np.abs(np.asarray(b)))), err_msg=field)
    assert abs(float(singles[0].alpha_deg) - float(singles[1].alpha_deg)) > 0.1


@pytest.mark.xfail(strict=False, reason=(
    "compiled, the tangent of the incidence after 30 implicit steps is NaN; under JAX_DEBUG_NANS it is "
    "finite and the CL tangent is 8e-4 from central differences (h 1e-5): the implicit path is not yet "
    "differentiable end to end (docs/dev/notes.md)"))
def test_a_block_of_steps_has_the_derivative_in_the_target_of_central_differences() -> None:
    """Thirty implicit steps, a correction every 10, from 2 deg toward CL
    0.3 (unsaturated corrections): ``jax.jvp`` of the incidence, the CL and
    the field with respect to the target against central differences.
    Only the floating leaves of the state carry derivatives; the target
    enters through a closure over the rest of the state."""
    from jaxrans.simulation import make_fixed_lift_stepper

    case = parse_case(*documents({"alpha_deg": 2.0}, {"fixed_lift": {"update_interval": 10}}))
    step, state = make_fixed_lift_stepper(case, case.grid())

    @jax.jit
    def outputs(target):
        final, _ = jax.lax.scan(lambda c, _: step(c), state._replace(target_cl=target), length=30)
        return final.alpha_deg, final.cl, final.inner.U

    target, h = jnp.asarray(TARGET), 1e-5
    values, tangents = jax.jvp(outputs, (target,), (jnp.ones_like(target),))
    plus, minus = outputs(target + h), outputs(target - h)
    assert float(values[0]) != 2.0 and float(tangents[0]) != 0.0        # two corrections taken
    for name, tangent, up, down in zip(("alpha_deg", "cl", "U"), tangents, plus, minus):
        tangent, central = np.asarray(tangent), (np.asarray(up) - np.asarray(down)) / (2 * h)
        assert np.all(np.isfinite(tangent)), name
        np.testing.assert_allclose(tangent, central, rtol=1e-4, atol=1e-6 * float(np.max(np.abs(central))),
                                   err_msg=name)


def test_the_ghosts_follow_the_incidence() -> None:
    """After a correction, the cells outside the blocks hold the new
    freestream, as a fresh start at that incidence does."""
    from jaxrans.simulation import make_fixed_lift_stepper, make_stepper

    case = parse_case(*documents(numerical={"time_integration": {"solver": "explicit"},
                                            "fixed_lift": {"update_interval": 2}}))
    grid = case.grid()
    step, state = make_fixed_lift_stepper(case, grid)
    state, _ = make_block(step, 4)(state)
    assert float(state.alpha_deg) > 0.0
    at = dataclasses.replace(case, flow=dataclasses.replace(case.flow, alpha_deg=float(state.alpha_deg)),
                             fixed_lift=None)
    fresh = make_stepper(at, grid)[1].U
    outside = ~np.asarray(grid.interior)
    assert outside.any()
    np.testing.assert_allclose(np.asarray(state.inner.U)[:, outside], np.asarray(fresh)[:, outside],
                               rtol=1e-14, atol=1e-15)


def test_a_block_ending_on_a_correction_gives_the_incidence_of_its_field() -> None:
    """Blocks of 20, a correction due every 10: the run stops at 40, where
    a correction is due. The result's incidence is the one its field was
    advanced at: its forces are those the last step reported (taken with
    that step's own freestream), and the residual at that incidence follows
    the run's last ones instead of jumping at the far field."""
    from jaxrans.numerics.residual import make_residual

    case = parse_case(*documents(numerical={
        "time_integration": {"solver": "explicit"},
        "convergence": {"forces_tol": None, "max_iters": 40, "block_iters": 20},
        "fixed_lift": {"update_interval": 10}}))
    result = run(case)
    assert result.history.n_iters == 40 and result.history.n_iters % case.fixed_lift.update_interval == 0
    assert result.case.flow.alpha_deg != 0.0
    last = result.history.monitors
    for name in ("cl", "cd", "cm"):
        np.testing.assert_allclose(getattr(result.forces, name), float(getattr(last, name)[-1]),
                                   rtol=1e-12, atol=1e-13, err_msg=name)
    operator = make_residual(result.grid, result.case.flow, case.numerics)
    norm = float(operator.norm(operator.residual(result.U)))
    reported = result.history.residual[-5:]
    assert reported.min() / 2 < norm < 2 * reported.max(), (norm, reported)


def test_grid_sequencing_passes_the_incidence_on() -> None:
    """Each level starts from the incidence the coarser one found: the
    sequenced run is the fine level marched from the coarse result at it."""
    from jaxrans.io.monitor import RunLog
    from jaxrans.simulation import _march

    numerical = {"time_integration": {"solver": "explicit"},
                 "convergence": {"forces_tol": None, "max_iters": 40, "block_iters": 20, "grid_sequencing": 1},
                 "fixed_lift": {"update_interval": 10}}
    case = parse_case(*documents(numerical=numerical))
    result = run(case)
    (level,) = result.levels
    found = level["alpha_deg"]
    assert found != 0.0 and result.start_alpha_deg == 0.0
    coarse = case.grid(coarsen=1)
    first = _march(case, coarse, RunLog(console=None), None)
    assert first.case.flow.alpha_deg == found
    at = dataclasses.replace(case, flow=dataclasses.replace(case.flow, alpha_deg=found))
    second = _march(at, case.grid(), RunLog(console=None), (first.U, coarse))
    assert second.case.flow.alpha_deg == result.case.flow.alpha_deg != found
    np.testing.assert_array_equal(np.asarray(second.U), np.asarray(result.U))


def test_a_converged_residual_does_not_stop_a_run_off_its_target() -> None:
    """``tol`` 0.1: the residual test alone would stop the run after its
    first block, the incidence barely moved. It stops only once CL is
    within ``CL_TOL`` of the target (no ``forces_tol``), as converged."""
    from jaxrans.solvers.fixed_lift import CL_TOL, lift_tolerance

    assert lift_tolerance(None) == CL_TOL == 1e-6 and lift_tolerance(1e-4) == 1e-4
    case = parse_case(*documents(numerical={"convergence": {"forces_tol": None, "max_iters": 800, "tol": 0.1}}))
    result = run(case)
    assert result.history.reason == "converged"
    assert result.history.n_iters > 5 * case.block_iters
    assert abs(result.forces.cl - TARGET) <= CL_TOL and 2.0 < result.case.flow.alpha_deg < 2.4


@pytest.mark.slow
def test_an_explicit_run_reaches_the_target_with_its_default_interval() -> None:
    """The explicit path's default interval (500): CL within 1e-6 of the
    target from about iteration 12300 (docs/dev/notes.md)."""
    case = parse_case(*documents(numerical={"time_integration": {"solver": "explicit"},
                                            "convergence": {"forces_tol": None, "max_iters": 16000}}))
    assert case.fixed_lift.update_interval == 500
    result = run(case)
    assert abs(result.forces.cl - TARGET) < 1e-6 and 2.0 < result.case.flow.alpha_deg < 2.4


# --- What is refused, and the command line -------------------------------------------


def test_a_target_out_of_reach_stops_the_run_and_still_writes_it(tmp_path, capsys) -> None:
    """CL 5 is out of reach of an airfoil: the incidence passes
    ``MAX_ALPHA_DEG``, the run stops between blocks as
    ``target_not_reached`` with its result at the last incidence, and the
    command line says so and exits 1."""
    from jaxrans.cli import main
    from jaxrans.solvers.fixed_lift import MAX_ALPHA_DEG

    case_doc, numerical = documents({"target_cl": 5.0}, {
        "time_integration": {"solver": "explicit"},
        "convergence": {"forces_tol": None, "max_iters": 400, "block_iters": 20},
        "fixed_lift": {"update_interval": 5, "max_step_deg": 5.0}})
    (tmp_path / "case.json").write_text(json.dumps(case_doc))
    (tmp_path / "numerical.json").write_text(json.dumps(numerical))
    assert main(["run", str(tmp_path), "--out", str(tmp_path / "out"), "--quiet"]) == 1
    out = capsys.readouterr().out
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["convergence"]["exit_reason"] == "target_not_reached"
    assert summary["convergence"]["iterations"] < 400
    alpha = summary["fixed_lift"]["alpha_deg"]
    assert MAX_ALPHA_DEG < alpha <= MAX_ALPHA_DEG + 20 * 5.0 / 5 and summary["flow"]["alpha_deg"] == alpha
    assert "target_not_reached after" in out and f"passed {MAX_ALPHA_DEG:g} deg: no incidence gives CL 5" in out




def test_a_sweep_refuses_a_target_lift() -> None:
    from jaxrans.sweep import Point, run_sweep

    case = parse_case(*documents())
    with pytest.raises(CaseError, match="target_cl"):
        run_sweep(case, [[Point(0.0, 0.5)]])


def test_slabs_over_devices_refuse_a_target_lift() -> None:
    case = parse_case(*documents())
    device = jax.devices()[0]
    with pytest.raises(CaseError, match="one device"):
        run(case, devices=[device, device])


def test_the_command_line_prints_the_incidence_found(tmp_path, capsys) -> None:
    from jaxrans.cli import main

    case_doc, numerical = documents(numerical={"convergence": {"max_iters": 40},
                                               "fixed_lift": {"update_interval": 10}})
    (tmp_path / "case.json").write_text(json.dumps(case_doc))
    (tmp_path / "numerical.json").write_text(json.dumps(numerical))
    main(["run", str(tmp_path), "--out", str(tmp_path / "out"), "--quiet"])
    out = capsys.readouterr().out
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())["fixed_lift"]
    assert "target CL 0.3 from alpha 0 deg" in out
    assert f"alpha = {summary['alpha_deg']:+.6f} deg for CL 0.3 (from 0 deg)" in out
    assert main(["sweep", str(tmp_path), "--out", str(tmp_path / "sweep")]) == 2
    assert "target_cl" in capsys.readouterr().err


def test_a_state_holds_traced_values_only() -> None:
    """Nothing of the incidence, target or counter is a Python constant."""
    from jaxrans.simulation import make_fixed_lift_stepper

    case = parse_case(*documents())
    _, state = make_fixed_lift_stepper(case, case.grid())
    assert isinstance(state, FixedLiftState)
    assert all(isinstance(leaf, jax.Array) for leaf in jax.tree_util.tree_leaves(state))
    assert state.count.dtype == jnp.int32 and float(state.target_cl) == TARGET
