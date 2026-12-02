"""The validation layer (validation/validate.py): every validation case loads,
its levels build the grid family it documents, and the judging helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from jaxrans import load_case
from jaxrans.post.forces import Forces
from jaxrans.solvers.driver import ConvergenceHistory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation"))
import validate as v  # noqa: E402

NAMES = sorted(d.name for d in (ROOT / "validation" / "cases").iterdir() if d.is_dir())


@pytest.mark.parametrize("name", NAMES)
def test_every_validation_case_and_level_parses(name) -> None:
    val = v.load_validation(name)
    assert val.levels and val.suite
    for level in val.levels:
        case = load_case(val.directory, v.level_overrides(level))
        assert case.name == name


def test_suites_are_ordered() -> None:
    assert [c.name for c in v.suite("rans")] == ["tmr_flatplate_sa", "tmr_naca0012_sa_a10"]
    with pytest.raises(KeyError, match="rans"):
        v.suite("nope")


def test_levels_are_selected_by_index_or_name() -> None:
    levels = v.load_validation("tmr_naca0012_sa_a10").levels
    assert v.select_levels(levels, "0,2") == [levels[0], levels[2]]
    assert v.select_levels(levels, "225-65") == [levels[1]]
    assert v.select_levels(levels, None) == list(levels)


def test_richardson_recovers_order_and_limit() -> None:
    f_star, c, p = 0.0553, 0.4, 1.7
    fit = v.richardson(tuple(f_star + c * h**p for h in (1.0, 0.5, 0.25)))
    assert fit.monotone and fit.order == pytest.approx(p, rel=1e-12)
    assert fit.extrapolated == pytest.approx(f_star, rel=1e-12)
    assert np.isnan(v.richardson((1.0, 0.9, 0.95)).order)


def judged(cl_history):
    from jaxrans.simulation import Result

    case = load_case(ROOT / "validation" / "cases" / "tmr_naca0012_sa_a10")
    result = Result(case, None, None, Forces(cl=1.091, cd=0.012273, cm=0.0, fx=0.0, fy=0.0),
                    ConvergenceHistory(residual=np.ones(3), reason="converged", n_iters=3),
                    np.asarray(cl_history), 0.0)
    return v.Judged(result, v.load_validation("tmr_naca0012_sa_a10").reference, 1e-4)


def test_a_short_run_never_counts_as_settled() -> None:
    assert not judged([1.091, 1.091]).settled
    assert judged([1.091] * 16).settled
    assert not judged([1.091] * 12 + [1.091, 1.1, 1.091, 1.1]).settled
    assert judged([1.091] * 16).failures() == []


# --- Periodic states (time-accurate cases) ---------------------------------------


def periodic(frequency=0.165, dt=0.05, span=150.0, growth=20.0):
    """A lift growing to a sine of amplitude 0.33 about 0.01, and a drag at twice its frequency."""
    t = np.arange(dt, span, dt)
    envelope = 1.0 - np.exp(-t / growth)
    cl = 0.01 + 0.33 * envelope * np.sin(2.0 * np.pi * frequency * t + 0.3)
    cd = 1.33 + 0.009 * envelope * np.cos(4.0 * np.pi * frequency * t)
    return t, cl, cd


def test_the_shedding_frequency_means_and_amplitudes_are_those_of_the_signal() -> None:
    found = v.shedding(*periodic(), periods=10)
    assert found.strouhal == pytest.approx(0.165, rel=1e-4)
    assert found.cd == pytest.approx(1.33, abs=1e-4) and found.cl_mean == pytest.approx(0.01, abs=2e-4)
    assert found.cl_amplitude == pytest.approx(0.33, rel=2e-3) and found.cd_amplitude == pytest.approx(0.009, rel=5e-3)
    assert found.period_spread < 1e-3


def test_a_history_with_too_few_periods_has_no_shedding() -> None:
    assert v.shedding(*periodic(span=40.0), periods=10) is None      # 6.6 periods
    assert v.shedding(*periodic(span=40.0), periods=4) is not None


def test_a_growing_oscillation_is_not_periodic_yet() -> None:
    t, cl, cd = periodic(span=50.0, growth=200.0, frequency=0.165)
    drifting = cl + 0.02 * t / t[-1] * np.sin(2.0 * np.pi * 0.05 * t)
    found = v.shedding(t, drifting, cd, periods=6)
    assert found.period_spread > v.PERIODIC_SPREAD


def test_a_time_accurate_case_is_judged_on_its_shedding() -> None:
    from types import SimpleNamespace

    ref = v.load_validation("cylinder_re100").reference
    done = SimpleNamespace(march=SimpleNamespace(reason="completed"))
    good = v.Shedding(ref.strouhal, ref.cd, ref.cl_amplitude, 0.0, 0.009, 1e-4, ref.periods)
    assert v.unsteady_failures(done, good, ref) == []
    off = v.Shedding(ref.strouhal * 1.05, ref.cd, ref.cl_amplitude * 0.8, 0.0, 0.009, 0.05, ref.periods)
    messages = v.unsteady_failures(done, off, ref)
    assert len(messages) == 3 and messages[0].startswith("not periodic") and "St" in messages[1]
    assert v.unsteady_failures(done, None, ref) == [f"fewer than {ref.periods} shedding periods in the run"]
    assert v.unsteady_failures(SimpleNamespace(march=SimpleNamespace(reason="non_finite")), good, ref) == ["non-finite state"]


def test_the_perturbed_start_breaks_the_symmetry_near_its_centre_only() -> None:
    val = v.load_validation("cylinder_re100")
    case = load_case(val.directory, v.level_overrides(val.levels[0]))
    grid = case.grid()
    U = np.asarray(v.perturbed_start(case, grid, val.perturbation))
    inside = np.asarray(grid.interior)
    cross = U[2][inside]
    x, y = (np.asarray(c)[inside] for c in grid.grid.centres)
    peak = val.perturbation["amplitude"] * case.flow.mach
    far = np.hypot(x - val.perturbation["centre"][0], y - val.perturbation["centre"][1]) > 6.0 * val.perturbation["radius"]
    assert 0.5 * peak < cross.max() <= peak and np.abs(cross[far]).max() < 1e-12
    assert v.perturbed_start(case, grid, None) is None
