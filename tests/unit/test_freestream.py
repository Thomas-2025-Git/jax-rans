"""The freestream in physical units: standard atmosphere, Sutherland's law,
the three ways to give a Reynolds number, and the y+ estimate."""

from __future__ import annotations

import pytest

from jaxrans.case import CaseError, parse_case
from jaxrans.case.freestream import estimated_y_plus, isa, resolve, sutherland, wall_spacing_for

GAMMA = 1.4
AIR = {"sutherland_temperature_K": 110.4}


def test_standard_atmosphere_and_sutherland_match_their_tables() -> None:
    assert isa(0.0) == pytest.approx((288.15, 101325.0))
    T, p = isa(11000.0)
    assert T == pytest.approx(216.65) and p == pytest.approx(22632.0, rel=2e-4)
    assert isa(20000.0)[1] == pytest.approx(5474.9, rel=1e-3)
    assert sutherland(288.15, 110.4) == pytest.approx(1.7894e-5, rel=1e-3)
    with pytest.raises(ValueError, match="altitude_m"):
        isa(25000.0)


def test_a_reynolds_number_from_altitude_or_pressure_is_rho_v_l_over_mu() -> None:
    sea, _ = resolve({"mach": 0.5, "altitude_m": 0.0, "length_unit_m": 2.0}, AIR, GAMMA)
    rho = 101325.0 / (287.05 * 288.15)
    expected = rho * 0.5 * (GAMMA * 287.05 * 288.15) ** 0.5 * 2.0 / sutherland(288.15, 110.4)
    assert sea.reynolds == pytest.approx(expected) and sea.temperature_K == 288.15
    same, _ = resolve({"mach": 0.5, "pressure_Pa": 101325.0, "temperature_K": 288.15, "length_unit_m": 2.0},
                      AIR, GAMMA)
    assert same.reynolds == pytest.approx(sea.reynolds)
    given, _ = resolve({"mach": 0.5, "reynolds": 6e6}, AIR, GAMMA)
    assert given.reynolds == 6e6 and given.temperature_K == 288.15 and given.pressure_Pa is None


@pytest.mark.parametrize("freestream, message", [
    ({"reynolds": 1e6, "altitude_m": 0.0, "length_unit_m": 1.0}, "one way only"),
    ({"altitude_m": 1000.0}, "needs 'freestream.length_unit_m'"),
    ({"altitude_m": 1000.0, "length_unit_m": 1.0, "temperature_K": 280.0}, "standard atmosphere sets it"),
    ({"pressure_Pa": 1e5, "length_unit_m": 1.0}, "needs 'freestream.temperature_K'"),
    ({"reynolds": 1e6, "length_unit_m": 1.0}, "only goes with"),
])
def test_an_incomplete_or_conflicting_freestream_is_refused(freestream, message) -> None:
    with pytest.raises(ValueError, match=message):
        resolve({"mach": 0.5, **freestream}, AIR, GAMMA)


def test_implausible_inputs_are_flagged() -> None:
    _, warnings = resolve({"mach": 0.5, "reynolds": 6e6, "temperature_K": 540.0}, AIR, GAMMA)
    assert any("kelvin" in w for w in warnings)


def test_the_y_plus_estimate_inverts() -> None:
    assert estimated_y_plus(5e-6, 6.5e6) == pytest.approx(1.2, abs=0.1)
    assert estimated_y_plus(wall_spacing_for(1.0, 3e7), 3e7) == pytest.approx(1.0)


def test_the_old_temperature_keys_say_what_they_became() -> None:
    case = {"general": {"case_name": "t"}, "domain": {"grid": "o_grid", "airfoil": "naca0012", "cells_airfoil": 32,
                                                      "cells_normal": 16, "wall_spacing": 1e-3},
            "freestream": {"mach": 0.5, "reynolds": 1e6, "temperature": 540.0}}
    with pytest.raises(CaseError, match="temperature_K, in kelvin"):
        parse_case(case, {})
