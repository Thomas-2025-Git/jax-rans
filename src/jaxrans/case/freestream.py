"""The freestream in physical units: from what the case gives to the Reynolds
number and temperature the solver needs, and what to tell the user about it.

A viscous case gives its Reynolds number in one of three ways:

* ``reynolds`` (per unit length of the grid) and ``temperature_K``;
* ``altitude_m`` (standard atmosphere) and ``length_unit_m``;
* ``pressure_Pa``, ``temperature_K`` and ``length_unit_m``.

``length_unit_m`` is the length in metres of one grid unit: the chord in
metres for a grid of unit chord. Air: ``R = 287.05 J/(kg K)``, Sutherland's
law ``mu = 1.716e-5 (T / 273.15)^1.5 (273.15 + S) / (T + S)`` Pa s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

GAS_CONSTANT = 287.05
"""Specific gas constant of air, J/(kg K)."""

SUTHERLAND_MU_REF, SUTHERLAND_T_REF = 1.716e-5, 273.15
"""Sutherland's reference viscosity (Pa s) and temperature (K) for air."""

ISA_SEA_LEVEL = (288.15, 101325.0)
"""Standard atmosphere at sea level: temperature (K) and pressure (Pa)."""

SKIN_FRICTION_EXPONENT = 1.0 / 7.0


def isa(altitude_m: float) -> tuple[float, float]:
    """Temperature (K) and pressure (Pa) of the International Standard
    Atmosphere from sea level to 20 km (troposphere, lower stratosphere)."""
    T0, p0 = ISA_SEA_LEVEL
    g, lapse = 9.80665, 0.0065
    if not 0.0 <= altitude_m <= 20000.0:
        raise ValueError(f"altitude_m must lie in [0, 20000], got {altitude_m}")
    if altitude_m <= 11000.0:
        T = T0 - lapse * altitude_m
        return T, p0 * (T / T0) ** (g / (lapse * GAS_CONSTANT))
    T11, p11 = isa(11000.0)
    return T11, p11 * math.exp(-g * (altitude_m - 11000.0) / (GAS_CONSTANT * T11))


def sutherland(T: float, S: float) -> float:
    """Dynamic viscosity of air at ``T`` (K), Sutherland temperature ``S`` (K), Pa s."""
    return SUTHERLAND_MU_REF * (T / SUTHERLAND_T_REF) ** 1.5 * (SUTHERLAND_T_REF + S) / (T + S)


@dataclass(frozen=True)
class Freestream:
    """The resolved freestream: ``reynolds`` per grid unit (None: inviscid),
    ``temperature_K``; with a length scale also the dimensional state."""

    reynolds: float | None
    temperature_K: float
    source: str
    pressure_Pa: float | None = None
    density: float | None = None
    speed: float | None = None
    viscosity: float | None = None
    length_unit_m: float | None = None

    def lines(self, mach: float, gamma: float) -> list[str]:
        """What a user should see before a run starts."""
        if self.reynolds is None:
            return ["inviscid"]
        a = math.sqrt(gamma * GAS_CONSTANT * self.temperature_K)
        out = [f"Re {self.reynolds:.4g} per grid unit ({self.source}), T {self.temperature_K:.2f} K, "
               f"speed of sound {a:.1f} m/s, velocity {mach * a:.1f} m/s"]
        if self.pressure_Pa is not None:
            out.append(f"p {self.pressure_Pa:.6g} Pa, density {self.density:.4g} kg/m^3, "
                       f"viscosity {self.viscosity:.4g} Pa s, grid unit {self.length_unit_m:g} m")
        return out


def resolve(freestream: dict, material: dict, gamma: float) -> tuple[Freestream, list[str]]:
    """The ``Freestream`` of the case's ``freestream`` and ``material_properties``
    values, and warnings. Raises ``ValueError`` for an incomplete or conflicting set."""
    given = {k for k in ("reynolds", "altitude_m", "pressure_Pa") if freestream.get(k) is not None}
    length = freestream.get("length_unit_m")
    T = freestream.get("temperature_K")
    S = material.get("sutherland_temperature_K") or 110.4
    if len(given) > 1:
        raise ValueError(f"give the Reynolds number one way only; got {sorted(given)} "
                         "(reynolds | altitude_m | pressure_Pa)")
    if not given:
        if length is not None:
            raise ValueError("'freestream.length_unit_m' given without 'altitude_m' or 'pressure_Pa'")
        return Freestream(None, T or ISA_SEA_LEVEL[0], "inviscid"), []
    (way,) = given
    if way == "reynolds":
        if length is not None:
            raise ValueError("'freestream.length_unit_m' only goes with 'altitude_m' or 'pressure_Pa'")
        T = ISA_SEA_LEVEL[0] if T is None else T
        state = Freestream(freestream["reynolds"], T, "given")
    else:
        if length is None:
            raise ValueError(f"'freestream.{way}' needs 'freestream.length_unit_m', the length of one grid "
                             "unit in metres (the chord, for a grid of unit chord)")
        if way == "altitude_m":
            if T is not None:
                raise ValueError("'freestream.temperature_K' given with 'altitude_m': the standard atmosphere sets it")
            T, p = isa(freestream["altitude_m"])
            source = f"standard atmosphere at {freestream['altitude_m']:g} m"
        else:
            if T is None:
                raise ValueError("'freestream.pressure_Pa' needs 'freestream.temperature_K'")
            p, source = freestream["pressure_Pa"], "from pressure and temperature"
        rho = p / (GAS_CONSTANT * T)
        V = freestream["mach"] * math.sqrt(gamma * GAS_CONSTANT * T)
        mu = sutherland(T, S)
        state = Freestream(rho * V * length / mu, T, source, p, rho, V, mu, length)
    warnings = []
    if not 150.0 <= state.temperature_K <= 400.0:
        warnings.append(f"freestream temperature {state.temperature_K:g} K is outside 150-400 K: "
                        "temperatures are in kelvin")
    if not 1e3 <= state.reynolds <= 1e9:
        warnings.append(f"Reynolds number {state.reynolds:.3g} per grid unit is unusual; "
                        "it is per unit length of the grid (per chord for a grid of unit chord)")
    return state, warnings


def estimated_y_plus(height: float, reynolds: float) -> float:
    """``y+`` of a first cell ``height`` (grid units) under a turbulent boundary
    layer at chord Reynolds number ``reynolds``: flat-plate skin friction
    ``Cf = 0.026 Re^(-1/7)`` (White), a mid-chord estimate."""
    cf = 0.026 * reynolds ** -SKIN_FRICTION_EXPONENT
    return height * reynolds * math.sqrt(0.5 * cf)


def wall_spacing_for(y_plus: float, reynolds: float) -> float:
    """First-cell height (grid units) for ``y_plus`` (``estimated_y_plus`` inverted)."""
    return y_plus / estimated_y_plus(1.0, reynolds)
