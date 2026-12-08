"""An operating point: a case at another incidence and Mach number.

Here, below the runs, so that both the batch of time-accurate cases
(``simulation.run_unsteady_batch``) and the steady sweep (``sweep.py``,
which imports ``simulation``) name their points the same way.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from .loader import Case


@dataclass(frozen=True)
class Point:
    """One operating point: incidence (degrees) and freestream Mach number."""

    alpha: float
    mach: float

    @property
    def name(self) -> str:
        return f"M{self.mach:.4f}_a{self.alpha:+.2f}"


def at_point(case: Case, point: Point) -> Case:
    """``case`` at ``point``; Reynolds number and temperature unchanged."""
    flow = dataclasses.replace(case.flow, alpha_deg=float(point.alpha), mach=float(point.mach))
    return dataclasses.replace(case, flow=flow, name=f"{case.name}_{point.name}")
