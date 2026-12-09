"""Frozen configs, validated once at construction so the numerics need no
input checks. Hashable and static under ``jit``; what a batch varies (a
polar's freestream) travels as an array instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import constants


TURBULENCE_MODELS: tuple[str, ...] = ("sa_noft2", "sa_noft2_qcr")
"""Spalart-Allmaras without the ft2 term, with SA-neg, and the same with the
quadratic constitutive relation QCR2000 (physics/spalart_allmaras.py)."""


@dataclass(frozen=True)
class FlowConditions:
    """Freestream and gas, nondimensional (constants.py). ``reynolds=None`` is
    inviscid; ``sutherland_ratio`` is ``S / T_inf`` (``None``: constant
    viscosity); ``nu_tilde_ratio`` is ``nu~_inf / nu_inf``.

    ``sweep_deg`` makes a 2D grid an infinite swept wing (2.5D): the grid is the
    section normal to the sweep line, ``alpha`` is streamwise, and the velocity
    gains a spanwise component (core/state.py, ``freestream_vector``).
    ``None``, the default, is plain 2D; ``0.0`` the 2.5D path without sweep."""

    mach: float
    alpha_deg: float = 0.0
    reynolds: float | None = None
    gamma: float = constants.GAMMA_AIR
    sutherland_ratio: float | None = None
    turbulence: str | None = None
    nu_tilde_ratio: float = 3.0
    sweep_deg: float | None = None

    def __post_init__(self) -> None:
        if not self.mach > 0.0:
            raise ValueError(f"mach must be positive, got {self.mach}")
        if self.sweep_deg is not None and not abs(self.sweep_deg) < 90.0:
            raise ValueError(f"sweep_deg must lie in (-90, 90), got {self.sweep_deg}")
        if self.in_plane_mach >= 1.0:
            # Subsonic/transonic freestream only: the characteristic far-field
            # BC assumes a subsonic outer boundary. Swept, its characteristics
            # are in the grid's plane: the in-plane Mach number counts.
            raise ValueError(
                f"freestream mach must be subsonic for the characteristic "
                f"far-field BC, got {self.mach}"
                + (f" (in-plane {self.in_plane_mach:.4g})" if self.swept else "")
            )
        if not self.gamma > 1.0:
            raise ValueError(f"gamma must exceed 1, got {self.gamma}")
        if self.reynolds is not None and not self.reynolds > 0.0:
            raise ValueError(f"reynolds must be positive or None, got {self.reynolds}")
        if self.sutherland_ratio is not None:
            if self.reynolds is None:
                raise ValueError("sutherland_ratio given for an inviscid case")
            if not self.sutherland_ratio > 0.0:
                raise ValueError(f"sutherland_ratio must be positive, got {self.sutherland_ratio}")
        if self.turbulence is not None:
            if self.turbulence not in TURBULENCE_MODELS:
                raise ValueError(f"turbulence must be one of {TURBULENCE_MODELS}, "
                                 f"got {self.turbulence!r}")
            if self.reynolds is None:
                raise ValueError("a turbulence model needs a Reynolds number")
        if not self.nu_tilde_ratio > 0.0:
            raise ValueError(f"nu_tilde_ratio must be positive, got {self.nu_tilde_ratio}")
        if abs(self.alpha_deg) > 90.0:
            raise ValueError(f"alpha_deg out of range, got {self.alpha_deg}")

    @property
    def inviscid(self) -> bool:
        return self.reynolds is None

    @property
    def alpha_rad(self) -> float:
        return float(np.deg2rad(self.alpha_deg))

    @property
    def swept(self) -> bool:
        """An infinite swept wing on a 2D grid (2.5D)."""
        return self.sweep_deg is not None

    @property
    def sweep_rad(self) -> float | None:
        return None if self.sweep_deg is None else float(np.deg2rad(self.sweep_deg))

    @property
    def in_plane_mach(self) -> float:
        """Mach number of the velocity in the grid's plane: ``M`` unswept,
        ``M sqrt(cos^2 alpha cos^2 Lambda + sin^2 alpha)`` swept."""
        if not self.swept:
            return self.mach
        a, sweep = self.alpha_rad, self.sweep_rad
        return float(self.mach * np.hypot(np.cos(a) * np.cos(sweep), np.sin(a)))

    @property
    def mu_inf(self) -> float:
        """``mu = M / Re``, at the freestream temperature."""
        if self.reynolds is None:
            raise ValueError("mu_inf is undefined for an inviscid case")
        return self.mach / self.reynolds


SOLVERS: tuple[str, ...] = ("explicit", "implicit")
"""Pseudo-time paths: multistage Runge-Kutta, pseudo-transient Newton-Krylov."""


@dataclass(frozen=True)
class NumericsConfig:
    """Discretization and stepping (``docs/case_reference.md``). ``tol`` is relative
    to the residual's running peak; ``forces_tol`` the largest spread of CL, CD
    and CM over the last quarter of a run for it to stop as settled (``None``:
    never), once the residual has also fallen ``settle_orders`` orders of
    magnitude from its peak (forces frozen on an unconverged field are not an
    answer); ``far_field`` keys ``numerics.boundary.FAR_FIELDS``."""

    flux: str = "hllc"
    limiter: str = "minmod"
    cfl: float = 1.5
    max_iters: int = 40_000
    tol: float = 1.0e-12
    forces_tol: float | None = 1.0e-4
    settle_orders: float = 2.0
    n_ghost: int = 2
    solver: str = "explicit"
    far_field: str = "characteristic"
    kappa: float = 0.0

    def __post_init__(self) -> None:
        if not self.cfl > 0.0:
            raise ValueError(f"cfl must be positive, got {self.cfl}")
        if self.max_iters < 1:
            raise ValueError(f"max_iters must be >= 1, got {self.max_iters}")
        if not 0.0 < self.tol < 1.0:
            raise ValueError(f"tol must lie in (0, 1), got {self.tol}")
        if self.forces_tol is not None and not self.forces_tol > 0.0:
            raise ValueError(f"forces_tol must be positive or null, got {self.forces_tol}")
        if self.n_ghost < 2:
            raise ValueError(
                f"n_ghost must be >= 2 for MUSCL reconstruction, got {self.n_ghost}"
            )
        if not -1.0 <= self.kappa <= 1.0:
            raise ValueError(f"muscl_kappa must lie in [-1, 1], got {self.kappa}")
        if self.kappa != 0.0 and self.limiter != "none":
            raise ValueError("muscl_kappa other than 0 is implemented without a limiter only "
                             f"(limiter 'none'), got limiter {self.limiter!r}")
        if self.solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}, got {self.solver!r}")

    @property
    def dtype(self) -> np.dtype:
        """Always float64: every verification gate runs in double (docs/dev/notes.md)."""
        return np.dtype("float64")


@dataclass(frozen=True)
class ImplicitConfig:
    """Pseudo-transient Newton-Krylov settings (solvers/implicit.py; meanings in
    ``docs/case_reference.md``, reasons in ``docs/dev/notes.md``)."""

    cfl: float = 10.0
    cfl_max: float = 1.0e3
    cfl_growth: float = 1.3
    cfl_cutback: float = 4.0
    cfl_min: float = 0.5
    preconditioner: str = "line_j"
    jacobian: str = "first_order"
    krylov_tol: float = 1.0e-2
    krylov_subspace: int = 10
    krylov_restarts: int = 2
    krylov_success: float = 0.5
    max_relative_update: float | None = None

    def __post_init__(self) -> None:
        if not self.cfl > 0.0:
            raise ValueError(f"cfl must be positive, got {self.cfl}")
        if self.cfl_max < self.cfl:
            raise ValueError(
                f"cfl_max must be at least the starting cfl {self.cfl}, "
                f"got {self.cfl_max}"
            )
        if not 0.0 < self.cfl_min <= self.cfl:
            raise ValueError(
                f"cfl_min must lie in (0, cfl], got {self.cfl_min}"
            )
        if self.cfl_growth < 1.0:
            raise ValueError(f"cfl_growth must be >= 1, got {self.cfl_growth}")
        if self.cfl_cutback <= 1.0:
            raise ValueError(f"cfl_cutback must exceed 1, got {self.cfl_cutback}")
        if self.jacobian not in ("exact", "first_order"):
            raise ValueError(
                f"jacobian must be 'exact' or 'first_order', got {self.jacobian!r}"
            )
        if not 0.0 < self.krylov_tol < 1.0:
            raise ValueError(f"krylov_tol must lie in (0, 1), got {self.krylov_tol}")
        if self.krylov_subspace < 1:
            raise ValueError(
                f"krylov_subspace must be >= 1, got {self.krylov_subspace}"
            )
        if self.krylov_restarts < 1:
            raise ValueError(
                f"krylov_restarts must be >= 1, got {self.krylov_restarts}"
            )
        if self.max_relative_update is not None and not self.max_relative_update > 0.0:
            raise ValueError(
                f"max_relative_update must be positive or None, got {self.max_relative_update}"
            )
        if not 0.0 < self.krylov_success < 1.0:
            raise ValueError(
                f"krylov_success must lie in (0, 1), got {self.krylov_success}"
            )


MOTION_TYPES: tuple[str, ...] = ("none", "pitch_plunge")
"""Prescribed motions of the grid (mesh/motion.py, ``MOTIONS``)."""


@dataclass(frozen=True)
class MotionConfig:
    """A prescribed rigid motion of the body and its grid (mesh/motion.py;
    meanings in ``docs/case_reference.md``, the design in
    ``docs/dev/notes.md``). Angles in degrees, ``plunge_amplitude`` in grid
    units, ``reduced_frequency`` ``k = omega L / (2 U_inf)`` with ``L`` the
    reference length, ``pivot`` ``(x, y)`` or ``(x, y, z)``. The solver's
    traced parameters are ``mesh.motion.motion_params`` of this."""

    type: str = "none"
    pitch_mean_deg: float = 0.0
    pitch_amplitude_deg: float = 0.0
    plunge_amplitude: float = 0.0
    reduced_frequency: float = 0.0
    pivot: tuple[float, ...] = (0.25, 0.0, 0.0)
    phase_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.type not in MOTION_TYPES:
            raise ValueError(f"motion type must be one of {MOTION_TYPES}, got {self.type!r}")
        values = (self.pitch_mean_deg, self.pitch_amplitude_deg, self.plunge_amplitude,
                  self.reduced_frequency, self.phase_deg, *self.pivot)
        if not all(np.isfinite(values)):
            raise ValueError(f"motion values must be finite, got {values}")
        if len(self.pivot) not in (2, 3):
            raise ValueError(f"pivot is [x, y] or [x, y, z], got {list(self.pivot)}")
        if self.reduced_frequency < 0.0:
            raise ValueError(f"reduced_frequency must be >= 0, got {self.reduced_frequency}")
        if abs(self.pitch_mean_deg) + abs(self.pitch_amplitude_deg) > 90.0:
            raise ValueError("pitch_mean_deg and pitch_amplitude_deg reach beyond 90 deg")

    @property
    def moves(self) -> bool:
        """The grid moves (a type other than ``none``)."""
        return self.type != "none"


TIME_MODELS: tuple[str, ...] = ("steady", "implicit_unsteady")
"""What the run computes: the steady state, or the flow in time by dual time
stepping (solvers/unsteady.py)."""


@dataclass(frozen=True)
class UnsteadyConfig:
    """A time-accurate run (solvers/unsteady.py; meanings in
    ``docs/case_reference.md``, the measured defaults in ``docs/dev/notes.md``).
    ``time_step`` and ``max_physical_time`` are in convective units,
    ``reference_length / U_inf``; the run ends at ``max_physical_time`` or
    after ``max_steps``, whichever comes first (at least one is given)."""

    time_step: float
    temporal_discretization: str = "bdf1"
    max_inner_iters: int = 20
    inner_tol: float = 2.0
    max_physical_time: float | None = None
    max_steps: int | None = None
    save_interval: int | None = None

    def __post_init__(self) -> None:
        if not self.time_step > 0.0:
            raise ValueError(f"time_step must be positive, got {self.time_step}")
        if self.max_inner_iters < 1:
            raise ValueError(f"max_inner_iters must be >= 1, got {self.max_inner_iters}")
        if not self.inner_tol > 0.0:
            raise ValueError(f"inner_tol must be positive, got {self.inner_tol}")
        if self.max_physical_time is None and self.max_steps is None:
            raise ValueError("give max_physical_time or max_steps (or both: the first reached ends the run)")
        if self.max_physical_time is not None and not self.max_physical_time > 0.0:
            raise ValueError(f"max_physical_time must be positive or null, got {self.max_physical_time}")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1 or null, got {self.max_steps}")
        if self.save_interval is not None and self.save_interval < 1:
            raise ValueError(f"save_interval must be >= 1 or null, got {self.save_interval}")
