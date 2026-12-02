"""Menter's k-omega shear-stress-transport model: pointwise pieces.

Two rows after the mean flow, ``rho k`` and ``rho omega``, in the conservative
form of the NASA Turbulence Modeling Resource (TMR),

    d(rho k)/dt + div(rho u k) = P~ - beta* rho omega k
                                 + div((mu + sigma_k mu_t) grad k)
    d(rho omega)/dt + div(rho u omega)
        = (gamma / nu_t) P~_omega - beta rho omega^2
          + div((mu + sigma_omega mu_t) grad omega)
          + 2 (1 - F1) rho sigma_omega2 (grad k . grad omega) / omega

    mu_t  = rho a1 k / max(a1 omega, I F2)
    F1    = tanh(arg1^4),   F2 = tanh(arg2^2)
    arg1  = min( max( sqrt(k) / (beta* omega d), 500 nu / (d^2 omega) ),
                 4 rho sigma_omega2 k / (CD d^2) )
    arg2  = max( 2 sqrt(k) / (beta* omega d), 500 nu / (d^2 omega) )
    CD    = max( 2 rho sigma_omega2 (grad k . grad omega) / omega, floor )

every constant blended, ``phi = F1 phi_1 + (1 - F1) phi_2``, and the
production limited, ``P~ = min(P, c_lim beta* rho omega k)``.

Three variants (``SSTVariant``), named as TMR names them:

* ``SST_2003`` (case name ``sst``), SST-2003m (Menter, Kuntz and Langtry
  2003): ``I`` the strain invariant ``S = sqrt(2 S_ij S_ij)``, ``c_lim = 10``
  in both equations, ``floor = 1e-10``, ``gamma_1 = 5/9``, ``gamma_2 = 0.44``;
* ``SST_1994`` (``sst_1994``), SSTm (Menter 1994): ``I`` the vorticity
  magnitude ``Omega``, ``c_lim = 20`` in the ``k`` equation only,
  ``floor = 1e-20``, ``gamma_i = beta_i / beta* - sigma_omega_i kappa^2 /
  sqrt(beta*)``;
* ``SST_1994_V`` (``sst_1994_v``), SST-Vm: SSTm with ``P = mu_t Omega^2``.

All are "m" forms: ``P = mu_t S^2`` (exact when incompressible), and the
``2/3 rho k`` part of the Boussinesq stress left out of the momentum and
energy equations, as in CFL3D's results on TMR, which these are checked
against. ``k`` is not part of the total energy.

On a wall ``k = 0`` (odd ghost) and ``omega = 60 nu / (beta_1 d_1^2)``,
``d_1`` the wall distance of the first cell centre (Menter 1994). Far field,
TMR's values for its verification cases unless the case gives a turbulence
intensity or a viscosity ratio: ``k = 9e-9 a_inf^2``,
``omega = 1e-6 rho_inf a_inf^2 / mu_inf`` (``mu_t / mu = 0.009``).

Stored rows: ``k / k_inf`` and ``omega / omega_inf``, both 1 in the far field
(core/state.py). Where a formula needs them, ``k`` is floored at 0 and
``omega`` at a small positive fraction of ``omega_inf``; destruction uses the
stored ``k``, so a transiently negative value is driven back.

References
----------
* NASA TMR, "The Menter Shear Stress Transport Turbulence Model",
  <https://tmbwg.github.io/turbmodels/sst.html> (equations, constants,
  variants and their names, boundary conditions).
* Menter, "Two-Equation Eddy-Viscosity Turbulence Models for Engineering
  Applications", AIAA J. 32 (1994) 1598-1605.
* Menter, Kuntz and Langtry, "Ten Years of Industrial Experience with the SST
  Turbulence Model", Turbulence, Heat and Mass Transfer 4 (2003) 625-632.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array

from ..core.state import Rows, dot
from . import navier_stokes
from .navier_stokes import Viscosity
from .turbulence_model import Local, TurbulenceModel, vorticity_magnitude

K_INF_TMR = 9.0e-9
"""``k_inf / a_inf^2`` of TMR's verification cases."""
OMEGA_INF_TMR = 1.0e-6
"""``omega_inf mu_inf / (rho_inf a_inf^2)`` of TMR's verification cases."""
OMEGA_FLOOR = 1.0e-8
"""Smallest stored ``omega / omega_inf`` a formula sees."""


@dataclass(frozen=True)
class SSTConstants:
    """Model constants, TMR SST page: set 1 near the wall, set 2 outside."""

    sigma_k1: float = 0.85
    sigma_w1: float = 0.5
    beta_1: float = 0.075
    sigma_k2: float = 1.0
    sigma_w2: float = 0.856
    beta_2: float = 0.0828
    beta_star: float = 0.09
    kappa: float = 0.41
    a1: float = 0.31


@dataclass(frozen=True)
class SSTVariant:
    """What differs between the versions of the model (module docstring).
    ``gammas``: ``(gamma_1, gamma_2)``, ``None`` for the 1994 formula."""

    strain_limiter: bool
    vorticity_production: bool
    production_limit: float
    limit_omega_production: bool
    cross_diffusion_floor: float
    gammas: tuple[float, float] | None


SST_2003 = SSTVariant(True, False, 10.0, True, 1.0e-10, (5.0 / 9.0, 0.44))
SST_1994 = SSTVariant(False, False, 20.0, False, 1.0e-20, None)
SST_1994_V = SSTVariant(False, True, 20.0, False, 1.0e-20, None)


def _sqrt(x: Array) -> Array:
    """``sqrt(max(x, 0))`` with derivative 0 at 0 (a uniform flow, ``k = 0``)."""
    positive = x > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, x, 1.0)), 0.0)


def strain_invariant_squared(g: Array) -> Array:
    """``S^2 = 2 S_ij S_ij`` from ``g[b, a] = d v_a / d x_b``."""
    symmetric = g + jnp.swapaxes(g, 0, 1)
    return 0.5 * jnp.sum(symmetric * symmetric, axis=(0, 1))


@dataclass(frozen=True)
class SSTModel(TurbulenceModel):
    """The model for one flow. ``k_inf`` and ``omega_inf`` (nondimensional,
    by ``a_inf^2`` and ``a_inf / L``) are the far-field values and the scales
    of the stored rows; ``viscosity`` gives the wall's ``nu``."""

    viscosity: Viscosity
    k_inf: float
    omega_inf: float
    variant: SSTVariant = SST_2003
    constants: SSTConstants = SSTConstants()
    c_cr1: float = 0.0

    names = ("k", "omega")
    fields = ("KRatio", "OmegaRatio")
    equations = ("K", "Omega")
    relax_floors = (1.0, 1.0e-3)
    positive = (True, True)

    @classmethod
    def of(cls, flow, mu_inf, variant: SSTVariant = SST_2003, c_cr1: float = 0.0) -> "SSTModel":
        """The model for a ``FlowConditions`` at ``mu_inf = M / Re`` (possibly
        traced). Far field: TMR's values, or from the flow's turbulence
        intensity ``Tu`` (``k = 3/2 (Tu U_inf)^2``) and viscosity ratio
        (``omega = rho k / (ratio mu)``) where given."""
        k_inf = K_INF_TMR if flow.turbulence_intensity is None else 1.5 * (flow.turbulence_intensity * flow.mach) ** 2
        ratio = K_INF_TMR / OMEGA_INF_TMR if flow.viscosity_ratio is None else flow.viscosity_ratio
        if flow.viscosity_ratio is None and flow.turbulence_intensity is None:
            omega_inf = OMEGA_INF_TMR / mu_inf
        else:
            omega_inf = k_inf / (ratio * mu_inf)
        return cls(Viscosity(mu_inf, flow.sutherland_ratio), k_inf, omega_inf, variant, c_cr1=c_cr1)

    @property
    def freestream(self) -> tuple:
        return (1.0, 1.0)

    @property
    def gammas(self) -> tuple[float, float]:
        c = self.constants
        if self.variant.gammas is not None:
            return self.variant.gammas
        root = c.beta_star ** 0.5
        return (c.beta_1 / c.beta_star - c.sigma_w1 * c.kappa**2 / root,
                c.beta_2 / c.beta_star - c.sigma_w2 * c.kappa**2 / root)

    def initial_rows(self, distance: Array) -> Array:
        """The far field, plus the viscous sublayer's ``omega = 6 nu /
        (beta_1 d^2)`` (Wilcox's solution, a tenth of the wall value at the
        first cell centre). Started at ``omega_inf`` on the wall, 1e5 times
        too small, the limited production of SST-2003 is proportional to
        ``omega``: a source that grows with its variable, which an implicit
        step answers by reducing it."""
        sublayer = 6.0 * self.viscosity.mu_inf / (self.constants.beta_1 * distance**2) / self.omega_inf
        return jnp.stack([jnp.ones_like(distance), 1.0 + sublayer])

    def k_omega(self, phi: Array) -> tuple[Array, Array]:
        """``(k, omega)`` a formula may divide by, from the stored rows."""
        return jnp.maximum(phi[0], 0.0) * self.k_inf, jnp.maximum(phi[1], OMEGA_FLOOR) * self.omega_inf

    def wall_ghost(self, q: Array, distance: Array | None, gamma: float, components: int) -> Array:
        """``k`` odd; ``omega`` such that the face value is Menter's
        ``60 nu / (beta_1 d_1^2)``, ``nu`` the cell's."""
        phi = q[Rows(components).turbulence]
        mu = self.viscosity(navier_stokes.temperature(q, gamma, components))
        wall = 60.0 * mu / (q[0] * self.constants.beta_1 * distance**2) / self.omega_inf
        return jnp.stack([-phi[0], 2.0 * wall - phi[1]])

    def invariant(self, grad_v: Array) -> Array:
        """What the shear-stress limiter compares ``a1 omega`` with."""
        if self.variant.strain_limiter:
            return _sqrt(strain_invariant_squared(grad_v))
        return vorticity_magnitude(grad_v)

    def blending(self, at: Local) -> tuple[Array, Array]:
        """``(F1, F2)``; without ``grad_phi`` the cross-diffusion is its floor."""
        c = self.constants
        k, omega = self.k_omega(at.phi)
        d2 = at.distance**2
        turbulent = _sqrt(k) / (c.beta_star * omega * at.distance)
        viscous = 500.0 * at.mu / (at.rho * d2 * omega)
        cross = self.cross_diffusion(at, omega)
        cd = jnp.maximum(cross, self.variant.cross_diffusion_floor)
        arg1 = jnp.minimum(jnp.maximum(turbulent, viscous), 4.0 * at.rho * c.sigma_w2 * k / (cd * d2))
        arg2 = jnp.maximum(2.0 * turbulent, viscous)
        return jnp.tanh(arg1**4), jnp.tanh(arg2**2)

    def cross_diffusion(self, at: Local, omega: Array) -> Array:
        """``2 rho sigma_omega2 (grad k . grad omega) / omega``, unfloored."""
        if at.grad_phi is None:
            return jnp.zeros_like(omega)
        product = dot(at.grad_phi[:, 0], at.grad_phi[:, 1]) * (self.k_inf * self.omega_inf)
        return 2.0 * at.rho * self.constants.sigma_w2 * product / omega

    def eddy_viscosity(self, at: Local) -> Array:
        """``rho a1 k / max(a1 omega, I F2)``; without the velocity gradient
        or the wall distance, its bound ``rho k / omega`` (time steps and
        preconditioners)."""
        k, omega = self.k_omega(at.phi)
        if at.grad_v is None or at.distance is None:
            return at.rho * k / omega
        a1 = self.constants.a1
        _, f2 = self.blending(at)
        return at.rho * a1 * k / jnp.maximum(a1 * omega, self.invariant(at.grad_v) * f2)

    def diffusion(self, at: Local, mu_t: Array) -> Array:
        """``(mu + sigma_k mu_t, mu + sigma_omega mu_t)``; without the wall
        distance, with the larger of each pair (a preconditioner's bound)."""
        c = self.constants
        if at.distance is None:
            sigma_k, sigma_w = max(c.sigma_k1, c.sigma_k2), max(c.sigma_w1, c.sigma_w2)
        else:
            f1, _ = self.blending(at)
            sigma_k = f1 * c.sigma_k1 + (1.0 - f1) * c.sigma_k2
            sigma_w = f1 * c.sigma_w1 + (1.0 - f1) * c.sigma_w2
        return jnp.stack([at.mu + sigma_k * mu_t, at.mu + sigma_w * mu_t])

    def source(self, at: Local) -> Array:
        c, v = self.constants, self.variant
        k, omega = self.k_omega(at.phi)
        f1, f2 = self.blending(at)
        beta = f1 * c.beta_1 + (1.0 - f1) * c.beta_2
        gamma_1, gamma_2 = self.gammas
        gamma = f1 * gamma_1 + (1.0 - f1) * gamma_2
        limiter = jnp.maximum(c.a1 * omega, self.invariant(at.grad_v) * f2)
        mu_t = at.rho * c.a1 * k / limiter
        # P / mu_t, and its limit c_lim beta* rho omega k / mu_t written
        # without the quotient by k.
        if v.vorticity_production:
            rate = vorticity_magnitude(at.grad_v) ** 2
        else:
            rate = strain_invariant_squared(at.grad_v)
        limited = jnp.minimum(rate, v.production_limit * c.beta_star * omega * limiter / c.a1)
        k_source = mu_t * limited - c.beta_star * at.rho * omega * at.phi[0] * self.k_inf
        omega_source = (gamma * at.rho * (limited if v.limit_omega_production else rate)
                        - beta * at.rho * omega**2
                        + (1.0 - f1) * self.cross_diffusion(at, omega))
        return jnp.stack([k_source / self.k_inf, omega_source / self.omega_inf])

    def source_diagonal(self, at: Local) -> Array:
        """``(beta* omega, 2 beta omega)``, ``beta`` the larger of the two."""
        c = self.constants
        _, omega = self.k_omega(at.phi)
        return jnp.stack([c.beta_star * omega, 2.0 * max(c.beta_1, c.beta_2) * omega])
