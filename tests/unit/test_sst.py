"""Menter's SST model: every pointwise piece against the formulas of the TMR
page written independently in sympy, at points that take each branch of each
``min`` / ``max``, and the derivatives finite on every branch.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from jaxrans.core.config import FlowConditions
from jaxrans.physics import sst
from jaxrans.physics.navier_stokes import Viscosity
from jaxrans.physics.turbulence_model import Local
from jaxrans.physics.turbulence_registry import turbulence_model

MU, K_INF, OMEGA_INF = 4.0e-8, 9.0e-9, 25.0
VARIANTS = {"sst": sst.SST_2003, "sst_1994": sst.SST_1994, "sst_1994_v": sst.SST_1994_V}

# (k, omega, d, velocity-gradient scale, grad k . grad omega scale): boundary
# layer, viscous sublayer, wake edge, freestream, strong shear, k = 0.
POINTS = {
    "log_layer": (4.0e-5, 4.0e2, 1.0e-3, 30.0, -1.0),
    "sublayer": (1.0e-8, 5.0e5, 2.0e-6, 3.0e3, -1.0),
    "outer": (2.0e-6, 30.0, 2.0e-2, 1.0, 1.0),
    "freestream": (9.0e-9, 25.0, 5.0, 1.0e-3, 0.0),
    "strong_shear": (4.0e-5, 50.0, 1.0e-3, 2.0e3, 1.0),
    "far_strong_shear": (4.0e-5, 50.0, 3.0, 2.0e3, 1.0),
    "no_turbulence": (0.0, 25.0, 1.0e-2, 10.0, 0.0),
}


def model_of(name: str) -> sst.SSTModel:
    return sst.SSTModel(Viscosity(MU), K_INF, OMEGA_INF, VARIANTS[name])


def state(point: str, dim: int, seed: int = 0):
    """``(Local, numbers)`` at a named point: random gradients of the given scales."""
    k, omega, d, shear, cross = POINTS[point]
    rng = np.random.default_rng(seed)
    grad_v = shear * rng.standard_normal((dim, dim))
    grad_k = rng.standard_normal(dim)
    grad_w = cross * np.sign(grad_k) * np.abs(rng.standard_normal(dim)) if cross else np.zeros(dim)
    scale = 1.0e-3 * k * omega / d**2 / max(float(np.abs(grad_k @ grad_w)), 1e-300) if cross else 0.0
    grad_k_phys, grad_w_phys = grad_k * np.sqrt(scale), grad_w * np.sqrt(scale)
    rho = 1.1
    at = Local(rho=jnp.asarray(rho), phi=jnp.asarray([k / K_INF, omega / OMEGA_INF]), mu=jnp.asarray(MU),
               grad_v=jnp.asarray(grad_v),
               grad_phi=jnp.asarray(np.stack([grad_k_phys / K_INF, grad_w_phys / OMEGA_INF], axis=1)),
               distance=jnp.asarray(d))
    return at, (rho, k, omega, d, grad_v, grad_k_phys, grad_w_phys)


def reference(name: str, numbers) -> dict:
    """The TMR formulas in sympy, exact arithmetic on the given floats; also
    which branch each ``min`` / ``max`` takes."""
    rho, k, omega, d, g, grad_k, grad_w = numbers
    R = sp.Rational
    rho, k, omega, d = (sp.Float(x, 40) for x in (rho, k, omega, d))
    mu = sp.Float(MU, 40)
    g = sp.Matrix(g.shape[0], g.shape[1], lambda b, a: sp.Float(g[b, a], 40))     # g[b, a] = d v_a / d x_b
    dim = g.shape[0]
    sk1, sw1, b1, sk2, sw2, b2 = R(85, 100), R(1, 2), R(75, 1000), 1, R(856, 1000), R(828, 10000)
    bs, kappa, a1 = R(9, 100), R(41, 100), R(31, 100)
    S = (g + g.T) / 2
    W = (g.T - g) / 2
    strain = sp.sqrt(2 * sum(S[i, j] ** 2 for i in range(dim) for j in range(dim)))
    vort = sp.sqrt(2 * sum(W[i, j] ** 2 for i in range(dim) for j in range(dim)))
    cross = sum(sp.Float(a, 40) * sp.Float(b, 40) for a, b in zip(grad_k, grad_w))
    old = name != "sst"
    raw_cd = 2 * rho * sw2 * cross / omega
    floor = sp.Float("1e-20") if old else sp.Float("1e-10")
    cd = sp.Max(raw_cd, floor)
    nu = mu / rho
    turbulent, viscous = sp.sqrt(k) / (bs * omega * d), 500 * nu / (d**2 * omega)
    third = 4 * rho * sw2 * k / (cd * d**2)
    arg1 = sp.Min(sp.Max(turbulent, viscous), third)
    f1 = sp.tanh(arg1**4)
    f2 = sp.tanh(sp.Max(2 * turbulent, viscous) ** 2)
    invariant = vort if old else strain
    mu_t = rho * a1 * k / sp.Max(a1 * omega, invariant * f2)
    production = mu_t * (vort**2 if name == "sst_1994_v" else strain**2)
    limit = (20 if old else 10) * bs * rho * omega * k
    limited = sp.Min(production, limit)
    blend = lambda one, two: f1 * one + (1 - f1) * two
    if old:
        gamma = blend(b1 / bs - sw1 * kappa**2 / sp.sqrt(bs), b2 / bs - sw2 * kappa**2 / sp.sqrt(bs))
    else:
        gamma = blend(R(5, 9), R(44, 100))
    rate = vort**2 if name == "sst_1994_v" else strain**2
    if k > 0:
        omega_production = gamma * rho * (production if old else limited) / mu_t
    else:       # the limit k -> 0 of P~ / mu_t, both proportional to k
        bound = 10 * bs * omega * sp.Max(a1 * omega, invariant * f2) / a1
        omega_production = gamma * rho * (rate if old else sp.Min(rate, bound))
    k_source = limited - bs * rho * omega * k
    omega_source = omega_production - blend(b1, b2) * rho * omega**2 + 2 * (1 - f1) * rho * sw2 * cross / omega
    values = {"f1": f1, "f2": f2, "mu_t": mu_t, "k_source": k_source, "omega_source": omega_source,
              "sigma_k": blend(sk1, sk2), "sigma_w": blend(sw1, sw2)}
    out = {key: float(sp.N(value, 30)) for key, value in values.items()}
    out["branches"] = {
        "cd_floored": bool(raw_cd < floor), "arg1_third": bool(third < sp.Max(turbulent, viscous)),
        "arg1_viscous": bool(viscous > turbulent), "stress_limited": bool(invariant * f2 > a1 * omega),
        "production_limited": bool(production > limit),
    }
    return out


@pytest.mark.parametrize("name", sorted(VARIANTS))
@pytest.mark.parametrize("dim", [2, 3])
def test_every_piece_matches_the_formulas_on_every_branch(name, dim) -> None:
    model = model_of(name)
    seen = {}
    for point in POINTS:
        at, numbers = state(point, dim)
        want = reference(name, numbers)
        for branch, taken in want["branches"].items():
            seen.setdefault(branch, set()).add(taken)
        f1, f2 = model.blending(at)
        mu_t = model.eddy_viscosity(at)
        source = np.asarray(model.source(at))
        diffusion = np.asarray(model.diffusion(at, mu_t))
        np.testing.assert_allclose(float(f1), want["f1"], rtol=1e-11, atol=1e-300, err_msg=point)
        np.testing.assert_allclose(float(f2), want["f2"], rtol=1e-11, atol=1e-300, err_msg=point)
        np.testing.assert_allclose(float(mu_t), want["mu_t"], rtol=1e-12, err_msg=point)
        k_scale = max(abs(want["k_source"]), 0.09 * numbers[0] * numbers[2] * numbers[1], 1e-300)
        assert abs(source[0] * K_INF - want["k_source"]) < 1e-11 * k_scale, point
        w_scale = max(abs(want["omega_source"]), 0.0828 * numbers[0] * numbers[2] ** 2)
        assert abs(source[1] * OMEGA_INF - want["omega_source"]) < 1e-11 * w_scale, point
        np.testing.assert_allclose(diffusion, [MU + want["sigma_k"] * want["mu_t"],
                                               MU + want["sigma_w"] * want["mu_t"]], rtol=1e-12, err_msg=point)
    assert all(taken == {True, False} for taken in seen.values()), seen


def test_the_variants_differ_where_tmr_says() -> None:
    assert model_of("sst").gammas == (5.0 / 9.0, 0.44)
    gamma_1, gamma_2 = model_of("sst_1994").gammas
    # TMR: 5/9 is about 0.43 % above the 1994 value, 0.44 less than 0.08 % below.
    np.testing.assert_allclose(5.0 / 9.0 / gamma_1 - 1.0, 0.0043, atol=1e-4)
    assert -0.00085 < 0.44 / gamma_2 - 1.0 < 0.0
    at, _ = state("strong_shear", 3)
    assert float(model_of("sst").eddy_viscosity(at)) != float(model_of("sst_1994").eddy_viscosity(at))
    assert float(model_of("sst_1994").source(at)[1]) != float(model_of("sst_1994_v").source(at)[1])


def test_far_field_values() -> None:
    """TMR's by default (mu_t / mu = 0.009); from the intensity and the
    viscosity ratio when the flow gives them."""
    flow = FlowConditions(0.2, reynolds=5e6, turbulence="sst")
    model = turbulence_model(flow)
    assert model.k_inf == 9e-9 and model.omega_inf == 1e-6 / flow.mu_inf
    np.testing.assert_allclose(model.k_inf / model.omega_inf / flow.mu_inf, 0.009, rtol=1e-14)
    assert model.freestream == (1.0, 1.0)
    at = Local(jnp.asarray(1.0), jnp.asarray([1.0, 1.0]), jnp.asarray(flow.mu_inf))
    np.testing.assert_allclose(float(model.eddy_viscosity(at)) / flow.mu_inf, 0.009, rtol=1e-14)
    given = turbulence_model(FlowConditions(0.2, reynolds=5e6, turbulence="sst", turbulence_intensity=0.01,
                                            viscosity_ratio=10.0))
    np.testing.assert_allclose(given.k_inf, 1.5 * (0.01 * 0.2) ** 2, rtol=1e-14)
    np.testing.assert_allclose(given.k_inf / given.omega_inf / flow.mu_inf, 10.0, rtol=1e-14)
    ratio_only = turbulence_model(FlowConditions(0.2, reynolds=5e6, turbulence="sst", viscosity_ratio=0.1))
    assert ratio_only.k_inf == 9e-9
    np.testing.assert_allclose(ratio_only.k_inf / ratio_only.omega_inf / flow.mu_inf, 0.1, rtol=1e-14)


def test_the_wall_sets_omega_and_zeroes_k() -> None:
    """Face values (ghost and cell averaged): ``k = 0`` exactly, ``omega =
    60 nu / (beta_1 d^2)`` with the cell's ``nu`` (Sutherland)."""
    model = sst.SSTModel(Viscosity(MU, 198.6 / 540.0), K_INF, OMEGA_INF)
    rng = np.random.default_rng(5)
    n, gamma = 6, 1.4
    q = jnp.asarray(np.concatenate([1.0 + 0.2 * rng.random((1, n)), rng.standard_normal((2, n)),
                                    (1.0 + 0.2 * rng.random((1, n))) / gamma, 10.0 * rng.random((2, n))]))
    d = jnp.asarray(1e-6 * (1.0 + rng.random(n)))
    ghost = model.wall_ghost(q, d, gamma, 2)
    assert float(jnp.max(jnp.abs(ghost[0] + q[4]))) == 0.0
    nu = np.asarray(model.viscosity(gamma * q[3] / q[0]) / q[0])
    np.testing.assert_allclose(0.5 * np.asarray(ghost[1] + q[5]) * OMEGA_INF, 60.0 * nu / (0.075 * np.asarray(d) ** 2),
                               rtol=1e-13)


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_reverse_mode_derivatives_are_finite_on_every_branch(name) -> None:
    """Including ``k = 0`` and a uniform flow, where the square roots have
    infinite slopes: the quotients and roots of unselected branches are
    guarded."""
    model = model_of(name)

    def total(rho, phi, mu, grad_v, grad_phi, distance):
        at = Local(rho, phi, mu, grad_v, grad_phi, distance)
        mu_t = model.eddy_viscosity(at)
        return jnp.sum(model.source(at)) + mu_t / MU + jnp.sum(model.diffusion(at, mu_t)) + sum(model.blending(at))

    for point in POINTS:
        at, _ = state(point, 3)
        for candidate in (at, at._replace(grad_v=jnp.zeros((3, 3))), at._replace(grad_phi=jnp.zeros((3, 2)))):
            for g in jax.grad(total, argnums=(0, 1, 2, 3, 4, 5))(*candidate):
                assert bool(jnp.all(jnp.isfinite(g))), (point, name)


def test_negative_k_is_driven_back_and_makes_no_eddy_viscosity() -> None:
    model = model_of("sst")
    at, _ = state("log_layer", 2)
    negative = at._replace(phi=at.phi.at[0].set(-3.0))
    assert float(model.eddy_viscosity(negative)) == 0.0
    assert float(model.source(negative)[0]) > 0.0
    assert bool(jnp.all(model.source_diagonal(negative) > 0.0))
