"""Derived volume fields (post/fields.py): vorticity, Q criterion, total
quantities, entropy, and the choice of the groups written."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.ndimage import minimum_filter

from jaxrans import CaseError, load_case
from jaxrans.core.state import primitive_to_conservative
from jaxrans.post.fields import VOLUME_GROUPS, volume_fields

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
SMALL_O = ("case.domain.cells_airfoil=48", "case.domain.cells_normal=24")
SMALL_C = ("case.domain.cells_airfoil=64", "case.domain.cells_wake=16", "case.domain.cells_normal=24")
OMEGA, SHEAR = 0.004, 0.0023          # subsonic out to the far field, 100 chords away
DERIVED = ("vorticity", "q_criterion")


def state(grid, gamma: float, velocity) -> jnp.ndarray:
    """Conservative canvas of unit density and ``p = 1/gamma`` with
    ``velocity(centres)`` (``(components, *canvas)``), SA rows at 3."""
    centres = np.asarray(grid.grid.centres)
    V = np.asarray(velocity(centres))
    ones = np.ones(centres.shape[1:])
    U = primitive_to_conservative(jnp.asarray(ones), jnp.asarray(V), jnp.asarray(ones / gamma), gamma)
    return U


def rotation(centres):
    """Solid-body rotation about z, ``u = -omega y, v = omega x``."""
    return np.stack([-OMEGA * centres[1], OMEGA * centres[0]])


def rotation_and_shear(centres):
    """The rotation plus a spanwise ``w = c x``: vorticity ``(0, -c, 2 omega)``,
    Q still ``omega^2`` (``dw/dx`` meets ``du/dz = 0``)."""
    if centres.shape[0] == 3:
        x, y = centres[0], centres[1]
    else:
        x, y = centres
    return np.stack([-OMEGA * y, OMEGA * x, SHEAR * x])


def deep_cells(grid) -> list[np.ndarray]:
    """Per block, the cells whose 3^d neighbours are all block cells: their
    face gradients read no boundary condition's ghost."""
    deep = minimum_filter(np.asarray(grid.interior).astype(np.int8), size=3, mode="constant", cval=0) > 0
    return [deep[tuple(w)] for w in grid.windows]


def interior_values(fields, masks, name):
    return np.concatenate([f[name][m] for f, m in zip(fields, masks)])


@pytest.fixture(scope="module")
def o_grid_case():
    case = load_case(EXAMPLES / "naca0012_euler", SMALL_O)
    return case, case.grid()


def test_solid_body_rotation_has_vorticity_2_omega_and_q_omega_squared(o_grid_case) -> None:
    """A linear field: the viscous gradient operator, averaged to cells, is
    exact for it, so the interior holds the exact values."""
    case, grid = o_grid_case
    U = state(grid, case.flow.gamma, rotation)
    fields = volume_fields(case, grid, U, groups=DERIVED)
    masks = deep_cells(grid)
    assert sum(m.sum() for m in masks) > 0.8 * grid.cells
    np.testing.assert_allclose(interior_values(fields, masks, "Vorticity"), 2.0 * OMEGA, rtol=1e-10)
    np.testing.assert_allclose(interior_values(fields, masks, "QCriterion"), OMEGA ** 2, rtol=1e-9)
    assert all(np.isfinite(f["Vorticity"]).all() and np.isfinite(f["QCriterion"]).all() for f in fields)


def test_a_uniform_stream_has_no_vorticity_and_the_freestream_total_quantities(o_grid_case) -> None:
    case, grid = o_grid_case
    gamma, M = case.flow.gamma, case.flow.mach
    alpha = np.radians(case.flow.alpha_deg)
    U = state(grid, gamma, lambda c: np.stack([M * np.cos(alpha) + 0 * c[0], M * np.sin(alpha) + 0 * c[0]]))
    fields = volume_fields(case, grid, U)
    masks = deep_cells(grid)
    assert np.abs(interior_values(fields, masks, "Vorticity")).max() < 1e-12
    assert np.abs(interior_values(fields, masks, "QCriterion")).max() < 1e-12
    p0 = (1.0 / gamma) * (1.0 + 0.5 * (gamma - 1.0) * M ** 2) ** (gamma / (gamma - 1.0))
    every = [np.ones_like(m) for m in masks]
    np.testing.assert_allclose(interior_values(fields, every, "TotalPressure"), p0, rtol=1e-13)
    np.testing.assert_allclose(interior_values(fields, every, "TotalTemperature"),
                               1.0 + 0.5 * (gamma - 1.0) * M ** 2, rtol=1e-13)
    np.testing.assert_allclose(interior_values(fields, every, "VelocityMagnitude"), M, rtol=1e-13)
    assert np.abs(interior_values(fields, every, "CoefTotalPressure")).max() < 1e-12
    assert np.abs(interior_values(fields, every, "Entropy")).max() < 1e-13


def test_total_quantities_follow_the_isentropic_relations(o_grid_case) -> None:
    """Any state: ``p0 = p (1 + (gamma-1)/2 M^2)^(gamma/(gamma-1))``,
    ``T0 = T (1 + (gamma-1)/2 M^2)``, entropy ``ln((p/p_inf)(rho_inf/rho)^gamma)``."""
    case, grid = o_grid_case
    gamma = case.flow.gamma
    rng = np.random.default_rng(0)
    shape = grid.shape
    rho = 1.0 + 0.2 * rng.random(shape)
    V = 0.8 * rng.random((2,) + shape) - 0.2
    p = (1.0 + 0.3 * rng.random(shape)) / gamma
    U = primitive_to_conservative(jnp.asarray(rho), jnp.asarray(V), jnp.asarray(p), gamma)
    (f,) = volume_fields(case, grid, U, groups=("flow", "total"))[:1]
    factor = 1.0 + 0.5 * (gamma - 1.0) * f["Mach"] ** 2
    np.testing.assert_allclose(f["TotalPressure"], f["Pressure"] * factor ** (gamma / (gamma - 1.0)), rtol=1e-12)
    np.testing.assert_allclose(f["TotalTemperature"], f["Temperature"] * factor, rtol=1e-12)
    np.testing.assert_allclose(f["Entropy"], np.log(gamma * f["Pressure"] / f["Density"] ** gamma), atol=1e-13)
    p0_inf = (1.0 / gamma) * (1.0 + 0.5 * (gamma - 1.0) * case.flow.mach ** 2) ** (gamma / (gamma - 1.0))
    np.testing.assert_allclose(f["CoefTotalPressure"], (f["TotalPressure"] - p0_inf) / (0.5 * case.flow.mach ** 2),
                               rtol=1e-11, atol=1e-12)


def test_a_swept_case_writes_the_vorticity_vector() -> None:
    """2.5D: three velocity components on a 2D grid, nothing varies along the span."""
    case = load_case(EXAMPLES / "rae2822_swept_sa", SMALL_C)
    grid = case.grid()
    U = state(grid, case.flow.gamma, rotation_and_shear)
    U = jnp.concatenate([U, 3.0 * U[:1]])                       # nu~ / nu_inf = 3
    fields = volume_fields(case, grid, U, groups=DERIVED)
    masks = deep_cells(grid)
    assert "Vorticity" not in fields[0]
    for name, value in (("VorticityX", 0.0), ("VorticityY", -SHEAR), ("VorticityZ", 2.0 * OMEGA)):
        np.testing.assert_allclose(interior_values(fields, masks, name), value, atol=1e-10)
    np.testing.assert_allclose(interior_values(fields, masks, "VorticityMagnitude"),
                               np.hypot(SHEAR, 2.0 * OMEGA), rtol=1e-10)
    np.testing.assert_allclose(interior_values(fields, masks, "QCriterion"), OMEGA ** 2, rtol=1e-9)


def test_a_3d_case_writes_the_vector_fields(tmp_path) -> None:
    """The ONERA M6 sample grid: the vorticity vector and Q, exact inside,
    written to and read back from ``volume.cgns``."""
    from jaxrans.io.results import read_volume, write_volume

    case = load_case(EXAMPLES / "onera_m6_sa")
    grid = case.grid()
    U = state(grid, case.flow.gamma, rotation_and_shear)
    U = jnp.concatenate([U, 3.0 * U[:1]])
    fields = volume_fields(case, grid, U, groups=("flow", "vorticity", "q_criterion"))
    masks = deep_cells(grid)
    assert sum(m.sum() for m in masks) > 0.5 * grid.cells
    for name, value in (("VorticityX", 0.0), ("VorticityY", -SHEAR), ("VorticityZ", 2.0 * OMEGA)):
        np.testing.assert_allclose(interior_values(fields, masks, name), value, atol=1e-9)
    np.testing.assert_allclose(interior_values(fields, masks, "QCriterion"), OMEGA ** 2, rtol=1e-8)
    write_volume(tmp_path / "v.cgns", grid.mesh, fields, case.flow, "m6")
    (zone,) = read_volume(tmp_path / "v.cgns")
    for name in ("VorticityX", "VorticityY", "VorticityZ", "VorticityMagnitude", "QCriterion", "VelocityZ"):
        np.testing.assert_array_equal(zone[name], fields[0][name])


def test_the_chosen_groups_are_written_and_the_state_restarts(tmp_path) -> None:
    from jaxrans import run
    from jaxrans.io.results import read_state, read_volume

    case = load_case(EXAMPLES / "naca0012_euler", SMALL_O + ("numerical.convergence.max_iters=10",
                                                             'case.output.volume_fields=["vorticity"]'))
    assert case.volume_fields == ("vorticity",)
    grid = case.grid()
    result = run(case, grid)
    result.write(tmp_path / "chosen")
    (zone,) = read_volume(tmp_path / "chosen" / "volume.cgns")
    assert set(zone) - {"name", "nodes"} == {"Density", "VelocityX", "VelocityY", "Pressure", "Vorticity"}
    inside = np.asarray(grid.interior)
    U = read_state(tmp_path / "chosen", grid, case.flow.gamma)
    np.testing.assert_allclose(np.asarray(U)[:, inside], np.asarray(result.U)[:, inside], rtol=1e-12, atol=1e-14)

    default = dataclasses.replace(result, case=dataclasses.replace(case, volume_fields=tuple(VOLUME_GROUPS)))
    default.write(tmp_path / "all")
    (zone,) = read_volume(tmp_path / "all" / "volume.cgns")
    assert {"Temperature", "Mach", "CoefPressure", "Res_Density", "TotalPressure", "Vorticity",
            "QCriterion"} <= set(zone)


def test_an_unknown_group_is_refused() -> None:
    with pytest.raises(CaseError, match="volume field group"):
        load_case(EXAMPLES / "naca0012_euler", SMALL_O + ('case.output.volume_fields=["vortex"]',))


def test_the_default_keeps_every_field_its_name_and_its_order() -> None:
    """The fields written before the groups existed come first, as before;
    the new ones follow."""
    from jaxrans.post.fields import residual_and_distance

    sa = ("case.freestream.reynolds=1000000.0", "case.turbulence.model=sa_noft2",
          'case.boundary_conditions.wall={"type": "no_slip_wall"}')
    case = load_case(EXAMPLES / "naca0012_euler", SMALL_O + sa)
    assert case.volume_fields == tuple(VOLUME_GROUPS)
    grid = case.grid()
    U = state(grid, case.flow.gamma, lambda c: np.stack([0.8 + 0 * c[0], 0 * c[0]]))
    U = jnp.concatenate([U, 3.0 * U[:1]])
    residual, distance = residual_and_distance(case, grid, U)
    names = list(volume_fields(case, grid, U, residual, distance)[0])
    before = ["Density", "VelocityX", "VelocityY", "Pressure", "Temperature", "Mach", "CoefPressure",
              "NuTildeRatio", "ViscosityEddyRatio", "WallDistance", "Res_Density", "Res_MomentumX",
              "Res_MomentumY", "Res_Energy", "Res_NuTilde"]
    new = ["VelocityMagnitude", "TotalPressure", "CoefTotalPressure", "TotalTemperature", "Entropy",
           "Vorticity", "QCriterion"]
    assert names == before + new
