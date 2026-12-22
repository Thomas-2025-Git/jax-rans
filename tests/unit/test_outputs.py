"""The files a run writes: CGNS volume and grid, Tecplot surface, CSV history."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jaxrans import load_case
from jaxrans.io.cgns import Zone, mesh_families, mesh_zones, write_cgns
from jaxrans.io.monitor import RunLog, equation_names, history_columns
from jaxrans.io.results import read_history, read_volume
from jaxrans.io.tecplot import TecplotZone, read_tecplot, write_tecplot
from jaxrans.mesh.cgns import read_cgns
from jaxrans.mesh.quality import cell_quality
from jaxrans.solvers.monitors import Monitors

pytest.importorskip("h5py")
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.fixture(scope="module")
def mesh():
    return load_case(EXAMPLES / "naca0012_blunt_sa").grid().mesh


def test_a_written_grid_reads_back_with_its_nodes_and_patches(mesh, tmp_path) -> None:
    path = write_cgns(tmp_path / "g.cgns", mesh_zones(mesh), cell_dim=2, physical_dim=2,
                      families=mesh_families(mesh))
    blocks = read_cgns(path)
    assert len(blocks) == len(mesh) == 3
    for block, raw in zip(mesh, blocks):
        np.testing.assert_array_equal(raw.x, np.asarray(block.x_node))
        np.testing.assert_array_equal(raw.y, np.asarray(block.y_node))
        written = sorted((d.side, d.start, d.stop, d.name) for d in raw.declared)
        expected = sorted((side, s.start, s.stop, s.patch) for side, s in block.sides.boundaries())
        assert written == expected


def test_cell_fields_are_stored_per_cell_in_index_order(tmp_path) -> None:
    x, y = np.meshgrid(np.arange(4.0), np.arange(3.0), indexing="ij")
    field = np.arange(6.0).reshape(3, 2)                      # (ni, nj) cells
    write_cgns(tmp_path / "f.cgns", [Zone("Block1", np.stack([x, y]), {"F": field})], cell_dim=2,
               physical_dim=2)
    (zone,) = read_volume(tmp_path / "f.cgns")
    np.testing.assert_array_equal(zone["F"], field)
    np.testing.assert_array_equal(zone["nodes"][0], x)


def test_the_tecplot_volume_has_a_zone_per_block_and_per_patch(mesh, tmp_path) -> None:
    """``volume.dat``: blocks with their nodes and cell values, then every
    patch as a line holding the values of the cells along it."""
    from jaxrans.io.cgns import patch_ranges
    from jaxrans.io.results import write_volume_tecplot

    fields = cell_quality(mesh)
    zones = read_tecplot(write_volume_tecplot(tmp_path / "v.dat", mesh, fields, "test"))
    patches = [(k, p) for k, block in enumerate(mesh) for p in patch_ranges(block)]
    assert len(zones) == len(mesh) + len(patches)
    for (title, data), block, q in zip(zones, mesh, fields):
        np.testing.assert_allclose(np.stack([data["X"], data["Y"]]), np.asarray(block.nodes), rtol=1e-10)
        np.testing.assert_allclose(data["Volume"], q["Volume"], rtol=1e-10)
    for (title, data), (k, (patch, _, begin, end)) in zip(zones[len(mesh):], patches):
        assert title == f"Block{k + 1} {patch}"
        n = max(e - b for b, e in zip(begin, end))
        assert data["X"].shape == (n + 1,) and data["Volume"].shape == (n,)


def test_grid_quality_flags_the_blunt_grids_growth(mesh) -> None:
    quality = cell_quality(mesh)
    assert [q["Volume"].shape for q in quality] == [(b.ni, b.nj) for b in mesh]
    assert all(q["Volume"].min() > 0 and q["MinAngle"].max() <= 90.0 + 1e-9 for q in quality)
    assert all(q["AspectRatio"].min() >= 1.0 and q["Growth"].min() >= 1.0 for q in quality)


def test_tecplot_zones_round_trip(tmp_path) -> None:
    line = TecplotZone("body 0", {"X": np.linspace(0, 1, 7), "Cp": np.sin(np.arange(7.0))})
    quads = TecplotZone("wing", {"X": np.arange(8.0), "Cp": np.array([0.5, -0.5])},
                        quads=np.array([[0, 1, 2, 3], [4, 5, 6, 7]]), nodal=("X",))
    write_tecplot(tmp_path / "s.dat", "test", [line, quads])
    (t0, d0), (t1, d1) = read_tecplot(tmp_path / "s.dat")
    assert (t0, t1) == ("body 0", "wing")
    np.testing.assert_allclose(d0["Cp"], line.data["Cp"], rtol=1e-10)
    np.testing.assert_allclose(d1["X"], np.arange(8.0))
    np.testing.assert_allclose(d1["Cp"], [0.5, -0.5])


def test_the_history_has_a_row_per_iteration_across_grids(tmp_path) -> None:
    from types import SimpleNamespace

    centres = np.stack(np.meshgrid(np.arange(3.0), np.arange(2.0), indexing="ij"))
    atlas = SimpleNamespace(grid=SimpleNamespace(centres=centres), interior=np.ones((3, 2), bool), cells=6)
    log = RunLog(tmp_path, console=None)

    def block(n, start):
        r = np.geomspace(start, start / 10, n)
        bounded = start == 1.0                  # the first block of each grid has a bounded cell
        return Monitors(r, np.stack([r, r, r, r], axis=1), 2 * r, np.full(n, 4), np.full(n, 10.0),
                        np.full(n, 0.1), np.ones(n), np.full(n, 0.3), np.full(n, 0.02), np.full(n, -0.1),
                        np.stack([2 * r, 3 * r, 4 * r, 5 * r], axis=1), np.tile([4, 1, 2, 5], (n, 1)),
                        np.full(n, 0.01 if bounded else 0.0), np.full(n, 5 if bounded else 0),
                        np.full(n, 2 if bounded else -1))

    for level in (1, 0):
        log.level(level, atlas)
        log.start(atlas, 4, 2)
        log(0, block(5, 1.0), 1.0)
        log(5, block(5, 0.1), 1.0)
    columns, rows = log.table()
    assert columns == history_columns(equation_names(4, 2), 2) and rows.shape == (20, len(columns))
    saved = read_history(tmp_path / "history.csv")
    np.testing.assert_array_equal(saved["Iteration"], np.arange(1, 21))
    np.testing.assert_array_equal(saved["Level"], [1] * 10 + [0] * 10)
    np.testing.assert_allclose(saved["Res_Max_X"], 2.0)                 # flat cell 4 of a 3 x 2 canvas
    np.testing.assert_allclose(saved["CL"], 0.3)
    np.testing.assert_allclose(saved["Res_Max_Energy_X"], 2.0)          # flat cell 5 is (2, 1)
    np.testing.assert_allclose(saved["Res_Max_Energy_Y"], 1.0)
    np.testing.assert_allclose(saved["Res_Max_MomentumY"] / saved["Res_Density"], 4.0)
    first = np.tile(np.repeat([True, False], 5), 2)
    np.testing.assert_array_equal(saved["Bound_Var"], np.where(first, 2, -1))
    np.testing.assert_allclose(saved["Bound_X"][first], 2.0)
    np.testing.assert_allclose(saved["Bound_Y"][first], 1.0)
    assert np.all(np.isnan(saved["Bound_X"][~first]))                    # nothing bounded: no location


def test_a_written_result_restarts_on_its_own_grid_only(tmp_path) -> None:
    """``read_state`` gives back the state a result was written from; another grid is refused."""
    from jaxrans import run
    from jaxrans.io.results import read_state

    small = ("case.domain.cells_airfoil=32", "case.domain.cells_normal=16", "numerical.convergence.max_iters=20")
    case = load_case(EXAMPLES / "naca0012_euler", small)
    grid = case.grid()
    result = run(case, grid)
    result.write(tmp_path / "r")
    U = read_state(tmp_path / "r", grid, case.flow.gamma)
    inside = np.asarray(grid.interior)
    np.testing.assert_allclose(np.asarray(U)[:, inside], np.asarray(result.U)[:, inside], rtol=1e-12, atol=1e-14)
    other = load_case(EXAMPLES / "naca0012_euler", small[:1] + ("case.domain.cells_normal=24",)).grid()
    with pytest.raises(ValueError, match="not the same grid"):
        read_state(tmp_path / "r", other, case.flow.gamma)


@pytest.mark.parametrize("example", ["naca0012_euler", pytest.param("main_flap_sa", marks=pytest.mark.slow)])
def test_the_largest_residual_is_placed_at_a_cell_of_the_grid(example) -> None:
    """``Res_Max_X/Y`` is the centre of a real cell: single- and multi-block canvases."""
    from jaxrans import RunLog, run

    small = (("case.domain.cells_airfoil=32", "case.domain.cells_normal=16") if example == "naca0012_euler"
             else ())
    case = load_case(EXAMPLES / example, small + ("numerical.convergence.max_iters=20",))
    grid = case.grid()
    columns, rows = run(case, grid, RunLog(console=None)).table
    where = rows[:, [columns.index("Res_Max_X"), columns.index("Res_Max_Y")]]
    centres = np.asarray(grid.grid.centres).reshape(2, -1)[:, np.asarray(grid.interior).ravel()].T
    distance = np.min(np.hypot(where[:, None, 0] - centres[None, :, 0], where[:, None, 1] - centres[None, :, 1]),
                      axis=1)
    assert distance.max() < 1e-12
