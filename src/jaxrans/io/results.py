"""A result directory: what a run writes, and reading it back.

    volume.cgns    grid, boundary patches and cell fields (post/fields.py), every block;
                   time-accurate with ``unsteady.average_from``: ``Mean_*`` and ``RMS_*`` fields too
    surface.dat    wall distributions, one Tecplot zone per body
    volume.dat     optional (``tecplot=True``): volume.cgns as a Tecplot ASCII file
    history.csv    one row per iteration (io/monitor.py); time-accurate: one per physical step
    volume_t<step>.cgns  time-accurate, every ``unsteady.save_interval`` steps: the fields then
    restart.cgns   time-accurate: the last two states, conservative, for an exact continuation
    summary.json   forces, convergence, timing, the case as run, provenance

``restart.cgns`` exists because ``volume.cgns`` cannot continue a
time-accurate march exactly: it holds the last state only, as primitive
fields whose conversion back to the conservative state is not bitwise. It
holds the conservative rows themselves (CGNS SIDS names, ``Density``,
``MomentumX``, ..., ``EnergyStagnationDensity``) of ``U^n`` and, with the
suffix ``Previous``, of ``U^n-1``, written by the same CGNS writer (float64,
``R8``) on the same zones; the scalars of the march (step, times, time
steps, CFL) are in ``summary.json`` under ``time.restart``. The steady
restart path (``read_state``) is unchanged and does not read it.
    log.txt        the console lines (written by the command line)

A sweep writes one such directory per point, and ``sweep.csv`` beside them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .cgns import mesh_families, mesh_zones, patch_ranges, write_cgns
from .output import _jsonable, environment_record, git_revision
from .tecplot import TecplotZone, read_tecplot, write_tecplot

VOLUME, SURFACE, HISTORY, SUMMARY = "volume.cgns", "surface.dat", "history.csv", "summary.json"
VOLUME_TECPLOT, RESTART = "volume.dat", "restart.cgns"
PREVIOUS = "Previous"
"""Suffix of the fields of ``U^n-1`` in ``restart.cgns``."""
MEAN, M2, RMS = "Mean_", "M2_", "RMS_"
"""Prefixes of the time statistics: ``volume.cgns`` holds ``Mean_`` and
``RMS_`` fields, ``restart.cgns`` the running ``Mean_`` and ``M2_``."""

SURFACE_NAMES = {"x": "X", "y": "Y", "z": "Z", "x_streamwise": "X_Streamwise", "cp": "CoefPressure",
                 "p": "Pressure", "cf": "CoefFriction", "cf_x": "CoefFrictionX", "cf_y": "CoefFrictionY",
                 "cf_z": "CoefFrictionZ", "tau_w": "WallShear", "y_plus": "YPlus",
                 "block": "Block", "i": "I", "k": "K"}
"""Column names of ``surface.dat`` for the keys of ``post.fields.wall_fields``."""


def write_volume(path: Path, mesh, fields: list[dict[str, np.ndarray]], flow, title: str) -> Path:
    reference = {"Mach": flow.mach, "AngleOfAttack": flow.alpha_deg, "SpecificHeatRatio": flow.gamma}
    if not flow.inviscid:
        reference["Reynolds"] = flow.reynolds
    if getattr(flow, "swept", False):
        reference["SweepAngle"] = flow.sweep_deg
    dim = np.asarray(mesh[0].nodes).shape[0]
    return write_cgns(path, mesh_zones(mesh, fields), cell_dim=dim, physical_dim=dim,
                      families=mesh_families(mesh), reference=reference, description=title)


def write_volume_tecplot(path: Path, mesh, fields: list[dict[str, np.ndarray]], title: str) -> Path:
    """The grid and cell ``fields`` as a Tecplot ASCII file: an ordered zone
    per block (nodes ``X``, ``Y`` [, ``Z``], fields cell-centred), then a zone
    per boundary patch of every block (a line in 2D, a surface in 3D)
    carrying the values of the cells along it."""
    axes = "XYZ"[:np.asarray(mesh[0].nodes).shape[0]]
    zones = []
    for k, (block, cell_fields) in enumerate(zip(mesh, fields)):
        nodes = np.asarray(block.nodes)
        zones.append(TecplotZone(f"Block{k + 1}", {**dict(zip(axes, nodes)), **cell_fields}, nodal=tuple(axes)))
    for k, (block, cell_fields) in enumerate(zip(mesh, fields)):
        nodes = np.asarray(block.nodes)
        for patch, _, begin, end in patch_ranges(block):
            flat = next(a for a, (b, e) in enumerate(zip(begin, end)) if b == e)
            at = tuple(slice(b - 1, e) for b, e in zip(begin, end))
            cells = tuple((0 if b == 1 else b - 2) if a == flat else slice(b - 1, e - 1)
                          for a, (b, e) in enumerate(zip(begin, end)))
            data = {c: np.squeeze(x[at], axis=flat) for c, x in zip(axes, nodes)}
            data.update({name: np.asarray(v)[cells] for name, v in cell_fields.items()})
            zones.append(TecplotZone(f"Block{k + 1} {patch}", data, nodal=tuple(axes)))
    return write_tecplot(path, title, zones)


def write_surface(path: Path, wall: dict[str, np.ndarray], faces, title: str) -> Path:
    """2D: an ordered zone per body, one point per wall face (its midpoint).
    3D: a quadrilateral zone per body, the face corners as nodes."""
    body = np.asarray(faces.body)
    zones = []
    for b in np.unique(body):
        pick = body == b
        if hasattr(faces, "corners"):
            corners = np.asarray(faces.corners)[pick]                      # (n, 4, 3)
            data = {c: corners[:, :, k].ravel() for k, c in enumerate("XYZ")}
            data.update({SURFACE_NAMES[k]: np.asarray(v)[pick] for k, v in wall.items()
                         if k in SURFACE_NAMES and k not in ("x", "y", "z")})
            quads = np.arange(4 * pick.sum()).reshape(-1, 4)
            zones.append(TecplotZone(f"body {int(b)}", data, quads, nodal=("X", "Y", "Z")))
        else:
            data = {SURFACE_NAMES[k]: np.asarray(v)[pick] for k, v in wall.items() if k in SURFACE_NAMES}
            zones.append(TecplotZone(f"body {int(b)}", data))
    return write_tecplot(path, title, zones)


def snapshot_name(step: int) -> str:
    """The volume file of a time-accurate run's snapshot at ``step``: numbered,
    so ParaView opens the snapshots of a directory as one time series."""
    return f"volume_t{step:07d}.cgns"


def write_time_history(path: Path, columns: dict[str, np.ndarray], append: bool = False) -> Path:
    """A time-accurate run's ``history.csv``, one row per physical step, the
    columns as named (integers stay integers); ``append`` adds rows to the
    file a previous call began, so an interrupted run keeps its history."""
    values = [np.asarray(v) for v in columns.values()]
    formats = ["%d" if np.issubdtype(v.dtype, np.integer) else "%.12e" for v in values]
    with open(path, "a" if append else "w") as out:
        if not append:
            out.write(",".join(columns) + "\n")
        np.savetxt(out, np.column_stack([v.astype(np.float64) for v in values]), delimiter=",", fmt=formats)
    return path


def write_summary(path: Path, record: dict[str, Any]) -> Path:
    payload = {**record, "provenance": {"git": git_revision(), "environment": environment_record()}}
    path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=False, default=float))
    return path


@dataclass(frozen=True)
class SavedResult:
    """A result directory read back: ``summary`` (dict), ``history`` (column
    name -> array), ``surface`` (one dict per body zone) and the path of
    ``volume.cgns`` (read with ``read_volume``)."""

    directory: Path
    summary: dict
    history: dict[str, np.ndarray]
    surface: list[dict[str, np.ndarray]]

    @property
    def volume(self) -> Path:
        return self.directory / VOLUME

    @property
    def restart(self) -> Path:
        """``restart.cgns`` (time-accurate results; read with ``read_restart``)."""
        return self.directory / RESTART


def read_history(path: str | Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
    return {name: np.asarray(data[name]) for name in data.dtype.names}


def read_surface(path: str | Path) -> dict[str, np.ndarray]:
    """``surface.dat`` as one table, a row per wall face, bodies one after the
    other with a ``Body`` column; 3D faces at the mean of their corners."""
    tables = []
    for body, (_, zone) in enumerate(read_tecplot(path)):
        n = min(len(v) for v in zone.values())
        table = {}
        for name, values in zone.items():
            values = np.asarray(values).ravel()
            table[name] = values.reshape(n, -1).mean(axis=1) if len(values) != n else values
        table["Body"] = np.full(n, float(body))
        tables.append(table)
    return {name: np.concatenate([t[name] for t in tables]) for name in tables[0]}


def load_result(directory: str | Path) -> SavedResult:
    directory = Path(directory)
    return SavedResult(directory, json.loads((directory / SUMMARY).read_text()),
                       read_history(directory / HISTORY),
                       [data for _, data in read_tecplot(directory / SURFACE)])


def read_volume(path: str | Path) -> list[dict[str, np.ndarray]]:
    """Per zone of a ``volume.cgns``: ``nodes`` ``(dim, *node shape)`` and its cell fields by name."""
    import h5py

    out = []
    with h5py.File(path, "r") as f:
        base = f["Base"]
        for name in base:
            zone = base[name]
            if zone.attrs.get("label", b"").strip(b"\0") != b"Zone_t":
                continue
            coords = zone["GridCoordinates"]
            nodes = np.stack([coords[f"Coordinate{c}"][" data"][()].T for c in "XYZ" if f"Coordinate{c}" in coords])
            fields = {}
            if "FlowSolution" in zone:
                for k in zone["FlowSolution"]:
                    if k != "GridLocation":
                        fields[k] = zone["FlowSolution"][k][" data"][()].T
            out.append({"name": name, "nodes": nodes, **fields})
    return out


def _zones_on(path: Path, grid) -> list[dict[str, np.ndarray]]:
    """``read_volume(path)``, refused unless on ``grid`` (same blocks, shapes and nodes)."""
    directory = path.parent
    zones = read_volume(path)
    if len(zones) != len(grid.mesh):
        raise ValueError(f"{directory}: {len(zones)} block(s), the case's grid has {len(grid.mesh)}")
    for zone, block in zip(zones, grid.mesh):
        nodes = np.asarray(block.nodes)
        if zone["nodes"].shape != nodes.shape:
            raise ValueError(f"{directory}: block {zone['name']} has nodes {zone['nodes'].shape[1:]}, the case's "
                             f"grid {nodes.shape[1:]}: not the same grid")
        if np.abs(zone["nodes"] - nodes).max() > 1e-9 * max(1.0, np.abs(nodes).max()):
            raise ValueError(f"{directory}: block {zone['name']} has other node positions: not the same grid")
    return zones


def read_state(directory: str | Path, grid, gamma: float) -> np.ndarray:
    """The conservative state of a written result on ``grid``'s canvas, to
    restart from (``simulation.run(initial=...)``): the result must be on the
    same grid (same blocks, shapes and nodes)."""
    import jax.numpy as jnp

    blocks = []
    for zone in _zones_on(Path(directory) / VOLUME, grid):
        rho = zone["Density"]
        velocity = [zone[f"Velocity{c}"] for c in "XYZ" if f"Velocity{c}" in zone]
        p = zone["Pressure"]
        energy = p / (gamma - 1.0) + 0.5 * rho * sum(v * v for v in velocity)
        rows = [rho, *(rho * v for v in velocity), energy]
        if "NuTildeRatio" in zone:
            rows.append(rho * zone["NuTildeRatio"])
        blocks.append(jnp.asarray(np.stack(rows)))
    return grid.pack(blocks, 1.0)


def conservative_names(rows: int, dim: int) -> list[str]:
    """CGNS SIDS names of the conservative rows; a turbulence model's rows,
    which the SIDS do not name as the solver stores them, by number."""
    flow = ["Density", *(f"Momentum{c}" for c in "XYZ"[:dim]), "EnergyStagnationDensity"]
    return flow + [f"TurbulenceRow{k + 1}" for k in range(rows - len(flow))]


def write_restart(path: Path, grid, U, U_previous, title: str, statistics=None) -> Path:
    """``restart.cgns``: the conservative rows of ``U`` and ``U_previous``
    (canvases of ``grid``) per block, as the solver holds them; with
    ``statistics`` (``{name: (mean, m2)}``, canvases), the running sums of the
    time averages as ``Mean_<name>`` and ``M2_<name>``."""
    names = conservative_names(np.shape(U)[0], grid.dim)
    fields = [{**dict(zip(names, np.asarray(now))), **{n + PREVIOUS: v for n, v in zip(names, np.asarray(before))}}
              for now, before in zip(grid.unpack(U), grid.unpack(U_previous))]
    for name, (mean, m2) in (statistics or {}).items():
        for block, m, s2 in zip(fields, grid.unpack(np.asarray(mean)), grid.unpack(np.asarray(m2))):
            block[f"{MEAN}{name}"], block[f"{M2}{name}"] = np.asarray(m), np.asarray(s2)
    return write_cgns(path, mesh_zones(grid.mesh, fields), cell_dim=grid.dim, physical_dim=grid.dim,
                      families=mesh_families(grid.mesh), description=title)


@dataclass(frozen=True)
class Restart:
    """What continues a time-accurate march exactly (``simulation.run_unsteady
    (restart=...)``): the last two states on the canvas of a grid (``U``,
    ``U_previous``; their physical cells only are meant, the rest is filled
    by the caller), the ``step`` reached, its ``time`` (convective), the time
    steps (``time_step`` convective, ``time_step_code`` in the solver's unit)
    and the ``cfl`` the inner iteration had reached. With time averages, their
    running sums: ``samples``, ``mean`` and ``m2`` (``(fields, *canvas)``, the
    fields in the order written) and the ``average_from`` they were taken
    with; ``None`` without."""

    directory: Path
    U: Any
    U_previous: Any
    step: int
    time: float
    time_step: float
    time_step_code: float
    cfl: float
    samples: Any = None
    mean: Any = None
    m2: Any = None
    average_from: float | None = None


def read_restart(directory: str | Path, grid) -> Restart | None:
    """The ``Restart`` a time-accurate result directory holds on ``grid``,
    ``None`` when it holds none (a steady result, or one written before
    ``restart.cgns`` existed). A result on another grid is refused."""
    import jax.numpy as jnp

    directory = Path(directory)
    summary = json.loads((directory / SUMMARY).read_text()) if (directory / SUMMARY).exists() else {}
    record = (summary.get("time") or {}).get("restart")
    if record is None or not (directory / RESTART).exists():
        return None
    zones = _zones_on(directory / RESTART, grid)
    fields = [name for name in zones[0] if name not in ("name", "nodes")]
    rows = sum(1 for name in fields if "_" not in name and not name.endswith(PREVIOUS))
    names = conservative_names(rows, grid.dim)

    def stacked(names: list[str]):
        return grid.pack([jnp.asarray(np.stack([zone[n] for n in names])) for zone in zones], 1.0)

    averaged = [name[len(MEAN):] for name in fields if name.startswith(MEAN)]
    statistics = {} if not averaged or "samples" not in record else {
        "samples": float(record["samples"]), "mean": stacked([MEAN + n for n in averaged]),
        "m2": stacked([M2 + n for n in averaged]), "average_from": record.get("average_from")}
    return Restart(directory, stacked(names), stacked([n + PREVIOUS for n in names]), int(record["step"]),
                   float(record["time"]), float(record["time_step"]), float(record["time_step_code"]),
                   float(record["cfl"]), **statistics)


def config_record(case) -> dict[str, Any]:
    return {"flow": asdict(case.flow), "numerics": asdict(case.numerics), "implicit": asdict(case.implicit)}
