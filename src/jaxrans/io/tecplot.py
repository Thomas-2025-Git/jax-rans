"""Tecplot ASCII files: ordered zones (curves, structured surfaces) and
quadrilateral surface zones, block-packed. Tecplot and ParaView read them.

Reference: Tecplot 360 Data Format Guide, ASCII data files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class TecplotZone:
    """``data`` by variable name. Ordered (``quads`` None): without
    ``nodal``, every array of the zone's shape (I[, J[, K]]); with it, the
    ``nodal`` variables of the node shape, the others one smaller along each
    axis, per cell (``CELLCENTERED``). Quadrilateral: ``nodal`` variables per
    node ``(n_nodes,)``, the others per element, ``quads`` ``(n, 4)``
    0-based node indices."""

    title: str
    data: dict[str, np.ndarray]
    quads: np.ndarray | None = None
    nodal: tuple[str, ...] = field(default=())


def _block(values: np.ndarray) -> str:
    flat = np.asarray(values, dtype=np.float64).ravel(order="F")
    lines = [" ".join(f"{v:.10e}" for v in flat[k:k + 5]) for k in range(0, flat.size, 5)]
    return "\n".join(lines) + "\n"


def write_tecplot(path: str | Path, title: str, zones: list[TecplotZone]) -> Path:
    """One file; every zone has the same variables, in the first zone's order."""
    path = Path(path)
    variables = list(zones[0].data)
    with open(path, "w") as f:
        f.write(f'TITLE = "{title}"\n')
        f.write("VARIABLES = " + " ".join(f'"{v}"' for v in variables) + "\n")
        for zone in zones:
            cell = [k + 1 for k, v in enumerate(variables) if zone.nodal and v not in zone.nodal]
            location = f", VARLOCATION=([{','.join(map(str, cell))}]=CELLCENTERED)" if cell else ""
            if zone.quads is None:
                shape = np.shape(zone.data[zone.nodal[0] if zone.nodal else variables[0]])
                sizes = ", ".join(f"{a}={n}" for a, n in zip("IJK", shape))
                f.write(f'ZONE T="{zone.title}", {sizes}, DATAPACKING=BLOCK{location}\n')
            else:
                n_nodes = len(zone.data[zone.nodal[0]])
                f.write(f'ZONE T="{zone.title}", NODES={n_nodes}, ELEMENTS={len(zone.quads)}, '
                        f"DATAPACKING=BLOCK, ZONETYPE=FEQUADRILATERAL{location}\n")
            for v in variables:
                f.write(_block(zone.data[v]))
            if zone.quads is not None:
                np.savetxt(f, np.asarray(zone.quads) + 1, fmt="%d")
    return path


def read_tecplot(path: str | Path) -> list[tuple[str, dict[str, np.ndarray]]]:
    """``(title, data)`` of every zone of a file ``write_tecplot`` wrote
    (ordered zones as 1D or 2D arrays; quadrilateral zones' values flat)."""
    text = Path(path).read_text().splitlines()
    variables = next(line for line in text if line.startswith("VARIABLES")).split("=", 1)[1]
    variables = [v.strip('"') for v in variables.split()]
    zones, k = [], 0
    while k < len(text):
        line = text[k]
        if not line.startswith("ZONE"):
            k += 1
            continue
        title = line.split('T="', 1)[1].split('"', 1)[0]
        spec = dict(item.strip().split("=", 1) for item in line.split('"', 2)[2].split(",") if "=" in item
                    and not item.strip().startswith("VARLOCATION") and "]" not in item)
        k += 1
        numbers = []
        cell = set()
        if "VARLOCATION" in line:
            inside = line.split("VARLOCATION=([", 1)[1].split("]", 1)[0]
            cell = {int(v) - 1 for v in inside.split(",")}
        if "NODES" in spec:
            n_nodes, n_el = int(spec["NODES"]), int(spec["ELEMENTS"])
            sizes = [n_el if j in cell else n_nodes for j in range(len(variables))]
        else:
            shape = tuple(int(spec[a]) for a in "IJK" if a in spec)
            cells = tuple(max(n - 1, 1) for n in shape)
            shapes = [cells if j in cell else shape for j in range(len(variables))]
            sizes = [int(np.prod(s)) for s in shapes]
        need = sum(sizes)
        while len(numbers) < need:
            numbers.extend(float(v) for v in text[k].split())
            k += 1
        data, at = {}, 0
        for j, (v, n) in enumerate(zip(variables, sizes)):
            values = np.asarray(numbers[at:at + n])
            data[v] = values if "NODES" in spec else values.reshape(shapes[j], order="F")
            at += n
        zones.append((title, data))
    return zones
