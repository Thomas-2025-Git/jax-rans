#!/usr/bin/env python3
"""Figures of a DPW-5 CRM wing-body result, the half model mirrored about
the symmetry plane:

* ``readme_dpw.png`` (the README's front figure): the wall coloured by Cp
  with isobars, and streamlines through the volume solution, over the wing
  and off its tip;
* ``dpw_cf.png``: the wall coloured by the skin-friction magnitude |Cf|.

User post-processing, not part of the library: reads only the files a run
writes (``volume.cgns``, ``surface.dat``). Needs pyvista.

    python scripts/plot_readme_dpw.py RESULT_DIR [--out docs/figures]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CP_CMAP = "RdYlBu_r"                      # suction blue, stagnation red: as the M6 figure
CF_CMAP = "YlGnBu_r"                      # low friction deep blue, high pale: the shock's foot a dark band
STREAMLINES = "#d6e6ff"                   # white-blue, apart from every colour of the Cp map
BACKGROUND = ("#0b0e14", "#1b2130")       # bottom, top


def volume_mesh(path: Path):
    """Every block of ``volume.cgns`` as one grid, its cell fields moved to the
    nodes, with the velocity as the vector ``V``."""
    import pyvista as pv
    from jaxrans.io.results import read_volume

    blocks = pv.MultiBlock()
    for zone in read_volume(path):
        x, y, z = zone["nodes"]
        grid = pv.StructuredGrid(x, y, z)
        for name in ("VelocityX", "VelocityY", "VelocityZ", "Mach"):
            grid.cell_data[name] = np.asarray(zone[name]).ravel(order="F")
        blocks.append(grid)
    mesh = blocks.combine(merge_points=True).cell_data_to_point_data()
    mesh.point_data["V"] = np.column_stack([mesh.point_data[f"Velocity{c}"] for c in "XYZ"])
    mesh.set_active_vectors("V")
    return mesh


def wall_mesh(path: Path):
    """The wall faces of ``surface.dat`` as one surface, Cp and |Cf| at its nodes."""
    import pyvista as pv
    from jaxrans.io.tecplot import read_tecplot

    pieces = []
    for _, zone in read_tecplot(path):
        corners = np.column_stack([np.asarray(zone[c]).ravel() for c in "XYZ"])
        n = len(corners) // 4
        faces = np.hstack([np.full((n, 1), 4), np.arange(4 * n).reshape(n, 4)]).ravel()
        piece = pv.PolyData(corners, faces)
        piece.cell_data["Cp"] = np.asarray(zone["CoefPressure"]).ravel()[:n]
        piece.cell_data["Cf"] = np.sqrt(sum(np.asarray(zone[f"CoefFriction{c}"]).ravel()[:n] ** 2 for c in "XYZ"))
        pieces.append(piece)
    wall = pieces[0].merge(pieces[1:]) if len(pieces) > 1 else pieces[0]
    return wall.clean(tolerance=1e-9).cell_data_to_point_data()


def seeds(wall):
    """Two sets of seeds: a ring round the tip edge over its rear half (the
    flow that rolls up into the tip vortex) and a spanwise rake ahead of and
    just above the wing (the flow over it, through the shock)."""
    import pyvista as pv

    b = wall.bounds                                     # x0 x1 y0 y1 z0 z1
    pts = np.asarray(wall.points)
    tip = pts[pts[:, 1] > b[3] - 0.01 * (b[3] - b[2])]
    le, te = tip[np.argmin(tip[:, 0])], tip[np.argmax(tip[:, 0])]
    ring = []
    for f in np.linspace(0.45, 0.95, 6):                # stations along the tip chord
        centre = le + f * (te - le)
        for t in np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False):
            ring.append(centre + 0.06 * np.array([0.0, np.cos(t), np.sin(t)]))
    wing = pts[pts[:, 1] > 0.15 * b[3]]                 # outboard of the body
    rake = []
    for yi in np.linspace(0.9, 0.92 * b[3], 16):
        near = wing[np.argsort(np.abs(wing[:, 1] - yi))[:200]]
        lead = near[np.argmin(near[:, 0])]
        rake.append(lead + [-0.5, 0.0, 0.025])
    return pv.PolyData(np.array(ring)), pv.PolyData(np.array(rake))


def mirror(mesh):
    """``mesh``'s mirror image about the symmetry plane ``y = 0``, without
    stored normals (a reflection would leave them pointing the wrong way;
    the renderer recomputes them)."""
    image = mesh.reflect((0, 1, 0), point=(0, 0, 0))
    for name in [n for n in image.point_data.keys() if "Normals" in n]:     # also a tube's TubeNormals
        image.point_data.pop(name)
    return image


def plotter(size):
    import pyvista as pv

    pv.OFF_SCREEN = True
    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background(BACKGROUND[0], top=BACKGROUND[1])
    return p


def bar(title: str, fmt: str) -> dict:
    return dict(title=title, color="white", position_x=0.06, position_y=0.05, width=0.28, height=0.035,
                label_font_size=13, title_font_size=15, fmt=fmt, n_labels=5)


def pressure_figure(volume, wall, size, out: Path) -> None:
    """Cp on both sides with isobars, streamlines on both sides."""
    lines = []
    for source in seeds(wall):
        sl = volume.streamlines_from_source(source, vectors="V", integration_direction="forward",
                                            max_time=14.0, initial_step_length=0.1,
                                            terminal_speed=1e-4, max_steps=4000)
        if sl.n_points:
            lines.append(sl.tube(radius=0.008, n_sides=8))
    isobars = wall.contour(np.arange(-1.0, 1.01, 0.1), scalars="Cp")
    p = plotter(size)
    for side in (lambda m: m.copy(), mirror):
        p.add_mesh(side(wall), scalars="Cp", cmap=CP_CMAP, clim=(-1.0, 1.0), smooth_shading=True,
                   specular=0.3, scalar_bar_args=bar("Cp", "%.1f"))
        p.add_mesh(side(isobars), color="#1a1a1a", line_width=1.2, opacity=0.55)
        for sl in lines:
            p.add_mesh(side(sl), color=STREAMLINES, smooth_shading=True, specular=0.4, opacity=0.9)
    # Ahead of the nose, below the wing's plane on one side: both upper surfaces and the wake.
    p.camera_position = [(-6.5, -9.5, 7.5), (5.5, 0.0, 0.6), (0.28, 0.25, 0.93)]
    p.camera.zoom(1.35)
    p.screenshot(str(out))
    print(f"written {out}")


def friction_figure(wall, size, out: Path) -> None:
    """|Cf| on both sides."""
    p = plotter(size)
    for side in (lambda m: m.copy(), mirror):
        p.add_mesh(side(wall), scalars="Cf", cmap=CF_CMAP, clim=(0.0, 0.006), smooth_shading=True,
                   specular=0.3, scalar_bar_args=bar("|Cf|", "%.3f"))
    # Ahead of the nose and above it: both wings' upper surfaces.
    p.camera_position = [(-3.5, -8.0, 12.5), (5.3, 0.0, 0.6), (0.45, 0.35, 0.82)]
    p.camera.zoom(1.08)
    p.screenshot(str(out))
    print(f"written {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("result", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/figures"), help="directory")
    ap.add_argument("--size", type=int, nargs=2, default=(1800, 1125))
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    wall = wall_mesh(a.result / "surface.dat")
    pressure_figure(volume_mesh(a.result / "volume.cgns"), wall, a.size, a.out / "readme_dpw.png")
    friction_figure(wall, a.size, a.out / "dpw_cf.png")


if __name__ == "__main__":
    main()
