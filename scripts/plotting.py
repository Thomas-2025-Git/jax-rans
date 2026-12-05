"""Figures from written results: fields, wall distributions, convergence, sweeps, grids.

    python scripts/plotting.py RESULT_DIR [--out DIR] [--window XMIN XMAX YMIN YMAX]
    python scripts/plotting.py SWEEP_DIR
    python scripts/plotting.py --grid CASE_DIR

Reads only what a run writes (``jaxrans.io.results``), never the solver, so
results computed on a cluster are plotted anywhere. Writes PNGs to
``<dir>/figures/``: ``mach.png``, ``cp_field.png``, ``cp.png``, ``cf.png``
(viscous), ``convergence.png``; for a sweep ``polar.png`` and ``cp_family.png``.
Outside the library on purpose: the library writes data (CGNS, Tecplot,
CSV) for ParaView and Tecplot; these are quick looks. Needs matplotlib.

Colours: magnitudes (Mach) on a one-hue sequential ramp; Cp, whose sign is the
point, diverging about Cp = 0; line series in a fixed order -- this code,
reference code, experiment.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SURFACE, TEXT, TEXT_SECONDARY, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
MESH = "#a9a7a1"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
SEQUENTIAL = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
DIVERGING = ("#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f4a6a5", "#e34948", "#a32c2c")
STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2.0,
}
WINDOW = (-0.4, 1.4, -0.6, 0.6)

Curve = tuple[np.ndarray, np.ndarray]


# --- Reading ----------------------------------------------------------------------


@dataclass(frozen=True)
class ResultFiles:
    """A result directory: per block ``(fields, x_node, y_node)``, the wall
    ``surface`` per body (``x``, ``y``, ``cp`` [, ``cf``]), histories."""

    name: str
    summary: dict
    blocks: list[tuple[dict, np.ndarray, np.ndarray]]
    surface: list[dict[str, np.ndarray]]
    history: dict[str, np.ndarray]

    @property
    def flow(self) -> dict:
        return self.summary["flow"]

    def bodies(self) -> list[dict[str, np.ndarray]]:
        return self.surface


SURFACE_KEYS = {"X": "x", "Y": "y", "CoefPressure": "cp", "CoefFriction": "cf"}


def load_result(directory: str | Path) -> ResultFiles:
    from jaxrans.io.results import load_result as load, read_volume

    saved = load(directory)
    zones = read_volume(saved.volume)
    if zones and zones[0]["nodes"].shape[0] == 3:
        raise SystemExit(f"{directory}: a 3D result; these figures are 2D only "
                         "(open volume.cgns and surface.dat in ParaView or Tecplot)")
    blocks = [(z, z["nodes"][0], z["nodes"][1]) for z in zones]
    surface = [{SURFACE_KEYS.get(k, k): v for k, v in zone.items()} for zone in saved.surface]
    return ResultFiles(saved.summary["case"], saved.summary, blocks, surface, saved.history)


def load_sweep(directory: str | Path) -> list[dict]:
    """``sweep.csv`` rows as dicts."""
    import csv

    with open(Path(directory) / "sweep.csv") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            if k not in ("Point", "Exit"):
                row[k] = float(v)
    return rows


# --- Drawing ----------------------------------------------------------------------


def _figure(**kwargs):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - optional dependency
        raise SystemExit("plotting needs matplotlib: pip install -e .[plot]") from error
    plt.rcParams.update(STYLE)
    return plt.subplots(layout="constrained", **kwargs)


def _save(fig, out: Path | None):
    if out is not None:
        import matplotlib.pyplot as plt

        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
    return fig


def _ramp(colours):
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("ramp", colours)


def _title(res: ResultFiles, what: str) -> str:
    f = res.flow
    re = "" if f.get("reynolds") is None else f", Re {f['reynolds']:.3g}"
    return f"{what}: {res.name}  (M {f['mach']:g}, α {f['alpha_deg']:g}°{re})"


def plot_field(res: ResultFiles, which: str, window=WINDOW, out: Path | None = None):
    """Cell values of ``"mach"`` (sonic line drawn) or ``"cp"`` in ``window``,
    block by block, the bodies filled."""
    from matplotlib.colors import Normalize, TwoSlopeNorm
    from matplotlib.patches import Polygon
    from matplotlib.ticker import MaxNLocator

    values = [fields["Mach" if which == "mach" else "CoefPressure"] for fields, _, _ in res.blocks]
    seen = np.concatenate([v[_in_window(x, y, window)] for v, (_, x, y) in zip(values, res.blocks)])
    if which == "mach":
        norm, cmap = Normalize(0.0, seen.max()), _ramp(SEQUENTIAL)
    else:
        lo, hi = min(seen.min(), -0.1), max(seen.max(), 0.1)
        norm, cmap = TwoSlopeNorm(vcenter=0.0, vmin=lo, vmax=hi), _ramp(DIVERGING)
    fig, ax = _figure(figsize=(8.0, 4.6))
    for v, (_, x, y) in zip(values, res.blocks):
        mesh = ax.pcolormesh(x, y, v, norm=norm, cmap=cmap, shading="flat", rasterized=True)
        if which == "mach" and v.max() > 1.0:
            xc = 0.25 * (x[:-1, :-1] + x[1:, :-1] + x[1:, 1:] + x[:-1, 1:])
            yc = 0.25 * (y[:-1, :-1] + y[1:, :-1] + y[1:, 1:] + y[:-1, 1:])
            ax.contour(xc, yc, v, levels=[1.0], colors=TEXT, linewidths=1.2)
    for body in res.bodies():
        ax.add_patch(Polygon(np.column_stack([body["x"], body["y"]]), facecolor=TEXT_SECONDARY,
                             edgecolor=TEXT, linewidth=0.8, zorder=5))
    label = "Mach number" if which == "mach" else "pressure coefficient Cp"
    ax.set(xlim=window[:2], ylim=window[2:], aspect="equal", xlabel="x / c", ylabel="y / c",
           title=_title(res, label.split(" Cp")[0].capitalize()))
    ax.grid(False)
    fig.colorbar(mesh, ax=ax, label=label, shrink=0.85, ticks=MaxNLocator(8))
    return _save(fig, out)


def _in_window(x, y, window):
    xc = 0.25 * (x[:-1, :-1] + x[1:, :-1] + x[1:, 1:] + x[:-1, 1:])
    yc = 0.25 * (y[:-1, :-1] + y[1:, :-1] + y[1:, 1:] + y[:-1, 1:])
    return (xc > window[0]) & (xc < window[1]) & (yc > window[2]) & (yc < window[3])


def plot_surface(res: ResultFiles, quantity: str = "cp", references: dict[str, Curve] | None = None,
                 out: Path | None = None):
    """Wall ``cp`` (suction up) or ``cf`` against x/c, body by body, with
    ``references`` (label -> points; dense ones drawn as lines) in slots 2 and 3."""
    fig, ax = _figure(figsize=(7.0, 4.4))
    bodies = res.bodies()
    for b, body in enumerate(bodies):
        x, value = body["x"], body[quantity]
        name = "this code" + (f", body {b}" if len(bodies) > 1 else "")
        k = int(np.argmin(x))
        if quantity == "cf" and 0 < k < x.size - 1:      # an airfoil: upper and lower from the LE
            ax.plot(x[k:], value[k:], color=SERIES[0], label=f"{name}, upper" if b == 0 else None)
            ax.plot(x[: k + 1], value[: k + 1], color=SERIES[0], linestyle=(0, (4, 2)),
                    label=f"{name}, lower" if b == 0 else None)
        else:
            closed = np.append(value, value[:1]) if k > 0 else value
            ax.plot(np.append(x, x[:1]) if k > 0 else x, closed, color=SERIES[0],
                    label="this code" if b == 0 else None)
    if quantity == "cf":
        ax.axhline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
    for slot, (label, (xr, yr)) in enumerate((references or {}).items(), start=1):
        style = (dict(linestyle=(0, (5, 2)), linewidth=1.5) if len(xr) > 120 else
                 dict(linestyle="none", marker="o", markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=0.8))
        ax.plot(xr, yr, color=SERIES[slot], label=label, **style)
    if quantity == "cp":
        ax.invert_yaxis()
    ax.set(xlabel="x / c", ylabel=quantity.capitalize(),
           title=_title(res, "Wall pressure" if quantity == "cp" else "Skin friction"))
    ax.legend(loc="best")
    return _save(fig, out)


def plot_grid(atlas, window=WINDOW, out: Path | None = None):
    """The grid near the bodies: block edges dark, walls coloured by body."""
    fig, axes = _figure(ncols=2, figsize=(12, 5))
    for ax, win in zip(axes, (None, window)):
        for block in atlas.mesh:
            x, y = np.asarray(block.x_node), np.asarray(block.y_node)
            ax.plot(x, y, color=MESH, lw=0.3)
            ax.plot(x.T, y.T, color=MESH, lw=0.3)
            for edge in (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]):
                ax.plot(x[edge], y[edge], color=TEXT_SECONDARY, lw=0.6)
        walls = atlas.walls.faces
        for body in range(walls.bodies):
            a, b = walls.a[walls.body == body], walls.b[walls.body == body]
            colour = SERIES[body % len(SERIES)]
            ax.plot(np.c_[a[:, 0], b[:, 0]].T, np.c_[a[:, 1], b[:, 1]].T, color=colour, lw=1.5)
            if win is not None:
                ax.annotate(f"body {body}", a[np.argmin(a[:, 0])], color=colour, fontsize=9,
                            xytext=(-30, 8), textcoords="offset points")
        ax.set_aspect("equal")
        ax.grid(False)
        if win is not None:
            ax.set(xlim=win[:2], ylim=win[2:])
    axes[0].set_title("whole domain")
    axes[1].set_title("near the bodies")
    return _save(fig, out)


def plot_convergence(res: ResultFiles, out: Path | None = None):
    fig, ax = _figure(figsize=(7.0, 3.6))
    h = res.history
    ax.semilogy(h["Iteration"], h["Res_Density"], color=SERIES[0], linewidth=1.5)
    ax.set(xlabel="iteration", ylabel="density residual (L2)", title=f"Convergence: {res.name}")
    return _save(fig, out)


def plot_result(directory: str | Path, out: str | Path | None = None, window=WINDOW,
                references: dict[str, dict[str, Curve]] | None = None) -> list[Path]:
    """Every standard figure of one result, with ``references`` per quantity
    (``"cp"``, ``"cf"``); returns the written paths."""
    res = load_result(directory)
    out = Path(out) if out is not None else Path(directory) / "figures"
    references = references or {}
    paths = {name: out / f"{name}.png" for name in ("mach", "cp_field", "cp", "cf", "convergence")}
    plot_field(res, "mach", window, paths["mach"])
    plot_field(res, "cp", window, paths["cp_field"])
    plot_surface(res, "cp", references.get("cp"), paths["cp"])
    if "cf" in res.surface[0]:
        plot_surface(res, "cf", references.get("cf"), paths["cf"])
    else:
        del paths["cf"]
    plot_convergence(res, paths["convergence"])
    return list(paths.values())


def plot_polar(directory: str | Path, out: Path | None = None):
    """CL-, CD-, CM-alpha and the drag polar of a sweep; points that did not
    converge or settle hollow."""
    rows = load_sweep(directory)
    alpha, cl, cd, cm = (np.array([r[k] for r in rows]) for k in ("Alpha", "CL", "CD", "CM"))
    steady = np.array([r["Exit"] in ("converged", "settled") for r in rows])
    fig, axes = _figure(nrows=2, ncols=2, figsize=(9.0, 7.0))
    for ax, x, y, labels in ((axes[0, 0], alpha, cl, ("α (deg)", "CL")), (axes[0, 1], alpha, cd, ("α (deg)", "CD")),
                             (axes[1, 0], alpha, cm, ("α (deg)", "CM (c/4, nose-up +)")),
                             (axes[1, 1], cd, cl, ("CD", "CL"))):
        ax.plot(x, y, color=SERIES[0], linewidth=1.5)
        ax.plot(x[steady], y[steady], "o", color=SERIES[0], markeredgecolor=SURFACE, label="converged or settled")
        ax.plot(x[~steady], y[~steady], "o", markerfacecolor=SURFACE, markeredgecolor=SERIES[0],
                markeredgewidth=1.5, label="not converged")
        ax.set(xlabel=labels[0], ylabel=labels[1])
    axes[0, 0].legend(loc="upper left")
    fig.suptitle(f"Sweep: {Path(directory).name}", fontweight="bold")
    return _save(fig, out)


def plot_cp_family(directory: str | Path, out: Path | None = None):
    """Wall Cp at up to six converged points of a sweep, on a sequential ramp."""
    rows = [r for r in load_sweep(directory) if r["Exit"] in ("converged", "settled")]
    rows = rows[:: max(1, len(rows) // 6)]
    ramp = _ramp(SEQUENTIAL[2:])          # from step 250: every shade readable on the surface
    fig, ax = _figure(figsize=(7.5, 4.8))
    for k, row in enumerate(rows):
        for b, body in enumerate(load_result(Path(directory) / row["Point"]).surface):
            ax.plot(body["x"], body["cp"], color=ramp(k / max(1, len(rows) - 1)), linewidth=1.6,
                    label=f"α {row['Alpha']:+.1f}°, M {row['Mach']:.3f}" if b == 0 else None)
    ax.invert_yaxis()
    ax.set(xlabel="x / c", ylabel="Cp", title=f"Wall pressure across the sweep: {Path(directory).name}")
    ax.legend(loc="lower right", ncols=2)
    return _save(fig, out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python scripts/plotting.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="a result or sweep directory; with --grid, a case directory")
    parser.add_argument("--grid", action="store_true", help="draw the case's grid (grid.png)")
    parser.add_argument("--out", type=Path, help="figure directory (default: DIRECTORY/figures)")
    parser.add_argument("--window", type=float, nargs=4, default=WINDOW,
                        metavar=("XMIN", "XMAX", "YMIN", "YMAX"), help="field plot window, chords")
    args = parser.parse_args(argv)
    out = args.out or args.directory / "figures"
    if args.grid:
        from jaxrans import load_case

        plot_grid(load_case(args.directory).grid(), tuple(args.window), out / "grid.png")
        paths = [out / "grid.png"]
    elif (args.directory / "sweep.csv").is_file():
        plot_polar(args.directory, out / "polar.png")
        plot_cp_family(args.directory, out=out / "cp_family.png")
        paths = [out / "polar.png", out / "cp_family.png"]
    else:
        paths = plot_result(args.directory, out, tuple(args.window))
    print("\n".join(map(str, paths)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
