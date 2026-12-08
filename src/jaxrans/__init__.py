"""Differentiable compressible RANS in JAX.

Cell-centred finite-volume solver on structured single- and multi-block
grids, 2D and 3D: compressible Euler, laminar Navier-Stokes and
Spalart-Allmaras RANS, steady with derivatives of the converged forces, or
time-accurate (``run_unsteady``).

    from jaxrans import load_case, run, sensitivity
    result = run(load_case("examples/naca0012_laminar"))
    result.write()
    sensitivity(result, outputs=("cl", "cd"), parameters=("alpha",))

or, from the shell, ``python -m jaxrans examples/naca0012_euler``.

Float64 is enabled here, before any submodule creates an array: JAX only
honours the x64 flag if it is set before the first allocation.
"""

import jax as _jax

_jax.config.update("jax_enable_x64", True)

from .case import Case, CaseError, load_case  # noqa: E402
from .simulation import Result, UnsteadyResult, run, run_unsteady  # noqa: E402
from .io.monitor import RunLog  # noqa: E402
from .derivatives import Sensitivity, sensitivity  # noqa: E402

__all__ = ["Case", "CaseError", "Result", "RunLog", "Sensitivity", "UnsteadyResult", "load_case", "run",
           "run_unsteady", "sensitivity"]
__version__ = "0.2.0"
