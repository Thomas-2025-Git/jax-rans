"""The turbulence models by case-file name (``turbulence.model``).

``TURBULENCE_MODELS`` maps a name to a constructor ``(flow, mu_inf) ->
TurbulenceModel``, looked up before tracing like every registry; ``mu_inf``
(``M / Re``) may be traced (a sweep's Mach numbers, a sensitivity). To add a
model: subclass ``turbulence_model.TurbulenceModel``, register it here, and
give it a unit test.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

from .spalart_allmaras import SAModel
from .sst import SST_1994, SST_1994_V, SST_2003, SSTModel
from .turbulence_model import C_CR1_QCR2000, TurbulenceModel

TURBULENCE_MODELS: dict[str, Callable[..., TurbulenceModel]] = {
    "sa_noft2": SAModel.of,
    "sa_noft2_qcr": partial(SAModel.of, c_cr1=C_CR1_QCR2000),
    "sst": partial(SSTModel.of, variant=SST_2003),
    "sst_1994": partial(SSTModel.of, variant=SST_1994),
    "sst_1994_v": partial(SSTModel.of, variant=SST_1994_V),
}
"""Spalart-Allmaras without the ft2 term, with SA-neg, and the same with the
quadratic constitutive relation QCR2000 (physics/spalart_allmaras.py);
Menter's k-omega SST: SST-2003m, and the 1994 model as SSTm and SST-Vm
(physics/sst.py)."""


def turbulence_model(flow, mu_inf=None) -> TurbulenceModel | None:
    """The model of a ``FlowConditions``, ``mu_inf`` (possibly traced)
    replacing its ``M / Re``; ``None`` when laminar or inviscid."""
    if flow.turbulence is None:
        return None
    try:
        build = TURBULENCE_MODELS[flow.turbulence]
    except KeyError:
        raise ValueError(f"unknown turbulence model {flow.turbulence!r}. "
                         f"Available: {sorted(TURBULENCE_MODELS)}") from None
    return build(flow, flow.mu_inf if mu_inf is None else mu_inf)
