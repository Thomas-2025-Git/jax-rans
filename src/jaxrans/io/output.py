"""Provenance: the git commit and the environment a result was made with.

Every result directory is self-describing (``io/results.py``): the case as
run, the commit, the library versions and the device travel with the fields.
Without that, a plot found three months later cannot be traced to the code
that made it.
"""

from __future__ import annotations

import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np


def git_revision(repo: str | Path | None = None) -> dict[str, Any]:
    """``{"commit", "dirty"}``; outside a repository the commit comes from a
    ``GIT_COMMIT`` file (a copy synced without ``.git``), else ``"unknown"`` -- never an error."""
    repo = Path(repo) if repo is not None else Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        return {"commit": commit, "dirty": bool(status)}
    except (subprocess.SubprocessError, OSError):
        # A copy synced without .git carries the hash in a file.
        stamp = repo / "GIT_COMMIT"
        if stamp.is_file():
            return {"commit": stamp.read_text().strip(), "dirty": False, "source": "GIT_COMMIT"}
        return {"commit": "unknown", "dirty": False}


def environment_record() -> dict[str, Any]:
    """Versions and device, for reproducing a run later."""
    record: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        import jax

        record["jax"] = jax.__version__
        record["jax_backend"] = jax.default_backend()
        record["jax_devices"] = [str(d) for d in jax.devices()]
        record["jax_device_kind"] = jax.devices()[0].device_kind
        record["jax_enable_x64"] = bool(jax.config.jax_enable_x64)
    except Exception:  # pragma: no cover - provenance must never break a run
        record["jax"] = "unavailable"
    return record


def _jsonable(obj: Any) -> Any:
    """Coerce numpy scalars and arrays into JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


