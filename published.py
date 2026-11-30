"""Saved page results.

The live app reads these files. Opening a page does not fit a model again.
Rebuild a file by rerunning the data script that writes it.
"""

from __future__ import annotations

import pickle
from pathlib import Path


def read(path: Path, version: int):
    if not path.exists():
        return None
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, TypeError):
        return None
    if not isinstance(payload, dict) or payload.get("version") != version:
        return None
    return payload.get("value")


def write(path: Path, version: int, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump({"version": version, "value": value}, handle, protocol=4)
    temporary.replace(path)
